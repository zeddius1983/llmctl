//! Session lifecycle: launching servers, persisting and rediscovering them,
//! and tracking their live status for the Session Manager.
//!
//! Process spawning/signalling is delegated to a [`SessionSupervisor`]
//! (ADR-005); this module owns the policy: port-conflict resolution, status
//! derivation (`Starting`/`Running`/`Stopped`/`Crashed`), and `/proc` sampling.

pub mod command;
pub mod context;
pub mod debug;
pub mod health;
pub mod logtail;
pub mod proc;
pub mod record;
pub mod supervisor;
pub mod telemetry;
pub mod throughput;

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, anyhow};

use command::Command;
use health::Health;
use logtail::LogTail;
use record::{DownloadRecord, RelayRecord, SessionRecord};
use supervisor::{DetachedSupervisor, LaunchSpec, SessionSupervisor};
use throughput::Throughput;

/// Observable lifecycle state of a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionStatus {
    /// llama.cpp is downloading one or more GGUF blobs into the Hub cache.
    Downloading,
    /// Process is up but `/health` isn't ready yet (model still loading).
    Starting,
    /// `/health` returned 200 (or it was previously Running and is still alive).
    Running,
    /// Stopped and waiting for the old process to exit before respawning.
    Restarting,
    /// We asked it to stop and the process is gone.
    Stopped,
    /// The process exited without us asking it to.
    Crashed,
    /// Alive but state can't be determined. Part of the documented state set
    /// (requirements §Session State Detection); reserved for richer health
    /// classification in Phase 4.
    #[allow(dead_code)]
    Unknown,
}

impl SessionStatus {
    /// Status glyph (matches the requirements' indicators).
    pub fn glyph(self) -> &'static str {
        match self {
            SessionStatus::Downloading => "⇩",
            SessionStatus::Running => "●",
            SessionStatus::Starting => "◐",
            SessionStatus::Restarting => "↻",
            SessionStatus::Crashed => "✖",
            SessionStatus::Stopped => "■",
            SessionStatus::Unknown => "?",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            SessionStatus::Downloading => "Downloading",
            SessionStatus::Running => "Running",
            SessionStatus::Starting => "Starting",
            SessionStatus::Restarting => "Restarting",
            SessionStatus::Crashed => "Crashed",
            SessionStatus::Stopped => "Stopped",
            SessionStatus::Unknown => "Unknown",
        }
    }

    /// Terminal states are not re-evaluated once reached.
    pub(crate) fn is_terminal(self) -> bool {
        matches!(self, SessionStatus::Stopped | SessionStatus::Crashed)
    }
}

/// A restart that has signalled the old process and is waiting for it to exit
/// before the replacement is spawned.
///
/// Respawning immediately is a race: the old server still holds its port, its
/// GPU memory, or — on the AMD NPU, which grants exactly one hardware context —
/// the device itself, and the replacement loses. Waiting is what makes a restart
/// land on the same port with the same resources.
struct PendingRestart {
    argv: Vec<String>,
    preferred_port: u16,
    /// The process being waited on: the *real* server, already re-acquired
    /// through any launcher wrapper. `None` if it was already gone.
    old_pid: Option<i32>,
    /// When politeness runs out and the old process gets SIGKILL.
    kill_at: std::time::Instant,
    /// Whether that escalation has happened, so it happens only once.
    escalated: bool,
}

/// How long a restart waits for a graceful exit before escalating to SIGKILL.
const RESTART_GRACE: std::time::Duration = std::time::Duration::from_secs(5);

/// One tracked session: its persisted record plus live, in-memory status.
pub struct Session {
    pub record: SessionRecord,
    pub status: SessionStatus,
    pub download_percent: Option<u8>,
    /// True once the user requested a stop/kill — distinguishes Stopped vs Crashed.
    requested_stop: bool,
    /// Prompt-processing and token-generation rates, and the position in the
    /// server's log they are read from.
    pub throughput: Throughput,
    /// How full the last request left the context.
    pub context: context::ContextFill,
    log_tail: LogTail,
    /// The tail of what the server has written, kept so the Session Manager can
    /// show it without re-reading the file. See [`remember`].
    recent: VecDeque<String>,
    /// Set while a restart is waiting out the old process; see [`PendingRestart`].
    restart_pending: Option<PendingRestart>,
    /// The requests a debug session recorded; `None` for one without a relay.
    pub debug: Option<debug::DebugLog>,
    /// The server reported that its model will never serve, and was stopped.
    telemetry_failed: bool,
}

impl Session {
    fn new(record: SessionRecord, status: SessionStatus) -> Self {
        let download_percent = download_percent(&record);
        let debug = record.relay.is_some().then(debug::DebugLog::default);
        Self {
            record,
            status,
            download_percent,
            requested_stop: false,
            throughput: Throughput::default(),
            context: context::ContextFill::default(),
            log_tail: LogTail::default(),
            recent: VecDeque::new(),
            restart_pending: None,
            debug,
            telemetry_failed: false,
        }
    }

    /// A session with pre-seeded rates, for rendering tests.
    #[cfg(test)]
    pub fn probe(record: SessionRecord, status: SessionStatus, throughput: Throughput) -> Self {
        Self { throughput, ..Self::new(record, status) }
    }

    /// Seconds the process has been alive (None for terminal states).
    pub fn uptime_secs(&self) -> Option<u64> {
        if self.status.is_terminal() {
            return None;
        }
        now_unix().checked_sub(self.record.started_unix)
    }

    /// The status glyph for this session: `◉` for one that is serving and
    /// recording its requests (the `debug` option), the status's own otherwise.
    /// Only Running changes: in every other state the server is not serving, and
    /// what matters is that.
    pub fn glyph(&self) -> &'static str {
        match self.status {
            SessionStatus::Running if self.debug.is_some() => "◉",
            status => status.glyph(),
        }
    }

    pub fn status_label(&self) -> String {
        session_status_label(self.status, self.download_percent)
    }

    /// The last `count` lines the server wrote, oldest first.
    pub fn recent_log(&self, count: usize) -> Vec<&str> {
        let skip = self.recent.len().saturating_sub(count);
        self.recent.iter().skip(skip).map(String::as_str).collect()
    }

    /// Seed the log tail directly, for rendering tests.
    #[cfg(test)]
    pub fn with_log(mut self, lines: &[&str]) -> Self {
        remember(&mut self.recent, &lines.iter().map(|l| l.to_string()).collect::<Vec<_>>());
        self
    }
}

/// How much of a session's log the Session Manager keeps in memory.
///
/// Deep enough to fill the pane on the tallest terminal anyone drives this with,
/// shallow enough that a dozen sessions cost a few hundred kilobytes between
/// them. The file keeps the rest; `L` opens it.
const RECENT_LINES: usize = 200;

/// Append what a server just wrote to the tail kept for it, dropping the oldest
/// lines past [`RECENT_LINES`].
///
/// Lines are cleaned on the way in, not on the way out: a progress bar redrawn
/// a thousand times arrives as one line holding a thousand states, and the pane
/// would otherwise reduce it again on every frame.
fn remember(recent: &mut VecDeque<String>, appended: &[String]) {
    for line in appended {
        let line = logtail::visible_line(line);
        if line.trim().is_empty() {
            continue;
        }
        if recent.len() == RECENT_LINES {
            recent.pop_front();
        }
        recent.push_back(line);
    }
}

fn session_status_label(status: SessionStatus, download_percent: Option<u8>) -> String {
    match download_percent {
        Some(percent) if status == SessionStatus::Downloading => {
            format!("Downloading ({percent}%)")
        }
        _ => status.label().into(),
    }
}

/// The model file a session has open, where its process token names one.
///
/// Only an absolute path locates storage. A tag (`qwen3:4b`) and a repo-relative
/// filename (`Q4_K_M/model.gguf`) are both non-empty and both resolve against
/// whatever the process's working directory happened to be, so treating either
/// as a path would compare it against an absolute deletion plan, match nothing,
/// and wave the deletion through.
fn storage_path(record: &SessionRecord) -> Option<PathBuf> {
    let path = PathBuf::from(&record.model_path);
    path.is_absolute().then_some(path)
}

/// The cache files a session's own transfer is writing.
///
/// A launch that fetches its own artifacts records where every blob is going,
/// and those paths are absolute even where the process token is not. They are
/// what identifies such a session's storage, because its *name* does not: the
/// online catalog calls a nested artifact `Q4/model.gguf` and the scanner that
/// finds the same file in the cache afterwards calls it `model.gguf`, so
/// deleting through the second one would answer a question the first was asked.
fn download_paths(record: &SessionRecord) -> Vec<PathBuf> {
    record
        .download
        .iter()
        .flat_map(|download| download.blobs.iter())
        .flat_map(|blob| [blob.complete_file.clone(), blob.incomplete_file.clone()])
        .collect()
}

/// Every absolute path in a session's own command line.
///
/// The model is not the only file a server holds open: a projector, an MTP
/// sidecar or a dFlash drafter is passed as its own flag, and a companion
/// already in the cache is named there and nowhere else — not in the process
/// token, and not in the download record, which lists only what this launch is
/// fetching. Deleting another quantization of the same repository would then
/// take a companion out from under a running server, because a companion is
/// spared only for the *cached* siblings the catalog lists and the running one
/// may not be among them.
///
/// Reading the argv over-blocks slightly: a log path or a binary is a path too.
/// Neither ever appears in a deletion plan, and erring towards refusing a
/// deletion is the right direction for a guard.
fn command_paths(record: &SessionRecord) -> impl Iterator<Item = PathBuf> + '_ {
    record.command.iter().map(PathBuf::from).filter(|path| path.is_absolute())
}

fn download_percent(record: &SessionRecord) -> Option<u8> {
    download_record_percent(record.download.as_ref()?)
}

fn download_record_percent(download: &DownloadRecord) -> Option<u8> {
    let expected: u128 = download.blobs.iter().map(|blob| blob.expected_bytes as u128).sum();
    if expected == 0 || download.blobs.is_empty() {
        return None;
    }
    let mut downloaded = 0_u128;
    let mut complete = true;
    for blob in &download.blobs {
        if blob.complete_file.is_file() {
            downloaded += blob.expected_bytes as u128;
        } else {
            complete = false;
            downloaded += std::fs::metadata(&blob.incomplete_file)
                .map(|metadata| metadata.len().min(blob.expected_bytes) as u128)
                .unwrap_or(0);
        }
    }
    if complete { None } else { Some(((downloaded.saturating_mul(100) / expected).min(99)) as u8) }
}

/// Everything the manager needs to launch a server. Built by the app from the
/// current runtime/model/profile selection and resolved options.
///
/// The argv is assembled by the runtime backend before it gets here — the
/// manager stays out of the business of knowing anyone's flags; it only patches
/// the `--port` value if the preferred port turns out to be taken.
pub struct LaunchRequest {
    pub runtime: String,
    pub model: String,
    /// The token that identifies this model in the server's own command line: a
    /// GGUF path for llama.cpp, a `name:size` tag for FastFlowLM. Used to
    /// re-acquire the process from `/proc`, so it must appear in the argv.
    pub model_path: String,
    /// The launch command, already built by the backend.
    pub command: Command,
    /// HTTP path whose `200` means "ready" for this runtime.
    pub health_path: String,
    pub download: Option<DownloadRecord>,
    pub profile: String,
    /// Total size of the model's files, for the Session Manager.
    pub size_bytes: Option<u64>,
    /// The compute backend the server will use, as the runtime resolved it.
    pub device: Option<String>,
    pub host: String,
    pub port: u16,
    /// Put a debug relay on `port` that records every generation request, and
    /// move the server itself to a private loopback port.
    pub debug: bool,
}

/// Owns the supervisor and the set of tracked sessions.
pub struct SessionManager {
    dir: PathBuf,
    log_dir: PathBuf,
    supervisor: Box<dyn SessionSupervisor>,
    pub sessions: Vec<Session>,
    persistence_errors: Vec<String>,
    health_checks: health::HealthChecks,
    telemetry: telemetry::Telemetry,
    /// The llmctl binary, which a debug session's relay runs as.
    relay_exe: Option<PathBuf>,
}

static SEQ: AtomicU64 = AtomicU64::new(0);

impl SessionManager {
    pub fn take_persistence_errors(&mut self) -> Vec<String> {
        std::mem::take(&mut self.persistence_errors)
    }

    /// Construct the manager, then rediscover sessions left running by a
    /// previous llmctl run (pruning any that are no longer alive).
    pub fn new(dir: PathBuf, log_dir: PathBuf) -> Self {
        let mut mgr = Self {
            dir,
            log_dir,
            supervisor: Box::new(DetachedSupervisor::new()),
            sessions: Vec::new(),
            persistence_errors: Vec::new(),
            health_checks: health::HealthChecks::default(),
            telemetry: telemetry::Telemetry::default(),
            relay_exe: relay_exe(),
        };
        mgr.rediscover();
        mgr
    }

    /// A manager whose supervisor never spawns, for tests about bookkeeping.
    #[cfg(test)]
    pub(crate) fn without_supervisor(dir: PathBuf, log_dir: PathBuf) -> Self {
        struct NeverSpawns;
        impl SessionSupervisor for NeverSpawns {
            fn spawn(&mut self, _spec: &LaunchSpec) -> Result<supervisor::Spawned> {
                Err(anyhow!("this test's supervisor does not spawn"))
            }
            fn stop(&self, _pid: i32) -> Result<()> {
                Ok(())
            }
            fn kill(&self, _pid: i32) -> Result<()> {
                Ok(())
            }
        }
        let mut mgr = Self {
            dir,
            log_dir,
            supervisor: Box::new(NeverSpawns),
            sessions: Vec::new(),
            persistence_errors: Vec::new(),
            health_checks: health::HealthChecks::default(),
            telemetry: telemetry::Telemetry::default(),
            relay_exe: None,
        };
        mgr.rediscover();
        mgr
    }

    /// Reload persisted records; keep those whose process is still alive and
    /// matches, delete the JSON for the rest (the spec's "stale records removed").
    pub fn rediscover(&mut self) {
        self.sessions.clear();
        for record in record::load_all(&self.dir) {
            let alive =
                proc::is_alive(record.pid) && proc::cmdline_matches(record.pid, &record.model_path);
            if alive {
                let status = if download_percent(&record).is_some() {
                    SessionStatus::Downloading
                } else {
                    SessionStatus::Starting
                };
                self.health_checks.request(probe_key(&record));
                let mut session = Session::new(record, status);
                // The log tail resumes near the end of the file, past the
                // lines a server prints once at load; see
                // `context::capacity_from_head`.
                let parse = crate::runtime::log_parsers(&session.record.runtime).context;
                session.context.size = context::capacity_from_head(&session.record.log_file, parse);
                self.sessions.push(session);
            } else {
                // The relay watches its server and leaves with it, but one
                // started by an older llmctl, or left behind by a crash, would
                // hold the session's port for good.
                stop_relay(self.supervisor.as_ref(), &record);
                record.delete(&self.dir);
            }
        }
        self.group_by_runtime();
    }

    /// Launch the already-built command in `req`, moving to a free port if the
    /// preferred one is taken. Returns the index of the new session.
    pub fn launch(&mut self, req: LaunchRequest) -> Result<usize> {
        let port = self.resolve_port(req.port, None);
        let upstream = if req.debug { Some(self.private_port()?) } else { None };

        // Every backend emits an explicit `--port`, so the resolved port can be
        // patched into the finished argv rather than rebuilding it. Behind a
        // relay the server takes the private port, on loopback only.
        let mut command = req.command;
        set_port_arg(&mut command.argv, upstream.unwrap_or(port));
        if upstream.is_some() {
            set_arg(&mut command.argv, "--host", "127.0.0.1");
            set_listen_host(&mut command.argv, "127.0.0.1");
        }

        let id = next_id();
        let log_file = supervisor::log_path(&self.log_dir, &id);
        let spec = LaunchSpec { argv: command.argv.clone(), log_file: log_file.clone() };
        let spawned = self.supervisor.spawn(&spec)?;
        let relay = match upstream {
            Some(upstream) => {
                let transcript = transcript_path(&self.log_dir, &id);
                let server = RelayedServer {
                    pid: spawned.pid,
                    binary: command.argv.first().cloned().unwrap_or_default(),
                    token: req.model_path.clone(),
                };
                let relay =
                    self.spawn_relay(&req.host, port, upstream, transcript, server, &log_file);
                match relay {
                    Ok(relay) => Some(relay),
                    Err(error) => {
                        let _ = self.supervisor.kill(spawned.pid);
                        return Err(error);
                    }
                }
            }
            None => None,
        };

        let record = SessionRecord {
            id,
            name: session_name(&req.model),
            runtime: req.runtime,
            model: req.model,
            model_path: req.model_path,
            size_bytes: req.size_bytes,
            device: req.device,
            profile: req.profile,
            pid: spawned.pid,
            host: req.host,
            port,
            command: command.argv,
            health_path: req.health_path,
            log_file,
            download: req.download,
            started_unix: now_unix(),
            relay,
        };
        if let Err(error) = record.save(&self.dir) {
            self.persistence_errors.push(format!(
                "{} (PID {}) is tracked in memory but its session record was not saved: {error}",
                record.name, record.pid
            ));
        }
        let status = if download_percent(&record).is_some() {
            SessionStatus::Downloading
        } else {
            SessionStatus::Starting
        };
        let launched = record.id.clone();
        self.sessions.push(Session::new(record, status));
        self.group_by_runtime();
        Ok(self
            .sessions
            .iter()
            .position(|session| session.record.id == launched)
            .unwrap_or(self.sessions.len() - 1))
    }

    /// Order the list so each runtime's sessions sit together, the groups in the
    /// order they first appeared and each group in launch order.
    ///
    /// The Session Manager heads every group with its runtime's name, and a list
    /// whose stored order differs from its displayed one would send the cursor
    /// jumping between groups on every keypress. Keeping the order here rather
    /// than in the renderer means the index a row is drawn at is the index every
    /// action uses.
    fn group_by_runtime(&mut self) {
        let mut order: Vec<String> = Vec::new();
        for session in &self.sessions {
            if !order.contains(&session.record.runtime) {
                order.push(session.record.runtime.clone());
            }
        }
        // Stable, so launch order survives inside each group.
        self.sessions.sort_by_key(|session| {
            order.iter().position(|runtime| *runtime == session.record.runtime).unwrap_or(0)
        });
    }

    /// The first session of `runtime` that still holds its resources — anything
    /// not yet Stopped or Crashed, including one still downloading, since that
    /// process is already up and will claim the device the moment it serves.
    ///
    /// Used to enforce [`crate::runtime::RuntimeBackend::single_session`].
    pub fn active_for_runtime(&self, runtime: &str) -> Option<&Session> {
        self.sessions.iter().find(|s| !s.status.is_terminal() && s.record.runtime == runtime)
    }

    /// Whether a live session of `runtime` is serving `model` and named no file
    /// on disk when it was launched.
    ///
    /// `model_path` holds the process token
    /// ([`RuntimeBackend::process_token`](crate::runtime::RuntimeBackend::process_token)),
    /// which only sometimes *is* a path: a FastFlowLM session records the tag
    /// `flm serve` was given, and a llama.cpp launch that fetches its own
    /// artifacts records the repo-relative filename it asked the Hub for.
    /// Neither locates storage, so those sessions are recognized by the name
    /// they were launched under — the only handle there is. Where a real path
    /// was recorded the files answer better (see
    /// [`SessionManager::active_model_paths`]), and two unrelated models that
    /// happen to share a filename stay independent.
    pub fn pathless_session_for(&self, runtime: &str, model: &str) -> bool {
        self.sessions.iter().any(|s| {
            !s.status.is_terminal()
                && s.record.runtime == runtime
                && s.record.model == model
                && storage_path(&s.record).is_none()
        })
    }

    /// Every file the live sessions of `runtime` have open or are writing —
    /// models, their companions, and the blobs a launch is still fetching.
    ///
    /// Names are not enough to decide what is in use: one GGUF reaches the
    /// catalog under more than one entry, and a session records the name it was
    /// launched under. The files it opened are the same either way.
    pub fn active_model_paths(&self, runtime: &str) -> Vec<PathBuf> {
        self.sessions
            .iter()
            .filter(|s| !s.status.is_terminal() && s.record.runtime == runtime)
            .flat_map(|s| {
                storage_path(&s.record)
                    .into_iter()
                    .chain(download_paths(&s.record))
                    .chain(command_paths(&s.record))
            })
            .collect()
    }

    /// The live pid that actually backs a session, re-acquiring the real server
    /// if a launcher wrapper re-exec'd or daemonized it under a different pid
    /// (and possibly its own session). Persists the record when the pid changes.
    /// Returns `None` if no live matching process exists.
    fn live_pid(&mut self, idx: usize) -> Option<i32> {
        let (pid, binary, model_path, port) = {
            let s = self.sessions.get(idx)?;
            let binary = s.record.command.first().cloned().unwrap_or_default();
            (s.record.pid, binary, s.record.model_path.clone(), s.record.server_port())
        };
        let exe = std::path::Path::new(&binary)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        // The recorded pid is authoritative only while it is the server binary.
        if proc::is_alive(pid)
            && proc::comm(pid).as_deref() == Some(&exe[..exe.len().min(15)])
            && proc::cmdline_matches(pid, &model_path)
        {
            return Some(pid);
        }
        // Otherwise the recorded pid is a launcher (or gone); find the real one.
        if let Some(real) = proc::find_server(&binary, &model_path, port) {
            if real != pid {
                let s = &mut self.sessions[idx];
                s.record.pid = real;
                if let Err(error) = s.record.save(&self.dir) {
                    self.persistence_errors.push(format!(
                        "Could not save PID {} for {}: {error}",
                        s.record.pid, s.record.name
                    ));
                }
            }
            return Some(real);
        }
        // Last resort: an unclassified but still-matching process is better than
        // signalling nothing.
        (proc::is_alive(pid) && proc::cmdline_matches(pid, &model_path)).then_some(pid)
    }

    pub fn poll_health(&mut self) {
        self.supervisor.reap();
        for (key, health) in self.health_checks.poll() {
            if health != Health::Ready {
                continue;
            }
            if let Some(session) = self.sessions.iter_mut().find(|session| {
                probe_key(&session.record) == key
                    && !session.status.is_terminal()
                    && session.restart_pending.is_none()
            }) {
                session.status = SessionStatus::Running;
                session.download_percent = None;
            }
        }
    }

    /// Refresh live status, rates and context fill for every session. Cheap enough
    /// to call on the periodic UI tick.
    pub fn refresh(&mut self) {
        self.poll_health();
        self.poll_telemetry();
        for idx in 0..self.sessions.len() {
            let session = &mut self.sessions[idx];
            if let (Some(log), Some(relay)) =
                (session.debug.as_mut(), session.record.relay.as_ref())
            {
                log.poll(&relay.transcript);
            }
            // A restart in flight owns this session until its replacement is up:
            // the old pid is on its way out and the new one does not exist yet,
            // so sampling it would only misread the gap as a crash.
            if self.sessions[idx].restart_pending.is_some() {
                continue;
            }
            if self.sessions[idx].status.is_terminal() {
                continue;
            }
            if self.live_pid(idx).is_none() {
                stop_relay(self.supervisor.as_ref(), &self.sessions[idx].record);
                let s = &mut self.sessions[idx];
                s.status =
                    if s.requested_stop { SessionStatus::Stopped } else { SessionStatus::Crashed };
                s.download_percent = None;
                continue;
            }

            let was_running = self.sessions[idx].status == SessionStatus::Running;
            let progress = download_percent(&self.sessions[idx].record);
            if let Some(poll) = crate::runtime::telemetry(&self.sessions[idx].record.runtime) {
                let record = &self.sessions[idx].record;
                // Straight to the server, past any debug relay: telemetry is
                // not a request worth recording.
                let host = if record.relay.is_some() { "127.0.0.1" } else { record.host.as_str() };
                self.telemetry.request(&record.id, host, record.server_port(), poll);
            }

            // The server already timed its own requests; read what it wrote
            // rather than timing anything here (see `session::throughput`).
            let parse = crate::runtime::log_parsers(&self.sessions[idx].record.runtime);
            let log_file = self.sessions[idx].record.log_file.clone();
            let appended = self.sessions[idx].log_tail.poll(&log_file);
            // Once a session is Running its status no longer depends on the
            // probe — the `was_running` arm below keeps it Running for as long
            // as the process lives — so re-probing every tick buys nothing. It
            // does cost something: servers that log each connection (FastFlowLM
            // logs four lines per request) fill their own log with llmctl's
            // health checks. Probe only while readiness is still in question.
            if !was_running {
                self.health_checks.request(probe_key(&self.sessions[idx].record));
            }
            let health = if was_running { Health::Ready } else { Health::Loading };

            let s = &mut self.sessions[idx];
            s.download_percent = progress;
            // In log order: a request's progress lines come before its summary,
            // and the summary is what ends it.
            let now = Instant::now();
            for line in &appended {
                if let Some(live) = (parse.live)(line) {
                    s.throughput.record_live(live, now);
                }
                if (parse.ends)(line) {
                    // `flm serve` runs one request at a time, unslotted.
                    s.throughput.record_end(None);
                }
                for measurement in (parse.throughput)(line) {
                    s.throughput.record(measurement);
                }
                for reading in (parse.context)(line) {
                    s.context.record(reading);
                }
            }
            remember(&mut s.recent, &appended);
            // Ready promotes to Running; otherwise keep Running if we were already
            // there (tolerate transient probe failures), else Starting.
            s.status = match health {
                Health::Ready => SessionStatus::Running,
                _ if was_running => SessionStatus::Running,
                _ if progress.is_some() => SessionStatus::Downloading,
                _ => SessionStatus::Starting,
            };
        }
    }

    /// Apply what telemetry polls reported, and stop any server whose model
    /// can never serve: Loom keeps such a process up, its readiness answering
    /// 503 forever, so without this the session would sit in Starting holding
    /// the device. Loom's reason goes into the session's log, where the Log
    /// pane shows it beside the Crashed status.
    fn poll_telemetry(&mut self) {
        let live: HashSet<String> = self
            .sessions
            .iter()
            .filter(|s| !s.status.is_terminal())
            .map(|s| s.record.id.clone())
            .collect();
        self.telemetry.retain(|id| live.contains(id));
        let now = Instant::now();
        for (id, events) in self.telemetry.poll() {
            let Some(idx) = self.sessions.iter().position(|s| s.record.id == id) else { continue };
            let mut failure = None;
            let s = &mut self.sessions[idx];
            for event in events {
                match event {
                    telemetry::Event::Live(live) => s.throughput.record_live(live, now),
                    telemetry::Event::Sample(sample) => s.throughput.record(sample),
                    telemetry::Event::End => s.throughput.record_end(None),
                    telemetry::Event::Context(reading) => s.context.record(reading),
                    telemetry::Event::Failed(message) => failure = Some(message),
                }
            }
            if let Some(message) = failure
                && !s.telemetry_failed
                && !s.requested_stop
            {
                s.telemetry_failed = true;
                append_log(
                    &s.record.log_file,
                    &format!("llmctl: the model failed to load: {message}"),
                );
                if let Some(pid) = self.live_pid(idx)
                    && let Err(error) = self.supervisor.stop(pid)
                {
                    self.persistence_errors.push(format!("Could not stop PID {pid}: {error}"));
                }
            }
        }
    }

    /// SIGTERM the server (re-acquiring the real pid behind a launcher wrapper).
    pub fn stop(&mut self, idx: usize) -> Result<()> {
        self.sessions.get_mut(idx).ok_or_else(|| anyhow!("no such session"))?.requested_stop = true;
        stop_relay(self.supervisor.as_ref(), &self.sessions[idx].record);
        match self.live_pid(idx) {
            Some(pid) => self.supervisor.stop(pid),
            None => Ok(()), // already gone
        }
    }

    /// SIGKILL the server (re-acquiring the real pid behind a launcher wrapper).
    pub fn kill(&mut self, idx: usize) -> Result<()> {
        self.sessions.get_mut(idx).ok_or_else(|| anyhow!("no such session"))?.requested_stop = true;
        stop_relay(self.supervisor.as_ref(), &self.sessions[idx].record);
        match self.live_pid(idx) {
            Some(pid) => self.supervisor.kill(pid),
            None => Ok(()),
        }
    }

    /// Ask the running process to stop, and arrange for the replacement to be
    /// spawned once it is actually gone.
    ///
    /// The respawn is deferred rather than immediate because SIGTERM only
    /// *starts* a shutdown: until the old server exits it still holds its port
    /// and its device, and a replacement launched in that window either lands on
    /// a different port or, on a single-session runtime, fails outright.
    /// [`SessionManager::poll_restarts`] finishes the job on the caller's tick,
    /// so nothing blocks the UI while the old process winds down.
    pub fn restart(&mut self, idx: usize) -> Result<()> {
        if self.sessions.get(idx).is_some_and(|s| s.restart_pending.is_some()) {
            return Err(anyhow!("already restarting"));
        }
        let live = self.live_pid(idx);
        let (argv, preferred_port) = {
            let s = self.sessions.get(idx).ok_or_else(|| anyhow!("no such session"))?;
            (s.record.command.clone(), s.record.port)
        };
        if let Some(pid) = live {
            let _ = self.supervisor.stop(pid);
        }
        // The replacement gets a relay of its own, watching its own process.
        stop_relay(self.supervisor.as_ref(), &self.sessions[idx].record);

        let session = &mut self.sessions[idx];
        session.restart_pending = Some(PendingRestart {
            argv,
            preferred_port,
            old_pid: live,
            kill_at: std::time::Instant::now() + RESTART_GRACE,
            escalated: false,
        });
        // Not a user-requested stop: the session is on its way back up, and must
        // not latch as Stopped if the old process disappears before the tick.
        session.requested_stop = false;
        session.status = SessionStatus::Restarting;
        Ok(())
    }

    /// Advance every pending restart: spawn the replacement for any whose old
    /// process has exited, and escalate to SIGKILL for any that has outstayed
    /// [`RESTART_GRACE`]. Cheap enough for the poll loop.
    ///
    /// Returns one message per restart whose replacement failed to spawn — the
    /// error the immediate-respawn version used to return from `restart` itself.
    /// A session that stays `Restarting` is one whose old process will not die;
    /// that is reported by showing it, not by inventing an outcome.
    pub fn poll_restarts(&mut self) -> Vec<String> {
        self.supervisor.reap();
        let mut errors = Vec::new();
        for idx in 0..self.sessions.len() {
            let Some((old_pid, kill_at, escalated)) = self.sessions[idx]
                .restart_pending
                .as_ref()
                .map(|p| (p.old_pid, p.kill_at, p.escalated))
            else {
                continue;
            };

            if !self.old_process_gone(idx, old_pid) {
                if !escalated && std::time::Instant::now() >= kill_at {
                    if let Some(pid) = old_pid {
                        let _ = self.supervisor.kill(pid);
                    }
                    if let Some(pending) = self.sessions[idx].restart_pending.as_mut() {
                        pending.escalated = true;
                    }
                }
                continue;
            }

            let Some(pending) = self.sessions[idx].restart_pending.take() else { continue };
            if let Err(error) = self.spawn_replacement(idx, pending) {
                self.sessions[idx].status = SessionStatus::Crashed;
                errors.push(format!("{}: {error}", self.sessions[idx].record.name));
            }
        }
        errors
    }

    /// Whether the process a restart is waiting on has exited. The argv check
    /// guards against a recycled pid looking like the old server.
    fn old_process_gone(&self, idx: usize, old_pid: Option<i32>) -> bool {
        let Some(pid) = old_pid else { return true };
        let Some(session) = self.sessions.get(idx) else { return true };
        !(proc::is_alive(pid) && proc::cmdline_matches(pid, &session.record.model_path))
    }

    /// Launch the replacement for a restart whose old process is gone, reusing
    /// the session slot. The preferred port is now genuinely free, so a restart
    /// normally comes back on the port it left.
    fn spawn_replacement(&mut self, idx: usize, pending: PendingRestart) -> Result<()> {
        let mut command = pending.argv;
        let port = self.resolve_port(pending.preferred_port, Some(idx));
        let old_relay = self.sessions[idx].record.relay.clone();
        let upstream = match old_relay {
            Some(_) => Some(self.private_port()?),
            None => None,
        };
        set_port_arg(&mut command, upstream.unwrap_or(port));

        let id = next_id();
        let log_file = supervisor::log_path(&self.log_dir, &id);
        let spec = LaunchSpec { argv: command.clone(), log_file: log_file.clone() };
        let spawned = self.supervisor.spawn(&spec)?;
        // The transcript carries over, so the Debug pane keeps the requests
        // the session served before the restart.
        let relay = match (old_relay, upstream) {
            (Some(old), Some(upstream)) => {
                let host = self.sessions[idx].record.host.clone();
                let server = RelayedServer {
                    pid: spawned.pid,
                    binary: command.first().cloned().unwrap_or_default(),
                    token: self.sessions[idx].record.model_path.clone(),
                };
                match self.spawn_relay(&host, port, upstream, old.transcript, server, &log_file) {
                    Ok(relay) => Some(relay),
                    Err(error) => {
                        let _ = self.supervisor.kill(spawned.pid);
                        return Err(error);
                    }
                }
            }
            _ => None,
        };

        let session = &mut self.sessions[idx];
        let old_record = session.record.clone();
        session.record.id = id;
        session.record.pid = spawned.pid;
        session.record.port = port;
        session.record.command = command;
        session.record.log_file = log_file;
        session.record.started_unix = now_unix();
        session.record.relay = relay;
        match session.record.save(&self.dir) {
            Ok(()) => old_record.delete(&self.dir),
            Err(error) => self.persistence_errors.push(format!(
                "{} restarted (PID {}) but its session record was not saved: {error}",
                session.record.name, session.record.pid
            )),
        }
        session.download_percent = download_percent(&session.record);
        session.status = if session.download_percent.is_some() {
            SessionStatus::Downloading
        } else {
            SessionStatus::Starting
        };
        session.requested_stop = false;
        // A registration failure latched for the old process must not hide the
        // replacement's: it would neither be logged nor stopped, and the
        // session would sit in Starting on a server holding its device.
        session.telemetry_failed = false;
        // The rates, the context fill and the read position belong to the
        // process that just went away. The replacement writes its own log from
        // byte zero and has said nothing yet about how fast it runs or how full
        // it is; carrying any of it across would show the old process's figures
        // as if they were the new one's. Its context size comes back from its
        // own load line.
        session.throughput = Throughput::default();
        session.context = context::ContextFill::default();
        session.log_tail = LogTail::default();
        session.recent.clear();
        Ok(())
    }

    /// Drop a terminated session (deletes its JSON). No-op if still alive.
    pub fn remove(&mut self, idx: usize) -> bool {
        let Some(session) = self.sessions.get(idx) else {
            return false;
        };
        if !session.status.is_terminal() {
            return false;
        }
        session.record.delete(&self.dir);
        // A transcript holds whole conversations; it goes with the session
        // rather than accumulating unseen.
        if let Some(relay) = &session.record.relay {
            for path in [relay.transcript.clone(), crate::relay::rotated(&relay.transcript)] {
                let _ = std::fs::remove_file(path);
            }
        }
        self.sessions.remove(idx);
        true
    }

    /// Choose a bindable port at or after `preferred`, skipping ports already
    /// used by other live sessions (`except` is excluded, e.g. during restart).
    fn resolve_port(&self, preferred: u16, except: Option<usize>) -> u16 {
        let in_use: Vec<u16> = self
            .sessions
            .iter()
            .enumerate()
            .filter(|(i, s)| Some(*i) != except && !s.status.is_terminal())
            .flat_map(|(_, s)| [s.record.port, s.record.server_port()])
            .collect();

        let mut port = preferred.max(1);
        for _ in 0..256 {
            if !in_use.contains(&port) && health::port_is_free(port) {
                return port;
            }
            port = port.saturating_add(1);
        }
        preferred
    }

    /// A free loopback port for a server behind a debug relay, chosen by the
    /// kernel so it stays clear of the ports users pick.
    fn private_port(&self) -> Result<u16> {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0))
            .map_err(|error| anyhow!("no free loopback port for the server: {error}"))?;
        Ok(listener.local_addr()?.port())
    }

    /// Start the relay that records a debug session's requests, listening on
    /// the session's endpoint and forwarding to its server.
    fn spawn_relay(
        &mut self,
        host: &str,
        port: u16,
        upstream: u16,
        transcript: PathBuf,
        server: RelayedServer,
        log_file: &std::path::Path,
    ) -> Result<RelayRecord> {
        let exe = self
            .relay_exe
            .clone()
            .ok_or_else(|| anyhow!("cannot find the llmctl binary to run the debug relay"))?;
        let args = crate::relay::Args {
            host: host.to_string(),
            port,
            upstream,
            transcript: transcript.clone(),
            watch: Some(server.pid),
            server: Some((server.binary, server.token)),
        };
        let spec = LaunchSpec { argv: args.argv(&exe), log_file: log_file.to_path_buf() };
        let spawned = self.supervisor.spawn(&spec)?;
        Ok(RelayRecord { pid: spawned.pid, upstream_port: upstream, transcript })
    }
}

/// The server a relay fronts, as the relay is to follow it: the pid llmctl
/// spawned, and the binary and model token that re-acquire the real server if
/// that pid was a launcher (see [`proc::find_server`]).
struct RelayedServer {
    pid: i32,
    binary: String,
    token: String,
}

/// The running llmctl binary, for starting relays. Replacing the binary while
/// llmctl runs (a `cargo install` over it) leaves `/proc/self/exe` pointing at
/// a deleted file; the new one at the same path is what a relay should run.
fn relay_exe() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let text = exe.to_string_lossy();
    match text.strip_suffix(" (deleted)") {
        Some(path) => Some(PathBuf::from(path)),
        None => Some(exe),
    }
}

/// A debug session's transcript, beside its log.
fn transcript_path(log_dir: &std::path::Path, id: &str) -> PathBuf {
    log_dir.join(format!("session-{id}.debug.jsonl"))
}

/// Stop a session's relay, if it has one still running. The relay is
/// recognized by its transcript path, so a recycled pid is left alone.
fn stop_relay(supervisor: &dyn SessionSupervisor, record: &SessionRecord) {
    if let Some(relay) = &record.relay
        && proc::is_alive(relay.pid)
        && proc::cmdline_matches(relay.pid, &relay.transcript.display().to_string())
    {
        let _ = supervisor.stop(relay.pid);
    }
}

fn probe_key(record: &SessionRecord) -> health::ProbeKey {
    health::ProbeKey {
        session: record.id.clone(),
        pid: record.pid,
        host: record.host.clone(),
        port: record.port,
        path: record.health_path.clone(),
    }
}

/// Add a line of llmctl's own to a session's log, best effort.
fn append_log(path: &Path, line: &str) {
    use std::io::Write;
    if let Ok(mut file) = std::fs::OpenOptions::new().append(true).open(path) {
        let _ = writeln!(file, "{line}");
    }
}

/// Seconds since the Unix epoch.
fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// A unique-ish session id: `<unix-seconds>-<counter>`.
fn next_id() -> String {
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{}-{}", now_unix(), seq)
}

/// Derive a session name like `qwen3-32b-q6_k-coding` from model + profile.
/// A session's display name: the model alone. The profile is a column of its
/// own in the Session Manager, so folding it in here would say it twice.
fn session_name(model: &str) -> String {
    slug(model.strip_suffix(".gguf").unwrap_or(model))
}

/// Lowercase, replacing runs of non-alphanumeric characters with a single dash.
fn slug(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_dash = false;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches('-').to_string()
}

/// Replace the value following `--port` in an argv (used on restart).
fn set_port_arg(argv: &mut [String], port: u16) {
    set_arg(argv, "--port", &port.to_string());
    // Loom names its endpoint as one `--listen=HOST:PORT` argument.
    for arg in argv.iter_mut() {
        if let Some(addr) = arg.strip_prefix(LISTEN)
            && let Some((host, _)) = addr.rsplit_once(':')
        {
            *arg = format!("{LISTEN}{host}:{port}");
        }
    }
}

/// The flag prefix of Loom's endpoint argument.
const LISTEN: &str = "--listen=";

/// Point a `--listen=HOST:PORT` argument at `host`, keeping its port.
fn set_listen_host(argv: &mut [String], host: &str) {
    for arg in argv.iter_mut() {
        if let Some(addr) = arg.strip_prefix(LISTEN)
            && let Some((_, port)) = addr.rsplit_once(':')
        {
            *arg = format!("{LISTEN}{host}:{port}");
        }
    }
}

/// Replace the value following `flag` in an argv.
fn set_arg(argv: &mut [String], flag: &str, value: &str) {
    if let Some(i) = argv.iter().position(|a| a == flag)
        && let Some(v) = argv.get_mut(i + 1)
    {
        *v = value.to_string();
    }
}

/// Format an uptime in seconds compactly, e.g. `2h 17m`, `3m`, `12s`.
pub fn format_uptime(secs: u64) -> String {
    let (h, m, s) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    if h > 0 {
        format!("{h}h {m}m")
    } else if m > 0 {
        format!("{m}m {s}s")
    } else {
        format!("{s}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_record_write_keeps_the_launched_session_manageable() {
        struct FakeSpawner;
        impl SessionSupervisor for FakeSpawner {
            fn spawn(&mut self, _: &LaunchSpec) -> Result<supervisor::Spawned> {
                Ok(supervisor::Spawned { pid: i32::MAX })
            }
            fn stop(&self, _: i32) -> Result<()> {
                Ok(())
            }
            fn kill(&self, _: i32) -> Result<()> {
                Ok(())
            }
        }
        let root =
            std::env::temp_dir().join(format!("llmctl-record-failure-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let mut manager = SessionManager::without_supervisor(root.join("missing"), root.clone());
        manager.supervisor = Box::new(FakeSpawner);
        let index = manager
            .launch(LaunchRequest {
                runtime: "llama.cpp".into(),
                model: "model".into(),
                model_path: "model".into(),
                command: Command { argv: vec!["fake".into(), "--port".into(), "18934".into()] },
                health_path: "/health".into(),
                download: None,
                profile: "Default".into(),
                size_bytes: None,
                device: None,
                host: "127.0.0.1".into(),
                port: 18934,
                debug: false,
            })
            .unwrap();
        assert_eq!(manager.sessions[index].record.pid, i32::MAX);
        assert_eq!(manager.sessions[index].status, SessionStatus::Starting);
        assert_eq!(manager.take_persistence_errors().len(), 1);
        assert!(manager.take_persistence_errors().is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_log_tail_keeps_the_last_lines_as_a_terminal_would_show_them() {
        let mut recent = VecDeque::new();

        // A progress bar redrawn in place is one line, in its final state.
        remember(
            &mut recent,
            &[
                "starting".into(),
                "\u{1b}[?25l\r\u{1b}[K[FLM]  Downloading: 0.3% (6.0MB / 2340.0MB)\r\u{1b}[K[FLM]  Downloading: 100.0% (2340.0MB / 2340.0MB)".into(),
                // Nothing but control bytes was never on screen at all.
                "\u{1b}[?25l\u{1b}[?25h".into(),
                "   ".into(),
            ],
        );
        assert_eq!(
            recent.iter().collect::<Vec<_>>(),
            ["starting", "[FLM]  Downloading: 100.0% (2340.0MB / 2340.0MB)"]
        );

        // Past the cap the oldest lines go, and the newest are the ones kept.
        let flood: Vec<String> = (0..RECENT_LINES * 2).map(|i| format!("line {i}")).collect();
        remember(&mut recent, &flood);
        assert_eq!(recent.len(), RECENT_LINES);
        assert_eq!(recent.front().map(String::as_str), Some("line 200"));
        assert_eq!(recent.back().map(String::as_str), Some("line 399"));
    }

    /// A debug session's server listens privately; its record still names the
    /// public port, and records from before the relay existed still load.
    #[test]
    fn a_relayed_record_finds_its_server_on_the_private_port() {
        let json = r#"{"id":"1","name":"n","runtime":"llama.cpp","model":"m",
            "model_path":"/m.gguf","profile":"p","pid":7,"host":"127.0.0.1","port":8000,
            "command":["llama-server"],"log_file":"/l","started_unix":0}"#;
        let mut record: SessionRecord = serde_json::from_str(json).unwrap();
        assert_eq!((record.relay.as_ref(), record.server_port()), (None, 8000));
        assert!(!serde_json::to_string(&record).unwrap().contains("relay"));

        record.relay =
            Some(RelayRecord { pid: 8, upstream_port: 41234, transcript: "/t.jsonl".into() });
        let record: SessionRecord =
            serde_json::from_str(&serde_json::to_string(&record).unwrap()).unwrap();
        assert_eq!((record.port, record.server_port()), (8000, 41234));
        assert_eq!(record.endpoint(), "http://127.0.0.1:8000/v1");

        let mut argv: Vec<String> =
            ["s", "--host", "0.0.0.0", "--port", "8000"].map(String::from).to_vec();
        set_port_arg(&mut argv, 41234);
        set_arg(&mut argv, "--host", "127.0.0.1");
        assert_eq!(argv, ["s", "--host", "127.0.0.1", "--port", "41234"]);
    }

    /// A recording session that is serving says so in its glyph; in any other
    /// state the glyph is the status's own.
    #[test]
    fn a_recording_session_is_marked_only_while_it_serves() {
        let json = r#"{"id":"1","name":"n","runtime":"llama.cpp","model":"m",
            "model_path":"/m.gguf","profile":"p","pid":7,"host":"127.0.0.1","port":8000,
            "command":["llama-server"],"log_file":"/l","started_unix":0}"#;
        let record: SessionRecord = serde_json::from_str(json).unwrap();
        let mut session = Session::new(record, SessionStatus::Running);
        assert_eq!(session.glyph(), "●");
        session.debug = Some(debug::DebugLog::default());
        assert_eq!(session.glyph(), "◉");
        for status in [SessionStatus::Starting, SessionStatus::Stopped, SessionStatus::Crashed] {
            session.status = status;
            assert_eq!(session.glyph(), status.glyph());
        }
    }

    #[test]
    fn the_log_tail_hands_out_its_newest_lines() {
        let session = Session::new(
            record::SessionRecord {
                id: "1".into(),
                name: "n".into(),
                runtime: "llama.cpp".into(),
                model: "m".into(),
                model_path: "m".into(),
                profile: "p".into(),
                size_bytes: None,
                device: None,
                pid: 1,
                host: "127.0.0.1".into(),
                port: 8000,
                command: vec![],
                health_path: "/health".into(),
                log_file: Default::default(),
                download: None,
                started_unix: 0,
                relay: None,
            },
            SessionStatus::Running,
        )
        .with_log(&["a", "b", "c"]);
        assert_eq!(session.recent_log(2), ["b", "c"], "the tail, not the head");
        assert_eq!(session.recent_log(9), ["a", "b", "c"], "asking for more is not an error");
    }

    #[test]
    fn slug_and_session_name() {
        assert_eq!(slug("Qwen3-32B-Q6_K"), "qwen3-32b-q6_k");
        assert_eq!(slug("Long Context"), "long-context");
        // The profile is its own column and is deliberately not folded in.
        assert_eq!(session_name("Gemma-27B-Q4_K_M.gguf"), "gemma-27b-q4_k_m");
    }

    #[test]
    fn uptime_formats_by_magnitude() {
        assert_eq!(format_uptime(45), "45s");
        assert_eq!(format_uptime(125), "2m 5s");
        assert_eq!(format_uptime(8225), "2h 17m");
    }

    #[test]
    fn download_progress_sums_complete_and_partial_shards() {
        use crate::session::record::DownloadBlob;

        let root = std::env::temp_dir().join(format!("llmctl-progress-{}", now_unix()));
        std::fs::create_dir_all(&root).unwrap();
        let first_complete = root.join("first");
        let second_incomplete = root.join("second.incomplete");
        let second_complete = root.join("second");
        std::fs::write(&first_complete, vec![0; 100]).unwrap();
        std::fs::write(&second_incomplete, vec![0; 34]).unwrap();
        let download = DownloadRecord {
            blobs: vec![
                DownloadBlob {
                    incomplete_file: root.join("first.incomplete"),
                    complete_file: first_complete,
                    expected_bytes: 100,
                },
                DownloadBlob {
                    incomplete_file: second_incomplete,
                    complete_file: second_complete.clone(),
                    expected_bytes: 100,
                },
            ],
        };

        assert_eq!(download_record_percent(&download), Some(67));
        std::fs::write(second_complete, vec![0; 100]).unwrap();
        assert_eq!(download_record_percent(&download), None);
        let _ = std::fs::remove_dir_all(root);
    }

    /// The single-session guard must see a session that is still starting or
    /// downloading (the device is spoken for) but ignore one that has ended.
    #[test]
    fn active_for_runtime_matches_only_live_sessions_of_that_runtime() {
        fn record(runtime: &str) -> SessionRecord {
            SessionRecord {
                id: "0-0".into(),
                name: format!("{runtime}-model"),
                runtime: runtime.into(),
                model: "m".into(),
                model_path: "m".into(),
                profile: "Default".into(),
                size_bytes: None,
                device: None,
                pid: 1,
                host: "127.0.0.1".into(),
                port: 1,
                command: vec![],
                health_path: "/health".into(),
                log_file: PathBuf::new(),
                download: None,
                started_unix: 0,
                relay: None,
            }
        }

        let dir = std::env::temp_dir().join(format!("llmctl-active-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut mgr = SessionManager::new(dir.clone(), dir);
        mgr.sessions = vec![
            Session::new(record("FastFlowLM"), SessionStatus::Crashed),
            Session::new(record("llama.cpp"), SessionStatus::Running),
        ];
        assert!(mgr.active_for_runtime("FastFlowLM").is_none(), "a crashed session is not live");
        assert!(mgr.active_for_runtime("vLLM").is_none(), "unknown runtime");
        assert!(mgr.active_for_runtime("llama.cpp").is_some());

        // Downloading counts: the process is up and will claim the device.
        mgr.sessions[0].status = SessionStatus::Downloading;
        assert!(mgr.active_for_runtime("FastFlowLM").is_some());
    }

    #[test]
    fn downloading_status_includes_percentage() {
        assert_eq!(session_status_label(SessionStatus::Downloading, Some(67)), "Downloading (67%)");
        assert_eq!(session_status_label(SessionStatus::Starting, None), "Starting");
    }

    fn opt(key: &str, value: &str) -> crate::domain::OptionItem {
        crate::domain::OptionItem {
            spec: crate::runtime::llama_cpp::SCHEMA.spec(key).unwrap(),
            value: value.into(),
            default: String::new(),
            range: None,
        }
    }

    /// Full pipeline against a real HTTP server that answers `/health` with 200:
    /// launch → Starting/Running → rediscover (new manager) → stop → Stopped →
    /// remove. Uses a local Python HTTP server.
    #[test]
    fn launch_lifecycle_with_fake_server() {
        use std::thread::sleep;
        use std::time::Duration;

        let base = std::env::temp_dir().join(format!("llmctl-life-{}", std::process::id()));
        let sess_dir = base.join("sessions");
        let log_dir = base.join("logs");
        std::fs::create_dir_all(&sess_dir).unwrap();
        std::fs::create_dir_all(&log_dir).unwrap();

        // A standalone executable that ignores llama flags and serves /health.
        let server = base.join("fake-server");
        std::fs::write(
            &server,
            "#!/usr/bin/env python3\n\
             import sys, http.server\n\
             port = 0\n\
             a = sys.argv\n\
             for i, x in enumerate(a):\n\
             \x20   if x == '--port':\n\
             \x20       port = int(a[i + 1])\n\
             class H(http.server.BaseHTTPRequestHandler):\n\
             \x20   def do_GET(self):\n\
             \x20       self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n\
             \x20   def log_message(self, *a):\n\
             \x20       pass\n\
             http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()\n",
        )
        .unwrap();
        std::fs::set_permissions(&server, std::os::unix::fs::PermissionsExt::from_mode(0o755))
            .unwrap();

        let command = crate::runtime::llama_cpp::command::LocalCommand {
            binary: &server.display().to_string(),
            model_path: "/models/fake.gguf",
            draft_path: None,
            projector_path: None,
        }
        .build(&[opt("host", "127.0.0.1"), opt("port", "18900")]);
        let request = || LaunchRequest {
            runtime: "llama.cpp".into(),
            model: "fake.gguf".into(),
            model_path: "/models/fake.gguf".into(),
            command: command.clone(),
            health_path: "/health".into(),
            download: None,
            profile: "Default".into(),
            size_bytes: None,
            device: None,
            host: "127.0.0.1".into(),
            port: 18900,
            debug: false,
        };

        let mut mgr = SessionManager::new(sess_dir.clone(), log_dir.clone());
        // Another test thread spawning a process while the script above was
        // still open for writing hands that child the write descriptor until
        // it execs, and Linux refuses to exec a file open for writing
        // (ETXTBSY). The window is brief; a failed spawn records nothing.
        let mut attempts = 0;
        let idx = loop {
            match mgr.launch(request()) {
                Ok(idx) => break idx,
                Err(error)
                    if attempts < 20
                        && error.chain().any(|cause| {
                            cause.downcast_ref::<std::io::Error>().is_some_and(|io| {
                                io.kind() == std::io::ErrorKind::ExecutableFileBusy
                            })
                        }) =>
                {
                    attempts += 1;
                    sleep(Duration::from_millis(50));
                }
                Err(error) => panic!("launch: {error:?}"),
            }
        };
        let pid = mgr.sessions[idx].record.pid;
        let port = mgr.sessions[idx].record.port;

        // Wait until /health reports Running.
        let mut running = false;
        for _ in 0..50 {
            mgr.refresh();
            if mgr.sessions[idx].status == SessionStatus::Running {
                running = true;
                break;
            }
            sleep(Duration::from_millis(100));
        }
        assert!(running, "session should reach Running via /health");
        assert!(mgr.sessions[idx].record.file_in(&sess_dir).exists(), "json persisted");

        // A fresh manager rediscovers the live session.
        let rediscovered = SessionManager::new(sess_dir.clone(), log_dir.clone());
        assert_eq!(rediscovered.sessions.len(), 1, "rediscovered the running session");
        assert_eq!(rediscovered.sessions[0].record.port, port);

        // Stop it; it should become Stopped (we requested it).
        mgr.stop(idx).expect("stop");
        let mut stopped = false;
        for _ in 0..50 {
            mgr.refresh();
            if mgr.sessions[idx].status == SessionStatus::Stopped {
                stopped = true;
                break;
            }
            sleep(Duration::from_millis(100));
        }
        assert!(stopped, "session should be Stopped after SIGTERM");
        // `Stopped` can latch a moment before the process fully exits (its
        // /proc cmdline empties during teardown), so poll for it to disappear.
        let mut gone = false;
        for _ in 0..50 {
            if !proc::is_alive(pid) {
                gone = true;
                break;
            }
            sleep(Duration::from_millis(100));
        }
        assert!(gone, "process gone after SIGTERM");

        // Remove the terminated record.
        assert!(mgr.remove(idx), "terminated session removable");
        assert!(mgr.sessions.is_empty());
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A restart must not spawn the replacement while the old process is still
    /// alive: on the AMD NPU the second process loses the race for the hardware
    /// context, and on any runtime it can be pushed off its own port.
    #[test]
    fn restart_waits_for_the_old_process_before_respawning() {
        use std::thread::sleep;
        use std::time::Duration;

        let base = std::env::temp_dir().join(format!("llmctl-restart-{}", std::process::id()));
        let sess_dir = base.join("sessions");
        let log_dir = base.join("logs");
        std::fs::create_dir_all(&sess_dir).unwrap();
        std::fs::create_dir_all(&log_dir).unwrap();

        // `sleep` ignores SIGTERM's urgency no more than any other process, but
        // it takes a moment to die — which is exactly the window under test.
        let req = LaunchRequest {
            runtime: "FastFlowLM".into(),
            model: "qwen3:0.6b".into(),
            model_path: "300".into(),
            command: Command { argv: vec!["sleep".into(), "300".into()] },
            health_path: "/v1/models".into(),
            download: None,
            profile: "Default".into(),
            size_bytes: None,
            device: None,
            host: "127.0.0.1".into(),
            port: 18930,
            debug: false,
        };

        let mut mgr = SessionManager::new(sess_dir.clone(), log_dir.clone());
        let idx = mgr.launch(req).expect("launch");
        sleep(Duration::from_millis(200)); // let exec happen
        let old_pid = mgr.sessions[idx].record.pid;
        let old_port = mgr.sessions[idx].record.port;

        mgr.restart(idx).expect("restart");
        assert_eq!(mgr.sessions[idx].status, SessionStatus::Restarting);
        assert_eq!(mgr.sessions[idx].record.pid, old_pid, "respawned before the old process died");
        // A second R while one is in flight must not stack another respawn.
        assert!(mgr.restart(idx).is_err(), "restart should refuse to overlap itself");
        // Refreshing mid-restart must not read the gap as a crash.
        mgr.refresh();
        assert_eq!(mgr.sessions[idx].status, SessionStatus::Restarting);

        let mut respawned = false;
        for _ in 0..50 {
            mgr.poll_restarts();
            if mgr.sessions[idx].status != SessionStatus::Restarting {
                respawned = true;
                break;
            }
            sleep(Duration::from_millis(100));
        }
        assert!(respawned, "restart never completed");
        assert!(!proc::is_alive(old_pid), "the old process outlived the restart");
        assert_ne!(mgr.sessions[idx].record.pid, old_pid, "a new process should be running");
        // The port was genuinely free by the time we spawned, so it is reused.
        assert_eq!(mgr.sessions[idx].record.port, old_port, "restart moved to a different port");

        let _ = mgr.kill(idx);
        let _ = std::fs::remove_dir_all(&base);
    }

    /// With nothing left alive to wait for, the first poll respawns immediately.
    #[test]
    fn restarting_a_dead_session_respawns_on_the_first_poll() {
        use std::thread::sleep;
        use std::time::Duration;

        let base = std::env::temp_dir().join(format!("llmctl-restart-dead-{}", std::process::id()));
        std::fs::create_dir_all(&base).unwrap();
        let mut mgr = SessionManager::new(base.join("sessions"), base.join("logs"));
        mgr.sessions.push(Session::new(
            SessionRecord {
                id: "0-0".into(),
                name: "dead".into(),
                runtime: "llama.cpp".into(),
                model: "m".into(),
                model_path: "300".into(),
                profile: "Default".into(),
                size_bytes: None,
                device: None,
                pid: -1,
                host: "127.0.0.1".into(),
                port: 18931,
                command: vec!["sleep".into(), "300".into()],
                health_path: "/health".into(),
                log_file: base.join("dead.log"),
                download: None,
                started_unix: 0,
                relay: None,
            },
            SessionStatus::Crashed,
        ));

        // Rates the old process reported, which the replacement has not earned.
        mgr.sessions[0].throughput.record(throughput::Sample {
            phase: throughput::Phase::Decode,
            tokens: 100,
            seconds: 2.0,
            slot: None,
        });
        mgr.sessions[0].context.record(context::Reading::Size(16384));
        mgr.sessions[0].context.record(context::Reading::Used(9000));
        // The old process failed to register its model and was stopped.
        mgr.sessions[0].telemetry_failed = true;

        mgr.restart(0).expect("restart");
        assert!(mgr.poll_restarts().is_empty(), "no spawn errors expected");
        assert_eq!(mgr.sessions[0].status, SessionStatus::Starting);
        assert!(mgr.sessions[0].record.pid > 0);
        assert!(
            mgr.sessions[0].throughput.rate(throughput::Phase::Decode).is_none(),
            "the replacement kept the old process's rates"
        );
        assert_eq!(
            mgr.sessions[0].context,
            context::ContextFill::default(),
            "the replacement kept the old process's context fill"
        );
        assert!(
            !mgr.sessions[0].telemetry_failed,
            "the old process's failure would hide the replacement's"
        );

        sleep(Duration::from_millis(100));
        let _ = mgr.kill(0);
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A replacement that cannot be spawned at all reports the failure instead
    /// of leaving the session stuck in `Restarting`. The refusal comes from the
    /// supervisor here rather than from a real failed exec — that path is
    /// covered by the supervisor tests.
    #[test]
    fn a_replacement_that_cannot_spawn_is_reported() {
        let base = std::env::temp_dir().join(format!("llmctl-restart-bad-{}", std::process::id()));
        std::fs::create_dir_all(&base).unwrap();
        let mut mgr = SessionManager::without_supervisor(base.join("sessions"), base.join("logs"));
        mgr.sessions.push(Session::new(
            SessionRecord {
                id: "0-0".into(),
                name: "broken".into(),
                runtime: "llama.cpp".into(),
                model: "m".into(),
                model_path: "nothing".into(),
                profile: "Default".into(),
                size_bytes: None,
                device: None,
                pid: -1,
                host: "127.0.0.1".into(),
                port: 18932,
                command: vec!["/nonexistent/llmctl-no-such-binary".into()],
                health_path: "/health".into(),
                log_file: base.join("broken.log"),
                download: None,
                started_unix: 0,
                relay: None,
            },
            SessionStatus::Crashed,
        ));

        mgr.restart(0).expect("restart");
        let errors = mgr.poll_restarts();
        assert_eq!(errors.len(), 1, "the spawn failure should be reported");
        assert!(errors[0].starts_with("broken:"), "{errors:?}");
        assert_eq!(mgr.sessions[0].status, SessionStatus::Crashed);
        assert!(mgr.poll_restarts().is_empty(), "a failed restart should not retry forever");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The Session Manager heads each runtime's sessions with its name, so the
    /// list is kept grouped: each runtime's sessions contiguous, the groups in
    /// the order they first appeared, launch order intact inside each.
    #[test]
    fn sessions_are_grouped_by_runtime_without_disturbing_launch_order() {
        let base = std::env::temp_dir().join(format!("llmctl-grouping-{}", std::process::id()));
        std::fs::create_dir_all(&base).unwrap();
        let mut mgr = SessionManager::without_supervisor(base.join("sessions"), base.join("logs"));
        let record = |id: &str, runtime: &str| SessionRecord {
            id: id.into(),
            name: id.into(),
            runtime: runtime.into(),
            model: "m".into(),
            model_path: "m".into(),
            profile: "Default".into(),
            size_bytes: None,
            device: None,
            pid: -1,
            host: "127.0.0.1".into(),
            port: 18934,
            command: Vec::new(),
            health_path: "/health".into(),
            log_file: base.join("s.log"),
            download: None,
            started_unix: 0,
            relay: None,
        };
        for (id, runtime) in
            [("a", "llama.cpp"), ("b", "FastFlowLM"), ("c", "llama.cpp"), ("d", "FastFlowLM")]
        {
            mgr.sessions.push(Session::new(record(id, runtime), SessionStatus::Running));
        }

        mgr.group_by_runtime();
        let order: Vec<&str> = mgr.sessions.iter().map(|s| s.record.id.as_str()).collect();
        assert_eq!(order, vec!["a", "c", "b", "d"]);
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Deleting a model asks two questions of the live sessions: which files
    /// are open, and — only for launches that opened none — which name is in
    /// use. Sharing a filename with a served model must not be enough.
    #[test]
    fn only_a_pathless_session_is_matched_by_name() {
        let base = std::env::temp_dir().join(format!("llmctl-pathless-{}", std::process::id()));
        std::fs::create_dir_all(&base).unwrap();
        let mut mgr = SessionManager::without_supervisor(base.join("sessions"), base.join("logs"));
        let record = |id: &str, model_path: &str| SessionRecord {
            id: id.into(),
            name: id.into(),
            runtime: "llama.cpp".into(),
            model: "model.gguf".into(),
            model_path: model_path.into(),
            profile: "Default".into(),
            size_bytes: None,
            device: None,
            pid: -1,
            host: "127.0.0.1".into(),
            port: 18933,
            command: Vec::new(),
            health_path: "/health".into(),
            log_file: base.join("s.log"),
            download: None,
            started_unix: 0,
            relay: None,
        };

        // A local launch: the file it loaded is on the record, so the name says
        // nothing that the path does not say better.
        mgr.sessions.push(Session::new(record("local", "/a/model.gguf"), SessionStatus::Running));
        assert!(!mgr.pathless_session_for("llama.cpp", "model.gguf"));
        assert_eq!(mgr.active_model_paths("llama.cpp"), vec![PathBuf::from("/a/model.gguf")]);

        // A launch that fetches from the Hub itself records the repo-relative
        // filename it asked for, which locates nothing on disk; the name is all
        // there is to go on.
        mgr.sessions
            .push(Session::new(record("remote", "Q4_K_M/model.gguf"), SessionStatus::Running));
        assert!(mgr.pathless_session_for("llama.cpp", "model.gguf"));
        assert!(!mgr.pathless_session_for("llama.cpp", "other.gguf"));
        assert!(!mgr.pathless_session_for("FastFlowLM", "model.gguf"));
        // And it adds nothing to the paths, or a relative path would be
        // compared against an absolute plan and match nothing.
        assert_eq!(mgr.active_model_paths("llama.cpp"), vec![PathBuf::from("/a/model.gguf")]);

        // A FastFlowLM tag is a name too, not a path.
        let mut tagged = record("tagged", "qwen3:4b");
        tagged.runtime = "FastFlowLM".into();
        mgr.sessions.push(Session::new(tagged, SessionStatus::Running));
        assert!(mgr.pathless_session_for("FastFlowLM", "model.gguf"));
        assert!(mgr.active_model_paths("FastFlowLM").is_empty());

        // A stopped session holds nothing.
        mgr.sessions[1].status = SessionStatus::Stopped;
        assert!(!mgr.pathless_session_for("llama.cpp", "model.gguf"));

        // What such a session is really holding is on its download record, in
        // absolute paths — the identity its name cannot supply, since the
        // online catalog and the cache scanner call the same artifact
        // different things.
        let mut fetching = record("fetching", "Q4/model.gguf");
        fetching.download = Some(DownloadRecord {
            blobs: vec![record::DownloadBlob {
                incomplete_file: PathBuf::from("/hub/blobs/aa.incomplete"),
                complete_file: PathBuf::from("/hub/blobs/aa"),
                expected_bytes: 10,
            }],
        });
        mgr.sessions.push(Session::new(fetching, SessionStatus::Downloading));
        let paths = mgr.active_model_paths("llama.cpp");
        assert!(paths.contains(&PathBuf::from("/hub/blobs/aa")), "{paths:?}");
        assert!(paths.contains(&PathBuf::from("/hub/blobs/aa.incomplete")), "{paths:?}");

        // And a companion already cached is named only in the argv: the
        // transfer is not fetching it, and the process token is the base
        // artifact. Relative arguments are not paths and stay out.
        let mut companion = record("companion", "Q4/model.gguf");
        companion.command = vec![
            "llama-server".into(),
            "--mmproj".into(),
            "/hub/blobs/mmproj".into(),
            "--port".into(),
            "8080".into(),
        ];
        mgr.sessions.push(Session::new(companion, SessionStatus::Running));
        let paths = mgr.active_model_paths("llama.cpp");
        assert!(paths.contains(&PathBuf::from("/hub/blobs/mmproj")), "{paths:?}");
        assert!(!paths.contains(&PathBuf::from("8080")), "{paths:?}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_port_skips_a_bound_port() {
        let dir = std::env::temp_dir().join(format!("llmctl-mgr-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mgr = SessionManager::without_supervisor(dir.clone(), dir);
        // Bind an ephemeral port so it is guaranteed in use, then confirm the
        // resolver moves past it to a free, higher port.
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let busy = listener.local_addr().unwrap().port();
        let got = mgr.resolve_port(busy, None);
        assert_ne!(got, busy);
        assert!(got > busy);
    }

    #[test]
    fn set_port_arg_rewrites_value() {
        let mut argv = vec![
            "llama-server".into(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            "8000".into(),
        ];
        set_port_arg(&mut argv, 8042);
        assert_eq!(argv.last().unwrap(), "8042");
    }

    #[test]
    fn a_listen_address_takes_the_resolved_port_and_the_relay_host() {
        let mut argv: Vec<String> =
            vec!["loom-serve".into(), "--device=amdgpu".into(), "--listen=0.0.0.0:8080".into()];
        set_port_arg(&mut argv, 8042);
        assert_eq!(argv[2], "--listen=0.0.0.0:8042");
        set_listen_host(&mut argv, "127.0.0.1");
        assert_eq!(argv[2], "--listen=127.0.0.1:8042");
        assert_eq!(argv[1], "--device=amdgpu");
    }
}
