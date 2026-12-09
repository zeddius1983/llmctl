//! The debug relay: a small HTTP forwarder that sits on a session's public port
//! in front of the real server and records every generation request, with the
//! reply the model streamed back, for the Session Manager's Debug pane.
//!
//! It runs as `llmctl relay …`, a detached process of its own (see
//! [`crate::session`]), so recording outlives the TUI just as the server does.
//! The server itself listens on a private loopback port. Neither llama.cpp nor
//! FastFlowLM logs the messages it was sent, so the wire is the only place a
//! conversation can be read from whole.
//!
//! Bytes pass through as they arrive: a streamed reply reaches the client
//! token by token, and what is recorded is decoded from a copy. Each request
//! goes to the server on a connection of its own, marked `Connection: close`,
//! which makes the end of the server's reply the end of the bytes and keeps the
//! relay out of the business of framing responses.

pub mod transcript;

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use serde_json::Value;

use transcript::{Assembler, Event, EventStream, Reply};

/// The subcommand that runs a relay instead of the TUI.
pub const SUBCOMMAND: &str = "relay";

/// A transcript is set aside as `<name>.1` once it grows past this, so a
/// long-lived session does not fill the disk; the Debug pane reads the current
/// file only.
const TRANSCRIPT_LIMIT: u64 = 32 * 1024 * 1024;

/// How often a streaming reply's new text is written out, which is how live
/// the Debug pane can be.
const DELTA_PERIOD: Duration = Duration::from_millis(200);

/// A non-streamed reply larger than this is passed on but not decoded.
const WHOLE_LIMIT: usize = 32 * 1024 * 1024;

/// What a relay is told on its command line.
#[derive(Debug, Clone, PartialEq)]
pub struct Args {
    /// Interface and port clients connect to: the session's endpoint.
    pub host: String,
    pub port: u16,
    /// Loopback port the server listens on.
    pub upstream: u16,
    /// Where to append the transcript.
    pub transcript: PathBuf,
    /// The server's process: the relay exits once it is gone.
    pub watch: Option<i32>,
    /// What identifies the server in `/proc` — its binary and the model token
    /// on its command line — so a launcher that hands off to the real server
    /// under another pid does not end the relay (see [`Watcher`]).
    pub server: Option<(String, String)>,
}

impl Args {
    /// The command line that starts a relay with these arguments.
    pub fn argv(&self, exe: &Path) -> Vec<String> {
        let mut argv = vec![
            exe.display().to_string(),
            SUBCOMMAND.into(),
            "--host".into(),
            self.host.clone(),
            "--port".into(),
            self.port.to_string(),
            "--upstream".into(),
            self.upstream.to_string(),
            "--transcript".into(),
            self.transcript.display().to_string(),
        ];
        if let Some(pid) = self.watch {
            argv.extend(["--watch".into(), pid.to_string()]);
        }
        if let Some((binary, token)) = &self.server {
            argv.extend([
                "--server-binary".into(),
                binary.clone(),
                "--server-token".into(),
                token.clone(),
            ]);
        }
        argv
    }

    /// Parse the arguments after the subcommand.
    pub fn parse(args: &[String]) -> Result<Self> {
        let mut host = None;
        let mut port = None;
        let mut upstream = None;
        let mut transcript = None;
        let mut watch = None;
        let mut binary = None;
        let mut token = None;
        let mut iter = args.iter();
        while let Some(flag) = iter.next() {
            let value = iter.next().ok_or_else(|| anyhow!("{flag} needs a value"))?;
            match flag.as_str() {
                "--host" => host = Some(value.clone()),
                "--port" => port = Some(value.parse().context("--port")?),
                "--upstream" => upstream = Some(value.parse().context("--upstream")?),
                "--transcript" => transcript = Some(PathBuf::from(value)),
                "--watch" => watch = Some(value.parse().context("--watch")?),
                "--server-binary" => binary = Some(value.clone()),
                "--server-token" => token = Some(value.clone()),
                other => return Err(anyhow!("unknown relay option {other}")),
            }
        }
        Ok(Self {
            host: host.unwrap_or_else(|| "127.0.0.1".into()),
            port: port.ok_or_else(|| anyhow!("--port is required"))?,
            upstream: upstream.ok_or_else(|| anyhow!("--upstream is required"))?,
            transcript: transcript.ok_or_else(|| anyhow!("--transcript is required"))?,
            watch,
            server: binary.zip(token),
        })
    }

    fn listen_address(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

/// Run a relay until its server goes away. Messages go to stderr, which the
/// supervisor points at the session's log.
pub fn run(args: &[String]) -> Result<()> {
    let args = Args::parse(args)?;
    let listener = TcpListener::bind(args.listen_address())
        .with_context(|| format!("llmctl relay: cannot listen on {}", args.listen_address()))?;
    eprintln!(
        "llmctl relay: {} → 127.0.0.1:{}, recording to {}",
        args.listen_address(),
        args.upstream,
        args.transcript.display()
    );

    if let Some(pid) = args.watch {
        let server = args.server.clone();
        let upstream = args.upstream;
        std::thread::spawn(move || {
            let mut watcher = Watcher::new(pid);
            let find = || {
                let (binary, token) = server.as_ref()?;
                crate::session::proc::find_server(binary, token, upstream)
            };
            loop {
                std::thread::sleep(Duration::from_secs(1));
                if !watcher.check(crate::session::proc::is_alive, find) {
                    std::process::exit(0);
                }
            }
        });
    }

    let transcript = Arc::new(Transcript::new(args.transcript.clone()));
    let ids = Arc::new(AtomicU64::new(0));
    let clients = Arc::new(AtomicUsize::new(0));
    for client in listener.incoming() {
        let Ok(mut client) = client else { continue };
        // A slot is taken before the worker exists and given back when it
        // ends, however it ends.
        let Some(slot) = ClientSlot::take(&clients) else {
            refuse(&mut client, "503 Service Unavailable", "llmctl relay: too many connections");
            continue;
        };
        let transcript = Arc::clone(&transcript);
        let ids = Arc::clone(&ids);
        let upstream = args.upstream;
        let worker = std::thread::Builder::new().stack_size(WORKER_STACK).spawn(move || {
            let _slot = slot;
            let _ = serve(client, upstream, &transcript, &ids);
        });
        // Out of threads: this connection is dropped (and its slot with it),
        // the listener carries on.
        if let Err(error) = worker {
            eprintln!("llmctl relay: cannot start a worker: {error}");
        }
    }
    Ok(())
}

/// Connections served at once. Far beyond what a local model serves in
/// parallel; past it a client is told so, rather than a thread per idle socket
/// eating the relay.
const MAX_CLIENTS: usize = 128;

/// How long a client may sit without sending, between requests or inside one,
/// and how long a write may wait on a client that stopped reading.
const CLIENT_IDLE: Duration = Duration::from_secs(60);
const CLIENT_WRITE: Duration = Duration::from_secs(120);

/// Each worker's stack. Its buffers are on the heap; the deepest it goes is
/// `serde_json`, which stops at 128 levels.
const WORKER_STACK: usize = 512 * 1024;

/// One of the [`MAX_CLIENTS`] connection slots, given back on drop.
struct ClientSlot(Arc<AtomicUsize>);

impl ClientSlot {
    fn take(clients: &Arc<AtomicUsize>) -> Option<Self> {
        let taken = clients.fetch_add(1, Ordering::AcqRel);
        if taken >= MAX_CLIENTS {
            clients.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        Some(Self(Arc::clone(clients)))
    }
}

impl Drop for ClientSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Follows the server a relay fronts, so the relay leaves when it does.
///
/// The pid llmctl spawned may be a launcher that forks the real server and
/// exits; the Session Manager re-acquires the server from `/proc` in that case
/// (`proc::find_server`), and so does this. Only a few seconds with neither is
/// the server gone, which also covers the moment between a launcher exiting
/// and its child being findable.
struct Watcher {
    pid: i32,
    misses: u8,
}

/// Consecutive checks without a server before the relay gives up.
const WATCH_MISSES: u8 = 3;

impl Watcher {
    fn new(pid: i32) -> Self {
        Self { pid, misses: 0 }
    }

    /// One check; `false` once the server is gone for good.
    fn check(&mut self, alive: impl Fn(i32) -> bool, find: impl Fn() -> Option<i32>) -> bool {
        if alive(self.pid) {
            self.misses = 0;
            return true;
        }
        if let Some(real) = find() {
            self.pid = real;
            self.misses = 0;
            return true;
        }
        self.misses += 1;
        self.misses < WATCH_MISSES
    }
}

/// Append-only transcript, shared by every connection.
pub struct Transcript {
    path: PathBuf,
    file: Mutex<Option<File>>,
}

impl Transcript {
    pub fn new(path: PathBuf) -> Self {
        Self { path, file: Mutex::new(None) }
    }

    /// Append one event as a line. Failures are dropped: losing a line of the
    /// transcript must never cost the client its reply.
    pub fn write(&self, event: &Event) {
        let Ok(mut line) = serde_json::to_vec(event) else { return };
        line.push(b'\n');
        let Ok(mut slot) = self.file.lock() else { return };
        let size = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        if size > TRANSCRIPT_LIMIT {
            let _ = std::fs::rename(&self.path, rotated(&self.path));
            *slot = None;
        }
        if slot.is_none() || !self.path.exists() {
            *slot = open_private(&self.path).ok();
        }
        if let Some(file) = slot.as_mut() {
            let _ = file.write_all(&line);
        }
    }
}

/// Open a file for appending that only its owner can read: a transcript holds
/// whole conversations. `mode` applies only when the file is created, so one
/// left by an older llmctl is narrowed as well.
pub fn open_private(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let file = File::options().create(true).append(true).mode(0o600).open(path)?;
    file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    Ok(file)
}

/// Where a full transcript is moved to.
pub fn rotated(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".1");
    PathBuf::from(name)
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// An HTTP message head: the start line and its headers.
#[derive(Debug)]
struct Head {
    start: String,
    headers: Vec<(String, String)>,
}

impl Head {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(key, _)| key.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    fn has_token(&self, name: &str, token: &str) -> bool {
        self.header(name)
            .is_some_and(|v| v.split(',').any(|part| part.trim().eq_ignore_ascii_case(token)))
    }

    fn parse(text: &str) -> Option<Self> {
        let mut lines = text.split("\r\n").flat_map(|l| l.split('\n'));
        let start = lines.next()?.trim_end().to_string();
        let headers = lines
            .filter_map(|line| {
                let (key, value) = line.split_once(':')?;
                Some((key.trim().to_string(), value.trim().to_string()))
            })
            .collect();
        Some(Self { start, headers })
    }
}

/// Largest request head accepted.
const HEAD_LIMIT: usize = 64 * 1024;

/// Longest chunk-size or trailer line accepted in a chunked request body.
const LINE_LIMIT: usize = 4 * 1024;

/// Append one line, newline included, to `buf`, reading no more than `budget`
/// bytes: a client that never sends the newline must not make the relay buffer
/// without end. `Ok(0)` is the end of input; a line still open when the
/// budget runs out is an error.
fn read_line_within(
    reader: &mut impl BufRead,
    buf: &mut Vec<u8>,
    budget: usize,
) -> io::Result<usize> {
    let read = reader.take(budget as u64).read_until(b'\n', buf)?;
    if read > 0 && buf.last() != Some(&b'\n') {
        let kind =
            if read >= budget { io::ErrorKind::InvalidData } else { io::ErrorKind::UnexpectedEof };
        return Err(io::Error::new(kind, "line too long or truncated"));
    }
    Ok(read)
}

/// One line of a chunked body's framing, without its line ending.
fn framing_line(reader: &mut impl BufRead) -> io::Result<String> {
    let mut line = Vec::new();
    read_line_within(reader, &mut line, LINE_LIMIT)?;
    Ok(String::from_utf8_lossy(&line).trim().to_string())
}

/// Read a request head, or `None` if the client closed the connection first.
fn read_head(reader: &mut impl BufRead) -> io::Result<Option<Head>> {
    let mut raw = Vec::new();
    loop {
        let before = raw.len();
        let budget = HEAD_LIMIT.saturating_sub(raw.len());
        if budget == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "head too large"));
        }
        let read = read_line_within(reader, &mut raw, budget)?;
        if read == 0 {
            return if raw.is_empty() {
                Ok(None)
            } else {
                Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated head"))
            };
        }
        let line = &raw[before..];
        if line == b"\r\n" || line == b"\n" {
            // Blank lines before a request are allowed and ignored.
            if before == 0 {
                raw.clear();
                continue;
            }
            break;
        }
    }
    Head::parse(&String::from_utf8_lossy(&raw))
        .map(Some)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad head"))
}

/// Read a request body, decoding chunked transfer encoding.
/// Largest request body the relay accepts. Generous — a request with a few
/// base64 images runs to tens of megabytes — but bounded, because the length
/// comes from the client.
const BODY_LIMIT: u64 = 128 * 1024 * 1024;

/// Why a request body could not be read.
#[derive(Debug)]
enum BodyError {
    /// Over [`BODY_LIMIT`]; answered with a 413 rather than read.
    TooLarge,
    Io(io::Error),
}

impl From<io::Error> for BodyError {
    fn from(error: io::Error) -> Self {
        BodyError::Io(error)
    }
}

/// The length a request declares, if it declares one.
fn declared_length(head: &Head) -> Option<u64> {
    head.header("content-length").and_then(|v| v.trim().parse().ok())
}

/// Read a request body, decoding chunked transfer encoding.
///
/// Memory grows with the bytes that actually arrive, never with what the
/// client claims is coming: a request declaring an exabyte and sending
/// nothing must cost nothing, and one past [`BODY_LIMIT`] is refused.
fn read_body(reader: &mut impl BufRead, head: &Head) -> Result<Vec<u8>, BodyError> {
    let mut body = Vec::new();
    if head.has_token("transfer-encoding", "chunked") {
        loop {
            let line = framing_line(reader)?;
            let size = line.split(';').next().unwrap_or_default();
            let size = u64::from_str_radix(size.trim(), 16)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad chunk size"))?;
            if size == 0 {
                // Trailers, up to the blank line, within the same budget as a
                // head.
                let mut trailers = 0;
                loop {
                    let mut line = Vec::new();
                    let read = read_line_within(reader, &mut line, LINE_LIMIT)?;
                    trailers += read;
                    if read == 0 || line.iter().all(u8::is_ascii_whitespace) {
                        return Ok(body);
                    }
                    if trailers > HEAD_LIMIT {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "trailers too large",
                        )
                        .into());
                    }
                }
            }
            // Against what is left rather than by adding: a size near
            // `u64::MAX` would wrap the sum past the check. `body` never
            // exceeds the limit, so the subtraction cannot.
            if size > BODY_LIMIT - body.len() as u64 {
                return Err(BodyError::TooLarge);
            }
            read_exactly(reader, size, &mut body)?;
            framing_line(reader)?;
        }
    }
    let length = declared_length(head).unwrap_or(0);
    if length > BODY_LIMIT {
        return Err(BodyError::TooLarge);
    }
    read_exactly(reader, length, &mut body)?;
    Ok(body)
}

/// Append exactly `length` more bytes to `body`, growing it as they arrive.
fn read_exactly(reader: &mut impl BufRead, length: u64, body: &mut Vec<u8>) -> io::Result<()> {
    let read = reader.take(length).read_to_end(body)?;
    if (read as u64) < length {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated body"));
    }
    Ok(())
}

/// Answer the client with an error of the relay's own and end the connection.
fn refuse(writer: &mut impl Write, status: &str, message: &str) {
    let _ = writer.write_all(
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: text/plain\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{message}",
            message.len()
        )
        .as_bytes(),
    );
}

/// Headers that describe one hop rather than the message, and so are not
/// forwarded: the relay frames its own request to the server.
fn hop_by_hop(name: &str) -> bool {
    [
        "connection",
        "keep-alive",
        "transfer-encoding",
        "content-length",
        "expect",
        "te",
        "upgrade",
        "proxy-connection",
        "proxy-authorization",
    ]
    .iter()
    .any(|hop| name.eq_ignore_ascii_case(hop))
}

/// The request as sent to the server.
fn upstream_request(head: &Head, body: &[u8]) -> Vec<u8> {
    let mut out = format!("{}\r\n", head.start);
    for (key, value) in &head.headers {
        if !hop_by_hop(key) {
            out.push_str(&format!("{key}: {value}\r\n"));
        }
    }
    out.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()));
    let mut out = out.into_bytes();
    out.extend_from_slice(body);
    out
}

/// Relay one client connection's requests until it closes.
///
/// The connection is shut down on the way out rather than just dropped: a
/// [`hang_up_watch`] thread may still hold a handle to it, and only a shutdown
/// tells the client the conversation is over.
fn serve(client: TcpStream, upstream: u16, transcript: &Transcript, ids: &AtomicU64) -> Result<()> {
    let handle = client.try_clone();
    let result = relay_requests(client, upstream, transcript, ids);
    if let Ok(handle) = handle {
        let _ = handle.shutdown(std::net::Shutdown::Both);
    }
    result
}

/// Abort the server's work if the client hangs up while waiting for it.
///
/// Reading the server's reply blocks until the server writes, which for a
/// non-streamed request or a long prompt is the whole job; a client that gives
/// up in the meantime would otherwise only be noticed by the next write, after
/// the server had spent the time anyway. This thread peeks at the client
/// instead — without consuming anything a keep-alive client sends next — and
/// on a close shuts the server connection, which llama.cpp and FastFlowLM both
/// take as a cancellation. It ends when the client sends more, closes, or the
/// connection is shut down by [`serve`].
fn hang_up_watch(client: &TcpStream, server: &TcpStream) -> Option<Arc<HangUp>> {
    let client = client.try_clone().ok()?;
    let server = server.try_clone().ok()?;
    let state = Arc::new(HangUp::default());
    let shared = Arc::clone(&state);
    // Without one (out of threads), the request still runs; it just cannot
    // be cut short by the client leaving.
    let spawned = std::thread::Builder::new().stack_size(64 * 1024).spawn(move || {
        let mut byte = [0u8; 1];
        loop {
            // The client socket's read timeout wakes this now and then, which
            // is when it notices the reply is over and it can go.
            let closed = match client.peek(&mut byte) {
                Ok(0) => true,
                Ok(_) => false,
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    if shared.replied.load(Ordering::Acquire) {
                        return;
                    }
                    continue;
                }
                Err(_) => true,
            };
            if closed && !shared.replied.load(Ordering::Acquire) {
                shared.cancelled.store(true, Ordering::Release);
                let _ = server.shutdown(std::net::Shutdown::Both);
            }
            return;
        }
    });
    spawned.ok().map(|_| state)
}

/// What a [`hang_up_watch`] and the request it guards tell each other.
#[derive(Default)]
struct HangUp {
    /// The reply is over; a close after this is not a cancellation.
    replied: std::sync::atomic::AtomicBool,
    /// The client left first, and the server connection was cut.
    cancelled: std::sync::atomic::AtomicBool,
}

fn relay_requests(
    client: TcpStream,
    upstream: u16,
    transcript: &Transcript,
    ids: &AtomicU64,
) -> Result<()> {
    let _ = client.set_nodelay(true);
    // A client that connects and goes quiet, or stops reading a reply, is
    // let go rather than holding a worker for good.
    client.set_read_timeout(Some(CLIENT_IDLE))?;
    client.set_write_timeout(Some(CLIENT_WRITE))?;
    let mut reader = BufReader::new(client.try_clone()?);
    let mut writer = client;
    while let Some(head) = read_head(&mut reader)? {
        let mut parts = head.start.split_whitespace();
        let method = parts.next().unwrap_or_default().to_string();
        let path = parts.next().unwrap_or_default().to_string();
        let too_large = "llmctl relay: the request body is over 128 MiB";
        if declared_length(&head).is_some_and(|length| length > BODY_LIMIT) {
            refuse(&mut writer, "413 Payload Too Large", too_large);
            return Ok(());
        }
        if head.has_token("expect", "100-continue") {
            writer.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        }
        let body = match read_body(&mut reader, &head) {
            Ok(body) => body,
            Err(BodyError::TooLarge) => {
                refuse(&mut writer, "413 Payload Too Large", too_large);
                return Ok(());
            }
            Err(BodyError::Io(error)) => return Err(error.into()),
        };

        let recording = transcript::records(&method, &path).then(|| {
            let id = format!("{}-{}", std::process::id(), ids.fetch_add(1, Ordering::Relaxed) + 1);
            let mut json = serde_json::from_slice::<Value>(&body).unwrap_or_else(|_| {
                Value::String(String::from_utf8_lossy(&body).chars().take(65_536).collect())
            });
            transcript::elide_binary(&mut json);
            transcript.write(&Event::Request {
                id: id.clone(),
                at_ms: now_ms(),
                method: method.clone(),
                path: path.clone(),
                body: json,
            });
            Recorder::new(id)
        });

        let mut server = match TcpStream::connect(("127.0.0.1", upstream)) {
            Ok(server) => server,
            Err(error) => {
                let message = format!("llmctl relay: the server is not reachable: {error}");
                refuse(&mut writer, "502 Bad Gateway", &message);
                if let Some(recorder) = recording {
                    recorder.finish(transcript, Some(message), Some(502));
                }
                return Ok(());
            }
        };
        let _ = server.set_nodelay(true);
        server.write_all(&upstream_request(&head, &body))?;
        let hang_up = hang_up_watch(&writer, &server);

        let mut response = ResponseHead::default();
        let mut recorder = recording;
        let mut buf = vec![0u8; 16 * 1024];
        let mut failure = None;
        loop {
            let read = match server.read(&mut buf) {
                Ok(0) => break,
                Ok(read) => read,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    failure = Some(format!("the server connection failed: {error}"));
                    break;
                }
            };
            let bytes = &buf[..read];
            let body = response.feed(bytes);
            // Marked before the client can have it: once it holds the whole
            // reply it may close at once, and that is not a hang-up.
            let complete = response.complete();
            if let (true, Some(hang_up)) = (complete, &hang_up) {
                hang_up.replied.store(true, Ordering::Release);
            }
            if let Err(error) = writer.write_all(bytes) {
                // The client hung up; dropping the server connection tells
                // the server to stop generating.
                failure = Some(format!("the client disconnected: {error}"));
                break;
            }
            if let Some(recorder) = recorder.as_mut() {
                recorder.feed(&response, body, transcript);
            }
            // The reply is over by its own framing; there is no need to wait
            // for the server to close.
            if complete {
                break;
            }
        }
        let mut status = response.status;
        if let Some(hang_up) = &hang_up {
            hang_up.replied.store(true, Ordering::Release);
            if hang_up.cancelled.load(Ordering::Acquire) {
                failure = Some("the client disconnected before the reply finished".into());
                // nginx's "client closed request": not the server's failure.
                status = status.or(Some(499));
            }
        }
        let keep_alive = failure.is_none() && response.reusable();
        if let Some(recorder) = recorder {
            recorder.finish(transcript, failure, status);
        }
        if !keep_alive {
            return Ok(());
        }
    }
    Ok(())
}

/// The response's status line and headers, sniffed from the bytes passing by.
#[derive(Debug, Default)]
struct ResponseHead {
    raw: Vec<u8>,
    done: bool,
    status: Option<u16>,
    chunked: bool,
    event_stream: bool,
    /// Whether the response says where it ends rather than closing.
    framed: bool,
    close: bool,
    /// The declared `Content-Length`, and how much of the body has passed.
    length: Option<u64>,
    passed: u64,
    /// Follows a chunked body to its last chunk and trailers.
    ends: Dechunk,
}

impl ResponseHead {
    /// Consume `bytes`, returning the part of them that is body.
    fn feed<'a>(&mut self, bytes: &'a [u8]) -> &'a [u8] {
        let body = self.split(bytes);
        if self.chunked {
            self.ends.feed(body, None);
        } else {
            self.passed += body.len() as u64;
        }
        body
    }

    /// Whether the whole response has been seen, by its own framing. A client
    /// that has it all may close before the server does, and that is no
    /// cancellation.
    fn complete(&self) -> bool {
        if !self.done {
            return false;
        }
        if self.chunked {
            return self.ends.state == ChunkState::Done;
        }
        self.length.is_some_and(|length| self.passed >= length)
    }

    fn split<'a>(&mut self, bytes: &'a [u8]) -> &'a [u8] {
        if self.done {
            return bytes;
        }
        let before = self.raw.len();
        self.raw.extend_from_slice(bytes);
        let Some(end) = self.raw.windows(4).position(|w| w == b"\r\n\r\n") else {
            if self.raw.len() > HEAD_LIMIT {
                self.done = true;
            }
            return &[];
        };
        self.done = true;
        let text = String::from_utf8_lossy(&self.raw[..end]).into_owned();
        if let Some(head) = Head::parse(&text) {
            self.status = head.start.split_whitespace().nth(1).and_then(|s| s.parse().ok());
            self.chunked = head.has_token("transfer-encoding", "chunked");
            self.event_stream = head
                .header("content-type")
                .is_some_and(|v| v.to_ascii_lowercase().contains("text/event-stream"));
            self.length = (!self.chunked)
                .then(|| head.header("content-length").and_then(|v| v.trim().parse().ok()))
                .flatten();
            self.framed = self.chunked || head.header("content-length").is_some();
            self.close = head.has_token("connection", "close");
        }
        let body_start = (end + 4).saturating_sub(before);
        &bytes[body_start.min(bytes.len())..]
    }

    fn reusable(&self) -> bool {
        self.framed && !self.close
    }
}

/// Undoes chunked transfer encoding as bytes arrive.
#[derive(Debug, Default)]
struct Dechunk {
    state: ChunkState,
    line: Vec<u8>,
    remaining: usize,
}

#[derive(Debug, Default, PartialEq)]
enum ChunkState {
    #[default]
    Size,
    Data,
    DataEnd,
    /// After the last chunk: trailer lines up to an empty one.
    Trailer,
    Done,
    /// Not chunked as it claims; nothing more is decoded, and where the body
    /// ends is unknown.
    Lost,
}

impl Dechunk {
    /// Decode `bytes` into `out`, or only follow the framing when it is `None`.
    fn feed(&mut self, mut bytes: &[u8], mut out: Option<&mut Vec<u8>>) {
        while !bytes.is_empty() {
            match self.state {
                ChunkState::Size => {
                    let byte = bytes[0];
                    bytes = &bytes[1..];
                    if byte != b'\n' {
                        // A size line is a few hex digits; anything this long
                        // is not one, and the rest is not worth decoding.
                        if self.line.len() >= LINE_LIMIT {
                            self.state = ChunkState::Lost;
                            return;
                        }
                        self.line.push(byte);
                        continue;
                    }
                    let line = String::from_utf8_lossy(&self.line).into_owned();
                    self.line.clear();
                    let size = line.trim().split(';').next().unwrap_or_default().trim().to_string();
                    match usize::from_str_radix(&size, 16) {
                        Ok(0) => self.state = ChunkState::Trailer,
                        Err(_) => self.state = ChunkState::Lost,
                        Ok(size) => {
                            self.remaining = size;
                            self.state = ChunkState::Data;
                        }
                    }
                }
                ChunkState::Data => {
                    let take = self.remaining.min(bytes.len());
                    if let Some(out) = out.as_deref_mut() {
                        out.extend_from_slice(&bytes[..take]);
                    }
                    bytes = &bytes[take..];
                    self.remaining -= take;
                    if self.remaining == 0 {
                        self.state = ChunkState::DataEnd;
                    }
                }
                ChunkState::DataEnd => {
                    let byte = bytes[0];
                    bytes = &bytes[1..];
                    if byte == b'\n' {
                        self.state = ChunkState::Size;
                    }
                }
                ChunkState::Trailer => {
                    let byte = bytes[0];
                    bytes = &bytes[1..];
                    if byte != b'\n' {
                        if self.line.len() >= LINE_LIMIT {
                            self.state = ChunkState::Lost;
                            return;
                        }
                        self.line.push(byte);
                        continue;
                    }
                    let blank = self.line.iter().all(|&b| b == b'\r');
                    self.line.clear();
                    if blank {
                        self.state = ChunkState::Done;
                    }
                }
                ChunkState::Done | ChunkState::Lost => return,
            }
        }
    }
}

/// Decodes one recorded request's reply and writes it to the transcript.
struct Recorder {
    id: String,
    started: Instant,
    dechunk: Dechunk,
    events: EventStream,
    whole: Vec<u8>,
    assembler: Assembler,
    flushed: Instant,
}

impl Recorder {
    fn new(id: String) -> Self {
        let now = Instant::now();
        Self {
            id,
            started: now,
            dechunk: Dechunk::default(),
            events: EventStream::default(),
            whole: Vec::new(),
            assembler: Assembler::default(),
            flushed: now,
        }
    }

    fn feed(&mut self, head: &ResponseHead, body: &[u8], transcript: &Transcript) {
        if body.is_empty() {
            return;
        }
        let mut decoded = Vec::new();
        let payload = if head.chunked {
            self.dechunk.feed(body, Some(&mut decoded));
            &decoded[..]
        } else {
            body
        };
        if head.event_stream {
            for chunk in self.events.feed(payload) {
                self.assembler.feed_chunk(&chunk);
            }
            if self.flushed.elapsed() >= DELTA_PERIOD {
                self.flush(transcript);
            }
        } else if self.whole.len() + payload.len() <= WHOLE_LIMIT {
            self.whole.extend_from_slice(payload);
        }
    }

    fn flush(&mut self, transcript: &Transcript) {
        self.flushed = Instant::now();
        let (reasoning, content) = self.assembler.take_pending();
        if reasoning.is_empty() && content.is_empty() {
            return;
        }
        transcript.write(&Event::Delta { id: self.id.clone(), reasoning, content });
    }

    fn finish(mut self, transcript: &Transcript, failure: Option<String>, status: Option<u16>) {
        let status = status.unwrap_or(502);
        let mut error = failure;
        if !self.whole.is_empty() {
            match serde_json::from_slice::<Value>(&self.whole) {
                Ok(body) if status < 400 => self.assembler.feed_whole(&body),
                Ok(body) => {
                    let message =
                        transcript::error_message(&body).unwrap_or_else(|| body.to_string());
                    error.get_or_insert(message);
                }
                Err(_) if status >= 400 => {
                    let text = String::from_utf8_lossy(&self.whole);
                    error.get_or_insert(text.chars().take(2000).collect());
                }
                Err(_) => {}
            }
        }
        // A server may report a failure in the body of a 200, or mid-stream.
        if let Some(message) = self.assembler.error() {
            error.get_or_insert_with(|| message.to_string());
        }
        let reply: Reply = self.assembler.into_reply();
        transcript.write(&Event::Reply {
            id: self.id,
            status,
            elapsed_ms: self.started.elapsed().as_millis() as u64,
            reply,
            error,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_survive_their_command_line() {
        let args = Args {
            host: "0.0.0.0".into(),
            port: 8000,
            upstream: 41234,
            transcript: PathBuf::from("/state/session-1.debug.jsonl"),
            watch: Some(4242),
            server: Some(("/usr/bin/llama-server".into(), "/m/model.gguf".into())),
        };
        let argv = args.argv(Path::new("/usr/bin/llmctl"));
        assert_eq!(argv[..2], ["/usr/bin/llmctl", "relay"]);
        assert_eq!(Args::parse(&argv[2..]).unwrap(), args);
        assert!(Args::parse(&["--port".into()]).is_err());
        assert_eq!(
            Args { host: "::".into(), ..args }.listen_address(),
            "[::]:8000",
            "an IPv6 interface is bracketed"
        );
    }

    /// Regression: the relay watched only the pid llmctl spawned, so a
    /// launcher that forks the server and exits took the endpoint down with it.
    #[test]
    fn the_watcher_follows_a_launcher_to_its_server_and_waits_out_a_gap() {
        let mut watcher = Watcher::new(10);
        assert!(watcher.check(|pid| pid == 10, || None), "the launcher is still up");
        // The launcher exits; the real server is found under its own pid.
        assert!(watcher.check(|pid| pid == 20, || Some(20)));
        assert_eq!(watcher.pid, 20);
        assert!(watcher.check(|pid| pid == 20, || None));
        // The server dies: a short gap is tolerated, then the relay leaves.
        assert!(watcher.check(|_| false, || None));
        assert!(watcher.check(|_| false, || None));
        assert!(!watcher.check(|_| false, || None));
    }

    /// Regression: a client that gave up while the server was still working
    /// went unnoticed until the server next wrote, so the abandoned request
    /// ran to completion.
    #[test]
    fn a_client_hanging_up_cancels_the_server_request() {
        use std::sync::mpsc;
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let upstream = server.local_addr().unwrap().port();
        let (saw_close, closed) = mpsc::channel();
        std::thread::spawn(move || {
            let (mut conn, _) = server.accept().unwrap();
            let mut reader = BufReader::new(conn.try_clone().unwrap());
            let head = read_head(&mut reader).unwrap().unwrap();
            read_body(&mut reader, &head).unwrap();
            // "Prefill": write nothing, wait for the relay to give up on us.
            let mut rest = Vec::new();
            let _ = conn.read_to_end(&mut rest);
            saw_close.send(()).unwrap();
        });

        let dir = std::env::temp_dir().join(format!("llmctl-relay-hangup-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.jsonl");
        let transcript = Transcript::new(path.clone());
        let front = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = front.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let mut conn = TcpStream::connect(("127.0.0.1", port)).unwrap();
            conn.write_all(b"POST /completion HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}").unwrap();
            std::thread::sleep(Duration::from_millis(200));
            // The client gives up before any reply.
        });
        let (conn, _) = front.accept().unwrap();
        serve(conn, upstream, &transcript, &AtomicU64::new(0)).unwrap();

        closed.recv_timeout(Duration::from_secs(5)).expect("the server connection was closed");
        let text = std::fs::read_to_string(&path).unwrap();
        let last: Event = serde_json::from_str(text.lines().last().unwrap()).unwrap();
        let Event::Reply { status: 499, error: Some(error), .. } = last else { panic!("{last:?}") };
        assert!(error.contains("disconnected"), "{error}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Regression: the declared length was allocated up front, so a tiny
    /// request claiming an enormous body aborted the relay.
    #[test]
    fn an_oversized_body_is_refused_without_allocating_it() {
        let head = Head::parse("POST / HTTP/1.1\r\nContent-Length: 4611686018427387904").unwrap();
        let mut reader = BufReader::new(&b""[..]);
        assert!(matches!(read_body(&mut reader, &head), Err(BodyError::TooLarge)));

        let head = Head::parse("POST / HTTP/1.1\r\nTransfer-Encoding: chunked").unwrap();
        let mut reader = BufReader::new(&b"fffffffffffff\r\n"[..]);
        assert!(matches!(read_body(&mut reader, &head), Err(BodyError::TooLarge)));
        // Regression: a size that wraps the running total past zero.
        let mut reader = BufReader::new(&b"1\r\na\r\nffffffffffffffff\r\naaaa"[..]);
        assert!(matches!(read_body(&mut reader, &head), Err(BodyError::TooLarge)));

        // A body that stops short of its length is an error, not a hang or a
        // zero-padded buffer.
        let head = Head::parse("POST / HTTP/1.1\r\nContent-Length: 10").unwrap();
        let mut reader = BufReader::new(&b"abc"[..]);
        assert!(matches!(read_body(&mut reader, &head), Err(BodyError::Io(_))));

        // Over the socket: answered 413, and the relay is still there to say so.
        let front = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = front.local_addr().unwrap().port();
        let client = std::thread::spawn(move || {
            let mut conn = TcpStream::connect(("127.0.0.1", port)).unwrap();
            conn.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 4611686018427387904\r\n\r\n")
                .unwrap();
            let mut received = String::new();
            conn.read_to_string(&mut received).unwrap();
            received
        });
        let (conn, _) = front.accept().unwrap();
        let transcript = Transcript::new(std::env::temp_dir().join("llmctl-relay-413.jsonl"));
        serve(conn, 1, &transcript, &AtomicU64::new(0)).unwrap();
        assert!(client.join().unwrap().starts_with("HTTP/1.1 413 Payload Too Large"));
    }

    /// Regression: the head limit was checked only after a whole line had
    /// arrived, so a line with no newline grew without bound.
    #[test]
    fn a_line_with_no_end_is_cut_off_at_the_limit() {
        let endless = vec![b'a'; HEAD_LIMIT * 4];
        let mut reader = BufReader::new(io::Cursor::new(&endless[..]));
        let error = read_head(&mut reader).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        // What was pulled from the input, the reader's own buffer included.
        let pulled = reader.get_ref().position() as usize;
        assert!(pulled <= HEAD_LIMIT + 8 * 1024, "pulled {pulled} bytes of one line");

        // Many short header lines run into the same budget.
        let mut many = b"POST / HTTP/1.1\r\n".to_vec();
        for _ in 0..HEAD_LIMIT / 8 {
            many.extend_from_slice(b"X: 1234\r\n");
        }
        assert!(read_head(&mut BufReader::new(&many[..])).is_err());

        // The same goes for a chunked body's size and trailer lines.
        let head = Head::parse("POST / HTTP/1.1\r\nTransfer-Encoding: chunked").unwrap();
        let size_line = vec![b'1'; LINE_LIMIT * 4];
        assert!(matches!(
            read_body(&mut BufReader::new(&size_line[..]), &head),
            Err(BodyError::Io(_))
        ));
        let mut trailer = b"0\r\n".to_vec();
        trailer.extend(vec![b'x'; LINE_LIMIT * 4]);
        assert!(matches!(
            read_body(&mut BufReader::new(&trailer[..]), &head),
            Err(BodyError::Io(_))
        ));

        // An ordinary head still reads, and a client that closes cleanly
        // between requests is not an error.
        let mut reader = BufReader::new(&b"\r\nGET /health HTTP/1.1\r\nHost: x\r\n\r\n"[..]);
        assert_eq!(read_head(&mut reader).unwrap().unwrap().start, "GET /health HTTP/1.1");
        assert!(read_head(&mut reader).unwrap().is_none());
    }

    /// Regression: transcripts were created under the umask, typically
    /// readable by every local user.
    #[test]
    fn transcripts_are_readable_by_their_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("llmctl-relay-mode-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;

        let fresh = dir.join("fresh.jsonl");
        Transcript::new(fresh.clone()).write(&Event::Delta {
            id: "1".into(),
            reasoning: String::new(),
            content: "x".into(),
        });
        assert_eq!(mode(&fresh), 0o600);

        // One an older llmctl left world-readable is narrowed on open.
        let old = dir.join("old.jsonl");
        std::fs::write(&old, b"").unwrap();
        std::fs::set_permissions(&old, std::fs::Permissions::from_mode(0o644)).unwrap();
        open_private(&old).unwrap();
        assert_eq!(mode(&old), 0o600);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Regression: every connection got an unbounded thread, so idle
    /// connections could exhaust them, and a failed spawn killed the relay.
    #[test]
    fn connection_slots_are_bounded_and_given_back() {
        let clients = Arc::new(AtomicUsize::new(0));
        let slots: Vec<ClientSlot> =
            (0..MAX_CLIENTS).map(|_| ClientSlot::take(&clients).unwrap()).collect();
        assert!(ClientSlot::take(&clients).is_none(), "one past the limit is refused");
        assert_eq!(clients.load(Ordering::Acquire), MAX_CLIENTS, "and not counted");
        drop(slots);
        assert_eq!(clients.load(Ordering::Acquire), 0);
        assert!(ClientSlot::take(&clients).is_some());
    }

    #[test]
    fn chunked_bodies_decode_however_they_are_split() {
        let wire = b"5\r\nhello\r\n7;ext=1\r\n, world\r\n0\r\n\r\n";
        for split in 1..wire.len() {
            let mut dechunk = Dechunk::default();
            let mut out = Vec::new();
            dechunk.feed(&wire[..split], Some(&mut out));
            assert_ne!(dechunk.state, ChunkState::Done, "split at {split}");
            dechunk.feed(&wire[split..], Some(&mut out));
            assert_eq!(out, b"hello, world", "split at {split}");
            assert_eq!(dechunk.state, ChunkState::Done, "split at {split}");
        }
    }

    #[test]
    fn the_response_head_is_found_across_reads() {
        let mut head = ResponseHead::default();
        assert!(head.feed(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n").is_empty());
        let body = head.feed(b"Transfer-Encoding: chunked\r\n\r\n5\r\nhello");
        assert_eq!(body, b"5\r\nhello");
        assert_eq!(head.status, Some(200));
        assert!(head.chunked && head.event_stream && head.reusable());
        assert_eq!(head.feed(b"more"), b"more");
    }

    #[test]
    fn hop_by_hop_headers_are_replaced_by_the_relays_own_framing() {
        let head = Head::parse(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\
             Connection: keep-alive\r\nExpect: 100-continue\r\nAuthorization: Bearer k",
        )
        .unwrap();
        let request = String::from_utf8(upstream_request(&head, b"{}")).unwrap();
        assert_eq!(
            request,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\n\
             Content-Length: 2\r\nConnection: close\r\n\r\n{}"
        );
    }

    #[test]
    fn request_bodies_are_read_by_length_or_in_chunks() {
        let head = Head::parse("POST / HTTP/1.1\r\nContent-Length: 3").unwrap();
        let mut reader = BufReader::new(&b"abcdef"[..]);
        assert_eq!(read_body(&mut reader, &head).unwrap(), b"abc");

        let head = Head::parse("POST / HTTP/1.1\r\nTransfer-Encoding: chunked").unwrap();
        let mut reader = BufReader::new(&b"3\r\nabc\r\n2\r\nde\r\n0\r\n\r\nNEXT"[..]);
        assert_eq!(read_body(&mut reader, &head).unwrap(), b"abcde");
        let mut rest = String::new();
        reader.read_to_string(&mut rest).unwrap();
        assert_eq!(rest, "NEXT", "the next request is left unread");
    }

    /// End to end over real sockets: a fake server streams a reply, the
    /// client receives it byte for byte, and the transcript holds the request
    /// and the reassembled answer.
    #[test]
    fn a_streamed_chat_is_relayed_and_recorded() {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let upstream = server.local_addr().unwrap().port();
        let sse = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n\
                   data: {\"choices\":[{\"delta\":{\"content\":\"51\"}}]}\n\n\
                   data: {\"choices\":[{\"finish_reason\":\"stop\",\"delta\":{}}]}\n\n\
                   data: [DONE]\n\n";
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
             Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{sse}\r\n0\r\n\r\n",
            sse.len()
        );
        let expected = response.clone();
        let fake = std::thread::spawn(move || {
            let (mut conn, _) = server.accept().unwrap();
            let mut reader = BufReader::new(conn.try_clone().unwrap());
            let head = read_head(&mut reader).unwrap().unwrap();
            let body = read_body(&mut reader, &head).unwrap();
            conn.write_all(response.as_bytes()).unwrap();
            (head.header("connection").map(str::to_string), body)
        });

        let dir = std::env::temp_dir().join(format!("llmctl-relay-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.jsonl");
        let _ = std::fs::remove_file(&path);
        let transcript = Transcript::new(path.clone());
        let front = TcpListener::bind("127.0.0.1:0").unwrap();
        let front_port = front.local_addr().unwrap().port();
        let client = std::thread::spawn(move || {
            let mut conn = TcpStream::connect(("127.0.0.1", front_port)).unwrap();
            let body = r#"{"messages":[{"role":"user","content":"17*3?"}],"stream":true}"#;
            conn.write_all(
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\
                     Content-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .unwrap();
            let mut received = String::new();
            conn.read_to_string(&mut received).unwrap();
            received
        });
        let (conn, _) = front.accept().unwrap();
        serve(conn, upstream, &transcript, &AtomicU64::new(0)).unwrap();

        assert_eq!(client.join().unwrap(), expected, "the reply reaches the client unaltered");
        let (connection, body) = fake.join().unwrap();
        assert_eq!(connection.as_deref(), Some("close"));
        assert!(String::from_utf8(body).unwrap().contains("17*3?"));

        let events: Vec<Event> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let Event::Request { path: request_path, body, .. } = &events[0] else {
            panic!("first event is the request: {events:?}")
        };
        assert_eq!(request_path, "/v1/chat/completions");
        assert_eq!(body["messages"][0]["content"], "17*3?");
        let Some(Event::Reply { status, reply, error, .. }) = events.last() else {
            panic!("last event is the reply")
        };
        assert_eq!((*status, error), (200, &None));
        assert_eq!((reply.reasoning.as_str(), reply.content.as_str()), ("think", "51"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Regression: a reply counted as finished only when the server closed, so
    /// a client that closed as soon as it had the whole reply (OpenCode often
    /// does) was recorded as a 499 "disconnected before the reply finished".
    #[test]
    fn a_client_closing_after_the_whole_reply_is_no_hang_up() {
        let json = r#"{"choices":[{"message":{"content":"51"},"finish_reason":"stop"}]}"#;
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"51\"}}]}\n\ndata: [DONE]\n\n";
        let replies = [
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{json}",
                json.len()
            ),
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                 Transfer-Encoding: chunked\r\n\r\n{:x}\r\n{sse}\r\n0\r\n\r\n",
                sse.len()
            ),
        ];
        for (n, reply) in replies.into_iter().enumerate() {
            let server = TcpListener::bind("127.0.0.1:0").unwrap();
            let upstream = server.local_addr().unwrap().port();
            let wire = reply.clone();
            std::thread::spawn(move || {
                let (mut conn, _) = server.accept().unwrap();
                let mut reader = BufReader::new(conn.try_clone().unwrap());
                let head = read_head(&mut reader).unwrap().unwrap();
                read_body(&mut reader, &head).unwrap();
                conn.write_all(wire.as_bytes()).unwrap();
                // The server lingers instead of closing.
                let mut rest = Vec::new();
                let _ = conn.read_to_end(&mut rest);
            });

            let dir =
                std::env::temp_dir().join(format!("llmctl-relay-whole-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("t.jsonl");
            let transcript = Transcript::new(path.clone());
            let front = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = front.local_addr().unwrap().port();
            let expected = reply.len();
            let client = std::thread::spawn(move || {
                let mut conn = TcpStream::connect(("127.0.0.1", port)).unwrap();
                conn.write_all(
                    b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}",
                )
                .unwrap();
                let mut received = vec![0u8; expected];
                conn.read_exact(&mut received).unwrap();
                // Closes at once, as soon as it has it all.
                String::from_utf8(received).unwrap()
            });
            let (conn, _) = front.accept().unwrap();
            serve(conn, upstream, &transcript, &AtomicU64::new(0)).unwrap();

            assert_eq!(client.join().unwrap(), reply, "reply {n} reaches the client whole");
            let text = std::fs::read_to_string(&path).unwrap();
            let last: Event = serde_json::from_str(text.lines().last().unwrap()).unwrap();
            let Event::Reply { status, error, reply, .. } = last else { panic!("{last:?}") };
            assert_eq!((status, error), (200, None), "reply {n}");
            assert_eq!(reply.content, "51", "reply {n}");
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn a_response_is_complete_by_its_own_framing() {
        let mut head = ResponseHead::default();
        head.feed(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nab");
        assert!(!head.complete());
        head.feed(b"cd");
        assert!(head.complete());

        let mut head = ResponseHead::default();
        head.feed(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nab\r\n0\r\n");
        assert!(!head.complete(), "the last chunk's blank line is still to come");
        head.feed(b"\r\n");
        assert!(head.complete());

        // Malformed chunking, or no framing at all, ends only at close.
        let mut head = ResponseHead::default();
        head.feed(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n");
        assert!(!head.complete());
        let mut head = ResponseHead::default();
        head.feed(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nall of it");
        assert!(!head.complete());
    }

    #[test]
    fn an_unreachable_server_is_a_recorded_502() {
        let closed = TcpListener::bind("127.0.0.1:0").unwrap();
        let upstream = closed.local_addr().unwrap().port();
        drop(closed);
        let dir = std::env::temp_dir().join(format!("llmctl-relay-502-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.jsonl");
        let transcript = Transcript::new(path.clone());
        let front = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = front.local_addr().unwrap().port();
        let client = std::thread::spawn(move || {
            let mut conn = TcpStream::connect(("127.0.0.1", port)).unwrap();
            conn.write_all(b"POST /completion HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}").unwrap();
            let mut received = String::new();
            conn.read_to_string(&mut received).unwrap();
            received
        });
        let (conn, _) = front.accept().unwrap();
        serve(conn, upstream, &transcript, &AtomicU64::new(0)).unwrap();
        assert!(client.join().unwrap().starts_with("HTTP/1.1 502 Bad Gateway"));
        let text = std::fs::read_to_string(&path).unwrap();
        let last: Event = serde_json::from_str(text.lines().last().unwrap()).unwrap();
        assert!(matches!(last, Event::Reply { status: 502, error: Some(_), .. }));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
