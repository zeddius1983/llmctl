//! Shared Hugging Face plumbing: the resumable file transfer, the repository
//! tree API, and URL construction.
//!
//! Two very different consumers download from the Hub. `discovery::online`
//! fetches GGUF blobs into the standard Hugging Face cache for llama.cpp, and
//! `runtime::flm` fetches a FastFlowLM model's files into `flm`'s own model
//! directory. They disagree about *where* bytes land and how completion is
//! recorded, but the transfer itself — `Range` resume, `HF_TOKEN` auth,
//! cancellation, size verification — is the same job, and lives here.

use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use serde::Deserialize;

const API: &str = "https://huggingface.co/api/models";

/// How often progress is reported: often enough that the Monitor, which
/// measures speed over one-second windows, charts a steady line rather than
/// stalls broken by spikes, and rarely enough not to flood the UI channel.
const PROGRESS_PERIOD: Duration = Duration::from_millis(250);
/// How often the reporting thread checks whether the range workers are done.
const WORKER_POLL: Duration = Duration::from_millis(50);
/// Streams one large file is fetched with. Through a high-latency path one
/// stream is held to a few MB/s by its CDN edge; four filled the link in
/// testing without being a burden on the Hub.
const DOWNLOAD_STREAMS: u64 = 4;
/// A file is only split if every range gets at least this much: below it,
/// another connection costs more than it gains.
const MIN_STREAM_BYTES: u64 = 32 * 1024 * 1024;
/// A stream that finishes its range takes over the back half of the range with
/// the most left, if that half is at least this big. Without it the slowest
/// connection sets the pace for the end of every download; measured 2026-12-04,
/// one of four streams fell to 270 KB/s and held a 21 GB file back by an hour
/// while a fresh connection to the same bytes got 10 MB/s. Kept small, since
/// whatever is left below twice this runs at the slowest stream's speed.
const MIN_STEAL_BYTES: u64 = 1024 * 1024;
/// How long a stream's speed is measured over before it is compared with the
/// others'.
const SLOW_WINDOW: Duration = Duration::from_secs(10);
/// A stream this many times slower than the fastest drops its connection and
/// resumes on a new one. Connections to the Hub's CDN differ wildly — four
/// opened together ran at 4.7 MB/s, 2.5 MB/s, 1 MB/s and 50 KB/s — and a new
/// connection to the same bytes is usually fast.
const SLOW_FACTOR: u64 = 8;
/// Marks a side piece: `<dest>.from-<offset>`.
const PIECE_INFIX: &str = ".from-";
const DOWNLOAD_ATTEMPTS: u32 = 5;
const INITIAL_RETRY_DELAY: Duration = Duration::from_secs(1);
const API_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// A read that waits this long for a byte gives the connection up. Short, since
/// a connection that stalls after delivering data is replaced at no cost (see
/// `range_attempt`); one that never delivers counts as a failed attempt.
const DOWNLOAD_READ_TIMEOUT: Duration = Duration::from_secs(30);

pub fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(API_READ_TIMEOUT)
        .build()
}

/// The client file transfers use. Unlike the API calls it speaks HTTP/2: on
/// some paths — a VLESS/Vision proxy tunnel, measured 2026-12-04 — the Hub's
/// CDN delivers one HTTP/1.1 stream at a fraction of the speed of an HTTP/2
/// one, and ureq speaks only HTTP/1.1. Each range of a split download builds
/// its own client, so the ranges travel on separate connections rather than
/// being multiplexed onto one.
///
/// The blocking client's `timeout` bounds each read, not the whole transfer, so
/// it is the stall detector the read timeout used to be.
fn download_client() -> Result<reqwest::blocking::Client> {
    // reqwest is built without a crypto provider of its own: it uses `ring`,
    // which ureq already links, rather than adding aws-lc-rs (~5 MB). Installing
    // is idempotent in effect; a later call just finds one there.
    let _ = rustls::crypto::ring::default_provider().install_default();
    reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(DOWNLOAD_READ_TIMEOUT)
        .build()
        .context("building the download HTTP client")
}

#[derive(Clone, Copy)]
struct RetryPolicy {
    attempts: u32,
    initial_delay: Duration,
}

impl RetryPolicy {
    const DOWNLOAD: Self = Self { attempts: DOWNLOAD_ATTEMPTS, initial_delay: INITIAL_RETRY_DELAY };

    fn delay_after(self, attempt: u32) -> Duration {
        self.initial_delay.saturating_mul(1_u32 << attempt.saturating_sub(1).min(4))
    }
}

/// How many streams a file may be fetched with.
#[derive(Clone, Copy)]
struct Split {
    streams: u64,
    min_bytes: u64,
    /// The smallest back half a finished stream takes over from another range.
    steal_bytes: u64,
    /// How long a stream's speed is measured before it may be replaced for
    /// being slow; `Duration::MAX` never replaces one.
    slow_window: Duration,
}

impl Split {
    const DOWNLOAD: Self = Self {
        streams: DOWNLOAD_STREAMS,
        min_bytes: MIN_STREAM_BYTES,
        steal_bytes: MIN_STEAL_BYTES,
        slow_window: SLOW_WINDOW,
    };
    const SINGLE: Self =
        Self { streams: 1, min_bytes: u64::MAX, steal_bytes: u64::MAX, slow_window: Duration::MAX };
}

enum AttemptError {
    Retryable(anyhow::Error),
    Fatal(anyhow::Error),
    /// A ranged request got the whole body back: the file cannot be split.
    RangesUnsupported,
    /// The connection ran far slower than another stream's; resume elsewhere.
    SlowConnection {
        rate: u64,
        fastest: u64,
    },
}

struct DownloadRequest<'a> {
    repo: &'a str,
    revision: &'a str,
    file: &'a str,
    url: &'a str,
    dest: &'a Path,
    expected_bytes: u64,
    cancelled: &'a AtomicBool,
    retry: RetryPolicy,
    split: Split,
}

/// One file in a repository tree, as reported by the Hub API.
#[derive(Debug, Clone, Deserialize)]
pub struct TreeEntry {
    pub path: String,
    /// Byte size. Present for plain and LFS files alike, which is why the tree
    /// endpoint is preferred over the LFS metadata on the model detail.
    #[serde(default)]
    pub size: u64,
}

/// A `GET` of `url` on the [`agent`], carrying `HF_TOKEN` when it is set and
/// the URL is the Hub's own.
pub fn request(url: &str) -> ureq::Request {
    let request = agent().get(url);
    match std::env::var("HF_TOKEN") {
        Ok(token) if url.starts_with("https://huggingface.co/") => {
            request.set("Authorization", &format!("Bearer {token}"))
        }
        _ => request,
    }
}

/// `GET` a JSON document from the Hub.
pub fn get_json(url: &str) -> Result<serde_json::Value> {
    request(url)
        .call()
        .with_context(|| format!("GET {url}"))?
        .into_json()
        .with_context(|| format!("parsing {url}"))
}

/// `GET /api/models/<repo>/tree/<revision>` — every file in the repository.
pub fn tree(repo: &str, revision: &str) -> Result<Vec<TreeEntry>> {
    let url = format!("{API}/{}/tree/{}", encode_url_path(repo), encode_url_path(revision));
    request(&url)
        .call()
        .with_context(|| format!("listing hf://{repo}@{revision}"))?
        .into_json()
        .with_context(|| format!("parsing the file list for hf://{repo}@{revision}"))
}

/// Download `file` from `repo` at `revision` into `dest`, resuming if `dest`
/// already holds a partial body.
///
/// A large file is fetched as several byte ranges at once: one HTTP stream runs
/// only as fast as the CDN edge and the path to it allow, which is often a small
/// fraction of the link. The first range grows `dest` itself; every other range
/// grows a side piece beside it (see [`partial_pieces`]), and the pieces are
/// appended to `dest` once all of them are in. `dest`'s length therefore only
/// ever counts bytes that are really there, from offset zero, and reaching the
/// expected size still means the transfer is complete.
///
/// `dest` is expected to be a scratch path that the caller renames into place
/// once this returns `Ok(true)`; that rename is what makes completion atomic and
/// observable. Returns `Ok(false)` if `cancelled` was set mid-transfer, leaving
/// the partial file and its pieces intact for a later resume.
pub fn download_file(
    repo: &str,
    revision: &str,
    file: &str,
    dest: &Path,
    expected_bytes: u64,
    cancelled: &AtomicBool,
    progress: impl FnMut(u64, u64),
) -> Result<bool> {
    let url = resolve_url(repo, revision, file);
    download_url(
        DownloadRequest {
            repo,
            revision,
            file,
            url: &url,
            dest,
            expected_bytes,
            cancelled,
            retry: RetryPolicy::DOWNLOAD,
            split: Split::DOWNLOAD,
        },
        progress,
    )
}

/// Bytes of `dest`'s eventual content already on disk: `dest` itself plus any
/// side pieces a parallel transfer has written. This, not `dest`'s length, is
/// what a progress display should show for an unfinished transfer.
pub fn partial_bytes(dest: &Path, expected_bytes: u64) -> u64 {
    let prefix = file_len(dest).min(expected_bytes);
    let pieces: u64 = pieces(dest)
        .iter()
        .map(|(start, path)| {
            let end = start.saturating_add(file_len(path)).min(expected_bytes);
            end.saturating_sub((*start).max(prefix))
        })
        .sum();
    prefix.saturating_add(pieces).min(expected_bytes)
}

/// The side pieces a parallel transfer into `dest` has left on disk. A caller
/// that deletes or abandons `dest` deletes these with it.
pub fn partial_pieces(dest: &Path) -> Vec<PathBuf> {
    pieces(dest).into_iter().map(|(_, path)| path).collect()
}

/// Delete every side piece of `dest`. Used once `dest` is complete — a crash
/// between appending a piece and deleting it leaves one behind — and by
/// callers throwing a partial transfer away.
pub fn remove_partial_pieces(dest: &Path) {
    for path in partial_pieces(dest) {
        if let Err(error) = std::fs::remove_file(&path) {
            tracing::warn!(piece = %path.display(), %error, "could not remove a download piece");
        }
    }
}

/// The side piece that holds the file's bytes from offset `start` on. The offset
/// is in the name, so a resume needs no other record of how the file was split.
fn piece_path(dest: &Path, start: u64) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(format!("{PIECE_INFIX}{start}"));
    dest.with_file_name(name)
}

/// `dest`'s side pieces with their start offsets, in offset order.
fn pieces(dest: &Path) -> Vec<(u64, PathBuf)> {
    let (Some(dir), Some(name)) = (dest.parent(), dest.file_name().and_then(|name| name.to_str()))
    else {
        return Vec::new();
    };
    let prefix = format!("{name}{PIECE_INFIX}");
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut found: Vec<(u64, PathBuf)> = entries
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            let start = entry.file_name().to_str()?.strip_prefix(&prefix)?.parse().ok()?;
            Some((start, entry.path()))
        })
        .collect();
    found.sort();
    found
}

fn file_len(path: &Path) -> u64 {
    path.metadata().map(|metadata| metadata.len()).unwrap_or(0)
}

/// Append to `dest` every piece that now continues it, in offset order, and
/// delete each once its bytes are in. A piece that `dest` already covers —
/// appended before a crash, never deleted — is dropped; one that overlaps it is
/// appended from where `dest` ends. Stops at the first gap.
///
/// Also how a caller finishes a transfer that was interrupted after every
/// range was written but before the pieces were appended: merging alone makes
/// `dest` whole, with nothing left to fetch.
pub fn merge_pieces(dest: &Path) -> Result<()> {
    for (start, path) in pieces(dest) {
        let have = file_len(dest);
        if start > have {
            break;
        }
        let end = start.saturating_add(file_len(&path));
        if end > have {
            let mut piece = std::fs::File::open(&path)
                .with_context(|| format!("opening download piece {}", path.display()))?;
            piece.seek(SeekFrom::Start(have - start)).context("seeking in a download piece")?;
            let mut output = OpenOptions::new()
                .create(true)
                .append(true)
                .open(dest)
                .with_context(|| format!("opening partial download {}", dest.display()))?;
            std::io::copy(&mut piece, &mut output)
                .with_context(|| format!("appending download piece {}", path.display()))?;
            output.flush().context("flushing a merged download")?;
        }
        std::fs::remove_file(&path)
            .with_context(|| format!("removing merged download piece {}", path.display()))?;
    }
    Ok(())
}

/// One stretch of the file, fetched by one stream into one file.
#[derive(Debug, Clone, PartialEq)]
struct ByteRange {
    /// `dest` for the first range, a side piece for the others.
    path: PathBuf,
    /// The file offset of `path`'s first byte.
    start: u64,
    /// One past the last byte this range covers.
    end: u64,
    /// Whether the request asks for exactly this range and insists on a 206.
    /// Only a lone stream may instead take a whole-file 200 and start over.
    bounded: bool,
}

/// How to cut what is still missing into ranges. Pieces left by an earlier
/// transfer keep their offsets so their bytes are reused; otherwise the rest of
/// the file after `dest` is cut fresh, into at most `split.streams` ranges of at
/// least `split.min_bytes` each.
fn plan_ranges(dest: &Path, expected_bytes: u64, split: Split) -> Vec<ByteRange> {
    let prefix = file_len(dest);
    let mut bounds = vec![prefix];
    bounds.extend(
        pieces(dest)
            .into_iter()
            .map(|(start, _)| start)
            .filter(|start| *start > prefix && *start < expected_bytes),
    );
    if bounds.len() == 1 && prefix < expected_bytes {
        let remaining = expected_bytes - prefix;
        let streams = (remaining / split.min_bytes.max(1)).clamp(1, split.streams.max(1));
        let step = remaining / streams;
        bounds.extend((1..streams).map(|index| prefix + index * step));
    }
    if bounds.len() == 1 {
        return vec![ByteRange {
            path: dest.to_path_buf(),
            start: 0,
            end: expected_bytes,
            bounded: false,
        }];
    }
    bounds.push(expected_bytes);
    bounds
        .windows(2)
        .enumerate()
        .map(|(index, window)| {
            if index == 0 {
                ByteRange { path: dest.to_path_buf(), start: 0, end: window[1], bounded: true }
            } else {
                ByteRange {
                    path: piece_path(dest, window[0]),
                    start: window[0],
                    end: window[1],
                    bounded: true,
                }
            }
        })
        .collect()
}

fn download_url(request: DownloadRequest<'_>, mut progress: impl FnMut(u64, u64)) -> Result<bool> {
    let DownloadRequest { repo, revision, file, dest, expected_bytes, cancelled, split, .. } =
        request;
    if cancelled.load(Ordering::Relaxed) {
        return Ok(false);
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating download directory {}", parent.display()))?;
    }
    merge_pieces(dest)?;
    // Every range landed before an interruption kept the pieces from being
    // appended: merging made `dest` whole, so there is nothing to fetch.
    if expected_bytes > 0 && file_len(dest) == expected_bytes {
        remove_partial_pieces(dest);
        progress(expected_bytes, expected_bytes);
        return Ok(true);
    }

    let mut ranges = plan_ranges(dest, expected_bytes, split);
    if ranges.len() > 1 {
        tracing::info!(
            repository = repo,
            revision,
            file,
            streams = ranges.len(),
            "parallel Hugging Face download"
        );
    }
    loop {
        match fetch_ranges(&request, &ranges, &mut progress) {
            Ok(true) => break,
            Ok(false) => return Ok(false),
            Err(AttemptError::RangesUnsupported) => {
                // Nothing was written by the request that found out, so `dest`
                // is still a valid prefix; the pieces cannot be used.
                tracing::warn!(
                    repository = repo,
                    revision,
                    file,
                    "server ignores Range requests; downloading as one stream"
                );
                remove_partial_pieces(dest);
                ranges = plan_ranges(dest, expected_bytes, Split::SINGLE);
            }
            Err(AttemptError::Retryable(error) | AttemptError::Fatal(error)) => return Err(error),
            Err(AttemptError::SlowConnection { .. }) => {
                return Err(anyhow!("a slow connection escaped its range's retry loop"));
            }
        }
    }

    merge_pieces(dest)?;
    remove_partial_pieces(dest);
    let downloaded = file_len(dest);
    if downloaded != expected_bytes {
        return Err(anyhow!(
            "incomplete Hugging Face download for {file}: assembled {downloaded} of {expected_bytes} bytes"
        ));
    }
    progress(expected_bytes, expected_bytes);
    Ok(true)
}

/// A range as it is being fetched. `end` moves down when another stream takes
/// over the back half of what is left; `next` is the offset of the next byte
/// to be written.
struct Slot {
    path: PathBuf,
    start: u64,
    end: AtomicU64,
    next: AtomicU64,
    bounded: bool,
    /// Bytes per second over the last full measuring window; zero while the
    /// range is not being fetched.
    rate: AtomicU64,
}

impl Slot {
    fn new(path: PathBuf, start: u64, end: u64, bounded: bool) -> Self {
        let next = start + file_len(&path);
        Self {
            path,
            start,
            end: AtomicU64::new(end),
            next: AtomicU64::new(next),
            bounded,
            rate: AtomicU64::new(0),
        }
    }

    fn remaining(&self) -> u64 {
        self.end.load(Ordering::Relaxed).saturating_sub(self.next.load(Ordering::Relaxed))
    }
}

/// Ranges not yet started, and those started, which a free stream may split.
struct Work {
    /// The best speed any stream reached during this transfer. Connections
    /// degrade together as well as alone, and a stream is only judged slow
    /// against something it could be doing.
    peak: u64,
    pending: VecDeque<Arc<Slot>>,
    started: Vec<Arc<Slot>>,
}

/// The range a free stream should fetch next: one not yet started, or else the
/// back half of the started range with the most left.
///
/// The victim keeps writing until its `next` reaches the new `end`. It checks
/// `end` before every write of at most one buffer, and the half taken is far
/// bigger than a buffer, so it cannot overrun the new boundary; if it ever did,
/// merging tolerates overlapping pieces.
fn next_slot(work: &Mutex<Work>, dest: &Path, split: Split) -> Option<Arc<Slot>> {
    let mut work = work.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(slot) = work.pending.pop_front() {
        work.started.push(Arc::clone(&slot));
        return Some(slot);
    }
    let victim =
        work.started.iter().filter(|slot| slot.bounded).max_by_key(|slot| slot.remaining())?;
    let half = victim.remaining() / 2;
    if half < split.steal_bytes.max(1) {
        return None;
    }
    let end = victim.end.load(Ordering::Relaxed);
    let middle = end - half;
    victim.end.store(middle, Ordering::Relaxed);
    tracing::debug!(
        from = victim.start,
        at = middle,
        bytes = half,
        "splitting a range for a free stream"
    );
    let slot = Arc::new(Slot::new(piece_path(dest, middle), middle, end, true));
    work.started.push(Arc::clone(&slot));
    Some(slot)
}

/// The speed a stream measured at `rate` is judged against: the best any
/// stream is running at now or reached earlier in this transfer.
fn fastest_rate(work: &Mutex<Work>, rate: u64) -> u64 {
    let mut work = work.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    work.peak = work.peak.max(rate);
    work.started.iter().map(|slot| slot.rate.load(Ordering::Relaxed)).fold(work.peak, u64::max)
}

/// Fetch the ranges with up to `split.streams` threads, reporting the combined
/// progress from this one. A stream that finishes takes on more work (see
/// [`next_slot`]) until none is left. The first to fail stops the rest; their
/// bytes stay on disk.
fn fetch_ranges(
    request: &DownloadRequest<'_>,
    ranges: &[ByteRange],
    progress: &mut impl FnMut(u64, u64),
) -> std::result::Result<bool, AttemptError> {
    let expected = request.expected_bytes;
    let done = AtomicU64::new(partial_bytes(request.dest, expected));
    let stop = AtomicBool::new(false);
    let work = Mutex::new(Work {
        pending: ranges
            .iter()
            .map(|range| {
                Arc::new(Slot::new(range.path.clone(), range.start, range.end, range.bounded))
            })
            .collect(),
        started: Vec::new(),
        peak: 0,
    });
    let streams = (ranges.len() as u64).clamp(1, request.split.streams.max(1));
    let report = |progress: &mut dyn FnMut(u64, u64)| {
        progress(done.load(Ordering::Relaxed).min(expected), expected);
    };

    let results = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..streams)
            .map(|_| {
                let (done, stop, work) = (&done, &stop, &work);
                scope.spawn(move || {
                    let result = fetch_slots(request, work, done, stop);
                    if !matches!(result, Ok(true)) {
                        stop.store(true, Ordering::Relaxed);
                    }
                    result
                })
            })
            .collect();
        let mut reported_at = Instant::now();
        while !workers.iter().all(|worker| worker.is_finished()) {
            std::thread::sleep(WORKER_POLL);
            if reported_at.elapsed() >= PROGRESS_PERIOD {
                report(progress);
                reported_at = Instant::now();
            }
        }
        workers
            .into_iter()
            .map(|worker| {
                worker.join().unwrap_or_else(|_| {
                    Err(AttemptError::Fatal(anyhow!("a download worker panicked")))
                })
            })
            .collect::<Vec<_>>()
    });
    report(progress);

    let mut completed = true;
    let mut failure = None;
    for result in results {
        match result {
            Ok(done) => completed &= done,
            Err(AttemptError::RangesUnsupported) => return Err(AttemptError::RangesUnsupported),
            Err(error) => {
                failure.get_or_insert(error);
            }
        }
    }
    match failure {
        Some(error) => Err(error),
        None => Ok(completed),
    }
}

/// One stream: fetch ranges until there are none left to take.
fn fetch_slots(
    request: &DownloadRequest<'_>,
    work: &Mutex<Work>,
    done: &AtomicU64,
    stop: &AtomicBool,
) -> std::result::Result<bool, AttemptError> {
    while let Some(slot) = next_slot(work, request.dest, request.split) {
        let fetched = fetch_range(request, &slot, work, done, stop);
        slot.rate.store(0, Ordering::Relaxed);
        if !fetched? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Fetch one range, retrying transient failures from wherever its file ends.
/// Each range gets a client, and so a connection, of its own: a connection
/// that has slowed down is left behind with the range it was serving. One that
/// runs far slower than another stream is replaced on the spot, without
/// counting as a failed attempt: data was flowing, just slowly.
fn fetch_range(
    request: &DownloadRequest<'_>,
    slot: &Slot,
    work: &Mutex<Work>,
    done: &AtomicU64,
    stop: &AtomicBool,
) -> std::result::Result<bool, AttemptError> {
    let DownloadRequest { repo, revision, file, cancelled, retry, .. } = *request;
    let halted = || cancelled.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed);
    let fastest = |rate| fastest_rate(work, rate);
    let attempts = retry.attempts.max(1);
    let mut client = download_client().map_err(AttemptError::Fatal)?;
    let mut attempt = 0;
    loop {
        if halted() {
            return Ok(false);
        }
        let result = range_attempt(&client, request, slot, done, &halted, &fastest);
        if let Err(AttemptError::SlowConnection { rate, fastest }) = result {
            tracing::info!(
                repository = repo,
                revision,
                file,
                range_start = slot.start,
                resume_offset = slot.next.load(Ordering::Relaxed),
                rate,
                fastest,
                "replacing a slow Hugging Face connection"
            );
            slot.rate.store(0, Ordering::Relaxed);
            client = download_client().map_err(AttemptError::Fatal)?;
            continue;
        }
        attempt += 1;
        match result {
            Ok(completed) => {
                if completed && attempt > 1 {
                    tracing::info!(
                        repository = repo,
                        revision,
                        file,
                        range_start = slot.start,
                        attempt,
                        "Hugging Face download recovered after retry"
                    );
                }
                return Ok(completed);
            }
            Err(AttemptError::Retryable(error)) if attempt >= attempts => {
                tracing::error!(
                    repository = repo,
                    revision,
                    file,
                    range_start = slot.start,
                    attempt,
                    error = %format_args!("{error:#}"),
                    "Hugging Face download exhausted its retries"
                );
                return Err(AttemptError::Fatal(
                    error
                        .context(format!("Hugging Face download failed after {attempts} attempts")),
                ));
            }
            Err(AttemptError::Retryable(error)) => {
                let delay = retry.delay_after(attempt);
                tracing::warn!(
                    repository = repo,
                    revision,
                    file,
                    range_start = slot.start,
                    attempt,
                    next_attempt = attempt + 1,
                    resume_offset = slot.next.load(Ordering::Relaxed),
                    delay_ms = delay.as_millis(),
                    error = %format_args!("{error:#}"),
                    "retrying interrupted Hugging Face download"
                );
                if !wait_for_retry(delay, &halted) {
                    return Ok(false);
                }
            }
            Err(error) => return Err(error),
        }
    }
}

fn range_attempt(
    client: &reqwest::blocking::Client,
    request: &DownloadRequest<'_>,
    slot: &Slot,
    done: &AtomicU64,
    halted: &impl Fn() -> bool,
    fastest: &impl Fn(u64) -> u64,
) -> std::result::Result<bool, AttemptError> {
    let DownloadRequest { repo, file, url, .. } = *request;
    let existing = file_len(&slot.path);
    let position = slot.start + existing;
    slot.next.store(position, Ordering::Relaxed);
    let end = slot.end.load(Ordering::Relaxed);
    if existing > 0 && position >= end {
        return Ok(true);
    }

    let mut call = client.get(url);
    if slot.bounded {
        call = call.header("Range", format!("bytes={position}-{}", end - 1));
    } else if existing > 0 {
        call = call.header("Range", format!("bytes={position}-"));
    }
    if let Ok(token) = std::env::var("HF_TOKEN") {
        call = call.bearer_auth(token);
    }
    let mut response = call.send().map_err(|error| {
        AttemptError::Retryable(anyhow!(error).context(format!("downloading hf://{repo}/{file}")))
    })?;
    let status = response.status().as_u16();
    if !response.status().is_success() {
        let error = anyhow!("Hugging Face returned HTTP {status} for hf://{repo}/{file}");
        if retryable_http_status(status) {
            return Err(AttemptError::Retryable(error));
        }
        return Err(AttemptError::Fatal(error));
    }

    // A server that ignores the Range header answers 200 with the whole body.
    // A lone stream discards its partial and takes it; a range of a split file
    // cannot, so the whole transfer falls back to one stream.
    let partial_content = status == 206;
    if slot.bounded && !partial_content {
        return Err(AttemptError::RangesUnsupported);
    }
    let resumed = existing > 0 && partial_content;
    let mut options = OpenOptions::new();
    options.create(true).write(true);
    if resumed {
        options.append(true);
    } else {
        options.truncate(true);
        // Take back what this file had counted toward the total.
        done.fetch_sub(existing.min(end - slot.start), Ordering::Relaxed);
        slot.next.store(slot.start, Ordering::Relaxed);
    }
    let mut output = options
        .open(&slot.path)
        .with_context(|| format!("opening partial download {}", slot.path.display()))
        .map_err(AttemptError::Fatal)?;

    let mut buffer = vec![0_u8; 256 * 1024];
    let mut window_started = Instant::now();
    let mut window_bytes = 0_u64;
    loop {
        if halted() {
            output
                .flush()
                .context("flushing cancelled Hugging Face download")
                .map_err(AttemptError::Fatal)?;
            return Ok(false);
        }
        let read = match response.read(&mut buffer) {
            Ok(read) => read,
            // A connection that stalls (the read timeout) or breaks after
            // delivering data is replaced like a slow one; it was working, so
            // this is not a failed attempt. Each such reconnect needs progress
            // first, so it cannot loop.
            Err(_) if slot.bounded && slot.next.load(Ordering::Relaxed) > position => {
                output
                    .flush()
                    .context("flushing Hugging Face download")
                    .map_err(AttemptError::Fatal)?;
                return Err(AttemptError::SlowConnection { rate: 0, fastest: fastest(0) });
            }
            Err(error) => {
                return Err(AttemptError::Retryable(
                    anyhow!(error).context("reading Hugging Face response"),
                ));
            }
        };
        if read == 0 {
            break;
        }
        // A bounded range writes only up to its current end, which another
        // stream may have pulled in since the request was sent. A lone stream
        // writes everything, so a body longer than expected shows up as a size
        // mismatch below.
        let next = slot.next.load(Ordering::Relaxed);
        let keep = if slot.bounded {
            (read as u64).min(slot.end.load(Ordering::Relaxed).saturating_sub(next)) as usize
        } else {
            read
        };
        output
            .write_all(&buffer[..keep])
            .context("writing Hugging Face download")
            .map_err(AttemptError::Fatal)?;
        slot.next.store(next + keep as u64, Ordering::Relaxed);
        done.fetch_add(keep as u64, Ordering::Relaxed);
        window_bytes += keep as u64;
        let elapsed = window_started.elapsed();
        if elapsed >= request.split.slow_window {
            let rate = (window_bytes as f64 / elapsed.as_secs_f64()) as u64;
            slot.rate.store(rate, Ordering::Relaxed);
            let fastest = fastest(rate);
            if slot.bounded && rate.saturating_mul(SLOW_FACTOR) < fastest {
                output
                    .flush()
                    .context("flushing Hugging Face download")
                    .map_err(AttemptError::Fatal)?;
                return Err(AttemptError::SlowConnection { rate, fastest });
            }
            window_started = Instant::now();
            window_bytes = 0;
        }
        if slot.bounded && next + keep as u64 >= slot.end.load(Ordering::Relaxed) {
            break;
        }
    }
    output.flush().context("flushing Hugging Face download").map_err(AttemptError::Fatal)?;

    let received = slot.next.load(Ordering::Relaxed);
    let end = slot.end.load(Ordering::Relaxed);
    let complete = if slot.bounded { received >= end } else { received == end };
    if !complete {
        return Err(AttemptError::Retryable(anyhow!(
            "incomplete Hugging Face download for {file}: received bytes up to {received} of {end}"
        )));
    }
    Ok(true)
}

fn retryable_http_status(status: u16) -> bool {
    status == 408 || status == 429 || (500..=599).contains(&status)
}

fn wait_for_retry(delay: Duration, halted: &impl Fn() -> bool) -> bool {
    const POLL_INTERVAL: Duration = Duration::from_millis(100);
    let mut remaining = delay;
    while !remaining.is_zero() {
        if halted() {
            return false;
        }
        let sleep = remaining.min(POLL_INTERVAL);
        std::thread::sleep(sleep);
        remaining = remaining.saturating_sub(sleep);
    }
    !halted()
}

pub fn resolve_url(repo: &str, revision: &str, file: &str) -> String {
    format!(
        "https://huggingface.co/{}/resolve/{}/{}",
        encode_url_path(repo),
        encode_url_path(revision),
        encode_url_path(file)
    )
}

pub fn encode_url_path(value: &str) -> String {
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'/') {
            encoded.push(byte as char);
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn urls_encode_only_what_needs_it() {
        assert_eq!(
            resolve_url("owner/repo", "main", "dir/model.gguf"),
            "https://huggingface.co/owner/repo/resolve/main/dir/model.gguf"
        );
        // A pinned revision keeps its dots and dashes verbatim.
        assert_eq!(
            resolve_url("FastFlowLM/Qwen3-0.6B-NPU2", "v0.9.22-faster-q4-1", "model.q4nx"),
            "https://huggingface.co/FastFlowLM/Qwen3-0.6B-NPU2/resolve/v0.9.22-faster-q4-1/model.q4nx"
        );
        // Path separators survive; anything else unsafe is percent-encoded.
        assert_eq!(
            resolve_url("owner/model", "main", "nested/model Q4_K_M.gguf"),
            "https://huggingface.co/owner/model/resolve/main/nested/model%20Q4_K_M.gguf"
        );
    }

    #[test]
    fn interrupted_transfer_retries_with_the_partial_file_range() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.gguf", listener.local_addr().unwrap());
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let server_requests = Arc::clone(&requests);
        let server = thread::spawn(move || {
            for attempt in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = Vec::new();
                let mut buffer = [0_u8; 1024];
                while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                    let read = stream.read(&mut buffer).unwrap();
                    assert!(read > 0);
                    request.extend_from_slice(&buffer[..read]);
                }
                server_requests.lock().unwrap().push(String::from_utf8(request).unwrap());

                if attempt == 0 {
                    stream
                        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 12\r\nConnection: close\r\n\r\nhello")
                        .unwrap();
                } else {
                    stream
                        .write_all(b"HTTP/1.1 206 Partial Content\r\nContent-Length: 7\r\nContent-Range: bytes 5-11/12\r\nConnection: close\r\n\r\n world!")
                        .unwrap();
                }
            }
        });

        let root = std::env::temp_dir().join(format!(
            "llmctl-hf-retry-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        let dest = root.join("model.gguf.part");
        let cancelled = AtomicBool::new(false);
        let completed = download_url(
            DownloadRequest {
                repo: "owner/repo",
                revision: "main",
                file: "model.gguf",
                url: &url,
                dest: &dest,
                expected_bytes: 12,
                cancelled: &cancelled,
                retry: RetryPolicy { attempts: 2, initial_delay: Duration::ZERO },
                split: Split::DOWNLOAD,
            },
            |_, _| {},
        )
        .unwrap();

        server.join().unwrap();
        assert!(completed);
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello world!");
        let requests = requests.lock().unwrap();
        assert!(!requests[0].to_ascii_lowercase().contains("range:"));
        assert!(requests[1].to_ascii_lowercase().contains("range: bytes=5-"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn zero_byte_transfer_still_creates_its_destination() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/empty", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 1024];
            while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                let read = stream.read(&mut buffer).unwrap();
                assert!(read > 0);
                request.extend_from_slice(&buffer[..read]);
            }
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .unwrap();
        });

        let root = std::env::temp_dir().join(format!(
            "llmctl-hf-empty-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        let dest = root.join("empty.part");
        let cancelled = AtomicBool::new(false);
        let completed = download_url(
            DownloadRequest {
                repo: "owner/repo",
                revision: "main",
                file: "empty",
                url: &url,
                dest: &dest,
                expected_bytes: 0,
                cancelled: &cancelled,
                retry: RetryPolicy { attempts: 1, initial_delay: Duration::ZERO },
                split: Split::DOWNLOAD,
            },
            |_, _| {},
        )
        .unwrap();

        server.join().unwrap();
        assert!(completed);
        assert_eq!(std::fs::metadata(&dest).unwrap().len(), 0);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn fully_written_pieces_finish_without_a_request() {
        // A port nothing listens on: any request would fail the download.
        let url = {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            format!("http://{}/model", listener.local_addr().unwrap())
        };
        let root = scratch_dir("merged-only");
        let dest = root.join("model.gguf.part");
        std::fs::write(&dest, b"hello ").unwrap();
        std::fs::write(piece_path(&dest, 6), b"world!").unwrap();
        let cancelled = AtomicBool::new(false);
        let mut reported = Vec::new();

        let completed = download_url(
            DownloadRequest {
                repo: "owner/repo",
                revision: "main",
                file: "model.gguf",
                url: &url,
                dest: &dest,
                expected_bytes: 12,
                cancelled: &cancelled,
                retry: RetryPolicy { attempts: 1, initial_delay: Duration::ZERO },
                split: Split::DOWNLOAD,
            },
            |done, total| reported.push((done, total)),
        )
        .unwrap();

        assert!(completed);
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello world!");
        assert!(partial_pieces(&dest).is_empty());
        assert_eq!(reported, [(12, 12)]);
        std::fs::remove_dir_all(root).unwrap();
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "llmctl-hf-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Serves `body` to any number of connections, each on its own thread so
    /// parallel ranges really run at once, and records every request's `Range`
    /// header (or `-` for none). Honours ranges unless told to ignore them.
    struct RangeServer {
        url: String,
        ranges: Arc<std::sync::Mutex<Vec<String>>>,
        finished: Arc<AtomicBool>,
        acceptor: Option<thread::JoinHandle<()>>,
    }

    impl RangeServer {
        fn start(body: &'static [u8], honour_ranges: bool) -> Self {
            Self::start_with(body, honour_ranges, None, false)
        }

        /// Like `start`, but a request for a range beginning at `slow_from` is
        /// answered at a crawl, as a connection to a struggling edge would be.
        /// With `paced`, every other answer runs at a steady ~400 KB/s instead
        /// of all at once, so its speed can be measured.
        fn start_with(
            body: &'static [u8],
            honour_ranges: bool,
            slow_from: Option<usize>,
            paced: bool,
        ) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let url = format!("http://{}/model.gguf", listener.local_addr().unwrap());
            let ranges = Arc::new(std::sync::Mutex::new(Vec::new()));
            let finished = Arc::new(AtomicBool::new(false));
            let (seen, done) = (Arc::clone(&ranges), Arc::clone(&finished));
            let acceptor = thread::spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    let Ok((stream, _)) = listener.accept() else {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    };
                    let seen = Arc::clone(&seen);
                    thread::spawn(move || {
                        serve(stream, body, honour_ranges, slow_from, paced, &seen)
                    });
                }
            });
            Self { url, ranges, finished, acceptor: Some(acceptor) }
        }

        fn ranges(&self) -> Vec<String> {
            let mut ranges = self.ranges.lock().unwrap().clone();
            ranges.sort();
            ranges
        }
    }

    impl Drop for RangeServer {
        fn drop(&mut self) {
            self.finished.store(true, Ordering::Relaxed);
            if let Some(acceptor) = self.acceptor.take() {
                acceptor.join().unwrap();
            }
        }
    }

    fn serve(
        mut stream: std::net::TcpStream,
        body: &[u8],
        honour_ranges: bool,
        slow_from: Option<usize>,
        paced: bool,
        seen: &std::sync::Mutex<Vec<String>>,
    ) {
        stream.set_nonblocking(false).unwrap();
        let mut request = Vec::new();
        let mut buffer = [0_u8; 1024];
        while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
            let read = stream.read(&mut buffer).unwrap();
            if read == 0 {
                return;
            }
            request.extend_from_slice(&buffer[..read]);
        }
        let request = String::from_utf8(request).unwrap().to_ascii_lowercase();
        let range = request
            .lines()
            .find_map(|line| line.strip_prefix("range: bytes="))
            .map(|range| range.trim().to_string());
        seen.lock().unwrap().push(range.clone().unwrap_or_else(|| "-".into()));
        let total = body.len();
        let span = range.filter(|_| honour_ranges).map(|range| {
            let (start, end) = range.split_once('-').unwrap();
            let start: usize = start.parse().unwrap();
            let end: usize = if end.is_empty() { total - 1 } else { end.parse().unwrap() };
            (start, end.min(total - 1))
        });
        let response = match span {
            Some((start, end)) => {
                let mut head = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{total}\r\nConnection: close\r\n\r\n",
                    end + 1 - start
                )
                .into_bytes();
                head.extend_from_slice(&body[start..=end]);
                head
            }
            None => {
                let mut head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n"
                )
                .into_bytes();
                head.extend_from_slice(body);
                head
            }
        };
        let slow = slow_from.is_some() && span.map(|(start, _)| start) == slow_from;
        if slow || paced {
            for chunk in response.chunks(if slow { 64 } else { 4096 }) {
                if stream.write_all(chunk).is_err() {
                    return;
                }
                thread::sleep(Duration::from_millis(10));
            }
            return;
        }
        let _ = stream.write_all(&response);
    }

    fn fetch(url: &str, dest: &Path, expected_bytes: u64, split: Split) -> Result<bool> {
        let cancelled = AtomicBool::new(false);
        download_url(
            DownloadRequest {
                repo: "owner/repo",
                revision: "main",
                file: "model.gguf",
                url,
                dest,
                expected_bytes,
                cancelled: &cancelled,
                retry: RetryPolicy { attempts: 2, initial_delay: Duration::ZERO },
                split,
            },
            |_, _| {},
        )
    }

    const BODY: &[u8] = b"hello world!";

    #[test]
    fn a_large_file_is_fetched_as_parallel_ranges_and_assembled() {
        let server = RangeServer::start(BODY, true);
        let root = scratch_dir("parallel");
        let dest = root.join("model.gguf.part");

        assert!(
            fetch(
                &server.url,
                &dest,
                12,
                Split {
                    streams: 3,
                    min_bytes: 1,
                    steal_bytes: u64::MAX,
                    slow_window: Duration::MAX
                }
            )
            .unwrap()
        );

        assert_eq!(std::fs::read(&dest).unwrap(), BODY);
        assert_eq!(server.ranges(), ["0-3", "4-7", "8-11"]);
        assert!(partial_pieces(&dest).is_empty(), "pieces left behind");
        drop(server);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_finished_stream_takes_over_half_of_a_slow_range() {
        // 16 KiB in two ranges; the first is served at ~6 KB/s, so on its own
        // it would take over a second.
        let body: &'static [u8] =
            Box::leak((0..16 * 1024).map(|index| (index % 251) as u8).collect::<Vec<_>>().into());
        let server = RangeServer::start_with(body, true, Some(0), false);
        let root = scratch_dir("steal");
        let dest = root.join("model.gguf.part");
        let started = Instant::now();

        let split =
            Split { streams: 2, min_bytes: 1, steal_bytes: 256, slow_window: Duration::MAX };
        assert!(fetch(&server.url, &dest, body.len() as u64, split).unwrap());

        assert_eq!(std::fs::read(&dest).unwrap(), body);
        assert!(partial_pieces(&dest).is_empty(), "pieces left behind");
        let ranges = server.ranges();
        assert!(ranges.len() > 2, "nothing was taken over: {ranges:?}");
        assert!(started.elapsed() < Duration::from_millis(1000), "took {:?}", started.elapsed());
        drop(server);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_connection_far_slower_than_another_is_replaced() {
        // Two 128 KiB ranges. The first connection crawls at ~6 KB/s, which
        // alone would take 20 s; the second runs at ~400 KB/s. Taking over
        // ranges is off, so only replacing the slow connection can save time.
        let body: &'static [u8] =
            Box::leak((0..256 * 1024).map(|index| (index % 251) as u8).collect::<Vec<_>>().into());
        let server = RangeServer::start_with(body, true, Some(0), true);
        let root = scratch_dir("slow");
        let dest = root.join("model.gguf.part");
        let started = Instant::now();

        let split = Split {
            streams: 2,
            min_bytes: 1,
            steal_bytes: u64::MAX,
            slow_window: Duration::from_millis(200),
        };
        assert!(fetch(&server.url, &dest, body.len() as u64, split).unwrap());

        assert_eq!(std::fs::read(&dest).unwrap(), body);
        let ranges = server.ranges();
        // The slow range was asked for again from where it had got to.
        assert!(
            ranges.iter().any(|range| range != "0-131071" && range != "131072-262143"),
            "the slow connection was kept: {ranges:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(5), "took {:?}", started.elapsed());
        drop(server);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn streams_are_judged_against_the_best_speed_of_the_transfer() {
        let work = Mutex::new(Work { pending: VecDeque::new(), started: Vec::new(), peak: 0 });
        let slot = Arc::new(Slot::new(PathBuf::from("/nonexistent/f.part"), 0, 1000, true));
        work.lock().unwrap().started.push(Arc::clone(&slot));

        // Early on a stream ran at 4 MB/s; it is now the only one, at 100 KB/s.
        assert_eq!(fastest_rate(&work, 4_000_000), 4_000_000);
        slot.rate.store(100_000, Ordering::Relaxed);
        // The best it is held to is still what the transfer reached, so a
        // stream that degrades along with every other one is still replaced.
        let fastest = fastest_rate(&work, 100_000);
        assert_eq!(fastest, 4_000_000);
        assert!(100_000 * SLOW_FACTOR < fastest);
    }

    #[test]
    fn a_range_split_mid_flight_stops_at_its_new_end() {
        let root = scratch_dir("split");
        let dest = root.join("f.part");
        let work = Mutex::new(Work {
            pending: VecDeque::new(),
            started: vec![Arc::new(Slot::new(dest.clone(), 0, 1000, true))],
            peak: 0,
        });
        let split =
            Split { streams: 2, min_bytes: 1, steal_bytes: 100, slow_window: Duration::MAX };

        let taken = next_slot(&work, &dest, split).expect("half of the range");
        assert_eq!((taken.start, taken.end.load(Ordering::Relaxed)), (500, 1000));
        assert_eq!(taken.path, piece_path(&dest, 500));
        let victim = Arc::clone(&work.lock().unwrap().started[0]);
        assert_eq!(victim.end.load(Ordering::Relaxed), 500);

        // The victim has 200 left after writing 300; the new range has 500.
        victim.next.store(300, Ordering::Relaxed);
        let again = next_slot(&work, &dest, split).expect("half of the new range");
        assert_eq!((again.start, again.end.load(Ordering::Relaxed)), (750, 1000));

        // Halves under steal_bytes are left where they are.
        taken.next.store(700, Ordering::Relaxed);
        victim.next.store(450, Ordering::Relaxed);
        again.next.store(900, Ordering::Relaxed);
        assert!(next_slot(&work, &dest, split).is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_server_without_range_support_falls_back_to_one_stream() {
        let server = RangeServer::start(BODY, false);
        let root = scratch_dir("no-ranges");
        let dest = root.join("model.gguf.part");

        assert!(
            fetch(
                &server.url,
                &dest,
                12,
                Split {
                    streams: 3,
                    min_bytes: 1,
                    steal_bytes: u64::MAX,
                    slow_window: Duration::MAX
                }
            )
            .unwrap()
        );

        assert_eq!(std::fs::read(&dest).unwrap(), BODY);
        // The last request is the lone stream, asking for no range at all.
        assert!(server.ranges().contains(&"-".to_string()), "{:?}", server.ranges());
        assert!(partial_pieces(&dest).is_empty(), "pieces left behind");
        drop(server);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_resumed_split_download_keeps_its_ranges_and_bytes() {
        let server = RangeServer::start(BODY, true);
        let root = scratch_dir("resume-split");
        let dest = root.join("model.gguf.part");
        // An earlier run got "hel" of the first range and "wo" of a range that
        // started at offset 6.
        std::fs::write(&dest, b"hel").unwrap();
        std::fs::write(piece_path(&dest, 6), b"wo").unwrap();
        assert_eq!(partial_bytes(&dest, 12), 5);

        assert!(
            fetch(
                &server.url,
                &dest,
                12,
                Split {
                    streams: 4,
                    min_bytes: 1,
                    steal_bytes: u64::MAX,
                    slow_window: Duration::MAX
                }
            )
            .unwrap()
        );

        assert_eq!(std::fs::read(&dest).unwrap(), BODY);
        // Only the missing bytes are asked for; the split is not redone.
        assert_eq!(server.ranges(), ["3-5", "8-11"]);
        assert!(partial_pieces(&dest).is_empty());
        drop(server);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn small_files_and_single_splits_use_one_unbounded_stream() {
        let root = scratch_dir("plan");
        let dest = root.join("f.part");
        let plan = plan_ranges(&dest, 10 * 1024 * 1024, Split::DOWNLOAD);
        assert_eq!(
            plan,
            [ByteRange { path: dest.clone(), start: 0, end: 10 * 1024 * 1024, bounded: false }]
        );

        // 100 MiB at a 32 MiB minimum splits three ways, the last range
        // taking the remainder.
        let size = 100 * 1024 * 1024;
        let plan = plan_ranges(&dest, size, Split::DOWNLOAD);
        let spans: Vec<(u64, u64)> = plan.iter().map(|range| (range.start, range.end)).collect();
        let step = size / 3;
        assert_eq!(spans, [(0, step), (step, 2 * step), (2 * step, size)]);
        assert_eq!(plan[0].path, dest);
        assert_eq!(plan[1].path, piece_path(&dest, step));
        assert!(plan.iter().all(|range| range.bounded));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn merging_skips_pieces_already_appended_and_trims_overlaps() {
        let root = scratch_dir("merge");
        let dest = root.join("f.part");
        // A crash after appending "lo " but before deleting its piece, then
        // a piece that overlaps the end of `dest`, then one past a gap.
        std::fs::write(&dest, b"hello ").unwrap();
        std::fs::write(piece_path(&dest, 3), b"lo ").unwrap();
        std::fs::write(piece_path(&dest, 5), b" wo").unwrap();
        std::fs::write(piece_path(&dest, 10), b"d!").unwrap();
        assert_eq!(partial_bytes(&dest, 12), 10);

        merge_pieces(&dest).unwrap();

        assert_eq!(std::fs::read(&dest).unwrap(), b"hello wo");
        assert_eq!(partial_pieces(&dest), [piece_path(&dest, 10)]);
        assert_eq!(partial_bytes(&dest, 12), 10);
        remove_partial_pieces(&dest);
        assert!(partial_pieces(&dest).is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn merging_completes_a_transfer_interrupted_after_every_range_landed() {
        let root = scratch_dir("merge-complete");
        let dest = root.join("f.part");
        // Every range written, none appended yet: progress reads full, `dest`
        // does not, and merging alone has to make it whole.
        std::fs::write(&dest, b"hello ").unwrap();
        std::fs::write(piece_path(&dest, 6), b"wor").unwrap();
        std::fs::write(piece_path(&dest, 9), b"ld!").unwrap();
        assert_eq!(partial_bytes(&dest, 12), 12);
        assert_eq!(file_len(&dest), 6);

        merge_pieces(&dest).unwrap();

        assert_eq!(std::fs::read(&dest).unwrap(), b"hello world!");
        assert!(partial_pieces(&dest).is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn only_transient_http_statuses_are_retried() {
        for status in [408, 429, 500, 502, 503, 504, 599] {
            assert!(retryable_http_status(status), "HTTP {status}");
        }
        for status in [400, 401, 403, 404, 416] {
            assert!(!retryable_http_status(status), "HTTP {status}");
        }
    }

    /// Live check against the real Hub: the tree endpoint must report a size for
    /// plain files (`config.json`) as well as LFS ones (`model.q4nx`), since the
    /// FastFlowLM downloader needs both. Ignored by default.
    #[test]
    #[ignore = "hits the network; run with --ignored"]
    fn tree_reports_sizes_for_plain_and_lfs_files() {
        let files = tree("FastFlowLM/Qwen3-0.6B-NPU2", "v0.9.22-faster-q4-1").unwrap();
        let by_name = |name: &str| files.iter().find(|f| f.path == name).cloned();

        let config = by_name("config.json").expect("config.json");
        assert!(config.size > 0, "plain file reported no size");

        let weights = by_name("model.q4nx").expect("model.q4nx");
        assert!(weights.size > 100_000_000, "LFS weights reported {} bytes", weights.size);
    }
}
