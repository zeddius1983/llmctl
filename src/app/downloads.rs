//! Transfer lifecycle and worker events, independent of navigation/rendering.
use crate::discovery;
use crate::runtime::{ModelTransfer, RuntimeId};
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{
    Arc,
    mpsc::{self, Receiver, Sender},
};
use std::time::{Duration, Instant};

#[derive(Debug)]
pub enum ModelDownloadStatus {
    Downloading,
    Cancelling,
    Downloaded(PathBuf),
    Cancelled,
    Interrupted,
    Failed(String),
}

/// Where a tracked download's bytes come from, and how to fetch them.
#[derive(Clone)]
pub(super) enum DownloadSource {
    /// Hugging Face blobs that llmctl fetches into the Hub cache itself.
    Hub(Box<crate::domain::RemoteModel>),
    /// A transfer whose layout and implementation belong to its backend.
    Backend(ModelTransfer),
}

pub struct ModelDownload {
    pub(super) id: u64,
    pub model_id: String,
    pub model: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub status: ModelDownloadStatus,
    pub(super) source: DownloadSource,
    pub(super) cancelled: Arc<AtomicBool>,
    /// Transfer speed while it is downloading, for the Monitor's chart.
    pub rate: TransferRate,
}

impl ModelDownload {
    /// A Hub download in `status`, for rendering tests outside this module.
    #[cfg(test)]
    pub fn fixture(
        model: &str,
        downloaded_bytes: u64,
        total_bytes: u64,
        status: ModelDownloadStatus,
    ) -> Self {
        let remote = serde_json::from_value(serde_json::json!({"repo": "org/repo"})).unwrap();
        Self {
            id: 1,
            model_id: model.into(),
            model: model.into(),
            downloaded_bytes,
            total_bytes,
            status,
            source: DownloadSource::Hub(Box::new(remote)),
            cancelled: Arc::new(AtomicBool::new(false)),
            rate: TransferRate::default(),
        }
    }

    pub fn percent(&self) -> u8 {
        transfer_percent(self.downloaded_bytes, self.total_bytes)
    }

    /// The paths this transfer is writing, so a deletion can tell whether it
    /// would remove files still being fetched — whatever the model is called
    /// in the catalog the user is deleting from.
    pub(super) fn targets(&self) -> Vec<PathBuf> {
        match &self.source {
            DownloadSource::Hub(remote) => remote
                .blobs
                .iter()
                .filter_map(|blob| discovery::online::cache_blob_paths(&remote.repo, &blob.oid))
                .flat_map(|(incomplete, complete)| {
                    let pieces = discovery::hf::partial_pieces(&incomplete);
                    pieces.into_iter().chain([incomplete, complete])
                })
                .collect(),
            DownloadSource::Backend(transfer) => transfer.targets.clone(),
        }
    }
}

/// How long one speed sample spans. Progress reports arrive whenever the
/// worker has read a chunk, so the speed is measured over fixed windows rather
/// than between reports: a stalled transfer then reads as zero instead of
/// keeping its last figure.
const RATE_WINDOW: Duration = Duration::from_secs(1);
/// Samples kept: enough history to fill the widest Monitor pane.
const RATE_HISTORY: usize = 240;
/// Samples the current speed is averaged over, so one slow chunk does not
/// make the figure flicker.
const RATE_SMOOTHING: usize = 3;
/// Samples the time-remaining estimate is averaged over: longer than the
/// displayed speed, so the estimate does not jump with every stall.
const ETA_SMOOTHING: usize = 10;

/// A download's speed history in bytes per second, one sample per
/// [`RATE_WINDOW`] of time spent downloading.
#[derive(Debug, Default)]
pub struct TransferRate {
    /// When the current window opened and the byte count at that moment;
    /// `None` while the transfer is not running.
    mark: Option<(Instant, u64)>,
    history: VecDeque<f64>,
    /// Bytes moved and time spent downloading, for the overall average.
    moved: u64,
    active: Duration,
}

impl TransferRate {
    /// Record `bytes` downloaded so far at `now`, closing the current window
    /// once it has lasted [`RATE_WINDOW`].
    pub(crate) fn sample(&mut self, bytes: u64, now: Instant) {
        let Some((opened, from)) = self.mark else {
            self.mark = Some((now, bytes));
            return;
        };
        let elapsed = now.saturating_duration_since(opened);
        if elapsed < RATE_WINDOW {
            return;
        }
        // A restarted file can report fewer bytes than before; that is no
        // negative speed, just nothing moved.
        let moved = bytes.saturating_sub(from);
        if self.history.len() == RATE_HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(moved as f64 / elapsed.as_secs_f64());
        self.moved += moved;
        self.active += elapsed;
        self.mark = Some((now, bytes));
    }

    /// Stop measuring: the transfer ended or was paused, and the time until it
    /// resumes is not time spent downloading.
    pub(super) fn pause(&mut self) {
        self.mark = None;
    }

    /// Oldest first.
    pub fn history(&self) -> impl ExactSizeIterator<Item = f64> + '_ {
        self.history.iter().copied()
    }

    /// The recent speed, or `None` before the first window has closed.
    pub fn current(&self) -> Option<f64> {
        self.recent(RATE_SMOOTHING)
    }

    /// Bytes per second over all the time spent downloading.
    pub fn average(&self) -> Option<f64> {
        let secs = self.active.as_secs_f64();
        (secs > 0.0).then(|| self.moved as f64 / secs)
    }

    /// Time left for `remaining` bytes at the recent pace; `None` while that
    /// pace is unknown or zero.
    pub fn eta(&self, remaining: u64) -> Option<Duration> {
        let rate = self.recent(ETA_SMOOTHING).filter(|rate| *rate > 0.0)?;
        Some(Duration::from_secs_f64(remaining as f64 / rate))
    }

    fn recent(&self, samples: usize) -> Option<f64> {
        let take = samples.min(self.history.len());
        (take > 0).then(|| self.history.iter().rev().take(take).sum::<f64>() / take as f64)
    }
}

pub(super) fn transfer_percent(downloaded_bytes: u64, total_bytes: u64) -> u8 {
    if total_bytes == 0 {
        return 0;
    }
    ((downloaded_bytes as u128 * 100 / total_bytes as u128).min(100)) as u8
}

pub(super) fn restore_model_downloads(models_dir: &std::path::Path) -> (Vec<ModelDownload>, u64) {
    let mut downloads = Vec::new();
    let mut next_id = 1_u64;
    for record in discovery::online::load_download_records(models_dir) {
        let total_bytes = record.remote.blobs.iter().map(|blob| blob.size_bytes).sum();
        let downloaded_bytes = discovery::online::cached_downloaded_bytes(&record.remote);
        if total_bytes > 0
            && downloaded_bytes >= total_bytes
            && discovery::online::finalize_cached_download(&record.remote).is_ok()
        {
            if let Err(error) =
                discovery::online::delete_download_record(models_dir, &record.model_id)
            {
                tracing::warn!(%error, model = %record.model_id, "failed to remove completed download record");
            }
            continue;
        }
        let status = if total_bytes == 0 {
            ModelDownloadStatus::Failed("persisted download has no blob size metadata".into())
        } else {
            ModelDownloadStatus::Interrupted
        };
        downloads.push(ModelDownload {
            id: next_id,
            model_id: record.model_id,
            model: record.model,
            downloaded_bytes,
            total_bytes,
            status,
            source: DownloadSource::Hub(Box::new(record.remote)),
            cancelled: Arc::new(AtomicBool::new(false)),
            rate: TransferRate::default(),
        });
        next_id = next_id.wrapping_add(1).max(1);
    }
    (downloads, next_id)
}

enum ModelDownloadEvent {
    Progress { id: u64, downloaded_bytes: u64, total_bytes: u64 },
    Finished { id: u64, result: std::result::Result<discovery::online::DownloadResult, String> },
}

pub(super) struct DownloadChanges {
    pub online: bool,
    pub runtimes: HashSet<RuntimeId>,
    pub records: Vec<String>,
}

pub struct DownloadManager {
    pub jobs: Vec<ModelDownload>,
    tx: Sender<ModelDownloadEvent>,
    rx: Receiver<ModelDownloadEvent>,
    next_id: u64,
}

impl DownloadManager {
    pub(super) fn load(root: &std::path::Path) -> Self {
        let (jobs, next_id) = restore_model_downloads(root);
        let (tx, rx) = mpsc::channel();
        Self { jobs, next_id, tx, rx }
    }

    pub(super) fn cancel(&mut self, index: usize) {
        if let Some(job) = self.jobs.get_mut(index)
            && matches!(job.status, ModelDownloadStatus::Downloading)
        {
            job.cancelled.store(true, Ordering::Relaxed);
            job.status = ModelDownloadStatus::Cancelling;
        }
    }

    pub(super) fn next_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    pub(super) fn spawn(&self, id: u64, source: DownloadSource, cancelled: Arc<AtomicBool>) {
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let (source_kind, source_name) = match &source {
                DownloadSource::Hub(remote) => (
                    "huggingface".to_string(),
                    format!(
                        "{}/{}",
                        remote.repo,
                        remote.file.as_deref().unwrap_or("unknown artifact")
                    ),
                ),
                DownloadSource::Backend(transfer) => {
                    (transfer.runtime.0.clone(), transfer.model.name.clone())
                }
            };
            tracing::info!(
                download_id = id,
                source = %source_kind,
                model = %source_name,
                "model download started"
            );
            let progress = |downloaded_bytes, total_bytes| {
                let _ = tx.send(ModelDownloadEvent::Progress { id, downloaded_bytes, total_bytes });
            };
            let result = match source {
                DownloadSource::Hub(remote) => {
                    discovery::online::download_model(&remote, &cancelled, progress)
                        .map_err(|error| error.to_string())
                }
                DownloadSource::Backend(transfer) => {
                    (transfer.run)(&transfer.model, transfer.variant.as_deref(), &cancelled, &mut {
                        progress
                    })
                    .map_err(|error| error.to_string())
                }
            };
            match &result {
                Ok(discovery::online::DownloadResult::Downloaded(path)) => tracing::info!(
                    download_id = id,
                    source = %source_kind,
                    model = %source_name,
                    path = %path.display(),
                    "model download completed"
                ),
                Ok(discovery::online::DownloadResult::Cancelled) => tracing::info!(
                    download_id = id,
                    source = %source_kind,
                    model = %source_name,
                    "model download cancelled"
                ),
                Err(error) if cancelled.load(Ordering::Relaxed) => tracing::info!(
                    download_id = id,
                    source = %source_kind,
                    model = %source_name,
                    %error,
                    "model download cancelled after transfer error"
                ),
                Err(error) => tracing::error!(
                    download_id = id,
                    source = %source_kind,
                    model = %source_name,
                    %error,
                    "model download failed"
                ),
            }
            let _ = tx.send(ModelDownloadEvent::Finished { id, result });
        });
    }

    pub(super) fn poll(&mut self) -> DownloadChanges {
        let mut refresh_models = false;
        let mut refresh_runtimes = HashSet::new();
        let mut completed_records = Vec::new();
        while let Ok(event) = self.rx.try_recv() {
            match event {
                ModelDownloadEvent::Progress { id, downloaded_bytes, total_bytes } => {
                    let Some(download) = self.jobs.iter_mut().find(|download| download.id == id)
                    else {
                        continue;
                    };
                    if !matches!(download.status, ModelDownloadStatus::Downloading) {
                        continue;
                    }
                    download.downloaded_bytes = downloaded_bytes.min(total_bytes);
                    download.total_bytes = total_bytes;
                }
                ModelDownloadEvent::Finished { id, result } => {
                    let Some(download) = self.jobs.iter_mut().find(|download| download.id == id)
                    else {
                        continue;
                    };
                    match result {
                        Ok(discovery::online::DownloadResult::Downloaded(path)) => {
                            download.downloaded_bytes = download.total_bytes;
                            download.status = ModelDownloadStatus::Downloaded(path);
                            match &download.source {
                                DownloadSource::Backend(transfer) => {
                                    refresh_runtimes.insert(transfer.runtime.clone());
                                }
                                DownloadSource::Hub(_) => {
                                    completed_records.push(download.model_id.clone());
                                    refresh_models = true;
                                }
                            }
                        }
                        Ok(discovery::online::DownloadResult::Cancelled) => {
                            download.status = ModelDownloadStatus::Cancelled;
                        }
                        Err(_) if download.cancelled.load(Ordering::Relaxed) => {
                            download.status = ModelDownloadStatus::Cancelled;
                        }
                        Err(error) => download.status = ModelDownloadStatus::Failed(error),
                    }
                }
            }
        }
        self.sample_rates(Instant::now());
        DownloadChanges {
            online: refresh_models,
            runtimes: refresh_runtimes,
            records: completed_records,
        }
    }
}

impl DownloadManager {
    /// Feed every job's byte count to its speed history; only a running
    /// transfer is measured.
    fn sample_rates(&mut self, now: Instant) {
        for job in &mut self.jobs {
            match job.status {
                ModelDownloadStatus::Downloading => job.rate.sample(job.downloaded_bytes, now),
                _ => job.rate.pause(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_attempts_and_late_progress_cannot_overwrite_a_cancelled_job() {
        let (tx, rx) = mpsc::channel();
        let remote =
            serde_json::from_value(serde_json::json!({"repo": "org/repo", "file": "model.gguf"}))
                .unwrap();
        let mut manager = DownloadManager {
            jobs: vec![ModelDownload {
                id: 2,
                model_id: "model".into(),
                model: "model".into(),
                downloaded_bytes: 0,
                total_bytes: 100,
                status: ModelDownloadStatus::Downloading,
                source: DownloadSource::Hub(Box::new(remote)),
                cancelled: Arc::new(AtomicBool::new(false)),
                rate: TransferRate::default(),
            }],
            tx,
            rx,
            next_id: 3,
        };
        manager
            .tx
            .send(ModelDownloadEvent::Progress { id: 1, downloaded_bytes: 99, total_bytes: 100 })
            .unwrap();
        manager.poll();
        assert_eq!(manager.jobs[0].downloaded_bytes, 0);
        manager
            .tx
            .send(ModelDownloadEvent::Progress { id: 2, downloaded_bytes: 50, total_bytes: 100 })
            .unwrap();
        manager.poll();
        manager.cancel(0);
        manager
            .tx
            .send(ModelDownloadEvent::Progress { id: 2, downloaded_bytes: 98, total_bytes: 100 })
            .unwrap();
        manager
            .tx
            .send(ModelDownloadEvent::Finished { id: 2, result: Err("cancelled read".into()) })
            .unwrap();
        let changes = manager.poll();
        assert_eq!(manager.jobs[0].downloaded_bytes, 50);
        assert!(matches!(manager.jobs[0].status, ModelDownloadStatus::Cancelled));
        assert!(changes.runtimes.is_empty() && changes.records.is_empty() && !changes.online);
    }

    #[test]
    fn speed_is_measured_over_whole_windows_and_reads_zero_when_stalled() {
        let start = Instant::now();
        let at = |secs: f64| start + Duration::from_secs_f64(secs);
        let mut rate = TransferRate::default();
        rate.sample(1_000, at(0.0));
        rate.sample(1_500, at(0.5));
        assert_eq!(rate.current(), None, "no window has closed yet");
        rate.sample(3_000, at(1.0));
        assert_eq!(rate.history().collect::<Vec<_>>(), [2_000.0]);
        // Nothing arrived for a second: a stall, not the last figure again.
        rate.sample(3_000, at(2.0));
        assert_eq!(rate.history().last(), Some(0.0));
        assert_eq!(rate.average(), Some(1_000.0));
        assert_eq!(rate.current(), Some(1_000.0));
    }

    #[test]
    fn a_pause_is_not_counted_as_time_spent_downloading() {
        let start = Instant::now();
        let at = |secs: u64| start + Duration::from_secs(secs);
        let mut rate = TransferRate::default();
        rate.sample(0, at(0));
        rate.sample(4_000, at(1));
        rate.pause();
        // Resumed a minute later; the first sample only opens a window.
        rate.sample(4_000, at(61));
        rate.sample(8_000, at(62));
        assert_eq!(rate.history().collect::<Vec<_>>(), [4_000.0, 4_000.0]);
        assert_eq!(rate.average(), Some(4_000.0));
        assert_eq!(rate.eta(8_000), Some(Duration::from_secs(2)));
    }

    #[test]
    fn the_history_is_bounded_and_eta_needs_a_moving_transfer() {
        let start = Instant::now();
        let mut rate = TransferRate::default();
        for second in 0..=(RATE_HISTORY as u64 + 10) {
            rate.sample(0, start + Duration::from_secs(second));
        }
        assert_eq!(rate.history().len(), RATE_HISTORY);
        assert_eq!(rate.eta(1_000), None, "a stalled transfer has no estimate");
    }
}
