//! Installing a Loom package (ADR-024).
//!
//! `loom-fetch` installs packages: it resolves origins, verifies every file
//! against the publisher's lock, unpacks compressed programs and writes the
//! card for the chosen preset. That is Loom's format and stays Loom's job. But
//! it fetches weights through `huggingface_hub`, one HTTP/1.1 stream at a time
//! — measured at 0.25–1.3 MB/s on a link where llmctl's own transfers reach
//! 9 MB/s (ADR-023), which turns a 20 GB model into an overnight job with no
//! progress llmctl can show. So the weights come first, through llmctl's Hub
//! downloader into the standard Hugging Face cache, and `loom-fetch` is then
//! pointed at those snapshots with `--origin=<name>=<dir>`: it verifies them
//! and links them into the package instead of downloading them again.
//!
//! The package is installed into `package.part` and renamed into place only
//! when `loom-fetch` succeeds, so a half-installed package is never scanned as
//! one; a cancelled or failed transfer resumes from the weights already in the
//! cache.

use std::path::{Path, PathBuf};
use std::process::{Command as ProcCommand, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde_json::Value;
use tracing::warn;

use super::catalog::{self, LockedFile};
use crate::discovery::hf;
use crate::discovery::online::{self, DownloadResult};
use crate::domain::{LoomSource, Model, RemoteBlob, RemoteModel};

/// The `loom-fetch` found at discovery. A transfer worker is a plain function
/// with no access to configuration, so discovery records it here.
static FETCH_BINARY: OnceLock<Option<PathBuf>> = OnceLock::new();

pub fn set_fetch_binary(binary: Option<PathBuf>) {
    let _ = FETCH_BINARY.set(binary);
}

pub fn fetch_binary() -> Option<&'static Path> {
    FETCH_BINARY.get().and_then(Option::as_deref)
}

/// Where a package is installed while `loom-fetch` runs.
pub fn scratch_dir(catalog_dir: &Path) -> PathBuf {
    catalog_dir.join(format!("{}.part", super::PACKAGE_DIR))
}

/// What one download will fetch: the card and lock at the source's revision,
/// and the files of the preset it installs.
struct Plan {
    card: Value,
    preset: String,
    files: Vec<LockedFile>,
}

impl Plan {
    fn read(source: &LoomSource, preset: Option<&str>) -> Result<Self> {
        let card_url = hf::resolve_url(&source.repo, &source.revision, "model.json");
        let lock_url = hf::resolve_url(&source.repo, &source.revision, "model.json.lock");
        let card = hf::get_json(&card_url)?;
        // A package without a lock still installs; loom-fetch fetches its
        // weights itself, slowly.
        let lock = hf::get_json(&lock_url).ok();
        Self::new(card, lock.as_ref(), preset)
    }

    /// The plan for `preset`, or with none the card's default.
    fn new(card: Value, lock: Option<&Value>, preset: Option<&str>) -> Result<Self> {
        let preset = match preset {
            Some(preset) => {
                if card.get("presets").and_then(|presets| presets.get(preset)).is_none() {
                    bail!("the model card has no preset {preset}");
                }
                preset.to_string()
            }
            None => catalog::default_preset(&card).context("the model card names no preset")?,
        };
        let files =
            lock.map(|lock| catalog::preset_files(&card, lock, &preset)).unwrap_or_default();
        Ok(Self { card, preset, files })
    }

    fn total(&self) -> u64 {
        self.files.iter().map(|file| file.size).sum()
    }

    /// The preset's files grouped by the Hub origin they come from, as the
    /// blob lists llmctl's downloader takes. Files without a hash cannot be
    /// placed in the cache and are left to `loom-fetch`.
    fn hub_downloads(&self) -> Vec<(String, RemoteModel)> {
        let origins = catalog::hub_origins(&self.card);
        let mut downloads: Vec<(String, RemoteModel)> = Vec::new();
        for file in &self.files {
            let Some((name, path)) = file.origin_file() else { continue };
            let (Some(origin), Some(sha)) = (origins.get(name), file.sha256.as_ref()) else {
                continue;
            };
            let blob = RemoteBlob { oid: sha.clone(), size_bytes: file.size, file: path.into() };
            match downloads.iter_mut().find(|(n, _)| n == name) {
                Some((_, remote)) => remote.blobs.push(blob),
                None => downloads.push((
                    name.to_string(),
                    RemoteModel {
                        repo: origin.repository.clone(),
                        revision: Some(origin.revision.clone()),
                        file: Some(path.to_string()),
                        blobs: vec![blob],
                        mtp_file: None,
                        dflash_file: None,
                        projector_file: None,
                        downloads: 0,
                        likes: 0,
                        gated: false,
                    },
                )),
            }
        }
        downloads
    }
}

/// The Hugging Face cache files a download of the package with this `card` and
/// `lock` will write — each blob and its in-progress name — so a deletion
/// through llama.cpp's `huggingface` source cannot pull weights out from under
/// the transfer. Planned from the catalog's copy of the card and lock, which
/// are pinned to the same revision the worker reads.
pub fn cache_targets(card: &Value, lock: Option<&Value>, preset: Option<&str>) -> Vec<PathBuf> {
    online::hugging_face_cache()
        .map(|hub| cache_targets_in(&hub, card, lock, preset))
        .unwrap_or_default()
}

fn cache_targets_in(
    hub: &Path,
    card: &Value,
    lock: Option<&Value>,
    preset: Option<&str>,
) -> Vec<PathBuf> {
    let Ok(plan) = Plan::new(card.clone(), lock, preset) else { return Vec::new() };
    plan.hub_downloads()
        .into_iter()
        .flat_map(|(_, remote)| {
            remote
                .blobs
                .into_iter()
                .filter_map(|blob| online::cache_blob_paths_in(hub, &remote.repo, &blob.oid))
                .flat_map(|(incomplete, complete)| [incomplete, complete])
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Download and install `model`'s package. The transfer worker behind `d`.
pub fn download(
    model: &Model,
    preset: Option<&str>,
    cancelled: &AtomicBool,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<DownloadResult> {
    let loom = model.loom().context("not a Loom package")?;
    let source = loom.source.as_ref().context("this package does not say where it came from")?;
    let fetch = fetch_binary().context("loom-fetch was not found beside loom-serve or on PATH")?;
    let plan = Plan::read(source, preset)?;
    let total = plan.total().max(1);

    // The weights, into the Hugging Face cache.
    let mut origins = Vec::new();
    let mut before = 0;
    for (name, mut remote) in plan.hub_downloads() {
        follow_rewritten_history(&mut remote)?;
        let size: u64 = remote.blobs.iter().map(|blob| blob.size_bytes).sum();
        let result = online::download_model(&remote, cancelled, |done, _| {
            progress((before + done).min(total), total)
        })?;
        let DownloadResult::Downloaded(primary) = result else {
            return Ok(DownloadResult::Cancelled);
        };
        let snapshot = snapshot_of(&primary, remote.file.as_deref().unwrap_or_default())
            .with_context(|| format!("locating the {name} snapshot of {}", remote.repo))?;
        origins.push((name, snapshot));
        before += size;
    }

    // The package, by loom-fetch, against those snapshots.
    let scratch = scratch_dir(&model.catalog_dir);
    if scratch.exists() {
        std::fs::remove_dir_all(&scratch)
            .with_context(|| format!("clearing {}", scratch.display()))?;
    }
    std::fs::create_dir_all(&model.catalog_dir)
        .with_context(|| format!("creating {}", model.catalog_dir.display()))?;
    let argv = fetch_argv(fetch, source, &plan.preset, &scratch, &origins);
    if !run_fetch(&argv, &scratch, cancelled)? {
        let _ = std::fs::remove_dir_all(&scratch);
        return Ok(DownloadResult::Cancelled);
    }

    let package = model.catalog_dir.join(super::PACKAGE_DIR);
    if package.exists() {
        std::fs::remove_dir_all(&package)
            .with_context(|| format!("replacing {}", package.display()))?;
    }
    std::fs::rename(&scratch, &package)
        .with_context(|| format!("installing {}", package.display()))?;
    progress(total, total);
    Ok(DownloadResult::Downloaded(package))
}

/// Move `remote` to its repository's current head when the commit the card
/// pins is gone. GGUF publishers squash their history (unsloth did, 2026-12),
/// which turns every pinned URL into a 404 while the very same files sit at
/// the new head. The move is made only when each blob there has the lock's
/// sha256, so the package still gets exactly the bytes it was ported against;
/// anything else is an error naming the file that changed.
fn follow_rewritten_history(remote: &mut RemoteModel) -> Result<()> {
    let Some(pinned) = remote.revision.clone() else { return Ok(()) };
    let api = |revision: &str, query: &str| {
        format!("https://huggingface.co/api/models/{}/revision/{revision}{query}", remote.repo)
    };
    match hf::request(&api(&pinned, "")).call() {
        Err(ureq::Error::Status(400 | 404, _)) => {}
        // Present, or unreachable: the download reports the latter itself.
        _ => return Ok(()),
    }
    let head = hf::get_json(&api("main", "?blobs=true"))?;
    let revision = rebase_on_head(remote, &head)?;
    warn!(
        repository = %remote.repo,
        pinned = %pinned,
        head = %revision,
        "the pinned revision is gone; its files are unchanged at the head"
    );
    remote.revision = Some(revision);
    Ok(())
}

/// The head commit `remote`'s blobs can be fetched from, given the Hub's
/// `revision/main?blobs=true` answer: only if every one of them is there with
/// the same sha256.
///
/// Only LFS files carry a sha256 in that answer; a plain git blob gives a git
/// SHA-1, which no lock records. The blobs llmctl downloads are the weights,
/// which the Hub stores in LFS, so one outside it counts as missing.
fn rebase_on_head(remote: &RemoteModel, head: &Value) -> Result<String> {
    let short = |rev: &str| rev.chars().take(10).collect::<String>();
    let pinned = remote.revision.as_deref().unwrap_or_default();
    let sha = head.get("sha").and_then(Value::as_str).context("the Hub named no head commit")?;
    let siblings = head.get("siblings").and_then(Value::as_array).cloned().unwrap_or_default();
    for blob in &remote.blobs {
        let at_head = siblings
            .iter()
            .find(|s| s.get("rfilename").and_then(Value::as_str) == Some(blob.file.as_str()))
            .and_then(|s| s.pointer("/lfs/sha256"))
            .and_then(Value::as_str);
        let wanted = blob.oid.strip_prefix("sha256:").unwrap_or(&blob.oid);
        if at_head != Some(wanted) {
            bail!(
                "{}@{} no longer exists on the Hub, and {} {} at its head; \
                 this package needs a new port",
                remote.repo,
                short(pinned),
                blob.file,
                if at_head.is_some() { "has changed" } else { "is missing" },
            );
        }
    }
    Ok(sha.to_string())
}

/// The snapshot directory a downloaded file sits in: its path with the file's
/// own repository-relative path taken off.
fn snapshot_of(primary: &Path, file: &str) -> Option<PathBuf> {
    let mut dir = primary.to_path_buf();
    for _ in Path::new(file).components() {
        dir = dir.parent()?.to_path_buf();
    }
    Some(dir)
}

fn fetch_argv(
    fetch: &Path,
    source: &LoomSource,
    preset: &str,
    output: &Path,
    origins: &[(String, PathBuf)],
) -> Vec<String> {
    let mut argv = vec![
        fetch.display().to_string(),
        format!("huggingface:{}@{}", source.repo, source.revision),
    ];
    argv.push(format!("--preset={preset}"));
    argv.push(format!("--output={}", output.display()));
    for (name, dir) in origins {
        argv.push(format!("--origin={name}={}", dir.display()));
    }
    argv.extend(["--materialize=share", "--no-input", "--json", "--quiet"].map(String::from));
    argv
}

/// Run `loom-fetch`, stopping it if the transfer is cancelled. Returns whether
/// it finished; an error carries `loom-fetch`'s own message.
fn run_fetch(argv: &[String], output: &Path, cancelled: &AtomicBool) -> Result<bool> {
    let mut child = ProcCommand::new(&argv[0])
        .args(&argv[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("running {}", argv[0]))?;
    // Drain both pipes on their own threads so a chatty loom-fetch never
    // blocks on a full pipe while this loop waits for it.
    let stdout = child.stdout.take().map(drain);
    let stderr = child.stderr.take().map(drain);
    let status = loop {
        if cancelled.load(Ordering::Relaxed) {
            stop(&mut child, output);
            return Ok(false);
        }
        if let Some(status) = child.try_wait()? {
            break status;
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    let stdout = stdout.and_then(|t| t.join().ok()).unwrap_or_default();
    let stderr = stderr.and_then(|t| t.join().ok()).unwrap_or_default();
    if status.success() {
        return Ok(true);
    }
    bail!("loom-fetch failed: {}", failure_message(&stdout, &stderr))
}

fn drain(mut pipe: impl std::io::Read + Send + 'static) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut text = String::new();
        let _ = pipe.read_to_string(&mut text);
        text
    })
}

/// `loom-fetch --json` reports a failure as `{"kind": "error", "message": …}`
/// on stdout; otherwise the last line it wrote is the best explanation.
fn failure_message(stdout: &str, stderr: &str) -> String {
    let reported = stdout.lines().rev().find_map(|line| {
        let value: Value = serde_json::from_str(line.trim()).ok()?;
        (value.get("kind")?.as_str()? == "error")
            .then(|| value.get("message")?.as_str().map(str::to_string))?
    });
    reported
        .or_else(|| stderr.lines().rev().find(|l| !l.trim().is_empty()).map(str::to_string))
        .unwrap_or_else(|| "no explanation given".into())
}

/// Stop a running `loom-fetch`. It may be a wrapper (a distrobox export) that
/// left the real process elsewhere, so anything still writing to `output` is
/// stopped too. `output` is the package's scratch directory: a second llmctl
/// installing the same package at the same moment shares it, and its
/// `loom-fetch` stops as well — as it must, since both write the same files.
fn stop(child: &mut std::process::Child, output: &Path) {
    let _ = child.kill();
    let _ = child.wait();
    let needle = format!("--output={}", output.display());
    let Ok(entries) = std::fs::read_dir("/proc") else { return };
    for entry in entries.filter_map(Result::ok) {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<i32>() else { continue };
        if crate::session::proc::cmdline(pid).iter().any(|arg| arg == &needle) {
            // SAFETY: plain signal delivery to a pid read from /proc.
            unsafe { libc::kill(pid, libc::SIGTERM) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_snapshot_is_the_files_path_taken_off() {
        let primary = Path::new("/hub/models--o--r/snapshots/abc/sub/model.gguf");
        assert_eq!(
            snapshot_of(primary, "sub/model.gguf").unwrap(),
            Path::new("/hub/models--o--r/snapshots/abc")
        );
        assert_eq!(
            snapshot_of(Path::new("/s/abc/model.gguf"), "model.gguf").unwrap(),
            Path::new("/s/abc")
        );
    }

    #[test]
    fn the_fetch_names_the_repository_preset_output_and_origins() {
        let hub = LoomSource { repo: "loom-fun/x-loom".into(), revision: "abc".into() };
        let argv = fetch_argv(
            Path::new("/bin/loom-fetch"),
            &hub,
            "chat",
            Path::new("/m/loom/loom-fun/x-loom/package.part"),
            &[("checkpoint".into(), PathBuf::from("/hub/snap"))],
        );
        assert_eq!(
            argv,
            [
                "/bin/loom-fetch",
                "huggingface:loom-fun/x-loom@abc",
                "--preset=chat",
                "--output=/m/loom/loom-fun/x-loom/package.part",
                "--origin=checkpoint=/hub/snap",
                "--materialize=share",
                "--no-input",
                "--json",
                "--quiet",
            ]
        );
    }

    #[test]
    fn hub_files_are_grouped_by_origin_and_need_a_hash() {
        let plan = Plan {
            card: serde_json::json!({"origins": {
                "checkpoint": {"kind": "hf", "repository": "o/ckpt", "revision": "r1"},
                "model": {"kind": "hf", "repository": "o/model", "revision": "r2"}
            }}),
            preset: "chat".into(),
            files: vec![
                LockedFile {
                    origin: "@checkpoint/a.gguf".into(),
                    size: 10,
                    sha256: Some("aa".into()),
                },
                LockedFile {
                    origin: "@checkpoint/b.gguf".into(),
                    size: 5,
                    sha256: Some("bb".into()),
                },
                LockedFile { origin: "@model/c.gguf".into(), size: 7, sha256: Some("cc".into()) },
                LockedFile { origin: "@model/nohash.gguf".into(), size: 1, sha256: None },
                LockedFile { origin: "tokenizer.json".into(), size: 3, sha256: Some("dd".into()) },
            ],
        };
        assert_eq!(plan.total(), 26);
        let downloads = plan.hub_downloads();
        assert_eq!(downloads.len(), 2);
        assert_eq!(downloads[0].0, "checkpoint");
        assert_eq!(downloads[0].1.repo, "o/ckpt");
        assert_eq!(downloads[0].1.revision.as_deref(), Some("r1"));
        assert_eq!(downloads[0].1.blobs.len(), 2);
        assert_eq!(downloads[1].1.blobs.len(), 1, "a file without a hash is left to loom-fetch");
    }

    #[test]
    fn a_transfer_protects_the_cache_blobs_it_will_write() {
        let card = serde_json::json!({
            "presets": {"chat": {"variant": "v"}, "big": {"variant": "w"}},
            "variants": {"v": {"weights": "@checkpoint/a.gguf"}, "w": {"weights": "@checkpoint/unused.gguf"}},
            "origins": {"checkpoint": {"kind": "hf", "repository": "o/ckpt", "revision": "r1"}}
        });
        let lock = serde_json::json!({"files": [
            {"origin": "@checkpoint/a.gguf", "size": 10, "sha256": "aa"},
            {"origin": "@checkpoint/unused.gguf", "size": 10, "sha256": "bb"}
        ]});
        let targets = cache_targets_in(Path::new("/hub"), &card, Some(&lock), None);
        assert_eq!(
            targets,
            [
                PathBuf::from("/hub/models--o--ckpt/blobs/aa.downloadInProgress"),
                PathBuf::from("/hub/models--o--ckpt/blobs/aa"),
            ]
        );
        assert!(cache_targets_in(Path::new("/hub"), &card, None, None).is_empty());
        assert_eq!(
            cache_targets_in(Path::new("/hub"), &card, Some(&lock), Some("big")),
            [
                PathBuf::from("/hub/models--o--ckpt/blobs/bb.downloadInProgress"),
                PathBuf::from("/hub/models--o--ckpt/blobs/bb"),
            ],
            "a chosen preset protects its own files"
        );
        assert!(
            cache_targets_in(Path::new("/hub"), &card, Some(&lock), Some("gone")).is_empty(),
            "a preset the card lacks plans nothing"
        );
    }

    #[test]
    fn a_squashed_history_is_followed_only_to_identical_files() {
        let remote = RemoteModel {
            repo: "o/q".into(),
            revision: Some("gone".into()),
            file: Some("Q/a-00001-of-00002.gguf".into()),
            blobs: vec![
                RemoteBlob {
                    oid: "aa".into(),
                    size_bytes: 1,
                    file: "Q/a-00001-of-00002.gguf".into(),
                },
                RemoteBlob { oid: "bb".into(), size_bytes: 1, file: "mmproj.gguf".into() },
            ],
            mtp_file: None,
            dflash_file: None,
            projector_file: None,
            downloads: 0,
            likes: 0,
            gated: false,
        };
        let head = |mmproj: &str| {
            serde_json::json!({"sha": "new", "siblings": [
                {"rfilename": "README.md"},
                {"rfilename": "Q/a-00001-of-00002.gguf", "lfs": {"sha256": "aa", "size": 1}},
                {"rfilename": "mmproj.gguf", "lfs": {"sha256": mmproj, "size": 1}}
            ]})
        };
        assert_eq!(rebase_on_head(&remote, &head("bb")).unwrap(), "new");
        let changed = rebase_on_head(&remote, &head("cc")).unwrap_err().to_string();
        assert!(
            changed.contains("o/q@gone") && changed.contains("mmproj.gguf has changed"),
            "{changed}"
        );
        let mut missing = head("bb");
        missing["siblings"].as_array_mut().unwrap().pop();
        let missing = rebase_on_head(&remote, &missing).unwrap_err().to_string();
        assert!(missing.contains("mmproj.gguf is missing"), "{missing}");
    }

    #[test]
    fn loom_fetchs_own_error_message_is_reported() {
        let stdout =
            "{\"kind\": \"error\", \"message\": \"preset: select explicitly (3 choices)\"}\n";
        assert_eq!(failure_message(stdout, "noise"), "preset: select explicitly (3 choices)");
        assert_eq!(failure_message("", "a\nlast words\n\n"), "last words");
    }
}
