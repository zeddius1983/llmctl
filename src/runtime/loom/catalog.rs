//! Loom's online catalogs, cached on disk (ADR-024).
//!
//! Two sources list packages that can be fetched:
//!
//! * **`loom-fun`** — community ports on the Hugging Face Hub, one repository
//!   per package. The organization listing gives each repository's commit;
//!   its card, lock and `info.json` are read at that commit, and kept until the
//!   commit changes.
//! * **`sdk`** — the catalog pinned to the installed SDK, as
//!   `loom-fetch --list --json` reports it: a GitHub snapshot whose cards sit
//!   beside its `catalog.json`.
//!
//! Reading both costs a few hundred small requests the first time, so it never
//! happens on the UI thread or at startup: the catalog is served from
//! `loom-catalog.json` in llmctl's cache directory, and refreshed from a
//! catalog worker when it is missing, older than [`TTL`], or the user asks.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::process::Command as ProcCommand;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::{debug, warn};

use crate::discovery::hf;
use crate::domain::LoomSource;

/// The cache file, in llmctl's cache directory.
pub const CACHE_FILE: &str = "loom-catalog.json";
/// How long a fetched catalog is served before a worker refreshes it.
const TTL_SECS: u64 = 6 * 3600;
/// The Hub organization publishing community ports.
pub const HUB_ORG: &str = "loom-fun";
/// The browser group for the SDK's own catalog.
pub const SDK_GROUP: &str = "sdk";
/// How many per-repository reads run at once.
const PARALLEL: usize = 8;

/// One package that can be fetched.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    /// The browser group: [`HUB_ORG`] or [`SDK_GROUP`].
    pub group: String,
    /// Where the package goes once installed: `models/loom/<owner>/<repo>`.
    pub owner: String,
    pub repo: String,
    pub source: LoomSource,
    pub card: Value,
    #[serde(default)]
    pub lock: Option<Value>,
    #[serde(default)]
    pub info: Option<Value>,
    #[serde(default)]
    pub description: Option<String>,
    /// Last change, seconds since the epoch, where the source says.
    #[serde(default)]
    pub modified: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Cache {
    pub fetched_unix: u64,
    /// The SDK snapshot the `sdk` entries were read from.
    #[serde(default)]
    pub sdk_revision: Option<String>,
    pub entries: Vec<Entry>,
}

impl Cache {
    pub fn is_stale(&self, now: u64) -> bool {
        now.saturating_sub(self.fetched_unix) >= TTL_SECS
    }
}

pub fn load(path: &Path) -> Option<Cache> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

pub fn save(path: &Path, cache: &Cache) {
    let written = serde_json::to_vec(cache).map_err(anyhow::Error::from).and_then(|bytes| {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let scratch = path.with_extension("json.tmp");
        std::fs::write(&scratch, bytes)?;
        std::fs::rename(&scratch, path)?;
        Ok(())
    });
    if let Err(err) = written {
        warn!(%err, path = %path.display(), "could not save the Loom catalog");
    }
}

pub fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Read both catalogs again, reusing what `previous` already holds for
/// anything that has not changed. A source that cannot be read keeps its
/// previous entries rather than vanishing from the browser.
pub fn refresh(previous: Option<&Cache>, fetch_binary: Option<&Path>) -> Cache {
    let kept = |group: &str| -> Vec<Entry> {
        previous
            .map(|cache| cache.entries.iter().filter(|e| e.group == group).cloned().collect())
            .unwrap_or_default()
    };
    let mut entries = match hub_entries(previous) {
        Ok(entries) => entries,
        Err(err) => {
            warn!(%err, "could not read the loom-fun catalog");
            kept(HUB_ORG)
        }
    };
    let mut sdk_revision = previous.and_then(|cache| cache.sdk_revision.clone());
    match fetch_binary.map(|binary| sdk_entries(binary, previous)) {
        Some(Ok((revision, sdk))) => {
            sdk_revision = revision;
            entries.extend(sdk);
        }
        Some(Err(err)) => {
            warn!(%err, "could not read the Loom SDK catalog");
            entries.extend(kept(SDK_GROUP));
        }
        None => entries.extend(kept(SDK_GROUP)),
    }
    Cache { fetched_unix: now_unix(), sdk_revision, entries }
}

/// One repository as the Hub's organization listing gives it.
#[derive(Debug, Deserialize)]
struct Listing {
    id: String,
    #[serde(default)]
    sha: Option<String>,
    #[serde(default, rename = "lastModified")]
    last_modified: Option<String>,
}

fn hub_entries(previous: Option<&Cache>) -> Result<Vec<Entry>> {
    // The plain listing omits the commit; `expand` asks for it.
    let url = format!(
        "https://huggingface.co/api/models?author={HUB_ORG}&limit=1000\
         &expand[]=sha&expand[]=lastModified"
    );
    let listings: Vec<Listing> = get(&url)?.into_json().context("parsing the loom-fun listing")?;
    let known: HashMap<(&str, &str), &Entry> = previous
        .map(|cache| {
            cache
                .entries
                .iter()
                .filter_map(|entry| match &entry.source {
                    LoomSource::Hub { repo, revision } => {
                        Some(((repo.as_str(), revision.as_str()), entry))
                    }
                    LoomSource::Sdk { .. } => None,
                })
                .collect()
        })
        .unwrap_or_default();

    let mut entries = Vec::new();
    let mut missing = Vec::new();
    for listing in listings {
        let Some(sha) = listing.sha else { continue };
        if let Some(entry) = known.get(&(listing.id.as_str(), sha.as_str())) {
            entries.push((*entry).clone());
        } else {
            missing.push((listing.id, sha, listing.last_modified));
        }
    }
    let fetched = parallel(missing, |(repo, sha, modified)| {
        let file = |name: &str| get_json(&hf::resolve_url(&repo, &sha, name));
        let card = match file("model.json") {
            Ok(card) => card,
            Err(err) => {
                debug!(%err, %repo, "skipping a loom-fun repository without a readable card");
                return None;
            }
        };
        let name = repo.rsplit('/').next().unwrap_or(&repo).to_string();
        Some(Entry {
            group: HUB_ORG.into(),
            owner: HUB_ORG.into(),
            repo: name,
            source: LoomSource::Hub { repo: repo.clone(), revision: sha.clone() },
            description: None,
            modified: modified.as_deref().and_then(parse_iso_date),
            lock: file("model.json.lock").ok(),
            info: file("info.json").ok(),
            card,
        })
    });
    entries.extend(fetched.into_iter().flatten());
    entries.sort_by_key(|entry| entry.repo.to_lowercase());
    Ok(entries)
}

/// `loom-fetch --list --json`: the SDK's pinned catalog.
#[derive(Debug, Deserialize)]
struct SdkCatalog {
    #[serde(default)]
    snapshot: Option<SdkSnapshot>,
    #[serde(default)]
    models: serde_json::Map<String, Value>,
}

#[derive(Debug, Deserialize)]
struct SdkSnapshot {
    location: String,
    #[serde(default)]
    revision: Option<String>,
}

fn sdk_entries(binary: &Path, previous: Option<&Cache>) -> Result<(Option<String>, Vec<Entry>)> {
    let output = ProcCommand::new(binary)
        .args(["--list", "--json", "--no-input", "--quiet"])
        .output()
        .context("running loom-fetch --list")?;
    anyhow::ensure!(output.status.success(), "loom-fetch --list exited with {}", output.status);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let json = stdout.find('{').map(|start| &stdout[start..]).context("no JSON from loom-fetch")?;
    let catalog: SdkCatalog = serde_json::from_str(json).context("parsing loom-fetch --list")?;
    let snapshot = catalog.snapshot.context("the SDK catalog names no snapshot")?;
    let base = snapshot.location.rsplit_once('/').map(|(base, _)| base).unwrap_or_default();

    // Cards change only with the snapshot.
    if let Some(cache) = previous
        && cache.sdk_revision.is_some()
        && cache.sdk_revision == snapshot.revision
    {
        let kept: Vec<Entry> =
            cache.entries.iter().filter(|e| e.group == SDK_GROUP).cloned().collect();
        if !kept.is_empty() {
            return Ok((snapshot.revision, kept));
        }
    }

    let models: Vec<(String, Value)> = catalog.models.into_iter().collect();
    let entries = parallel(models, |(id, listing)| {
        let card_path = listing.get("card")?.as_str()?;
        let card_url = format!("{base}/{card_path}");
        let card = get_json(&card_url).ok()?;
        let (owner, repo) = id.split_once('/').unwrap_or(("sdk", id.as_str()));
        Some(Entry {
            group: SDK_GROUP.into(),
            owner: owner.into(),
            repo: repo.into(),
            source: LoomSource::Sdk { model: id.clone(), card: card_url.clone() },
            description: listing.get("description").and_then(Value::as_str).map(str::to_string),
            modified: None,
            lock: get_json(&format!("{card_url}.lock")).ok(),
            info: None,
            card,
        })
    });
    Ok((snapshot.revision, entries.into_iter().flatten().collect()))
}

fn get(url: &str) -> Result<ureq::Response> {
    let mut request = hf::agent().get(url);
    if url.starts_with("https://huggingface.co/")
        && let Ok(token) = std::env::var("HF_TOKEN")
    {
        request = request.set("Authorization", &format!("Bearer {token}"));
    }
    request.call().with_context(|| format!("GET {url}"))
}

fn get_json(url: &str) -> Result<Value> {
    get(url)?.into_json().with_context(|| format!("parsing {url}"))
}

/// Run `work` over `items` on up to [`PARALLEL`] threads, keeping order.
fn parallel<T: Send, R: Send>(items: Vec<T>, work: impl Fn(T) -> R + Sync) -> Vec<R> {
    let mut results = Vec::with_capacity(items.len());
    let mut items = items.into_iter().peekable();
    while items.peek().is_some() {
        let chunk: Vec<T> = items.by_ref().take(PARALLEL).collect();
        let work = &work;
        let done: Vec<R> = std::thread::scope(|scope| {
            let handles: Vec<_> =
                chunk.into_iter().map(|item| scope.spawn(move || work(item))).collect();
            handles.into_iter().filter_map(|handle| handle.join().ok()).collect()
        });
        results.extend(done);
    }
    results
}

/// `2026-12-06T16:59:58.000Z` as seconds since the epoch (date and time, UTC).
fn parse_iso_date(text: &str) -> Option<u64> {
    let (date, time) = text.split_once('T')?;
    let mut ymd = date.split('-').map(|part| part.parse::<i64>().ok());
    let (y, m, d) = (ymd.next()??, ymd.next()??, ymd.next()??);
    let mut hms = time.trim_end_matches('Z').split(':');
    let h: i64 = hms.next()?.parse().ok()?;
    let min: i64 = hms.next()?.parse().ok()?;
    let s: i64 = hms.next()?.split('.').next()?.parse().ok()?;
    // Days from civil date (Howard Hinnant's algorithm).
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    u64::try_from(days * 86_400 + h * 3600 + min * 60 + s).ok()
}

// ---------------------------------------------------------------------------
// Cards
// ---------------------------------------------------------------------------

/// The preset llmctl fetches when nobody chose one: `chat` where the card has
/// it, else the first by name. Cards are read with their keys sorted, so the
/// card's own first preset is not known — and on a card with per-device
/// presets (`chat`, `chat-r9700`, `cdna-text`) the plain one is the portable
/// choice.
pub fn default_preset(card: &Value) -> Option<String> {
    let presets = card.get("presets")?.as_object()?;
    if presets.contains_key("chat") {
        return Some("chat".into());
    }
    presets.keys().next().cloned()
}

/// A file a preset needs, as its lock records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockedFile {
    /// `@checkpoint/model.gguf`, or a path inside the package.
    pub origin: String,
    pub size: u64,
    pub sha256: Option<String>,
}

impl LockedFile {
    /// The named origin and the path inside it, for a file that comes from
    /// one (`@checkpoint/model.gguf` → `checkpoint`, `model.gguf`).
    pub fn origin_file(&self) -> Option<(&str, &str)> {
        self.origin.strip_prefix('@')?.split_once('/')
    }
}

/// The locked files `preset` uses: those its variant names, for its service.
///
/// A card lists every variant's parameters, and a lock every file any of them
/// needs; a preset uses one variant and one service. Every string under the
/// variant (outside other services) that names a locked file is a file the
/// preset needs. Without a match — an unfamiliar card layout — every locked
/// file counts, which overstates a download rather than missing part of it.
pub fn preset_files(card: &Value, lock: &Value, preset: &str) -> Vec<LockedFile> {
    let locked: Vec<LockedFile> = lock
        .get("files")
        .and_then(Value::as_array)
        .map(|files| {
            files
                .iter()
                .filter_map(|file| {
                    Some(LockedFile {
                        origin: file.get("origin")?.as_str()?.to_string(),
                        size: file.get("size").and_then(Value::as_u64).unwrap_or(0),
                        sha256: file.get("sha256").and_then(Value::as_str).map(str::to_string),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let preset_value = card.pointer(&format!("/presets/{}", pointer_escape(preset)));
    let variant = preset_value
        .and_then(|p| p.get("variant"))
        .and_then(Value::as_str)
        .and_then(|name| card.pointer(&format!("/variants/{}", pointer_escape(name))));
    let service = preset_value.and_then(|p| p.get("service")).and_then(Value::as_str);
    let Some(variant) = variant else { return locked };
    let mut named = BTreeSet::new();
    match variant.as_object() {
        Some(fields) => {
            for (key, value) in fields {
                if key == "services" {
                    if let Some(selected) = service.and_then(|s| value.get(s)) {
                        strings(selected, &mut named);
                    }
                } else {
                    strings(value, &mut named);
                }
            }
        }
        None => strings(variant, &mut named),
    }
    let used: Vec<LockedFile> =
        locked.iter().filter(|file| named.contains(file.origin.as_str())).cloned().collect();
    if used.is_empty() { locked } else { used }
}

/// Every string value under `value`.
fn strings<'a>(value: &'a Value, out: &mut BTreeSet<&'a str>) {
    match value {
        Value::String(text) => {
            out.insert(text);
        }
        Value::Array(items) => items.iter().for_each(|item| strings(item, out)),
        Value::Object(fields) => fields.values().for_each(|item| strings(item, out)),
        _ => {}
    }
}

/// Escape a key for a JSON pointer segment.
fn pointer_escape(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

/// A Hub origin a card names: where its `@<name>/…` files come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubOrigin {
    pub repository: String,
    pub revision: String,
}

/// The card's origins that are Hub repositories, by name.
pub fn hub_origins(card: &Value) -> HashMap<String, HubOrigin> {
    let Some(origins) = card.get("origins").and_then(Value::as_object) else {
        return HashMap::new();
    };
    origins
        .iter()
        .filter(|(_, origin)| origin.get("kind").and_then(Value::as_str) == Some("hf"))
        .filter_map(|(name, origin)| {
            Some((
                name.clone(),
                HubOrigin {
                    repository: origin.get("repository")?.as_str()?.to_string(),
                    revision: origin.get("revision")?.as_str()?.to_string(),
                },
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shape of `loom-fun/Qwen-Qwen4-35B-A3B-loom`: one variant serving
    /// two services, files from two Hub origins.
    fn card() -> Value {
        serde_json::json!({
            "model": {"id": "Qwen/Qwen4-35B-A3B"},
            "origins": {
                "checkpoint": {"kind": "hf", "repository": "loom-fun/Qwen4-35B-A3B-GGUF", "revision": "900d"},
                "model": {"kind": "hf", "repository": "ggml-org/Qwen4-35B-A3B-GGUF", "revision": "06c1"},
                "document": {"kind": "url", "url": "https://example.invalid/"}
            },
            "variants": {
                "gguf": {
                    "services": {
                        "chat": {"parameters": {"model": {"files": [
                            {"path": "parameter/a.gguf", "origin": "@checkpoint/a.gguf"},
                            {"path": "parameter/mtp.gguf", "origin": "@model/mtp.gguf"}
                        ]}}, "tokenizers": {"text": "tokenizer.json"}},
                        "chat-r9700": {"parameters": {"model": {"files": [
                            {"path": "parameter/r.gguf", "origin": "@checkpoint/r.gguf"}
                        ]}}}
                    }
                }
            },
            "presets": {
                "chat": {"service": "chat", "variant": "gguf"},
                "chat-r9700": {"service": "chat-r9700", "variant": "gguf"}
            }
        })
    }

    fn lock() -> Value {
        serde_json::json!({"files": [
            {"origin": "@checkpoint/a.gguf", "size": 100, "sha256": "aa"},
            {"origin": "@model/mtp.gguf", "size": 20, "sha256": "bb"},
            {"origin": "@checkpoint/r.gguf", "size": 300, "sha256": "cc"},
            {"origin": "tokenizer.json", "size": 5}
        ]})
    }

    #[test]
    fn a_preset_needs_only_its_own_services_files() {
        let files = preset_files(&card(), &lock(), "chat");
        let origins: Vec<&str> = files.iter().map(|f| f.origin.as_str()).collect();
        assert_eq!(origins, ["@checkpoint/a.gguf", "@model/mtp.gguf", "tokenizer.json"]);
        assert_eq!(files[0].origin_file(), Some(("checkpoint", "a.gguf")));
        assert_eq!(files[2].origin_file(), None, "the tokenizer ships with the package");

        let r9700: Vec<String> =
            preset_files(&card(), &lock(), "chat-r9700").into_iter().map(|f| f.origin).collect();
        assert_eq!(r9700, ["@checkpoint/r.gguf"]);
    }

    #[test]
    fn an_unknown_preset_counts_every_locked_file() {
        assert_eq!(preset_files(&card(), &lock(), "vision").len(), 4);
    }

    #[test]
    fn only_hub_origins_are_downloadable() {
        let origins = hub_origins(&card());
        assert_eq!(origins.len(), 2);
        assert_eq!(origins["model"].repository, "ggml-org/Qwen4-35B-A3B-GGUF");
        assert_eq!(origins["checkpoint"].revision, "900d");
    }

    #[test]
    fn the_plain_chat_preset_is_preferred() {
        assert_eq!(default_preset(&card()).as_deref(), Some("chat"));
        let embedding = serde_json::json!({"presets": {"embedding": {}}});
        assert_eq!(default_preset(&embedding).as_deref(), Some("embedding"));
        assert_eq!(default_preset(&serde_json::json!({})), None);
    }

    #[test]
    fn hub_dates_parse_to_unix_seconds() {
        assert_eq!(parse_iso_date("1970-01-02T00:00:01.000Z"), Some(86_401));
        assert_eq!(parse_iso_date("2026-12-06T16:59:58.000Z"), Some(1_796_576_398));
        assert_eq!(parse_iso_date("yesterday"), None);
    }

    #[test]
    fn a_catalog_goes_stale_after_its_ttl() {
        let cache = Cache { fetched_unix: 1000, ..Cache::default() };
        assert!(!cache.is_stale(1000 + TTL_SECS - 1));
        assert!(cache.is_stale(1000 + TTL_SECS));
    }

    #[test]
    #[ignore = "reads the live Hub and runs loom-fetch"]
    fn reads_both_live_catalogs() {
        let fetch = crate::runtime::resolve_binary("loom-fetch");
        let cache = refresh(None, fetch.as_deref());
        let hub = cache.entries.iter().filter(|e| e.group == HUB_ORG).count();
        let sdk = cache.entries.iter().filter(|e| e.group == SDK_GROUP).count();
        assert!(hub > 10, "{hub} loom-fun packages");
        assert!(fetch.is_none() || sdk > 0, "{sdk} SDK packages");
        let qwen = cache.entries.iter().find(|e| e.repo == "unsloth-Qwen3-0.6B-loom").unwrap();
        assert!(qwen.lock.is_some() && qwen.info.is_some());
        let again = refresh(Some(&cache), None);
        assert_eq!(again.entries.len(), cache.entries.len());
    }
}
