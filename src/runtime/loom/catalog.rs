//! Loom's online catalog, cached on disk (ADR-024).
//!
//! Discover packages by the Hub's Loom tag or by configured authors. The
//! listing gives each repository's commit and files; its card, lock and
//! `info.json` are read at that commit, and kept until the commit changes.
//!
//! Reading it all costs many small requests the first time, so it never
//! happens on the UI thread or at startup: the catalog is served from
//! `loom-catalog.json` in llmctl's cache directory, and refreshed from a
//! catalog worker when it is missing, older than [`TTL`], or the user asks.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::warn;

use crate::discovery::hf;
use crate::domain::LoomSource;

/// The cache file, in llmctl's cache directory.
pub const CACHE_FILE: &str = "loom-catalog.json";
/// How long a fetched catalog is served before a worker refreshes it.
const TTL_SECS: u64 = 6 * 3600;
/// The most repositories one page of Hub results returns.
const LISTING_LIMIT: usize = 1000;
/// How many per-repository reads run at once.
const PARALLEL: usize = 8;

/// One package that can be fetched.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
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
    /// Older caches only covered loom-fun. Reuse those entries but refresh immediately.
    #[serde(default)]
    authors: Option<Vec<String>>,
    pub fetched_unix: u64,
    pub entries: Vec<Entry>,
}

impl Cache {
    pub fn is_stale(&self, now: u64) -> bool {
        now.saturating_sub(self.fetched_unix) >= TTL_SECS
    }
}

/// A blank author would turn the author query into an unrestricted Hub listing.
pub fn normalize_authors(authors: &[String]) -> Vec<String> {
    authors.iter().map(|a| a.trim()).filter(|a| !a.is_empty()).map(str::to_owned).collect()
}

pub fn load(path: &Path, authors: &[String]) -> Option<Cache> {
    let mut cache: Cache = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    if cache.authors.as_deref() != Some(authors) {
        cache.fetched_unix = 0;
        if !authors.is_empty() {
            cache
                .entries
                .retain(|entry| authors.iter().any(|a| a.eq_ignore_ascii_case(&entry.owner)));
        }
    }
    Some(cache)
}

fn save(path: &Path, cache: &Cache) {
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

/// Read the catalog again, reusing what `previous` already holds for any
/// repository whose commit has not changed. If the Hub cannot be read, the
/// previous entries stay rather than vanishing from the browser.
///
/// Only a complete read is stamped fresh. A failure keeps the old timestamp,
/// so the next catalog pass tries again rather than taking it as fresh for a
/// whole TTL.
pub fn refresh(path: &Path, previous: Option<Cache>, authors: &[String]) -> Option<Cache> {
    let result = hub_entries(previous.as_ref(), authors);
    update_cache(path, previous, authors, result)
}

fn update_cache(
    path: &Path,
    previous: Option<Cache>,
    authors: &[String],
    result: Result<(Vec<Entry>, bool)>,
) -> Option<Cache> {
    let (entries, complete) = match result {
        Ok(result) => result,
        Err(err) => {
            warn!(%err, "could not read the Loom catalog");
            return previous;
        }
    };
    let fetched_unix =
        if complete { now_unix() } else { previous.as_ref().map_or(0, |cache| cache.fetched_unix) };
    let cache = Cache { authors: Some(authors.to_vec()), fetched_unix, entries };
    // A partial refresh for a different scope must not replace the full disk snapshot.
    if complete || previous.as_ref().is_none_or(|old| old.authors == cache.authors) {
        save(path, &cache);
    }
    Some(cache)
}

#[derive(Debug, Deserialize)]
struct HubFile {
    rfilename: String,
}

#[derive(Debug, Deserialize)]
struct Listing {
    id: String,
    sha: Option<String>,
    #[serde(rename = "lastModified")]
    last_modified: Option<String>,
    siblings: Option<Vec<HubFile>>,
}

impl Listing {
    fn has(&self, name: &str) -> bool {
        self.siblings.as_deref().unwrap_or_default().iter().any(|file| file.rfilename == name)
    }
}

/// Follow the Hub's cursor as the tag grows past one page.
fn list_packages(filter: &str) -> Result<Vec<Listing>> {
    let url = format!(
        "https://huggingface.co/api/models?{filter}&limit={LISTING_LIMIT}\
         &expand[]=sha&expand[]=lastModified&expand[]=siblings"
    );
    listing_pages(url, |url| hf::request(url).call().with_context(|| format!("listing {url}")))
}

fn listing_pages(
    mut url: String,
    get: impl Fn(&str) -> Result<ureq::Response>,
) -> Result<Vec<Listing>> {
    let mut listings = Vec::new();
    let mut visited = HashSet::new();
    loop {
        anyhow::ensure!(visited.insert(url.clone()), "repeated Hub listing cursor");
        let response = get(&url)?;
        let next = response.header("Link").and_then(|links| {
            links.split(',').find_map(|link| {
                let (url, rel) = link.trim().split_once(">;")?;
                let url = url.strip_prefix('<')?;
                (rel.trim() == r#"rel="next""#
                    && url.starts_with("https://huggingface.co/api/models?"))
                .then(|| url.to_owned())
            })
        });
        let page: Vec<Listing> = response.into_json().context("parsing the Loom listing")?;
        listings.extend(page.into_iter().filter(|listing| listing.has("model.json")));
        let Some(next) = next else { break };
        url = next;
    }
    Ok(listings)
}

/// The catalog's entries, and whether every repository could be read.
fn hub_entries(previous: Option<&Cache>, authors: &[String]) -> Result<(Vec<Entry>, bool)> {
    let mut listings = Vec::new();
    if authors.is_empty() {
        listings = list_packages("filter=loom")?;
    } else {
        for author in authors {
            listings.extend(list_packages(&format!("author={}", hf::encode_url_path(author)))?);
        }
    }
    listings.sort_by(|a, b| a.id.cmp(&b.id));
    listings.dedup_by(|a, b| a.id == b.id);
    let known: HashMap<(&str, &str), &Entry> = previous
        .map(|cache| {
            cache
                .entries
                .iter()
                .map(|entry| ((entry.source.repo.as_str(), entry.source.revision.as_str()), entry))
                .collect()
        })
        .unwrap_or_default();

    let mut entries = Vec::new();
    let mut missing = Vec::new();
    for listing in listings {
        let Some(sha) = listing.sha.as_deref() else { continue };
        if let Some(entry) = known.get(&(listing.id.as_str(), sha)) {
            entries.push((*entry).clone());
        } else {
            missing.push(listing);
        }
    }
    let fetched = parallel(missing, |listing| {
        let outcome = read_entry(&listing);
        (listing.id, outcome)
    });
    Ok(assemble(entries, fetched, previous))
}

/// What reading one repository's files at a commit came to.
#[derive(Debug)]
enum Fetched {
    Entry(Box<Entry>),
    /// The Hub says it has no card: not a package.
    NotAPackage,
    /// A file could not be read just now.
    Failed,
}

/// Both components become directory names under the local package root.
fn package_parts(repo: &str) -> Option<(&str, &str)> {
    let (owner, name) = repo.split_once('/')?;
    for part in [owner, name] {
        if matches!(part, "" | "." | "..") || part.contains(['/', '\\', ':', '\0']) {
            return None;
        }
    }
    Some((owner, name))
}

fn read_entry(listing: &Listing) -> Fetched {
    let repo = &listing.id;
    let Some((owner, name)) = package_parts(repo) else { return Fetched::NotAPackage };
    let Some(sha) = &listing.sha else { return Fetched::Failed };
    let file = |name: &str| {
        if !listing.has(name) {
            return Ok(None);
        }
        optional_json(&hf::resolve_url(repo, sha, name)).inspect_err(|err| {
            warn!(%err, %repo, file = name, "could not read a Loom file");
        })
    };
    let card = match file("model.json") {
        Ok(Some(card)) if is_package(&card) => card,
        Ok(_) => return Fetched::NotAPackage,
        Err(_) => return Fetched::Failed,
    };
    let (Ok(lock), Ok(info)) = (file("model.json.lock"), file("info.json")) else {
        return Fetched::Failed;
    };
    Fetched::Entry(Box::new(Entry {
        owner: owner.into(),
        repo: name.into(),
        source: LoomSource { repo: repo.clone(), revision: sha.clone() },
        description: None,
        modified: listing.last_modified.as_deref().and_then(parse_iso_date),
        lock,
        info,
        card,
    }))
}

/// The browser needs a model id and loom-fetch needs a preset.
fn is_package(card: &Value) -> bool {
    card.pointer("/model/id").and_then(Value::as_str).is_some_and(|id| !id.is_empty())
        && default_preset(card).is_some()
}

/// A Hub file: `None` when the Hub answers that it is not there (a 4xx other
/// than rate limiting), an error when it could not be read.
fn optional_json(url: &str) -> Result<Option<Value>> {
    match hf::request(url).call() {
        Ok(response) => parse_file(response.into_reader(), url),
        Err(ureq::Error::Status(code, _)) if (400..500).contains(&code) && code != 429 => Ok(None),
        Err(err) => Err(err).with_context(|| format!("GET {url}")),
    }
}

/// Malformed metadata at a pinned commit will not improve on retry. Read
/// errors still leave the catalog stale, even if they interrupted a JSON token.
fn parse_file(reader: impl std::io::Read, url: &str) -> Result<Option<Value>> {
    match serde_json::from_reader(reader) {
        Ok(value) => Ok(Some(value)),
        Err(err) if err.is_io() => Err(err).with_context(|| format!("reading {url}")),
        Err(err) => {
            warn!(%err, %url, "ignoring invalid Loom JSON");
            Ok(None)
        }
    }
}

/// The entries reused unchanged, plus those just read. A repository that could
/// not be read keeps the entry `previous` had for it, at whatever commit, and
/// leaves the catalog incomplete so that it is read again.
fn assemble(
    mut entries: Vec<Entry>,
    fetched: Vec<(String, Fetched)>,
    previous: Option<&Cache>,
) -> (Vec<Entry>, bool) {
    let mut complete = true;
    for (repo, outcome) in fetched {
        match outcome {
            Fetched::Entry(entry) => entries.push(*entry),
            Fetched::NotAPackage => {}
            Fetched::Failed => {
                complete = false;
                let kept = previous
                    .into_iter()
                    .flat_map(|cache| &cache.entries)
                    .find(|entry| entry.source.repo == repo);
                entries.extend(kept.cloned());
            }
        }
    }
    entries.sort_by_key(|entry| entry.repo.to_lowercase());
    (entries, complete)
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
pub(super) fn pointer_escape(key: &str) -> String {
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

    const HUB_ORG: &str = "loom-fun";

    fn entry(repo: &str, revision: &str) -> Entry {
        Entry {
            owner: HUB_ORG.into(),
            repo: repo.into(),
            source: LoomSource { repo: format!("{HUB_ORG}/{repo}"), revision: revision.into() },
            description: None,
            modified: None,
            lock: None,
            info: None,
            card: Value::Null,
        }
    }

    #[test]
    fn a_repository_that_could_not_be_read_keeps_its_entry_and_is_read_again() {
        let previous = Cache {
            authors: None,
            fetched_unix: 7,
            entries: vec![entry("a", "old"), entry("b", "old"), entry("c", "old")],
        };
        let fetched = vec![
            (format!("{HUB_ORG}/b"), Fetched::Failed),
            (format!("{HUB_ORG}/c"), Fetched::NotAPackage),
            (format!("{HUB_ORG}/d"), Fetched::Entry(Box::new(entry("d", "new")))),
        ];
        let (entries, complete) = assemble(vec![entry("a", "old")], fetched, Some(&previous));
        let listed: Vec<_> =
            entries.iter().map(|e| (e.repo.as_str(), e.source.revision.as_str())).collect();
        assert_eq!(listed, [("a", "old"), ("b", "old"), ("d", "new")]);
        assert!(!complete, "a failed read leaves the catalog stale");

        let fetched = vec![(format!("{HUB_ORG}/d"), Fetched::Entry(Box::new(entry("d", "new"))))];
        assert!(assemble(Vec::new(), fetched, None).1);
    }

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
    fn missing_and_null_file_lists_do_not_hide_other_packages() {
        let page = r#"[
            {"id":"a/no-files"},
            {"id":"b/null-files","siblings":null},
            {"id":"c/package","siblings":[{"rfilename":"model.json"}]}
        ]"#;
        let packages =
            listing_pages("first".into(), |_| Ok(ureq::Response::new(200, "OK", page)?)).unwrap();
        assert_eq!(packages.len(), 1);
        assert_eq!(packages[0].id, "c/package");
    }

    #[test]
    fn a_repeated_cursor_aborts_the_listing() {
        let first = "https://huggingface.co/api/models?filter=loom";
        let second = "https://huggingface.co/api/models?cursor=abc";
        let result = listing_pages(first.into(), |url| {
            let next = if url == first { second } else { first };
            Ok(format!("HTTP/1.1 200 OK\r\nLink: <{next}>; rel=\"next\"\r\n\r\n[]").parse()?)
        });
        assert!(result.unwrap_err().to_string().contains("repeated Hub listing cursor"));
    }

    #[test]
    fn blank_authors_never_reach_the_hub_query() {
        let authors = ["".into(), "  a  ".into(), "  ".into(), "b".into()];
        assert_eq!(normalize_authors(&authors), ["a", "b"]);
        assert!(normalize_authors(&["  ".into()]).is_empty());
    }

    #[test]
    fn package_ids_must_have_two_safe_directory_names() {
        assert_eq!(package_parts("a/model-1.0"), Some(("a", "model-1.0")));
        for id in
            ["a", "/b", "a/", "a//b", "a/b/c", "./b", "a/.", "../b", "a/..", r"a/..\b", "a/C:"]
        {
            assert!(package_parts(id).is_none(), "{id}");
        }
    }

    #[test]
    fn malformed_files_are_skipped_but_read_failures_are_retried() {
        for bytes in [b"invalid".as_slice(), b"{", b""] {
            assert!(parse_file(bytes, "model.json").unwrap().is_none());
        }
        assert_eq!(parse_file(b"{}".as_slice(), "info.json").unwrap(), Some(serde_json::json!({})));
        struct Broken;
        impl std::io::Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::ConnectionReset.into())
            }
        }
        let broken = std::io::Read::chain(b"{".as_slice(), Broken);
        assert!(parse_file(broken, "model.json").is_err());
    }

    #[test]
    fn only_loom_cards_with_a_model_and_preset_are_listed() {
        assert!(is_package(&card()));
        assert!(!is_package(&serde_json::json!({"model": {"id": "other"}})));
        assert!(!is_package(&serde_json::json!({"presets": {"chat": {}}})));
        let weights: Listing = serde_json::from_value(serde_json::json!({
            "id": "someone/weights", "sha": "abc", "siblings": [{"rfilename": "weights.gguf"}]
        }))
        .unwrap();
        assert!(!weights.has("model.json"));
    }

    #[test]
    fn changing_authors_invalidates_the_cache_and_hides_excluded_owners() {
        let path = std::env::temp_dir().join(format!("loom-authors-{}.json", std::process::id()));
        let mut other = entry("same", "abc");
        other.owner = "other".into();
        other.source.repo = "other/same".into();
        let cache = Cache {
            authors: Some(vec![]),
            fetched_unix: 123,
            entries: vec![entry("same", "abc"), other],
        };
        save(&path, &cache);
        assert_eq!(load(&path, &[]).unwrap().fetched_unix, 123);
        let authors = ["other".to_string()];
        let restricted = load(&path, &authors).unwrap();
        assert_eq!(restricted.fetched_unix, 0);
        assert_eq!(restricted.entries.len(), 1);
        assert_eq!(restricted.entries[0].source.repo, "other/same");

        let offline =
            update_cache(&path, Some(restricted), &authors, Err(anyhow::anyhow!("offline")))
                .unwrap();
        assert_eq!(offline.entries.len(), 1);
        assert_eq!(load(&path, &[]).unwrap().entries.len(), 2);
        update_cache(&path, Some(offline), &authors, Ok((vec![], false)));
        assert_eq!(load(&path, &[]).unwrap().fetched_unix, 123);
        assert_eq!(load(&path, &[]).unwrap().entries.len(), 2);
        std::fs::write(&path, r#"{"fetched_unix":123,"entries":[]}"#).unwrap();
        assert_eq!(load(&path, &[]).unwrap().fetched_unix, 0);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "reads the live Hub"]
    fn reads_the_live_catalog() {
        let tagged = list_packages("filter=loom").unwrap();
        let authors = ["zeddius1983".to_string()];
        let path = std::env::temp_dir().join(format!("loom-live-{}.json", std::process::id()));
        let cache = refresh(&path, None, &authors).unwrap();
        assert!(cache.entries.len() >= 2);
        for entry in &cache.entries {
            assert_eq!(entry.owner, "zeddius1983");
            assert_eq!(entry.source.repo, format!("zeddius1983/{}", entry.repo));
            assert!(tagged.iter().any(|listing| listing.id == entry.source.repo));
        }
        let count = cache.entries.len();
        let again = refresh(&path, Some(cache), &authors).unwrap();
        assert_eq!(again.entries.len(), count);
        std::fs::remove_file(path).unwrap();
    }
}
