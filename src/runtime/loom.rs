//! The Loom backend: `loom-serve` from AMD's `hrx-loom` SDK (ADR-024).
//!
//! Loom differs from both other runtimes in ways that shape this module:
//!
//! * **A model is a package, not a file.** `loom-fetch` installs a directory
//!   holding a `model.json` card, `.loom` programs compiled at load, a
//!   tokenizer and weights. llmctl keeps each under
//!   `models/loom/<owner>/<repo>/package/`, with the profiles beside it in
//!   `models/loom/<owner>/<repo>/profiles/`, and finds packages by their card.
//! * **Capacities are not flags.** Context, rows, prefill and the default
//!   output limit belong to a deployment document, so a text launch writes one
//!   (`serve/<hash>.json` beside the profiles) and serves that.
//! * **Flags take `--flag=value` only**, and the endpoint is a single
//!   `--listen=HOST:PORT`. The session layer knows both spellings.
//! * **The log says nothing about requests.** Throughput and failures come
//!   from the server's HTTP telemetry instead: `/v1/status` and `/logz`,
//!   polled off the UI thread (see [`poll_telemetry`]).

mod catalog;
mod info;
mod transfer;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command as ProcCommand;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, UNIX_EPOCH};

use serde_json::Value;
use tracing::{debug, warn};

use crate::config::{Defaults, LoomConfig};
use crate::domain::{LoomModel, LoomPreset, LoomSource, Model, OptionItem, Runtime};
use crate::profiles::registry::{DEFAULT, OptionKind, OptionSchema, OptionSpec};
use crate::profiles::templates::Template;
use crate::runtime::{CatalogCtx, Deletion, LaunchContext, RuntimeBackend, tree_bytes};
use crate::session::command::Command;
use crate::session::context::Reading;
use crate::session::telemetry::{Event, TelemetryState};
use crate::session::throughput::{Live, Phase, Sample};

pub const NAME: &str = "Loom";

/// This runtime's subtree of llmctl's managed catalog.
const CATALOG_ROOT: &str = "loom";
/// The package directory inside a model's catalog directory.
pub const PACKAGE_DIR: &str = "package";
/// Where generated deployment documents go, inside a model's catalog directory.
const SERVE_DIR: &str = "serve";
/// Installed packages.
const LOCAL_GROUP: &str = "local";
/// Packages that can be fetched, from [`catalog`].
const ONLINE_GROUP: &str = "online";
/// The card file that makes a directory a package.
const CARD: &str = "model.json";

use OptionKind::{Enum, Int, Str};

/// Prefix of a spec's `cli` that names a field of the deployment document
/// rather than a command-line flag.
const DEFINITION: &str = "definition.";

/// Loom's option set, from `loom-serve --help` (SDK 0.3.0).
///
/// Specs whose `cli` starts with `--` become `--flag=value` arguments; those
/// starting with [`DEFINITION`] become fields of the deployment document's
/// `definition`, which is the only place Loom accepts them.
pub static SPECS: &[OptionSpec] = &[
    OptionSpec {
        key: "device",
        cli: "--device",
        kind: Enum(&["amdgpu", "xdna", "vulkan", "task"]),
        default: "amdgpu",
        step: 1.0,
        description: "Device to serve on: amdgpu (AMD GPU), xdna (AMD NPU), vulkan, or task \
                      (CPU). The package must ship programs for it.",
    },
    OptionSpec {
        key: "preset",
        cli: "model.preset",
        kind: Str,
        default: DEFAULT,
        step: 0.0,
        description: "Named preset of the model card ('default' takes the card's first). \
                      A fetched package usually holds only the preset it was fetched with.",
    },
    OptionSpec {
        key: "context",
        cli: "definition.context_capacity",
        kind: Int { min: Some(1), max: None },
        default: "16384",
        step: 4096.0,
        description: "Context per row in tokens ('default' keeps the preset's). Capped at \
                      the model's limit: Loom refuses a larger one.",
    },
    OptionSpec {
        key: "rows",
        cli: "definition.rows",
        kind: Int { min: Some(1), max: Some(256) },
        default: "4",
        step: 1.0,
        description: "Resident rows: how many requests run side by side ('default' keeps \
                      the preset's).",
    },
    OptionSpec {
        key: "prefill",
        cli: "definition.prefill_capacity",
        kind: Int { min: Some(1), max: None },
        default: "1024",
        step: 512.0,
        description: "Most prompt tokens admitted in one submission across all rows \
                      ('default' keeps the preset's).",
    },
    OptionSpec {
        key: "max-tokens",
        cli: "definition.max_tokens",
        kind: Int { min: Some(1), max: None },
        default: "4096",
        step: 1024.0,
        description: "Default output limit for a request that sets none ('default' keeps \
                      the preset's).",
    },
    OptionSpec {
        key: "pool-backing",
        cli: "--pool_backing",
        kind: Enum(&["default", "elastic", "fixed"]),
        default: "default",
        step: 1.0,
        description: "Device memory backing: elastic commits on demand (Loom's default), fixed \
                      reserves up front. On the NPU (xdna), 'default' means fixed: it has no \
                      elastic pools.",
    },
    OptionSpec {
        key: "memory",
        cli: "--memory_bytes",
        kind: Str,
        default: DEFAULT,
        step: 0.0,
        description: "Budget for elastic device memory, e.g. 64gib ('default' is the \
                      device's capacity).",
    },
    OptionSpec {
        key: "wait-mode",
        cli: "--wait_mode",
        kind: Enum(&["default", "active", "blocking"]),
        default: "default",
        step: 1.0,
        description: "Device completion policy: active polls for latency (Loom's default), \
                      blocking saves CPU.",
    },
    OptionSpec {
        key: "workers",
        cli: "--workers",
        kind: Int { min: Some(1), max: Some(256) },
        default: "8",
        step: 1.0,
        description: "CPU workers for compiling programs, scheduling and media jobs.",
    },
    OptionSpec {
        key: "workspace-idle-ms",
        cli: "--workspace_idle_ms",
        kind: Int { min: Some(0), max: None },
        default: "30000",
        step: 10000.0,
        description: "Release idle workspace memory after this many milliseconds \
                      ('default' never does).",
    },
    OptionSpec {
        key: "parameter-idle-ms",
        cli: "--parameter_idle_ms",
        kind: Int { min: Some(0), max: None },
        default: "300000",
        step: 60000.0,
        description: "Deactivate idle weights after this many milliseconds; the next request \
                      reloads them ('default' never does).",
    },
    OptionSpec {
        key: "host",
        cli: "--listen",
        kind: Str,
        default: "127.0.0.1",
        step: 0.0,
        description: "Network interface to bind the server to (half of --listen).",
    },
    OptionSpec {
        key: "port",
        cli: "--listen",
        kind: Int { min: Some(1), max: Some(65535) },
        default: "8080",
        step: 1.0,
        description: "TCP port the server listens on (half of --listen; Loom's default is 8080).",
    },
    super::DEBUG_OPTION,
];

/// Options Loom applies its own default to when absent. The device and the
/// endpoint are always explicit: the endpoint because llmctl needs it to probe
/// and re-acquire the server, the device because Loom has no default one.
fn omit_token(key: &str) -> Option<&'static str> {
    match key {
        "device" | "host" | "port" => None,
        "debug" => Some("off"),
        _ => Some(DEFAULT),
    }
}

fn is_flag(_key: &str) -> bool {
    false
}

fn cli_value(_key: &str, value: &str) -> String {
    value.to_string()
}

/// Loom's option vocabulary bound to its CLI dialect.
pub static SCHEMA: OptionSchema = OptionSchema { specs: SPECS, omit_token, is_flag, cli_value };

/// Loom's built-in profile templates. The device is an option, not a
/// template: a package's preset already carries tuned capacities, and what the
/// NPU additionally needs is applied by [`LoomBackend::build_command`].
pub static TEMPLATES: &[Template] = &[
    Template { name: "Default", overrides: &[] },
    Template {
        name: "Low Memory",
        overrides: &[("workspace-idle-ms", "30000"), ("parameter-idle-ms", "300000")],
    },
    Template { name: "Server", overrides: &[("host", "0.0.0.0")] },
];

/// The Loom backend: a discovered `loom-serve`.
pub struct LoomBackend {
    runtime: Runtime,
    hub_authors: Vec<String>,
    /// Set by the first catalog read. That one happens at startup, before the
    /// first frame, and must not wait on the network; later reads run on a
    /// catalog worker and may refresh the online catalog.
    started: AtomicBool,
    /// The online catalog as the last read listed it, kept for what a
    /// download will write (`model_transfer`).
    entries: Mutex<Vec<catalog::Entry>>,
}

impl LoomBackend {
    /// Run `f` on the catalog entry `model` is, or was installed from.
    fn with_entry<R>(&self, model: &Model, f: impl FnOnce(&catalog::Entry) -> R) -> Option<R> {
        let package = &model.loom()?.package;
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.iter().find(|entry| format!("{}/{}", entry.owner, entry.repo) == *package).map(f)
    }

    pub fn discover(cfg: &LoomConfig) -> Self {
        let binary_path = super::resolve_binary(&cfg.binary);
        if binary_path.is_none() {
            debug!(binary = %cfg.binary, "loom-serve not found");
        }
        let version = binary_path.as_deref().and_then(query_version);
        // `loom-fetch` ships beside `loom-serve`; a configured one wins.
        let fetch = super::resolve_binary(&cfg.fetch_binary).or_else(|| {
            let sibling = binary_path.as_deref()?.with_file_name("loom-fetch");
            sibling.is_file().then_some(sibling)
        });
        transfer::set_fetch_binary(fetch);
        Self {
            hub_authors: cfg.hub_authors.clone(),
            started: AtomicBool::new(false),
            entries: Mutex::default(),
            runtime: Runtime {
                name: NAME.into(),
                description: "AMD GPU/NPU inference via loom-serve".into(),
                version: version.map(|v| format!("loom-serve {v}")),
                bench_path: None,
                binary_path,
                formats: vec!["Loom package".into()],
                devices: Vec::new(),
            },
        }
    }
}

impl RuntimeBackend for LoomBackend {
    fn id(&self) -> super::RuntimeId {
        super::RuntimeId(NAME.into())
    }

    fn descriptor(&self) -> &Runtime {
        &self.runtime
    }

    fn schema(&self) -> &'static OptionSchema {
        &SCHEMA
    }

    fn templates(&self) -> &'static [Template] {
        TEMPLATES
    }

    /// Installed packages, then everything the online catalogs offer that is
    /// not installed. The online catalog is read from its cache; a catalog
    /// worker refreshes it when it is missing or stale, or on `F5`.
    fn models(&self, ctx: &CatalogCtx) -> Vec<Model> {
        let root = ctx.models_dir.join(CATALOG_ROOT);
        let cache_path = cache_path(ctx);
        let startup = !self.started.swap(true, Ordering::Relaxed);
        let mut cache = catalog::load(&cache_path, &self.hub_authors);
        let stale = cache.as_ref().is_none_or(|c| c.is_stale(catalog::now_unix()));
        if !startup && (ctx.reload || stale) {
            let fresh = catalog::refresh(cache.as_ref(), &self.hub_authors);
            catalog::save(&cache_path, &fresh);
            cache = Some(fresh);
        }
        let mut entries = cache.map(|c| c.entries).unwrap_or_default();
        entries.sort_by_key(|entry| entry.repo.to_lowercase());
        let models = catalog_models(&root, &entries);
        *self.entries.lock().unwrap_or_else(|e| e.into_inner()) = entries;
        models
    }

    /// The online catalog is read off the UI thread; ask for that read at
    /// startup when the cached copy will not do.
    fn wants_background_refresh(&self, ctx: &CatalogCtx) -> bool {
        catalog::load(&cache_path(ctx), &self.hub_authors)
            .is_none_or(|c| c.is_stale(catalog::now_unix()))
    }

    fn model_transfer(&self, model: &Model, variant: Option<&str>) -> Option<super::ModelTransfer> {
        let loom = model.loom()?;
        if loom.installed || loom.source.is_none() || transfer::fetch_binary().is_none() {
            return None;
        }
        let mut targets =
            vec![transfer::scratch_dir(&model.catalog_dir), model.catalog_dir.join(PACKAGE_DIR)];
        // The weights land in the Hugging Face cache first, where llama.cpp's
        // `huggingface` source lists them under other ids.
        let cached = self.with_entry(model, |entry| {
            transfer::cache_targets(&entry.card, entry.lock.as_ref(), variant)
        });
        targets.extend(cached.into_iter().flatten());
        Some(super::ModelTransfer {
            runtime: self.id(),
            model: Box::new(model.clone()),
            targets,
            variant: variant.map(str::to_string),
            run: transfer::download,
        })
    }

    /// Each of the card's presets with what it downloads, when there is more
    /// than one; the one the publisher starts this GPU on is recommended.
    fn transfer_variants(&self, model: &Model) -> Vec<super::TransferVariant> {
        if model.loom().is_none_or(|loom| loom.installed) {
            return Vec::new();
        }
        self.with_entry(model, |entry| {
            let Some(presets) = entry.card.get("presets").and_then(Value::as_object) else {
                return Vec::new();
            };
            if presets.len() < 2 {
                return Vec::new();
            }
            let recommended = recommended_preset(entry, info::local_gpu());
            presets
                .keys()
                .map(|name| {
                    let mut detail = Vec::new();
                    if let Some(lock) = &entry.lock {
                        let bytes: u64 = catalog::preset_files(&entry.card, lock, name)
                            .iter()
                            .map(|f| f.size)
                            .sum();
                        detail.push(crate::domain::human_size(bytes));
                    }
                    let context = entry
                        .card
                        .pointer(&format!(
                            "/presets/{}/execution/context_capacity",
                            catalog::pointer_escape(name)
                        ))
                        .and_then(Value::as_u64);
                    if let Some(context) = context {
                        detail.push(format!("{} context", info::token_count(context)));
                    }
                    super::TransferVariant {
                        name: name.clone(),
                        detail: detail.join(" · "),
                        recommended: recommended.as_deref() == Some(name.as_str()),
                    }
                })
                .collect()
        })
        .unwrap_or_default()
    }

    /// The features, presets and — for this machine's GPU — the test gates,
    /// memory and measured speeds the package's `info.json` records.
    fn model_details(&self, model: &Model) -> Vec<super::Detail> {
        let Some(loom) = model.loom() else { return Vec::new() };
        let gpu = info::local_gpu();
        self.with_entry(model, |entry| details(entry, loom, gpu)).unwrap_or_default()
    }

    /// The package directory and the deployment documents written for it.
    /// The weights stay: they are links into the Hugging Face cache, which
    /// llama.cpp's `huggingface` source lists and can delete with its own
    /// share-aware plan (ADR-015), and another package may use them too.
    fn deletion(&self, model: &Model, _catalog: &[Model]) -> Option<Deletion> {
        if !model.loom()?.installed {
            return None;
        }
        let package = model.catalog_dir.join(PACKAGE_DIR);
        if !package.join(CARD).is_file() {
            return None;
        }
        let serve = model.catalog_dir.join(SERVE_DIR);
        let mut trees = vec![package];
        if serve.is_dir() {
            trees.push(serve);
        }
        let bytes = trees.iter().map(|tree| tree_bytes(tree)).sum();
        Some(Deletion { trees, bytes, ..Deletion::default() })
    }

    fn device_label(&self, options: &[OptionItem]) -> Option<String> {
        let device = options.iter().find(|o| o.spec.key == "device")?;
        Some(
            match device.value.split("://").next().unwrap_or_default() {
                "amdgpu" => "GPU",
                "xdna" => "NPU",
                "vulkan" => "Vulkan",
                "task" => "CPU",
                other => other,
            }
            .into(),
        )
    }

    /// `context` is bounded by the most any of the card's presets allows: Loom
    /// fails the registration of a larger one, and does so only after startup.
    fn effective_kind(&self, spec: &OptionSpec, model: &Model) -> OptionKind {
        match (spec.key, model.context_length) {
            ("context", Some(ctx)) => {
                OptionKind::Int { min: Some(1), max: Some(i64::try_from(ctx).unwrap_or(i64::MAX)) }
            }
            _ => spec.kind,
        }
    }

    fn spec_default(&self, spec: &OptionSpec, _model: &Model, defaults: &Defaults) -> String {
        match spec.key {
            "host" => defaults.host.clone(),
            _ => match SCHEMA.omit_token(spec.key) {
                Some(token) => token.to_string(),
                None => spec.default.to_string(),
            },
        }
    }

    fn clamp_to_model(&self, key: &str, value: String, model: &Model) -> String {
        if key != "context" {
            return value;
        }
        match (model.context_length, value.parse::<i64>()) {
            (Some(ctx), Ok(v)) if v > i64::try_from(ctx).unwrap_or(i64::MAX) => ctx.to_string(),
            _ => value,
        }
    }

    /// `loom-serve --device=… --listen=HOST:PORT --model=<target> [--flag=value …]`.
    ///
    /// A text model is served through a generated deployment document, written
    /// here, so that its capacities apply; anything else is served from the
    /// package directory with the chosen preset.
    fn build_command(&self, ctx: &LaunchContext) -> Command {
        let options = ctx.options;
        let value = |key: &str| {
            options.iter().find(|o| o.spec.key == key).map(|o| o.value.clone()).unwrap_or_default()
        };
        let mut argv = vec![ctx.binary.to_string()];
        argv.push(format!("--device={}", value("device")));
        argv.push(format!("--listen={}:{}", value("host"), value("port")));
        argv.push(format!("--model={}", model_target(ctx.model(), options)));
        if !is_text(ctx.model())
            && let Some(preset) = chosen_preset(options)
        {
            argv.push(format!("--preset={preset}"));
        }
        // The NPU fails at startup with an elastic pool ("no native memory route
        // supports the complete pool scope"), and elastic is Loom's default.
        if value("device").starts_with("xdna") && value("pool-backing") == DEFAULT {
            argv.push("--pool_backing=fixed".into());
        }
        for opt in options {
            if !opt.spec.cli.starts_with("--")
                || matches!(opt.spec.key, "device" | "host" | "port")
                || SCHEMA.matching_omit_token(opt.spec.key, &opt.value).is_some()
            {
                continue;
            }
            argv.push(format!("{}={}", opt.spec.cli, opt.value));
        }
        Command { argv }
    }

    /// Loom has no terminal chat.
    fn chat_argv(&self, _ctx: &LaunchContext) -> Option<Vec<String>> {
        None
    }

    /// `loom-benchmark` measures `.loom` kernels, not a served model.
    fn bench_argv(&self, _ctx: &LaunchContext) -> Option<Vec<String>> {
        None
    }

    /// `200` only once a model admits inference; `/healthz` answers as soon as
    /// the listener is up, before anything is loaded.
    fn health_path(&self) -> &'static str {
        "/v1/ready"
    }

    /// The `--model` target, which is unique to the package and, for a
    /// deployment, to the capacities it sets.
    fn process_token(&self, ctx: &LaunchContext) -> String {
        model_target(ctx.model(), ctx.options)
    }

    fn launch_blocker(&self, ctx: &LaunchContext) -> Option<String> {
        let loom = ctx.model().loom()?;
        if !loom.installed {
            return Some(
                "this package is not downloaded yet; press d on the model to fetch it".into(),
            );
        }
        let preset = chosen_preset(ctx.options)?;
        if loom.presets.iter().any(|p| p.name == preset) {
            return None;
        }
        let known: Vec<&str> = loom.presets.iter().map(|p| p.name.as_str()).collect();
        Some(format!(
            "this package has no preset '{preset}' (it has: {}); fetch it with that preset or \
             pick another",
            known.join(", ")
        ))
    }

    /// Listed only where `loom-serve` is installed: unlike FastFlowLM there is
    /// no single piece of hardware whose presence makes it worth offering.
    fn listed(&self) -> bool {
        self.runtime.binary_path.is_some()
    }
}

// ---------------------------------------------------------------------------
// Packages
// ---------------------------------------------------------------------------

/// The catalog cache file, beside llmctl's other caches.
fn cache_path(ctx: &CatalogCtx) -> PathBuf {
    ctx.cache_path.parent().unwrap_or(Path::new(".")).join(catalog::CACHE_FILE)
}

/// Installed packages under `root`, then the online `entries` that are not
/// installed. An installed package that the online catalog also lists takes
/// its source from there, so it knows where an update would come from.
/// The preset the publisher starts this machine's GPU on, if the card has it;
/// else the card's own default.
fn recommended_preset(entry: &catalog::Entry, gpu: Option<&info::LocalGpu>) -> Option<String> {
    let quick_start = gpu
        .zip(entry.info.as_ref())
        .and_then(|(gpu, info)| info::device_report(info, &info::device_keys(gpu)))
        .and_then(|report| report.preset)
        .filter(|preset| {
            entry.card.pointer(&format!("/presets/{}", catalog::pointer_escape(preset))).is_some()
        });
    quick_start.or_else(|| catalog::default_preset(&entry.card))
}

/// The detail panel's lines for a package listed as `entry`.
fn details(
    entry: &catalog::Entry,
    loom: &LoomModel,
    gpu: Option<&info::LocalGpu>,
) -> Vec<super::Detail> {
    use super::{Detail, Tone};
    let mut lines = Vec::new();
    let presets: Vec<&str> = if loom.installed {
        loom.presets.iter().map(|p| p.name.as_str()).collect()
    } else {
        entry
            .card
            .get("presets")
            .and_then(Value::as_object)
            .map(|presets| presets.keys().map(String::as_str).collect())
            .unwrap_or_default()
    };
    if !presets.is_empty() {
        let label = if loom.installed { "Installed" } else { "Presets" };
        lines.push(Detail::new(label, presets.join(", "), Tone::Plain));
    }
    let Some(info) = &entry.info else { return lines };
    let report = gpu.and_then(|gpu| info::device_report(info, &info::device_keys(gpu)));
    let features = info::features(info, report.as_ref().map(|r| r.key.as_str()));
    if !features.is_empty() {
        lines.push(Detail::new("Features", features.join(" · "), Tone::Plain));
    }
    let tested = info::tested_devices(info);
    let Some(gpu) = gpu else {
        if !tested.is_empty() {
            lines.push(Detail::new("Tested on", tested.join(", "), Tone::Plain));
        }
        return lines;
    };
    let elsewhere =
        if tested.is_empty() { String::new() } else { format!("; only {}", tested.join(", ")) };
    let Some(report) = report else {
        lines.push(Detail::new("Tested", format!("not on {}{elsewhere}", gpu.gfx), Tone::Bad));
        return lines;
    };
    // A record without gates is a placeholder: its state says why.
    if !report.gated {
        let (verdict, tone) = match report.state.as_deref() {
            Some("not_a_target") => ("not a target".to_string(), Tone::Bad),
            Some("unsupported") => match report.required_bytes {
                Some(bytes) => {
                    (format!("unsupported, needs {}", crate::domain::human_size(bytes)), Tone::Bad)
                }
                None => ("unsupported".to_string(), Tone::Bad),
            },
            Some("supported") => ("supported, not measured".to_string(), Tone::Plain),
            _ => (format!("not measured{elsewhere}"), Tone::Plain),
        };
        lines.push(Detail::new("Tested", format!("{}: {verdict}", report.key), tone));
        if let Some(reason) = report.reason {
            lines.push(Detail::new("Why", reason, Tone::Plain));
        }
        return lines;
    }
    let total = report.passed + report.failed.len();
    let (verdict, tone) = if report.failed.is_empty() {
        (format!("{}: {total} gates passed", report.key), Tone::Good)
    } else {
        (
            format!(
                "{}: {} of {total} gates failed ({})",
                report.key,
                report.failed.len(),
                report.failed.join(", ")
            ),
            Tone::Bad,
        )
    };
    lines.push(Detail::new("Tested", verdict, tone));
    if let Some(bytes) = report.memory_bytes {
        lines.push(Detail::new("Memory", crate::domain::human_size(bytes), Tone::Plain));
    }
    let speeds: Vec<String> = [("decode", report.decode), ("prefill", report.prefill)]
        .into_iter()
        .filter_map(|(phase, rate)| Some(format!("{phase} {:.0} t/s", rate?)))
        .collect();
    if !speeds.is_empty() {
        lines.push(Detail::new("Measured", speeds.join(" · "), Tone::Plain));
    }
    if !loom.installed
        && presets.len() > 1
        && let Some(preset) = recommended_preset(entry, Some(gpu))
    {
        lines.push(Detail::new("Start with", preset, Tone::Plain));
    }
    lines
}

fn catalog_models(root: &Path, entries: &[catalog::Entry]) -> Vec<Model> {
    let mut models = scan(root);
    let installed: HashSet<String> =
        models.iter().filter_map(|m| m.loom().map(|l| l.package.clone())).collect();
    for model in &mut models {
        let package = model.loom().map(|l| l.package.clone()).unwrap_or_default();
        let listed = entries.iter().find(|e| format!("{}/{}", e.owner, e.repo) == package);
        if let (
            Some(entry),
            crate::domain::CatalogEntry::Model(crate::domain::ModelSource::Loom(loom)),
        ) = (listed, &mut model.entry)
        {
            loom.source = Some(entry.source.clone());
        }
    }
    for entry in entries {
        let package = format!("{}/{}", entry.owner, entry.repo);
        if installed.contains(&package) {
            continue;
        }
        let catalog_path = vec![ONLINE_GROUP.to_string(), entry.owner.clone(), entry.repo.clone()];
        let card = Card {
            card: &entry.card,
            lock: entry.lock.as_ref(),
            architecture: None,
            modified: entry.modified,
        };
        let placement = Placement {
            owner: &entry.owner,
            repo: &entry.repo,
            catalog_path,
            path: PathBuf::new(),
            catalog_dir: root.join(&entry.owner).join(&entry.repo),
        };
        if let Some(mut model) = model_from(&card, placement, false) {
            if let crate::domain::CatalogEntry::Model(crate::domain::ModelSource::Loom(loom)) =
                &mut model.entry
            {
                loom.source = Some(entry.source.clone());
            }
            models.push(model);
        }
    }
    models
}

/// Every package under `root`, found as `<owner>/<repo>/package/model.json`.
/// Each model's profile directory is created on the way, as for FastFlowLM:
/// the profile store adopts only a model whose `profiles/` exists.
fn scan(root: &Path) -> Vec<Model> {
    let mut models = Vec::new();
    for owner in sorted_dirs(root) {
        for repo in sorted_dirs(&owner) {
            let package = repo.join(PACKAGE_DIR);
            if !package.join(CARD).is_file() {
                continue;
            }
            let (Some(owner_name), Some(repo_name)) = (file_name(&owner), file_name(&repo)) else {
                continue;
            };
            match read_package(&package, &repo, &owner_name, &repo_name) {
                Some(model) => {
                    if let Err(err) = std::fs::create_dir_all(repo.join("profiles")) {
                        debug!(%err, path = %repo.display(), "could not create the profile directory");
                    }
                    models.push(model);
                }
                None => warn!(path = %package.display(), "unreadable Loom model card"),
            }
        }
    }
    models
}

fn sorted_dirs(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut dirs: Vec<PathBuf> =
        entries.filter_map(Result::ok).map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    dirs
}

fn file_name(path: &Path) -> Option<String> {
    path.file_name().map(|n| n.to_string_lossy().into_owned())
}

/// The documents describing a package: its card and lock, and what else is
/// known about it.
struct Card<'a> {
    card: &'a Value,
    lock: Option<&'a Value>,
    architecture: Option<String>,
    modified: Option<u64>,
}

/// Where a model sits: in the browser, and on disk.
struct Placement<'a> {
    owner: &'a str,
    repo: &'a str,
    catalog_path: Vec<String>,
    /// The package directory; empty for a package not yet downloaded.
    path: PathBuf,
    catalog_dir: PathBuf,
}

/// The model a package directory holds, read from its card, lock and
/// `llm_config.json`.
fn read_package(package: &Path, catalog_dir: &Path, owner: &str, repo: &str) -> Option<Model> {
    let card: Value = serde_json::from_slice(&std::fs::read(package.join(CARD)).ok()?).ok()?;
    let lock: Option<Value> = std::fs::read(package.join("model.json.lock"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let architecture = std::fs::read(package.join("llm_config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .and_then(|config| config.get("arch")?.as_str().map(str::to_string));
    let modified = std::fs::metadata(package.join(CARD))
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|since| since.as_secs());
    let mut model = model_from(
        &Card { card: &card, lock: lock.as_ref(), architecture, modified },
        Placement {
            owner,
            repo,
            catalog_path: vec![LOCAL_GROUP.into(), owner.to_string(), repo.to_string()],
            path: package.to_path_buf(),
            catalog_dir: catalog_dir.to_path_buf(),
        },
        true,
    )?;
    if lock.is_none() {
        model.size_bytes = linked_bytes(package);
    }
    if let crate::domain::CatalogEntry::Model(crate::domain::ModelSource::Loom(loom)) =
        &mut model.entry
    {
        loom.source = document_source(&card);
    }
    Some(model)
}

/// The Hub repository and revision an installed card was fetched from, which
/// `loom-fetch` records as the card's `document` origin.
fn document_source(card: &Value) -> Option<LoomSource> {
    let url = card.pointer("/origins/document/url")?.as_str()?;
    let rest = url.strip_prefix("https://huggingface.co/")?;
    let (repo, revision) = rest.split_once("/resolve/")?;
    let revision = revision.trim_end_matches('/');
    (!repo.is_empty() && !revision.is_empty())
        .then(|| LoomSource { repo: repo.into(), revision: revision.into() })
}

/// A model from a package's documents. An installed card keeps only the
/// preset it was fetched with; an online one lists them all, and its size is
/// what the preset llmctl would fetch needs.
fn model_from(documents: &Card, at: Placement, installed: bool) -> Option<Model> {
    let card = documents.card;
    let model_id = card.pointer("/model/id")?.as_str()?.to_string();
    let presets = presets(card);
    let fetched = catalog::default_preset(card);
    let service_kind = fetched
        .as_deref()
        .and_then(|preset| card.pointer(&format!("/presets/{preset}/service")))
        .and_then(Value::as_str)
        .and_then(|service| card.pointer(&format!("/services/{service}/kind")))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let files = match (documents.lock, fetched.as_deref()) {
        (Some(lock), Some(preset)) => catalog::preset_files(card, lock, preset),
        _ => Vec::new(),
    };
    let context_length = presets.iter().filter_map(|p| p.context_capacity).max();
    let package = format!("{}/{}", at.owner, at.repo);
    Some(Model {
        entry: crate::domain::CatalogEntry::Model(crate::domain::ModelSource::Loom(LoomModel {
            package: package.clone(),
            model_id,
            presets,
            service_kind: service_kind.clone(),
            installed,
            source: None,
        })),
        id: format!("loom:{package}"),
        name: at.repo.to_string(),
        path: at.path,
        shard_paths: Vec::new(),
        mtp_path: None,
        dflash_path: None,
        dflash_block_size: None,
        projector_path: None,
        has_mtp: false,
        catalog_path: at.catalog_path,
        catalog_dir: at.catalog_dir,
        size_bytes: files.iter().map(|f| f.size).sum(),
        // The weights' quantization, not a drafter's or projector's.
        quantization: files
            .iter()
            .filter(|f| f.origin.ends_with(".gguf"))
            .max_by_key(|f| f.size)
            .and_then(|f| quantization_of(&f.origin)),
        architecture: documents.architecture.clone(),
        context_length,
        modified: documents.modified,
        has_chat_template: service_kind == "text",
        runtime: NAME.to_string(),
    })
}

/// The card's presets with their execution capacities, in card order.
fn presets(card: &Value) -> Vec<LoomPreset> {
    let Some(presets) = card.get("presets").and_then(Value::as_object) else { return Vec::new() };
    presets
        .iter()
        .map(|(name, preset)| {
            let field =
                |key: &str| preset.pointer(&format!("/execution/{key}")).and_then(Value::as_u64);
            LoomPreset {
                name: name.clone(),
                context_capacity: field("context_capacity"),
                rows: field("rows"),
                prefill_capacity: field("prefill_capacity"),
                max_tokens: field("max_tokens"),
            }
        })
        .collect()
}

/// Without a lock, the size of everything the package names, links followed.
fn linked_bytes(package: &Path) -> u64 {
    walkdir::WalkDir::new(package)
        .follow_links(true)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_file())
        .filter_map(|entry| entry.metadata().ok())
        .map(|meta| meta.len())
        .sum()
}

/// The quantization a GGUF file's name carries:
/// `@checkpoint/Qwen3-0.6B-Q4_K_M.gguf` is `Q4_K_M`, and so is the first shard
/// `Qwen4-UD-Q4_K_XL-00001-of-00002.gguf` — the tag is the last name part that
/// looks like one, not merely the last part.
fn quantization_of(origin: &str) -> Option<String> {
    let stem = origin.rsplit('/').next()?.strip_suffix(".gguf")?;
    stem.rsplit(['-', '.']).find(|part| is_quant_tag(part)).map(str::to_string)
}

fn is_quant_tag(part: &str) -> bool {
    let upper = part.to_ascii_uppercase();
    let numbered = |prefix: &str| {
        upper
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
    };
    numbered("Q")
        || numbered("IQ")
        || matches!(upper.as_str(), "BF16" | "F16" | "F32" | "MXFP4" | "FP8")
}

fn is_text(model: &Model) -> bool {
    model.loom().is_some_and(|loom| loom.service_kind == "text")
}

/// The preset the profile asks for, or `None` for the card's first.
fn chosen_preset(options: &[OptionItem]) -> Option<String> {
    options
        .iter()
        .find(|o| o.spec.key == "preset")
        .map(|o| o.value.trim().to_string())
        .filter(|v| !v.is_empty() && !v.eq_ignore_ascii_case(DEFAULT))
}

/// What `--model` names: a deployment document for a text model, else the
/// package directory.
fn model_target(model: &Model, options: &[OptionItem]) -> String {
    if !is_text(model) {
        return model.path.display().to_string();
    }
    let document = deployment(model, options);
    match write_deployment(&model.catalog_dir, &document) {
        Some(path) => path.display().to_string(),
        // Serving the bare package still works; only the capacities are lost.
        None => model.path.display().to_string(),
    }
}

/// The deployment document serving `model` with `options`' capacities.
///
/// `name` is the card's `model.id`, so a request names the model exactly as it
/// would without a deployment. `preset` is always explicit: a card with several
/// presets refuses a deployment that leaves it open.
pub fn deployment(model: &Model, options: &[OptionItem]) -> Value {
    let loom = model.loom();
    let preset = chosen_preset(options)
        .or_else(|| loom.and_then(|l| l.presets.first()).map(|p| p.name.clone()));
    let mut definition = serde_json::Map::new();
    definition.insert("kind".into(), Value::from("text"));
    for opt in options {
        let Some(field) = opt.spec.cli.strip_prefix(DEFINITION) else { continue };
        if SCHEMA.matching_omit_token(opt.spec.key, &opt.value).is_some() {
            continue;
        }
        if let Ok(number) = opt.value.parse::<u64>() {
            definition.insert(field.into(), Value::from(number));
        }
    }
    let mut reference = serde_json::Map::new();
    reference.insert("path".into(), Value::from(model.path.join(CARD).display().to_string()));
    if let Some(preset) = preset {
        reference.insert("preset".into(), Value::from(preset));
    }
    serde_json::json!({
        "name": loom.map(|l| l.model_id.clone()).unwrap_or_else(|| model.name.clone()),
        "model": Value::Object(reference),
        "definition": Value::Object(definition),
    })
}

/// Write `document` under `catalog_dir/serve/`, named by its content so that a
/// running session's file is never rewritten under it, and return its path.
fn write_deployment(catalog_dir: &Path, document: &Value) -> Option<PathBuf> {
    let text = serde_json::to_string_pretty(document).ok()?;
    let dir = catalog_dir.join(SERVE_DIR);
    let path = dir.join(format!("{}.json", fnv(text.as_bytes())));
    if std::fs::read(&path).is_ok_and(|existing| existing == text.as_bytes()) {
        return Some(path);
    }
    let written = std::fs::create_dir_all(&dir).and_then(|()| {
        let scratch = path.with_extension("json.tmp");
        std::fs::write(&scratch, &text)?;
        std::fs::rename(&scratch, &path)
    });
    match written {
        Ok(()) => Some(path),
        Err(err) => {
            warn!(%err, path = %path.display(), "could not write the Loom deployment document");
            None
        }
    }
}

/// 64-bit FNV-1a, as hex: a stable name for a document's content.
fn fnv(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    format!("{hash:016x}")
}

// ---------------------------------------------------------------------------
// `loom-serve` CLI plumbing
// ---------------------------------------------------------------------------

/// `loom-serve --version` prints `loom-serve 0.3.0 (commit …)`; a distrobox
/// wrapper may print a container banner first.
fn query_version(binary: &Path) -> Option<String> {
    let output = ProcCommand::new(binary).arg("--version").output().ok()?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    parse_version(&text)
}

fn parse_version(text: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let rest = line.trim().strip_prefix("loom-serve ")?;
        let version = rest.split_whitespace().next()?;
        version.starts_with(|c: char| c.is_ascii_digit()).then(|| version.to_string())
    })
}

// ---------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------

/// How long one telemetry request may take.
const TELEMETRY_TIMEOUT: Duration = Duration::from_millis(1500);

/// One telemetry round against a session's server, on a worker thread.
///
/// Until the model is ready, `/v1/status` is read: it is the only place a
/// registration that failed after startup shows (the process stays up, and
/// `/v1/ready` answers 503 forever). Once ready, the model's `/logz` is read
/// from the last cursor on.
pub fn poll_telemetry(host: &str, port: u16, state: &mut TelemetryState) -> Vec<Event> {
    let Some(model) = state.model.clone() else {
        let Some((200, body)) =
            crate::session::health::get(host, port, "/v1/status", &[], TELEMETRY_TIMEOUT)
        else {
            return Vec::new();
        };
        return read_status(&body, state);
    };
    let mut headers = vec![("X-Loom-Model", model.as_str())];
    let cursor = state.cursor.clone();
    if let Some(cursor) = cursor.as_deref() {
        headers.push(("X-Loom-Cursor", cursor));
    }
    match crate::session::health::get(host, port, "/logz", &headers, TELEMETRY_TIMEOUT) {
        Some((200, body)) => read_logz(&body, state),
        // The model went away (a server restarted under the same port, say):
        // learn it again from the status.
        Some((404, _)) => {
            *state = TelemetryState::default();
            Vec::new()
        }
        _ => Vec::new(),
    }
}

/// Read `/v1/status`: a failed registration, or the ready model to follow and
/// the context it was given.
pub fn read_status(body: &str, state: &mut TelemetryState) -> Vec<Event> {
    let Ok(status) = serde_json::from_str::<Value>(body) else { return Vec::new() };
    let Some(models) = status.get("data").and_then(Value::as_array) else { return Vec::new() };
    let mut events = Vec::new();
    for model in models {
        let registration = model.pointer("/loom/registration").and_then(Value::as_str);
        match registration {
            Some("failed") => {
                let message = model
                    .pointer("/loom/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("the model failed to register");
                events.push(Event::Failed(message.to_string()));
            }
            Some("ready") => {
                if let Some(id) = model.get("id").and_then(Value::as_str) {
                    state.model = Some(id.to_string());
                }
                if let Some(size) = model.get("context_length").and_then(Value::as_u64) {
                    events.push(Event::Context(Reading::Size(size)));
                }
            }
            _ => {}
        }
    }
    events
}

/// Read a batch of a model's `/logz` records.
///
/// Three kinds of record matter, each for what it alone states reliably:
///
/// * `request_stats` is the server's own summary of a finished request — its
///   time to first token, its whole duration and its token counts — written
///   once, after the request's last step, so the ring overflowing between
///   polls cannot lose it. Each becomes the request's measurement.
/// * `counters` is a snapshot taken as the batch is served, so requests
///   received minus requests finished says whether one is running *now*. The
///   record ring lags it: steps of a request that has just finished can still
///   arrive after its counters say so, and must not revive it.
/// * `epoch` records time each scheduling step (`model_ns` for
///   `prefill_tokens` or `decode_tokens`). The ring keeps 128 records, a
///   fraction of a second of decoding, so a batch holds only the latest steps:
///   enough for the current rate, not for totals.
pub fn read_logz(body: &str, state: &mut TelemetryState) -> Vec<Event> {
    let mut events = Vec::new();
    // This batch's prefill and decode steps: (tokens, model nanoseconds).
    let mut batch = [(0u64, 0u64); 2];
    let mut last_phase = None;
    let mut snapshot = None;
    for line in body.lines() {
        let Ok(record) = serde_json::from_str::<Value>(line) else { continue };
        let field = |key: &str| record.get(key).and_then(Value::as_u64).unwrap_or(0);
        match record.get("event").and_then(Value::as_str) {
            Some("epoch") => {
                let (prefill, decode, ns) =
                    (field("prefill_tokens"), field("decode_tokens"), field("model_ns"));
                // A mixed step's time cannot be split; it counts as prefill,
                // the phase a newly arrived request is in.
                let (phase, tokens) = if prefill > 0 { (0, prefill) } else { (1, decode) };
                if tokens > 0 && ns > 0 {
                    batch[phase].0 += tokens;
                    batch[phase].1 += ns;
                    last_phase = Some(phase);
                }
            }
            Some("request_stats") => events.extend(request_summary(&record)),
            Some("counters") => {
                let Some(values) = record.get("values") else { continue };
                let count = |key: &str| values.get(key).and_then(Value::as_u64).unwrap_or(0);
                let finished =
                    count("completed") + count("failed") + count("cancelled") + count("rejected");
                snapshot =
                    Some((count("requests").saturating_sub(finished), count("output_tokens")));
            }
            Some("cursor") => {
                if let Some(cursor) = record.get("value").and_then(Value::as_str) {
                    state.cursor = Some(cursor.to_string());
                }
            }
            _ => {}
        }
    }
    match snapshot {
        Some((0, output)) => {
            state.output_base = Some(output);
            events.push(Event::End);
        }
        Some((_, output)) => {
            let base = *state.output_base.get_or_insert(output.saturating_sub(batch[1].0));
            if let Some(phase) = last_phase {
                let (tokens, ns) = batch[phase];
                events.push(Event::Live(Live {
                    phase: if phase == 0 { Phase::Prefill } else { Phase::Decode },
                    tokens: (phase == 1).then(|| output.saturating_sub(base)),
                    rate: Some(tokens as f64 / (ns as f64 / 1e9)),
                    progress: None,
                    slot: None,
                    until_done: false,
                }));
            }
        }
        None => {}
    }
    events
}

/// A finished request's measurements from its `request_stats` record.
///
/// The prompt is the request's input less what it generated (Loom counts each
/// generated token as input to the next step), read over the time to the first
/// token; the rest of the output over the remaining time, queueing excluded.
fn request_summary(record: &Value) -> Vec<Event> {
    let ns = |key: &str| record.get(key).and_then(Value::as_u64).unwrap_or(0);
    let count = |key: &str| {
        record.pointer(&format!("/counters/{key}")).and_then(Value::as_u64).unwrap_or(0)
    };
    let (input, output) = (count("input_tokens"), count("output_tokens"));
    let (first, total) = (ns("first_token_ns"), ns("duration_ns"));
    let mut events = Vec::new();
    let prompt = input.saturating_sub(output);
    if prompt > 0 && first > 0 {
        events.push(Event::Sample(Sample {
            phase: Phase::Prefill,
            tokens: prompt,
            seconds: first as f64 / 1e9,
            slot: None,
        }));
    }
    let decode_ns = total.saturating_sub(first).saturating_sub(ns("queue_ns"));
    if output > 1 && decode_ns > 0 {
        events.push(Event::Sample(Sample {
            phase: Phase::Decode,
            tokens: output - 1,
            seconds: decode_ns as f64 / 1e9,
            slot: None,
        }));
    }
    if let Some(position) = record.get("position").and_then(Value::as_u64).filter(|p| *p > 0) {
        events.push(Event::Context(Reading::Used(position)));
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::OptionItem;

    fn temp_dir(tag: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|since| since.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("llmctl-loom-{tag}-{nonce}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    const CARD_JSON: &str = r#"{
      "schema_version": 1,
      "model": {"id": "Qwen/Qwen3-0.6B", "name": "Qwen3-0.6B (Loom port, GGUF)"},
      "services": {"chat": {"kind": "text", "version": 1}},
      "presets": {
        "chat": {"service": "chat", "variant": "gguf",
                 "execution": {"rows": 4, "context_capacity": 40960,
                               "prefill_capacity": 1024, "max_tokens": 4096}}
      }
    }"#;

    const LOCK_JSON: &str = r#"{"files": [
      {"origin": "@checkpoint/Qwen3-0.6B-Q4_K_M.gguf", "size": 396705472},
      {"origin": "tokenizer.json", "size": 5969576}
    ]}"#;

    /// A package installed the way `loom-fetch --output` leaves it.
    fn install(root: &Path, owner: &str, repo: &str) -> PathBuf {
        let package = root.join(owner).join(repo).join(PACKAGE_DIR);
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(package.join(CARD), CARD_JSON).unwrap();
        std::fs::write(package.join("model.json.lock"), LOCK_JSON).unwrap();
        std::fs::write(package.join("llm_config.json"), r#"{"arch": "qwen3"}"#).unwrap();
        package
    }

    fn model_in(root: &Path) -> Model {
        install(root, "loom-fun", "unsloth-Qwen3-0.6B-loom");
        scan(root).remove(0)
    }

    fn opt(key: &str, value: &str) -> OptionItem {
        OptionItem {
            spec: SCHEMA.spec(key).unwrap(),
            value: value.into(),
            default: value.into(),
            range: None,
        }
    }

    fn defaults() -> Vec<OptionItem> {
        SPECS
            .iter()
            .map(|spec| {
                let value = omit_token(spec.key).unwrap_or(spec.default);
                opt(spec.key, value)
            })
            .collect()
    }

    fn with(mut options: Vec<OptionItem>, key: &str, value: &str) -> Vec<OptionItem> {
        options.retain(|o| o.spec.key != key);
        options.push(opt(key, value));
        options
    }

    #[test]
    fn a_package_is_read_from_its_card_lock_and_config() {
        let root = temp_dir("scan");
        let model = model_in(&root);
        let loom = model.loom().unwrap();
        assert_eq!(loom.package, "loom-fun/unsloth-Qwen3-0.6B-loom");
        assert_eq!(loom.model_id, "Qwen/Qwen3-0.6B");
        assert_eq!(loom.service_kind, "text");
        assert_eq!(loom.presets.len(), 1);
        assert_eq!(model.catalog_path, ["local", "loom-fun", "unsloth-Qwen3-0.6B-loom"]);
        assert_eq!(model.profile_key(), "loom:loom-fun/unsloth-Qwen3-0.6B-loom");
        assert_eq!(model.context_length, Some(40960));
        assert_eq!(model.size_bytes, 396705472 + 5969576);
        assert_eq!(model.quantization.as_deref(), Some("Q4_K_M"));
        assert_eq!(model.architecture.as_deref(), Some("qwen3"));
        assert!(model.catalog_dir.join("profiles").is_dir(), "profiles are materialized");
        assert!(model.has_chat_template);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_directory_without_a_card_is_not_a_package() {
        let root = temp_dir("nocard");
        std::fs::create_dir_all(root.join("acme/half-fetched/package")).unwrap();
        std::fs::create_dir_all(root.join("acme/other")).unwrap();
        assert!(scan(&root).is_empty());
        assert!(scan(&root.join("missing")).is_empty());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_text_launch_serves_a_deployment_with_only_the_capacities_set() {
        let root = temp_dir("deploy");
        let model = model_in(&root);
        let options = with(defaults(), "context", "8192");
        let ctx = LaunchContext::new("/bin/loom-serve", &model, &options).unwrap();
        let argv = backend().build_command(&ctx).argv;
        assert_eq!(argv[0], "/bin/loom-serve");
        assert_eq!(argv[1], "--device=amdgpu");
        assert_eq!(argv[2], "--listen=127.0.0.1:8080");
        let target = argv[3].strip_prefix("--model=").unwrap();
        assert!(target.starts_with(&model.catalog_dir.join("serve").display().to_string()));
        assert_eq!(argv.len(), 4, "options at 'default' stay off the command line: {argv:?}");

        let document: Value = serde_json::from_slice(&std::fs::read(target).unwrap()).unwrap();
        assert_eq!(document["name"], "Qwen/Qwen3-0.6B");
        assert_eq!(document["model"]["preset"], "chat", "the card's first preset, named");
        assert_eq!(
            document["model"]["path"],
            model.path.join("model.json").display().to_string().as_str()
        );
        assert_eq!(
            document["definition"],
            serde_json::json!({"kind": "text", "context_capacity": 8192})
        );

        let backend = backend();
        assert_eq!(backend.process_token(&ctx), target, "the token is the served target");
        let again = backend.build_command(&ctx).argv;
        assert_eq!(again[3], argv[3], "the same capacities name the same document");
        let other = with(options.clone(), "rows", "2");
        let ctx = LaunchContext::new("/bin/loom-serve", &model, &other).unwrap();
        assert_ne!(backend.build_command(&ctx).argv[3], argv[3]);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn flags_are_spelled_with_an_equals_sign() {
        let root = temp_dir("flags");
        let model = model_in(&root);
        let options =
            with(with(with(defaults(), "device", "xdna"), "pool-backing", "fixed"), "workers", "4");
        let ctx = LaunchContext::new("loom-serve", &model, &options).unwrap();
        let backend = backend();
        let argv = backend.build_command(&ctx).argv;
        assert!(argv.contains(&"--device=xdna".to_string()));
        assert!(argv.contains(&"--pool_backing=fixed".to_string()));
        assert!(argv.contains(&"--workers=4".to_string()));
        assert!(argv.iter().all(|a| a == "loom-serve" || a.contains('=')), "{argv:?}");
        assert_eq!(backend.device_label(&options).as_deref(), Some("NPU"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn the_npu_gets_fixed_pools_unless_the_profile_says_otherwise() {
        let root = temp_dir("npu");
        let model = model_in(&root);
        let argv = |options: &[OptionItem]| {
            let ctx = LaunchContext::new("loom-serve", &model, options).unwrap();
            backend().build_command(&ctx).argv
        };
        let fixed = "--pool_backing=fixed".to_string();
        assert!(!argv(&defaults()).iter().any(|a| a.starts_with("--pool_backing")));
        let npu = argv(&with(defaults(), "device", "xdna"));
        assert_eq!(npu.iter().filter(|a| **a == fixed).count(), 1);
        let elastic = with(with(defaults(), "device", "xdna"), "pool-backing", "elastic");
        assert!(argv(&elastic).contains(&"--pool_backing=elastic".to_string()));
        assert!(!argv(&elastic).contains(&fixed));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_non_text_package_is_served_whole_with_its_preset() {
        let root = temp_dir("embed");
        let mut model = model_in(&root);
        if let crate::domain::CatalogEntry::Model(crate::domain::ModelSource::Loom(loom)) =
            &mut model.entry
        {
            loom.service_kind = "embedding".into();
            loom.presets[0].name = "embedding".into();
        }
        let options = with(defaults(), "preset", "embedding");
        let ctx = LaunchContext::new("loom-serve", &model, &options).unwrap();
        let backend = backend();
        let argv = backend.build_command(&ctx).argv;
        assert_eq!(argv[3], format!("--model={}", model.path.display()));
        assert_eq!(argv[4], "--preset=embedding");
        assert!(!model.catalog_dir.join("serve").exists(), "no deployment for a non-text model");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn an_unknown_preset_blocks_the_launch() {
        let root = temp_dir("preset");
        let model = model_in(&root);
        let backend = backend();
        let options = with(defaults(), "preset", "vision");
        let ctx = LaunchContext::new("loom-serve", &model, &options).unwrap();
        let blocker = backend.launch_blocker(&ctx).unwrap();
        assert!(blocker.contains("'vision'") && blocker.contains("chat"), "{blocker}");
        let options = with(defaults(), "preset", "chat");
        let ctx = LaunchContext::new("loom-serve", &model, &options).unwrap();
        assert_eq!(backend.launch_blocker(&ctx), None);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn context_is_capped_at_the_cards_largest_preset() {
        let root = temp_dir("clamp");
        let model = model_in(&root);
        let backend = backend();
        assert_eq!(backend.clamp_to_model("context", "131072".into(), &model), "40960");
        assert_eq!(backend.clamp_to_model("context", "8192".into(), &model), "8192");
        assert_eq!(backend.clamp_to_model("context", DEFAULT.into(), &model), DEFAULT);
        let spec = SCHEMA.spec("context").unwrap();
        assert!(backend.effective_kind(spec, &model).validate("40961").is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn all_resolved_defaults_pass_launch_validation() {
        let root = temp_dir("validate");
        let model = model_in(&root);
        let backend = backend();
        let defaults = crate::config::Defaults { host: "127.0.0.1".into(), port: 8000 };
        let options: Vec<OptionItem> = SPECS
            .iter()
            .map(|spec| opt(spec.key, &backend.spec_default(spec, &model, &defaults)))
            .collect();
        crate::profiles::validate_options(&backend, &model, &options).unwrap();
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn the_version_line_is_found_behind_a_container_banner() {
        let text = "Starting container...  [ OK ]\nloom-serve 0.3.0 (commit e2c41a7)\n";
        assert_eq!(parse_version(text).as_deref(), Some("0.3.0"));
        assert_eq!(parse_version("loom-serve: command not found"), None);
    }

    fn backend() -> LoomBackend {
        LoomBackend {
            runtime: runtime(),
            hub_authors: Vec::new(),
            started: AtomicBool::new(true),
            entries: Mutex::default(),
        }
    }

    fn online_entry(owner: &str, repo: &str) -> catalog::Entry {
        catalog::Entry {
            owner: owner.into(),
            repo: repo.into(),
            source: LoomSource { repo: format!("{owner}/{repo}"), revision: "abc".into() },
            card: serde_json::from_str(CARD_JSON).unwrap(),
            lock: Some(serde_json::from_str(LOCK_JSON).unwrap()),
            info: None,
            description: None,
            modified: Some(1),
        }
    }

    /// The Qwen4 card's shape: a portable preset and one for the R9700, with
    /// `info.json` records for both devices.
    fn two_preset_entry() -> catalog::Entry {
        let mut entry = online_entry("loom-fun", "Qwen-Qwen4-35B-A3B-loom");
        let chat = entry.card["presets"]["chat"].clone();
        entry.card["presets"]["chat-r9700"] = chat;
        entry.info = Some(serde_json::json!({
            "card": {"features": {"tool_calling": {"status": "yes", "value": null}}},
            "devices": {
                "radeon-r9700": {
                    "gates": {"golden": {"status": "pass"}},
                    "quick_start": {"preset": "chat-r9700"}
                },
                "strix-halo": {
                    "gates": {"golden": {"status": "pass"}, "agent": {"status": "fail"}},
                    "memory_bytes": 45_000_000_000u64,
                    "quick_start": {"preset": "chat"},
                    "performance": {"sessions": [{"metrics": {"decode": {"loom": 75.6}}}]}
                }
            }
        }));
        entry
    }

    fn gpu(gfx: &str, gb: u64) -> info::LocalGpu {
        info::LocalGpu { gfx: gfx.into(), memory_bytes: gb << 30 }
    }

    #[test]
    fn identical_repo_names_from_different_publishers_install_separately() {
        let root = Path::new("/models/loom");
        let entries = [online_entry("first", "shared"), online_entry("second", "shared")];
        let models = catalog_models(root, &entries);
        assert_eq!(models.len(), 2);
        for (model, owner) in models.iter().zip(["first", "second"]) {
            assert_eq!(model.catalog_path, ["online", owner, "shared"]);
            assert_eq!(model.catalog_dir, root.join(owner).join("shared"));
            assert_eq!(
                model.loom().unwrap().source.as_ref().unwrap().repo,
                format!("{owner}/shared")
            );
        }
    }

    #[test]
    fn the_recommended_preset_is_the_quick_start_for_this_gpu() {
        let entry = two_preset_entry();
        let preset = |gpu: Option<&info::LocalGpu>| recommended_preset(&entry, gpu);
        assert_eq!(preset(Some(&gpu("gfx1201", 32))).as_deref(), Some("chat-r9700"));
        assert_eq!(preset(Some(&gpu("gfx1151", 124))).as_deref(), Some("chat"));
        assert_eq!(preset(Some(&gpu("gfx1150", 16))).as_deref(), Some("chat"), "untested: default");
        assert_eq!(preset(None).as_deref(), Some("chat"));
    }

    #[test]
    fn the_details_report_this_gpus_gates() {
        let entry = two_preset_entry();
        let model = catalog_models(Path::new("/nowhere"), std::slice::from_ref(&entry)).remove(0);
        let loom = model.loom().unwrap();
        let text = |details: Vec<super::super::Detail>| {
            details.into_iter().map(|d| format!("{}: {}", d.label, d.value)).collect::<Vec<_>>()
        };
        assert_eq!(
            text(details(&entry, loom, Some(&gpu("gfx1151", 124)))),
            [
                "Presets: chat, chat-r9700",
                "Features: tools",
                "Tested: strix-halo: 1 of 2 gates failed (agent)",
                "Memory: 41.9 GB",
                "Measured: decode 76 t/s",
                "Start with: chat",
            ]
        );
        assert_eq!(
            text(details(&entry, loom, Some(&gpu("gfx1150", 16))))[2],
            "Tested: not on gfx1150; only radeon-r9700, strix-halo"
        );
        assert_eq!(text(details(&entry, loom, None))[2], "Tested on: radeon-r9700, strix-halo");

        let mut placeholders = entry.clone();
        let devices = &mut placeholders.info.as_mut().unwrap()["devices"];
        devices["gfx1201-16gb"] = serde_json::json!({"state": "not_measured"});
        devices["radeon-r9700"] =
            serde_json::json!({"state": "not_a_target", "reason": "no RDNA4 kernels"});
        let shown = |gpu: &info::LocalGpu| text(details(&placeholders, loom, Some(gpu)));
        assert_eq!(
            shown(&gpu("gfx1201", 16))[2],
            "Tested: gfx1201-16gb: not measured; only strix-halo",
            "a record without gates is not a pass"
        );
        assert_eq!(
            shown(&gpu("gfx1201", 32))[2..],
            ["Tested: radeon-r9700: not a target", "Why: no RDNA4 kernels"]
        );
    }

    #[test]
    fn the_quantization_is_found_in_shard_and_plain_names() {
        assert_eq!(
            quantization_of("@checkpoint/Qwen3-0.6B-Q4_K_M.gguf").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(
            quantization_of("@c/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf").as_deref(),
            Some("Q4_K_XL")
        );
        assert_eq!(quantization_of("@c/Ornith-122B-f16.gguf").as_deref(), Some("f16"));
        assert_eq!(quantization_of("@c/mmproj-model.gguf"), None);
        assert_eq!(quantization_of("tokenizer.json"), None);
    }

    #[test]
    fn online_packages_are_listed_until_installed() {
        let root = temp_dir("online");
        install(&root, "loom-fun", "installed-loom");
        let entries =
            [online_entry("loom-fun", "installed-loom"), online_entry("loom-fun", "remote-loom")];
        let models = catalog_models(&root, &entries);
        assert_eq!(models.len(), 2, "the installed one is listed once, under local");

        let local = &models[0];
        assert_eq!(local.catalog_path[0], "local");
        let source = local.loom().unwrap().source.clone();
        assert_eq!(
            source,
            Some(LoomSource { repo: "loom-fun/installed-loom".into(), revision: "abc".into() })
        );

        let remote = &models[1];
        assert_eq!(remote.catalog_path, ["online", "loom-fun", "remote-loom"]);
        assert!(!remote.loom().unwrap().installed);
        assert_eq!(remote.path, PathBuf::new());
        assert_eq!(remote.catalog_dir, root.join("loom-fun/remote-loom"));
        assert_eq!(remote.size_bytes, 396705472 + 5969576);
        assert_eq!(remote.profile_key(), "loom:loom-fun/remote-loom", "profiles survive install");

        let backend = backend();
        assert!(backend.deletion(remote, &models).is_none());
        let options = defaults();
        let ctx = LaunchContext::new("loom-serve", remote, &options).unwrap();
        assert!(backend.launch_blocker(&ctx).unwrap().contains("press d"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn deleting_a_package_removes_it_and_its_deployments_but_not_its_profiles() {
        let root = temp_dir("delete");
        let package = install(&root, "loom-fun", "pkg");
        let model = scan(&root).remove(0);
        std::fs::create_dir_all(model.catalog_dir.join(SERVE_DIR)).unwrap();
        let plan = backend().deletion(&model, std::slice::from_ref(&model)).unwrap();
        assert_eq!(plan.trees, [package.clone(), model.catalog_dir.join(SERVE_DIR)]);
        plan.execute().unwrap();
        assert!(!package.exists());
        assert!(model.catalog_dir.join("profiles").is_dir());
        assert!(scan(&root).is_empty());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn an_installed_card_names_the_hub_revision_it_came_from() {
        let card = serde_json::json!({"origins": {"document": {"kind": "url",
            "url": "https://huggingface.co/loom-fun/x-loom/resolve/7a98/"}}});
        assert_eq!(
            document_source(&card),
            Some(LoomSource { repo: "loom-fun/x-loom".into(), revision: "7a98".into() })
        );
        assert_eq!(document_source(&serde_json::json!({})), None);
    }

    fn runtime() -> Runtime {
        Runtime {
            name: NAME.into(),
            description: String::new(),
            version: None,
            binary_path: Some("/bin/loom-serve".into()),
            bench_path: None,
            formats: Vec::new(),
            devices: Vec::new(),
        }
    }

    #[test]
    fn a_failed_registration_is_reported_with_looms_reason() {
        let mut state = TelemetryState::default();
        let body = r#"{"data":[{"id":"Qwen/Qwen3-0.6B","loom":{"registration":"failed",
            "error":{"code":3,"message":"llm requires … a context of at most 40960"}}}]}"#;
        let events = read_status(body, &mut state);
        assert!(matches!(&events[..], [Event::Failed(m)] if m.contains("at most 40960")));
        assert_eq!(state.model, None);

        let preparing = r#"{"data":[{"id":"m","loom":{"registration":"preparing"}}]}"#;
        assert!(read_status(preparing, &mut state).is_empty());
        let ready =
            r#"{"data":[{"id":"m","context_length":8192,"loom":{"registration":"ready"}}]}"#;
        assert!(matches!(
            &read_status(ready, &mut state)[..],
            [Event::Context(Reading::Size(8192))]
        ));
        assert_eq!(state.model.as_deref(), Some("m"));
    }

    fn epoch(prefill: u64, decode: u64, ns: u64) -> String {
        format!(
            r#"{{"event":"epoch","prefill_tokens":{prefill},"decode_tokens":{decode},"model_ns":{ns}}}"#
        )
    }

    fn counters(requests: u64, completed: u64, output: u64) -> String {
        format!(
            r#"{{"event":"counters","values":{{"requests":{requests},"completed":{completed},"failed":0,"cancelled":0,"rejected":0,"output_tokens":{output}}}}}"#
        )
    }

    fn live(events: &[Event]) -> Vec<Live> {
        events
            .iter()
            .filter_map(|e| match e {
                Event::Live(live) => Some(*live),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_running_request_reads_as_its_latest_steps_rate() {
        let mut state = TelemetryState::default();
        let idle =
            [counters(3, 3, 900), r#"{"event":"cursor","value":"id:1:9"}"#.into()].join("\n");
        assert_eq!(read_logz(&idle, &mut state), vec![Event::End]);
        assert_eq!(state.cursor.as_deref(), Some("id:1:9"));

        // A prompt of 100 tokens in 50 ms.
        let reading = [epoch(100, 0, 50_000_000), counters(4, 3, 901)].join("\n");
        let events = live(&read_logz(&reading, &mut state));
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].phase, Phase::Prefill);
        assert!((events[0].rate.unwrap() - 2000.0).abs() < 1e-6);

        // Two decode steps of 4 ms each; 11 tokens out since the request began.
        let decoding =
            [epoch(0, 1, 4_000_000), epoch(0, 1, 4_000_000), counters(4, 3, 911)].join("\n");
        let events = live(&read_logz(&decoding, &mut state));
        assert_eq!(events[0].phase, Phase::Decode);
        assert!((events[0].rate.unwrap() - 250.0).abs() < 1e-6);
        assert_eq!(events[0].tokens, Some(11));
    }

    #[test]
    fn steps_that_arrive_after_the_request_finished_do_not_revive_it() {
        let mut state = TelemetryState { output_base: Some(900), ..TelemetryState::default() };
        let late =
            [epoch(0, 1, 4_000_000), epoch(0, 1, 4_000_000), counters(4, 4, 1200)].join("\n");
        assert_eq!(read_logz(&late, &mut state), vec![Event::End]);
        assert_eq!(state.output_base, Some(1200), "the next request counts from here");
    }

    #[test]
    fn a_finished_request_is_measured_from_its_own_summary() {
        let mut state = TelemetryState::default();
        // Recorded from loom-serve 0.3.0: a 16-token prompt, 300 tokens out.
        let stats = r#"{"event":"request_stats","request":3,"position":316,"queue_ns":3532563,"first_token_ns":6663553,"duration_ns":1063023109,"finish_reason":"length","counters":{"requests":1,"completed":1,"input_tokens":316,"output_tokens":300}}"#;
        let events = read_logz(&[stats.to_string(), counters(4, 4, 1200)].join("\n"), &mut state);
        let samples: Vec<Sample> = events
            .iter()
            .filter_map(|e| match e {
                Event::Sample(sample) => Some(*sample),
                _ => None,
            })
            .collect();
        assert_eq!(samples.len(), 2, "{events:?}");
        assert_eq!((samples[0].phase, samples[0].tokens), (Phase::Prefill, 16));
        assert_eq!((samples[1].phase, samples[1].tokens), (Phase::Decode, 299));
        let decode = samples[1].rate().unwrap();
        assert!((decode - 284.0).abs() < 0.1, "{decode}");
        assert!(events.contains(&Event::Context(Reading::Used(316))));
        assert_eq!(events.last(), Some(&Event::End));
    }

    /// Serves a real package on the GPU and reads its telemetry. Needs an
    /// installed `loom-serve`, an AMD GPU, and the Qwen3-0.6B package under
    /// `~/.config/llmctl/models/loom/loom-fun/unsloth-Qwen3-0.6B-loom/package`.
    #[test]
    #[ignore = "needs loom-serve, an AMD GPU and an installed Qwen3-0.6B package"]
    fn serves_a_package_and_reads_its_telemetry() {
        let backend = LoomBackend::discover(&LoomConfig::default());
        let binary = backend.runtime.binary_path.clone().expect("loom-serve on PATH");
        let root =
            directories::BaseDirs::new().unwrap().home_dir().join(".config/llmctl/models/loom");
        let model = scan(&root)
            .into_iter()
            .find(|m| m.loom().unwrap().package == "loom-fun/unsloth-Qwen3-0.6B-loom")
            .expect("the Qwen3-0.6B package installed");
        let options = with(with(defaults(), "port", "18099"), "context", "8192");
        let binary = binary.display().to_string();
        let ctx = LaunchContext::new(&binary, &model, &options).unwrap();
        let argv = backend.build_command(&ctx).argv;
        let mut child = std::process::Command::new(&argv[0])
            .args(&argv[1..])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();

        let mut state = TelemetryState::default();
        let deadline = std::time::Instant::now() + Duration::from_secs(120);
        let mut size = None;
        while state.model.is_none() && std::time::Instant::now() < deadline {
            for event in poll_telemetry("127.0.0.1", 18099, &mut state) {
                match event {
                    Event::Context(Reading::Size(s)) => size = Some(s),
                    Event::Failed(message) => panic!("registration failed: {message}"),
                    _ => {}
                }
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        assert_eq!(size, Some(8192), "the deployment's context applies");
        assert_eq!(
            crate::session::health::probe("127.0.0.1", 18099, backend.health_path()),
            crate::session::health::Health::Ready
        );
        poll_telemetry("127.0.0.1", 18099, &mut state); // the baseline

        let reply = std::process::Command::new("curl")
            .args(["-s", "http://127.0.0.1:18099/v1/chat/completions", "--json"])
            .arg(r#"{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Hi"}],"max_tokens":32}"#)
            .output()
            .unwrap();
        assert!(String::from_utf8_lossy(&reply.stdout).contains("chat.completion"));
        let mut events = Vec::new();
        for _ in 0..20 {
            events.extend(poll_telemetry("127.0.0.1", 18099, &mut state));
            if events.iter().any(|e| matches!(e, Event::End)) {
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        // The child may be a wrapper (a distrobox export); stop the real server.
        let token = backend.process_token(&ctx);
        if let Some(pid) = crate::session::proc::find_server(&binary, &token, 18099) {
            unsafe { libc::kill(pid, libc::SIGTERM) };
        }
        let _ = child.wait();
        assert!(
            events.iter().any(|e| matches!(e, Event::Sample(s) if s.phase == Phase::Decode)),
            "{events:?}"
        );
    }
}
