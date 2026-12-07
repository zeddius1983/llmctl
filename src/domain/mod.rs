//! Core domain types shared across the app. Pure data, no I/O.

pub mod options;
mod wire;

use std::path::PathBuf;
use wire::ModelFile;

use serde::{Deserialize, Serialize};

/// A discovered inference backend.
#[derive(Debug, Clone)]
pub struct Runtime {
    pub name: String,
    #[allow(dead_code)] // shown in the runtime detail view (Phase 1)
    pub description: String,
    pub version: Option<String>,
    pub binary_path: Option<PathBuf>,
    pub bench_path: Option<PathBuf>,
    pub formats: Vec<String>,
    /// Device identifiers reported by the runtime (for example ROCm0 or Vulkan0).
    pub devices: Vec<String>,
}

/// Shared catalog metadata with an explicit directory or model payload.
/// The wire representation stays compatible with older scan caches.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "ModelFile", into = "ModelFile")]
pub struct Model {
    pub entry: CatalogEntry,
    /// Stable catalog identity, distinct from the display filename.
    #[serde(default)]
    pub id: String,
    pub name: String,
    pub path: PathBuf,
    /// All physical shards (one entry for a non-split model).
    #[serde(default)]
    pub shard_paths: Vec<PathBuf>,
    /// A same-directory `mtp-*.gguf` sidecar paired with this base model.
    /// llama.cpp loads it as a speculative draft model, never as a standalone
    /// model.
    #[serde(default)]
    pub mtp_path: Option<PathBuf>,
    /// A same-directory `dflash-*.gguf` sidecar paired with this base model.
    /// llama.cpp loads it as the draft model for `--spec-type draft-dflash`,
    /// never as a standalone model.
    #[serde(default)]
    pub dflash_path: Option<PathBuf>,
    /// The drafter's trained block size (`dflash.block_size`): the most tokens
    /// it can emit per pass, and the value llama.cpp clamps
    /// `--spec-draft-n-max` to. Known only once the drafter is on disk.
    #[serde(default)]
    pub dflash_block_size: Option<u64>,
    /// A compatible multimodal projector sidecar. The projector encodes image
    /// or audio inputs for the base model and is never launched by itself.
    #[serde(default)]
    pub projector_path: Option<PathBuf>,
    /// Whether the base GGUF itself contains Multi-Token Prediction heads.
    #[serde(default)]
    pub has_mtp: bool,
    /// Source/provider/repository/artifact path shown by the model browser.
    #[serde(default)]
    pub catalog_path: Vec<String>,
    /// Managed catalog leaf containing the manifest, symlink, and profiles.
    #[serde(default)]
    pub catalog_dir: PathBuf,
    pub size_bytes: u64,
    pub quantization: Option<String>,
    pub architecture: Option<String>,
    pub context_length: Option<u64>,
    /// Last-modified time, seconds since the Unix epoch (cache invalidation).
    pub modified: Option<u64>,
    pub has_chat_template: bool,
    /// Which runtime owns this model. Determines the profile-store namespace,
    /// so profiles never leak between runtimes.
    pub runtime: String,
}

/// A directory can carry repository metadata, but never a launchable source.
#[derive(Debug, Clone)]
pub enum CatalogEntry {
    Directory { repository: Option<RemoteModel> },
    Model(ModelSource),
}

/// A GGUF may keep its remote identity after being cached locally. FastFlowLM
/// has its own tag-addressed identity, and a Loom package its card's; no two
/// identities can coexist.
#[derive(Debug, Clone)]
pub enum ModelSource {
    Gguf { remote: Option<RemoteModel> },
    FastFlowLm(FlmModel),
    Loom(LoomModel),
}

fn main_revision() -> String {
    "main".to_string()
}

/// An installed Loom model package: a directory holding a `model.json` card,
/// its `.loom` programs, a tokenizer and weights, as `loom-fetch` installs it.
///
/// Identity is the package's place in llmctl's tree (`<owner>/<repo>`), not the
/// card's `model.id`: two ports of one upstream model share a `model.id` but
/// are different packages with different programs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoomModel {
    /// `<owner>/<repo>` — the Hub repository the package came from, or the
    /// directory pair it was found under.
    pub package: String,
    /// The card's `model.id`: what clients put in a request's `model` field.
    pub model_id: String,
    /// Named presets, in card order. An installed card usually keeps only the
    /// one it was fetched with.
    #[serde(default)]
    pub presets: Vec<LoomPreset>,
    /// The service kind of the first preset (`text`, `embedding`, `image`…).
    /// Only `text` services take execution overrides through a deployment.
    #[serde(default)]
    pub service_kind: String,
    /// Whether the package is on disk. An online catalog entry is not, until
    /// it is downloaded.
    #[serde(default = "installed_by_default")]
    pub installed: bool,
    /// Where the package can be fetched from, when known.
    #[serde(default)]
    pub source: Option<LoomSource>,
}

fn installed_by_default() -> bool {
    true
}

/// Where a Loom package comes from: a Hub repository at a revision, or a model
/// of the catalog pinned to the installed SDK.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum LoomSource {
    Hub {
        repo: String,
        revision: String,
    },
    /// `card` is the URL of the model's card in the SDK's catalog snapshot;
    /// its lock sits beside it as `<card>.lock`.
    Sdk {
        model: String,
        card: String,
    },
}

/// One preset of a Loom card, with the execution capacities it sets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoomPreset {
    pub name: String,
    #[serde(default)]
    pub context_capacity: Option<u64>,
    #[serde(default)]
    pub rows: Option<u64>,
    #[serde(default)]
    pub prefill_capacity: Option<u64>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
}

/// A model in FastFlowLM's curated NPU catalog, as reported by `flm list`.
///
/// Unlike a GGUF file, this is a tag in a fixed catalog: it exists (and is
/// browsable, with full metadata) whether or not it has been downloaded.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlmModel {
    /// The `name:size` tag — the model's identity everywhere in `flm`.
    pub tag: String,
    /// Whether the model files are present locally.
    pub installed: bool,
    /// Hugging Face repository name, which is also the on-disk directory name
    /// under `flm`'s model root.
    pub repo: String,
    /// Repository revision this model is pinned to. Several FastFlowLM models
    /// live on a tag rather than `main`, so downloading the wrong revision
    /// yields weights the installed `flm` cannot load.
    #[serde(default = "main_revision")]
    pub revision: String,
    /// The files a model directory must contain — exactly what llmctl
    /// downloads. Deliberately narrower than the repository, which also carries
    /// a README and the `.xclbin` NPU kernels that ship with `flm` itself.
    #[serde(default)]
    pub files: Vec<String>,
    /// Capability labels (`vision`, `reasoning`, `tool-calling`, …). Drives the
    /// browser's grouping; may be empty.
    pub labels: Vec<String>,
    /// Accepts image input, so `--img-pre-resize` is meaningful.
    pub vlm: bool,
    /// Provides speech recognition, so `--asr` is meaningful.
    pub asr: bool,
    /// Upper bound for `--prefill-chunk-len`.
    pub max_prefill_len: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteModel {
    pub repo: String,
    pub revision: Option<String>,
    pub file: Option<String>,
    /// Hugging Face LFS blobs comprising this artifact (one or more GGUF
    /// shards), used to observe llama.cpp's native download progress.
    #[serde(default)]
    pub blobs: Vec<RemoteBlob>,
    /// Repository-relative companion selected for speculative MTP decoding.
    #[serde(default)]
    pub mtp_file: Option<String>,
    /// Repository-relative companion selected for dFlash speculative decoding.
    #[serde(default)]
    pub dflash_file: Option<String>,
    /// Repository-relative multimodal projector selected for this artifact.
    #[serde(default)]
    pub projector_file: Option<String>,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(default)]
    pub gated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteBlob {
    pub oid: String,
    pub size_bytes: u64,
    /// Repository-relative filename for this blob. Required when llmctl
    /// downloads split GGUF artifacts directly into the Hub cache.
    #[serde(default)]
    pub file: String,
}

/// A reusable launch configuration.
///
/// Built-ins are global, read-only templates; editing options forks a
/// model-scoped instance (see plan: profile scoping).
#[derive(Debug, Clone)]
pub struct Profile {
    pub name: String,
    /// Built-ins are read-only templates; editing forks a model-scoped instance.
    #[allow(dead_code)] // enforced in Phase 2
    pub builtin: bool,
    pub favorite: bool,
}

/// One editable launch option. Static schema metadata is shared; the value,
/// resolved default, and range belong to this model/profile instance.
#[derive(Debug, Clone)]
pub struct OptionItem {
    pub spec: &'static options::OptionSpec,
    pub value: String,
    pub default: String,
    /// Human-readable allowed range, e.g. "0.0 – 2.0" (None for free-form).
    pub range: Option<String>,
}

impl Runtime {
    /// Human-readable size, e.g. "23.8 GB".
    pub fn formats_label(&self) -> String {
        self.formats.join(", ")
    }
}

impl Model {
    /// Synthetic catalog directories have no launchable source path.
    ///
    /// A not-yet-downloaded model has no local path either, so the remote and
    /// FastFlowLM identities are what distinguish "a real model you don't have
    /// yet" from "a folder".
    pub fn is_catalog_dir(&self) -> bool {
        matches!(self.entry, CatalogEntry::Directory { .. })
    }

    pub fn remote(&self) -> Option<&RemoteModel> {
        match &self.entry {
            CatalogEntry::Directory { repository } => repository.as_ref(),
            CatalogEntry::Model(ModelSource::Gguf { remote }) => remote.as_ref(),
            CatalogEntry::Model(ModelSource::FastFlowLm(_) | ModelSource::Loom(_)) => None,
        }
    }

    pub fn flm(&self) -> Option<&FlmModel> {
        match &self.entry {
            CatalogEntry::Model(ModelSource::FastFlowLm(flm)) => Some(flm),
            _ => None,
        }
    }

    pub fn loom(&self) -> Option<&LoomModel> {
        match &self.entry {
            CatalogEntry::Model(ModelSource::Loom(loom)) => Some(loom),
            _ => None,
        }
    }

    pub fn is_model(&self) -> bool {
        !self.is_catalog_dir()
    }

    /// Stable persistence identity used before and after an online model is
    /// downloaded into the Hugging Face cache.
    /// For FastFlowLM the key is the tag, which is deliberately independent of
    /// `catalog_path`: the same model is rendered under every capability label
    /// it carries, and all of those views must share one set of profiles.
    pub fn profile_key(&self) -> String {
        if let Some(flm) = self.flm() {
            return format!("flm:{}", flm.tag);
        }
        if let Some(loom) = self.loom() {
            return format!("loom:{}", loom.package);
        }
        match self.remote() {
            Some(remote) => match &remote.file {
                Some(file) => format!("hf:{}/{}", remote.repo, file),
                None => format!("hf:{}", remote.repo),
            },
            None => self.path.to_string_lossy().into_owned(),
        }
    }

    pub fn display_label(&self) -> &str {
        self.catalog_path.last().map(String::as_str).unwrap_or(&self.name)
    }

    pub fn supports_mtp(&self) -> bool {
        self.has_mtp
            || self.mtp_path.is_some()
            || self.remote().is_some_and(|remote| remote.mtp_file.is_some())
    }

    /// Whether a dFlash draft companion is paired with this model, cached
    /// locally or still only named by the remote repository.
    pub fn supports_dflash(&self) -> bool {
        self.dflash_path.is_some()
            || self.remote().is_some_and(|remote| remote.dflash_file.is_some())
    }

    pub fn supports_multimodal(&self) -> bool {
        self.projector_path.is_some()
            || self.remote().is_some_and(|remote| remote.projector_file.is_some())
    }
}

/// Format a Unix timestamp (seconds) as `YYYY-MM-DD` (UTC).
pub fn format_unix_date(secs: u64) -> String {
    // days since epoch → civil date (Howard Hinnant's algorithm).
    let z = (secs / 86_400) as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let day = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let month = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = if month <= 2 { year + 1 } else { year };
    format!("{year:04}-{month:02}-{day:02}")
}

/// Format a byte count as a short human string (e.g. "12.3 GB").
pub fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut size = bytes as f64;
    let mut unit = 0;
    while size >= 1024.0 && unit < UNITS.len() - 1 {
        size /= 1024.0;
        unit += 1;
    }
    if unit == 0 { format!("{bytes} B") } else { format!("{size:.1} {}", UNITS[unit]) }
}
