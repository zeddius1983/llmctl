# Architecture Decision Records

Each ADR captures a decision, its context, and consequences. Status is one of
Proposed / Accepted / Superseded.

---

## ADR-001: Rust + ratatui for the TUI

**Status:** Accepted

**Context:** We needed a language/TUI stack for a keyboard-driven manager in the
style of Yazi. Candidates: Rust + ratatui, Go + Bubble Tea, Python + Textual.

**Decision:** Use **Rust + ratatui + crossterm** (with tokio planned for async
process management). Yazi itself is Rust; this gives a single static binary,
fast startup, strong TUI libraries, and good async process control.

> Note: an early template draft labelled this "Bubble Tea instead of Ratatui".
> That was a placeholder; the actual decision is the reverse — ratatui was
> chosen and Bubble Tea/Textual were rejected.

**Consequences:** More upfront code than Bubble Tea/Textual and slower iteration
than Python, but the best fit for performance, distribution (one binary), and
long-term process-management needs. GGUF header parsing is done by hand.

---

## ADR-002: Profiles scoped per runtime + model

**Status:** Accepted

**Context:** The spec lists built-in profiles (Default/Chat/Coding/…) *and* says
profiles are scoped to runtime+model *and* that editing options auto-saves. Taken
literally these conflict: shared built-ins can't be mutated per model.

**Decision:** Built-in profiles are **global, read-only templates** (defined in
`templates.rs`). Editing an option (or favoriting) for a given model **forks a
model-scoped instance** keyed by `(runtime, model, profile)`, persisted to
`profiles.json` and auto-saved. Resolution layers: instance override → template
override → config default → registry default.

**Consequences:** Clean separation between shared defaults and per-model tweaks.
Built-ins can be used, forked, favorited, and duplicated but not renamed or
deleted; `d` on a built-in *resets* (drops the model-scoped instance) rather than
deleting. Custom profiles (`a`/`D`) support full rename/delete.

---

## ADR-003: GGUF / llama.cpp only in the MVP

**Status:** Accepted

**Context:** Many runtimes and formats exist (vLLM, Ollama, LM Studio, SGLang,
ExLlamaV2; GGUF, safetensors, …). Supporting all upfront would balloon scope.

**Decision:** The MVP supports **only llama.cpp and GGUF models**, on **Linux**.
A vLLM runtime appears in the UI as a **stub** (with placeholder models) purely
to exercise multi-runtime navigation; it is not launchable.

**Consequences:** Discovery, the option registry, and templates are specialized
to llama-server. Abstractions (runtime list, `SessionSupervisor` trait) leave
room to add runtimes later without rewriting the UI. macOS/Windows deferred.

---

## ADR-004: Yazi sliding three-column navigation

**Status:** Accepted (supersedes the initial five-fixed-pane sketch)

**Context:** The requirements illustrate five panes (Runtime/Model/Profile/
Options/Info). An initial implementation rendered all five populated at once,
which did not feel like Yazi.

**Decision:** Render a **sliding three-column miller view** (Parent | Current |
Preview) over `root ▸ Runtime ▸ Model ▸ Profile ▸ Options`. The Preview column
shows the hovered item's children; at the Options leaf it becomes the option
detail/editor (absorbing the spec's "Info" pane). All status sits in a
three-line footer (path, metadata, hotkeys).

**Consequences:** Matches the file-manager metaphor exactly; you only ever see
one level ahead. Child lists are derived from and reset by parent selection.

---

## ADR-005: Detached processes + rediscovery (not a daemon)

**Status:** Accepted (implemented in Phase 3)

**Context:** Sessions must survive TUI restarts ("never lose visibility of a
running server"). Options: a long-lived supervisor daemon, or detached child
processes that are rediscovered.

**Decision:** Ship a **`DetachedSupervisor`** behind a `SessionSupervisor`
trait: spawn `llama-server` via `setsid()` in its own process group, persist
`session-<id>.json`, and rediscover live sessions on startup by validating the
PID and `/proc/<pid>/cmdline` (pruning stale records). A daemon or
`systemd-run --user --scope` backend can implement the same trait later.

**Consequences:** Far less scope than a daemon (no second binary, no IPC
protocol) while meeting the persistence requirement. Trade-off: no built-in
auto-restart-on-crash — deferred to a future supervisor backend.

---

## ADR-006: Static option registry; filename-first quantization

**Status:** Accepted

**Context:** The Options pane needs authoritative metadata (default, range, CLI
flag, description) and validation. `llama-server --help` is unstable to parse.
GGUF `general.file_type` is often coarse/wrong for modern quants (e.g. Unsloth
`Q4_K_XL`, `MXFP4`).

**Decision:** Maintain a **static option registry** in `registry.rs` as the
source of truth; use `--help` only to display the runtime and validate flag
existence (future). For quantization, **prefer the filename label**, falling
back to the header's `file_type`.

**Consequences:** Predictable option metadata and validation independent of
llama.cpp version. Quant labels match what users downloaded. New options are a
one-line registry addition.

---

## ADR-007: Synchronous poll-tick + `libc` for sessions (not tokio/nix)

**Status:** Accepted (supersedes the Phase 3 plan to add tokio + nix)

**Context:** Phase 3 (launch & sessions) needs to spawn detached servers, signal
them, sample `/proc`, poll `/health`, and refresh the UI periodically. The
original plan listed **tokio** (async) and **nix** (`setsid`/signals). The user
asked to keep things as simple as possible.

**Decision:** Keep the existing **synchronous** draw/input loop and add a
periodic tick driven by `crossterm::event::poll` with a short timeout (no async
runtime). Use **`libc`** directly for the few OS primitives needed:
`setsid()` (in a `pre_exec` hook), `kill(-pgid, …)`, `sysconf` (page size / CPU
count), and `signal(SIGCHLD, SIG_IGN)` so detached children are auto-reaped.
`/proc` and `/health` are read with std file/TCP I/O — no HTTP-client crate
(a tiny `GET /health` over `TcpStream`), and clipboard yank uses the OSC 52
terminal escape (with a hand-rolled base64) rather than a clipboard dependency.

**Consequences:** One small dependency (`libc`) instead of two large subsystems,
and no async rewrite of the event loop. The tick cadence (≈1 s) bounds how
quickly status/resource readings update — fine for a manager view. A future
runtime with genuinely concurrent needs could still adopt tokio behind the
`SessionSupervisor` trait without disturbing the UI.

---

## ADR-008: Process control folded into Phase 3 (not deferred to Phase 4)

**Status:** Accepted (adjusts the roadmap split)

**Context:** The roadmap originally put the `SessionSupervisor`/launch machinery
in Phase 3 but the `s`/`x`/`R`/`K` keybindings and the log view in Phase 4. In
practice a supervisor with no way to start, stop, or inspect a session is not
demonstrable, and the MVP success criteria require launching, monitoring logs,
and stopping/restarting in one flow.

**Decision:** Ship the full launch→manage→stop lifecycle in Phase 3: command
builder + `y` yank, `s` launch, the Session Manager screen (status/PID/port/
uptime/CPU/memory), rediscovery + prune, `/health` promotion, port-conflict
resolution, `x`/`K`/`R` stop/kill/restart, `c` copy endpoint, and a tailing
`L` log view. Phase 4 is narrowed to richer log search and startup-failure
classification.

**Consequences:** Phase 3 is the working MVP milestone. Startup-failure
classification (port-in-use, OOM, GPU/Vulkan/CUDA init, …) and log search remain
for Phase 4; the `Unknown` session state is reserved for that richer
classification.

---

## ADR-009: Managed model catalog with source-aware identity

**Status:** Accepted

**Context:** A flat list keyed and displayed by GGUF filename is ambiguous when
the same artifact name exists under multiple providers or model stores. Profiles
were also persisted in one `profiles.json`, keyed by an absolute model path,
which made the user-visible hierarchy and the persistence identity diverge.
Users need a Yazi-style source/provider/repository/artifact hierarchy, global
model search, and support for arbitrary configured model directories.

**Decision:** Discovery normalizes models into a managed physical catalog under
`~/.config/llmctl/models`. Known LM Studio and Hugging Face layouts receive
source-specific parsing; arbitrary configured sources preserve their relative
directory layout as a best-effort fallback. Each artifact leaf contains a
`model.gguf` symlink, a generated hidden `.llmctl.yml` identity/ownership
manifest, and a `profiles/` directory containing YAML profile instances. The
TUI mirrors this variable-depth catalog in its Miller columns. Search indexes
catalog leaves and jumps back to the regular hierarchy.

The catalog is derived from discovery but is the stable user-visible identity
layer. Launches continue to use the original path recorded in the manifest,
which avoids split-GGUF sibling lookup problems. Generated entries are only
reconciled when marked by an llmctl manifest; user profile data is never removed
merely because a source is temporarily unavailable.

Auxiliary GGUF sidecars are attributes of that identity rather than additional
catalog leaves. In particular, `mtp-<base filename>.gguf` is paired with its
same-directory base model and recorded in the base manifest. The sidecar stem
may omit a quantization suffix present on the base artifact. Integrated MTP is
identified from GGUF metadata (with a filename fallback). Both forms make
`draft-mtp` the model-aware profile default; only the sidecar form needs
llama.cpp's `--spec-draft-model` argument.

`mmproj-*.gguf` files follow the same companion rule. A generic projector is
attached locally only when its directory contains one unambiguous base-model
family, preventing a flat mixed-model directory from receiving an unrelated
projector. Local server and chat launches pass the selected projector through
`--mmproj`.

Catalog/profile writes are change-aware and profile mutations persist only the
affected YAML file. If a catalog leaf cannot be created or written, that
profile remains in the legacy JSON fallback until YAML persistence succeeds.
Hugging Face snapshot selection prefers `refs/main`, then uses a deterministic
mtime/revision/path ordering. Search results are cached per query, and selecting
a GGUF result atomically switches to the compatible llama.cpp runtime and tree
route.

On first run, llmctl creates a readable `config.toml` that explicitly lists the
four standard sources (llama.cpp cache, Hugging Face, LM Studio, and
`~/models`). A `config.yaml` from the former implementation is ignored but never
deleted automatically because it may contain model presets worth migrating.

**Consequences:** Models with identical filenames remain distinguishable by
source and provider, profiles live beside their model identity, and custom
folders work without requiring a prescribed layout. Discovery now needs source
descriptors, catalog reconciliation, collision-safe path normalization, legacy
profile migration, and variable-depth browser state. The catalog contains
absolute source paths and is therefore local machine state despite residing in
the XDG configuration directory.

---

## ADR-010: Hugging Face as a lazy virtual catalog; llama.cpp owns downloads

**Status:** Accepted

**Context:** Online GGUF models should participate in the existing Yazi-style
hierarchy and profile workflow. A separate screen would split that experience,
while an llmctl downloader would duplicate revisioned cache, shard, resume,
authentication, and projector behavior already handled by llama.cpp.

**Decision:** Add `online ▸ huggingface` as a virtual source below llama.cpp.
Selecting it fetches 30 trending compatible repositories; selecting a
repository lazily fetches GGUF files and metadata. Background threads perform
blocking HTTPS and return results to the synchronous event loop. Metadata,
stable remote identity, and profiles live under the managed catalog. Launch
uses `--hf-repo` plus `--hf-file`, inheriting `HF_TOKEN` only from the
environment. Once cached, the same leaf links to the downloaded file and
launches by local path. `F5` refreshes the current online scope.

**Consequences:** Online models reuse Model → Profile → Options and llama.cpp's
cache behavior. The domain model carries explicit remote identity because an
empty local path no longer necessarily means a directory. Online `/` searches
the Hub after a short debounce, keeps results transient, and promotes only the
repository selected with Enter into the cached catalog. Local `/` searches
recurse only below the current catalog directory, so remote and unrelated local
sources never leak into the results. Richer filters, structured progress, and
download-only remain follow-ups.

Repository IDs are presented as flat `provider/repository` rows, with likes and
download counts visible on each row. Online search is Hub-wide from the
repository list and artifact-local after entering a repository.

Compatibility filtering uses the Hub's `gguf` and `llama.cpp` facets without a
pipeline constraint. A `text-generation` constraint incorrectly excludes
llama.cpp-compatible multimodal repositories classified as `image-text-to-text`
or `any-to-any` (for example, current Gemma 4 GGUF releases).

The online repository pane exposes three views: Trending (`trendingScore`),
Most likes (`likes`), and Most downloads (`downloads`), cycled with `s`. The GGUF
files pane uses the same `Model` title as local repositories.
Switching views or pressing online `F5` cancels the logical generation, removes
generated online metadata and symlinks, and fetches a clean first page. Profile
YAML and actual Hugging Face cache files are user/model data and remain intact.

Online repository parsing classifies `mtp-*` and `mmproj-*` GGUFs as companion
artifacts and hides them as standalone model leaves. A root MTP publisher alias
is preferred over nested precision variants; projector selection prefers an
unqualified publisher default, then BF16/F16 and smaller quantizations. Direct
downloads materialize the base and selected companions in the standard Hub
cache. Native `-hf` launches use llama.cpp's automatic root-MTP/projector
discovery, with `--spec-draft-hf` reserved for repositories that expose only a
nested MTP quant. Once cached, launches use explicit `--spec-draft-model` and
`--mmproj` paths.

An uncached artifact can also be downloaded without launching a server by
pressing `d`. llmctl streams every GGUF shard into the standard Hugging Face
blob and snapshot cache. Multiple transfers can run concurrently as peers of
server processes. Sessions and Downloads occupy a 70/30 vertical split in the
left jobs column and use one continuous up/down selection. Each job owns a
cancellation token; cancelled partial files remain resumable with `R` or
another `d`. This keeps download-only files compatible with llama.cpp and
other Hub-cache consumers. A minimal per-job JSON record lives under the
managed catalogue's `online/huggingface/.downloads` directory. Refresh and sort
cleanup explicitly skip that directory. On restart, llmctl reconstructs byte
progress from the Hub blobs and presents the job as `Interrupted`; it does not
resume network activity until the user presses `R` or selects the model with
`d`. Completed or explicitly removed jobs delete their record.

## ADR-011: Runtimes behind a `RuntimeBackend` trait

**Status:** Accepted (2026-07-26).

**Context:** llmctl shipped as a single-runtime tool wearing a multi-runtime
interface. The Runtime column existed, but its second row was `domain::stubs`,
a fabricated non-launchable "vLLM" node whose only job was to make the
navigation exercisable. Everything below that column — the option registry, the
command builder, the health probe, model discovery, the profile store — was one
hardcoded llama.cpp implementation, and `app/mod.rs` dispatched by comparing
`runtime.name` against the string literals `"llama.cpp"` and `"vLLM"` in about
a dozen places. Adding a real second runtime by extending that pattern would
have multiplied the string branches with no compiler help for the sites missed.

**Decision:** Introduce `src/runtime/` with a `RuntimeBackend` trait and hold
backends as `PaneList<Box<dyn RuntimeBackend>>`. The trait owns everything that
differs: binary discovery, the option schema, built-in templates, model
enumeration, model-aware defaults and clamping, command/chat/benchmark argv, the
readiness path, the `/proc` identity token, and per-launch capability checks.

Two supporting types make this work without threading `&dyn RuntimeBackend`
into deep call sites:

* `OptionSchema` (in `profiles/registry.rs`) bundles a runtime's `&'static
  [OptionSpec]` table with its CLI-encoding rules (`omit_token`, `is_flag`,
  `cli_value`) as function pointers. It is `Copy`, so resolution and command
  building pass it around freely. The option *tables* moved out of
  `profiles/registry.rs` and `profiles/templates.rs` into the backends; what
  remains in `profiles/` is the generic option model.
* `LaunchRequest` now carries a finished `Command` plus a `health_path`, built
  by the backend before it reaches `SessionManager`. The manager keeps port
  resolution — it patches the resolved `--port` into the finished argv, which
  every backend emits explicitly — but no longer knows anyone's flags.

`domain::stubs` and every `"vLLM"` / `"llama.cpp"` string branch are deleted.
`Model` gains a `runtime` field, which also fixes a latent bug: the profile
store previously attributed *every* loaded profile to `"llama.cpp"` regardless
of origin.

**Alternatives considered:** A `RuntimeKind` enum with exhaustive `match`
dispatch would have been a smaller change and would still have let the compiler
find every site needing a new arm, but it keeps per-runtime knowledge spread
across the modules that match on it. A minimal string branch mirroring the vLLM
stub was rejected outright: it scales worst and the compiler cannot check it.

**Consequences:** Adding a runtime means adding a module under `src/runtime/`
and one entry in `runtime::discover`, not another branch in the app. One place
still resolves a runtime by *name* rather than through the trait —
`runtime::templates_for`, used by the profile store, which reads runtime names
off disk long before any backend has been probed. Session records gained a
`health_path` field defaulting to `/health`, so records written by older
versions still rediscover correctly.

## ADR-012: FastFlowLM as a curated, virtual, tag-addressed catalog

**Status:** Accepted (2026-07-26).

**Context:** FastFlowLM (`flm`) runs models on an AMD XDNA2 NPU — hardware
llama.cpp cannot target — making it complementary rather than redundant. It
differs from llama.cpp in ways that resist the existing model plumbing: its
catalog is curated rather than scanned, its models are tags rather than file
paths, and it exposes no `/health`. The published documentation also disagrees
with the shipping CLI in several places, so this design was derived by probing
`flm` v0.9.45 directly.

**Decision:**

*Catalog.* `flm list --json` returns the entire catalog — installed and not — in
one call, with context length, quantization, disk footprint, and capability
labels. There is no filesystem scan and no separate "online" subtree; a
not-yet-downloaded model is fully browsable and directly launchable, because
`flm serve` fetches it on demand. Every `flm` invocation prints a
`[FLM] Fetching models from: …` banner before its JSON, which is stripped
before parsing.

*Tree shape.* Models split into `local` and `online` at the top, mirroring
llama.cpp's catalog, then group by capability label (`reasoning`, `vision`,
`tool-calling`, `audio`, `embeddings`) with a `chat` fallback for the unlabeled.
Labels overlap, so a model is emitted once per group it belongs to. This makes
the FastFlowLM tree **virtual**, unlike the local GGUF catalog that
`discovery::catalog::reconcile` materializes as real directories: identity must
not derive from `catalog_path`. `Model::profile_key` therefore returns
`flm:<tag>`, and the managed catalog leaf is keyed by tag alone, so a model
rendered under three labels still has exactly one set of profiles.
`Model::is_catalog_dir` additionally consults the new `flm` field, because a
not-installed model has an empty path and would otherwise read as a folder.

*Sessions.* The `--port` flag is always emitted explicitly. `flm`'s own default
is the sentinel `-1`, and llmctl needs a concrete port both for health checks
and to re-acquire the server process by command line. Readiness is `GET
/v1/models` returning 200; FastFlowLM has no `/health`. The process token
recorded for `/proc` matching is the tag, since that is what appears in argv.

*Exclusivity.* The XDNA driver grants one hardware context at a time. A second
`flm serve` (or `flm run`) spawns happily, gets as far as loading the model, and
dies with `DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed (err=-22)`, leaving a
crashed session behind. `RuntimeBackend::single_session` lets a runtime declare
that, and llmctl refuses the second start with the name of the session already
holding the device. This is deliberately narrow: how many servers to run is
normally the user's call — two llama.cpp servers that overcommit VRAM still
start, and may be exactly what was wanted — so the guard is only for hardware
that admits one client and where the second launch *cannot* work. It gates
starting a model, not building its command, so `y` still previews and copies the
launch line while a session is up.

Restart is the same collision with the user on the right side of it, so it is
handled by waiting rather than refusing. `SessionManager::restart` signals the
old process and records a `PendingRestart`; `poll_restarts`, driven from the
input loop, spawns the replacement only once that process is actually gone,
escalating to SIGKILL after five seconds. The wait is deferred rather than a
blocking loop because llmctl has no async runtime (ADR-007) and a synchronous
wait would freeze the TUI for the whole of a large model's teardown. This also
fixes a smaller pre-existing race for every runtime: respawning while the old
server still held its socket could push a restart onto a different port.

*Catalog caching.* `flm list --json` is memoized on the backend. Measured at
~150 ms on the development machine, because `flm` is frequently a launcher
script and every call pays a container hop — and cycling the arrangement with
`s` used to re-read it purely to regroup identical entries. `CatalogCtx.reload`
is how a caller says it has reason to believe the catalog changed: the `F5`
refresh, and a download finishing. Rearranging does not set it, and drops from
~155 ms to ~60 µs. Materializing the managed profile directories moved into the
same cache-fill path, so that write happens once per catalog read rather than
once per regroup. The trade is that a model installed by another process is
invisible until `F5` — which is what `F5` is for.

*Downloads.* llmctl fetches the model's files from Hugging Face itself — see
the amendment below.

*Browsing.* `local`/`online` reuses llama.cpp's group names but not its Hugging
Face browser, and `discovery::online::is_online_path` tests only the first path
segment — so the runtime, not the path, decides which surface is active.
`RuntimeBackend::supports_online_browse` gates that: `/` filters FastFlowLM's
catalog in place rather than querying the Hub, and `s` does not offer Hub sort
orders for a catalog that is a fixed list rather than a ranked feed. In their
place `RuntimeBackend::catalog_views` lets a runtime offer arrangements of its
own catalog; FastFlowLM offers Categories (grouped by capability label) and Flat
(one row per model). An arrangement is a view only — identity stays the tag, so
profiles are unaffected by switching.

**Consequences:** FastFlowLM is listed even when absent or unusable, with the
reason (missing binary, or an NPU stack that `flm validate` reports as not
ready) surfaced in the status line rather than at launch time.

`flm bench` was originally recorded here as absent from v0.9.45, on the strength
of it not appearing in `flm --help`. That was wrong: it is a *hidden* subcommand
that the same v0.9.45 parses and runs. `bench_argv` now returns
`flm bench <tag> [--pmode …]` and `bench_path` points at `flm` itself, so `b`
works for FastFlowLM. Only the power mode carries over from the profile — the
benchmark drives its own per-stage context lengths and opens no socket. The
lesson generalizes: probe a runtime's CLI by invoking a subcommand, not by
trusting its help text to be complete.

A practical note that shaped the session design: `flm` may legitimately be a
*wrapper* rather than the server binary — on the development machine it is a
distrobox entry point, so the process llmctl spawns has `comm` `podman` and the
real server lives inside a container. This works without special-casing because
`session::proc::find_server` already re-acquires the real process by `comm` plus
argv match, and the container shares the host PID and network namespaces. Any
runtime fronted by a launcher script benefits from the same mechanism.

*Listing (2026-10-26).* FastFlowLM appears in the Runtime column only where
there is something to use: an NPU bound to the kernel's `amdxdna` driver (a
PCI-address entry under `/sys/bus/pci/drivers/amdxdna`), or an installed `flm`.
A machine with neither — the common case away from Ryzen AI — never sees it.
One with the NPU but no `flm`, or `flm` with the NPU stack not ready, shows it
dimmed, with the reason on the status line. The rule lives behind
`RuntimeBackend::listed` (default: always), and any unusable runtime that is
listed is dimmed.

## ADR-013: llmctl downloads FastFlowLM models, not `flm pull`

**Status:** Accepted (2026-07-27). Amends the *Downloads* section of ADR-012.

**Context:** ADR-012 built downloading on `flm pull`, tracking progress by
watching the model directory grow. In use that proved unreliable: `flm pull`
cannot resume, and `flm` does not correctly recognize a partially-downloaded
model — an interrupted pull leaves a directory that reads as installed but is
not. A multi-gigabyte transfer with no resume and a failure mode that
misrepresents itself as success is not something to build a download UX on.

llmctl already had the right machinery for llama.cpp's Hugging Face downloads:
`Range` resume, cancellation, per-file size verification, and progress into the
Session Manager. FastFlowLM's models *are* Hugging Face repositories under
<https://huggingface.co/FastFlowLM>, so it applies directly.

**Decision:** llmctl performs the download itself.

The transfer core was extracted from `discovery::online`'s blob downloader into
`discovery::hf` and is now shared by both runtimes. `runtime::flm::download`
resolves per-file sizes from `GET /api/models/<repo>/tree/<revision>`, then
fetches each file the catalog lists into `~/.config/flm/models/<Repo>/`, writing
to a `<file>.llmctl-part` scratch name and renaming only once the file is
byte-complete.

That gives resume at two levels — a half-written file continues via `Range`, and
a file already present at its expected size is skipped on a later attempt — and,
because nothing appears under its real name until it is whole, `flm` can never
mistake a partial download for an installed model. The failure mode that
prompted this ADR is structurally impossible.

Three facts made this viable, all verified against `flm` v0.9.45 rather than
taken from documentation:

* Placing the files is sufficient. A directory populated by llmctl makes
  `flm list` report `installed: true` and `flm check` pass.
* `flm list`'s `files[]` is exactly a model directory's contents — confirmed
  against an installed model. The repository also holds a README and `.xclbin`
  NPU kernels, which are **not** part of it; they ship with `flm`.
* Revisions matter. Several models are pinned to a tag
  (`v0.9.22-faster-q4-1`), so `FlmModel` carries a `revision` and the downloader
  honors it. Fetching `main` for those would produce weights the installed `flm`
  cannot load. This is also why the `online` catalog is driven by `flm list`
  rather than by browsing the Hub organization: only `flm list` knows the right
  revision, the right file set, and `flm_min_version`.

Note that the repository *id* (`FastFlowLM/Qwen3-0.6B-NPU2`) and the directory
name `flm` stores it under (`Qwen3-0.6B-NPU2`) differ; conflating them yields a
404 from the Hub.

**Consequences:** `flm pull` is no longer used anywhere. Downloading needs
neither the `flm` binary nor a ready NPU — it is a plain Hugging Face fetch — so
a model can be staged on a machine whose NPU stack is not yet configured. No
resume record is persisted, because none is needed: the partial files on disk
*are* the resume state, which also means resume survives an llmctl restart.

Launching a model that is not downloaded still falls through to `flm serve`,
which fetches it natively — deliberately the same shape as llama.cpp's `-hf`
launch. `FlmBackend::launch_download` reports progress for that path too. Since
`flm` writes straight to final filenames there is no rename to observe, so the
tracking record points at a sentinel `complete_file` that never exists, keeping
progress tied to byte growth; the `Downloading` state ends when the health probe
reports ready. A `DownloadRecord::Directory` variant would express this more
honestly and is noted as a follow-up.

**Amendment (2026-10-25): updates commit atomically.** The scratch-name scheme
protected a *fresh* download but not an *update*.

- **What went wrong.** `flm` counts a model as installed once all its files are
  present under their real names and `config.json`'s `flm_version` meets the
  catalog's `flm_min_version`. When a new `flm` pins a newer revision, the
  model reads as not installed and llmctl offers the download. It used to
  rename each file into place as soon as it finished. The small `config.json`
  finished first, the new `flm_version` made the directory read as installed
  over the old weights, and an interrupted transfer left a model that `flm`
  listed as local, llmctl offered no download for, and `flm serve` died
  loading. Seen with Qwen3.6-35B-A3B on `flm` 1.0.6.
- **Atomic commit.** Every changed file is now fetched under its scratch name
  first, and none is renamed until all are complete, with `config.json` last
  (`commit_order`). An interrupted update leaves the previous revision
  intact and loadable.
- **Detecting unfinished transfers.** A `.llmctl-part` file beside any of a
  model's files marks the transfer unfinished (`unfinished`), whatever `flm`
  reports. Such a model offers `d` to resume, and its launch is refused with
  that instruction. This also recovers directories left behind by the old
  scheme.
- **Known limitation.** "Already have it" still means the right size, not the
  right content. A file that changed between revisions without changing size
  is not re-fetched. The tree API's LFS `oid` would close that gap.

---

## ADR-014: dFlash drafters are directory-scoped companions, downloaded first

**Status:** Accepted

**Context:** llama.cpp's `--spec-type` gained `draft-dflash`, a drafter loaded
from a separate GGUF through the same `--spec-draft-model` slot MTP uses.
Publishers ship it beside the model it drafts for under an unqualified name —
`unsloth/Muse-Glimmer-30B-GGUF` carries one `dflash-kquant.gguf` for all
fourteen quantizations of the model. That breaks the two assumptions the MTP
pairing rests on: the companion filename names its base model, and llama.cpp can
find or fetch the companion itself from an `-hf` launch.

**Decision:** A dFlash drafter is a companion attribute of a base model, like an
MTP sidecar or a projector, recorded as `Model::dflash_path` (and
`RemoteModel::dflash_file`) rather than as its own catalog leaf. Because its
name identifies no base model, it is paired the way a generic projector is: by
directory, and only when that directory publishes a single model family. In a
Hugging Face repository the pairing is repository-wide, so every quantization
gets the same drafter. Where several variants exist, the publisher's unqualified
file wins, then the most compact quantization — a drafter is run for speed.

`spec-type` becomes `draft-dflash` by model-aware default when a drafter is on
disk **and** the configured `llama-server` advertises that spec type — a
model-aware default must never turn a working undrafted launch into one the
binary rejects, so the capability is sniffed from the cached `--help` like
`--hf-repo` and `--mmproj-auto` already are, and an explicitly saved
`draft-dflash` on an older binary is refused by `launch_blocker`. It outranks
`draft-mtp` if a model somehow offers both; the resolved
`spec-type` (not the model) then decides which companion fills
`--spec-draft-model`, so the two drafters can coexist in one catalog.

A dFlash drafter must be downloaded before it can be used. `--spec-draft-hf`
takes only a `repo[:quant]` selector — there is no `--hf-file` equivalent for
the draft model — so an unqualified `dflash-*.gguf` cannot be addressed
remotely. llmctl includes the drafter in the blobs it downloads with the model,
and a launch that selects `draft-dflash` without a cached drafter is refused by
`launch_blocker` with that instruction rather than being started and failing
inside llama-server.

Reproducing a published multi-GPU configuration also needs options llmctl did
not expose, so `split-mode`, `tensor-split`, `parallel`, and
`sleep-idle-seconds` join the llama.cpp option table, all omitted at the
`default` sentinel.

`--spec-draft-n-max` defaults to the drafter's `dflash.block_size` (read from
the companion's GGUF header) rather than llama.cpp's 3. dFlash emits a whole
block per forward pass, so throughput keeps climbing to the block size even as
the acceptance *rate* falls — measured on a Radeon 8060S with
Muse-Glimmer-30B-Q4_K_XL: 11.2 t/s undrafted, then 16.3 / 27.4 / 28.5 t/s at
n-max 3 / 8 / 16, with acceptance 0.66 / 0.35 / 0.24 and mean accepted length
3.0 / 3.9 / 4.5. llama.cpp clamps above the block size anyway, so the default is
also the ceiling.

The deprecated `--no-mmap` switch is replaced by the `load-mode` option
(`-lm {none,mmap,mlock,mmap+mlock,dio}`), which supersedes `--mmap`, `--mlock`,
and `--direct-io` upstream. A profile saved as `mmap: off` is recovered as
`load-mode: none` through a new `RuntimeBackend::legacy_value` hook — a
key-level counterpart to `normalize_legacy`, consulted only when the profile
carries no value under the current key — so a renamed flag never silently drops
a user's setting. Binaries too old to advertise `--load-mode` are refused by
`launch_blocker` unless the option sits at its omitted default.

**Consequences:** A model whose directory mixes families gets no drafter rather
than a guessed one; that is deliberate, and a per-model companion selector
(already a noted follow-up for MTP/projector precision) would cover it. The
`Drafter` enum is the single place that maps a `spec-type` value to the
companion it needs, so `draft-eagle3`/`draft-dspark` can be paired later without
touching the command builder.

---

## ADR-015: Deleting a model is a planned, confirmed, share-aware unlink

**Status:** Accepted — implemented (`D` in the Model pane)

**Context:** llmctl could put models on disk and never take them off. That is
worst for the Hugging Face cache, which is the storage llmctl fills fastest and
the one a user cannot manage by hand: `models--org--repo/blobs/` holds files
named by content hash, so "which of these is the quantization I stopped using"
is not a question the filesystem can answer. `huggingface-cli delete-cache`
exists but works on revisions, not on the artifact the browser selected, and
knows nothing about llmctl's own scanned model directories or `flm`'s.

**Decision:** `RuntimeBackend::deletion` returns a `Deletion` — a plan holding
the exact paths and the bytes they occupy — which the app confirms before
anything is unlinked. `y`/Enter proceeds; every other key cancels, unlike the
message overlay that any key dismisses. Assent is a key, not a key *code*:
crossterm spells Ctrl+Y as `Char('y')` with a modifier flag, so a chord that
merely contains the confirm key backs out like anything else. Shift is
tolerated on the letter, because that is how `Y` arrives at all, and not on
Enter — a terminal in enhanced-keyboard mode reports Shift+Enter distinctly,
and that is a chord the user pressed meaning something else. What executes is the plan the user
agreed to, not a recomputation.

The prompt is one line — `Remove <model> (<size>) from disk?`. The plan's paths
are llmctl's bookkeeping, not the user's decision: the size is what they weigh,
and a wall of Hub cache paths in a modal is noise that also does not fit. The
size is the *net* figure, excluding anything held back for another model, so it
is what actually comes back.

Three storage shapes sit behind the one trait method:

- **Scanned GGUFs** — the shards, plus the sidecars no other scanned model
  points at, each followed through any symlink. This is not a nicety: the Hub
  cache is one of the directories llmctl scans, and a GGUF in it *is* a link
  into `blobs/`, so unlinking the name alone frees nothing. The same cache
  holds absolute links (llmctl's) and relative ones (`huggingface_hub`'s), so
  targets are canonicalized before being compared — otherwise two spellings of
  one blob read as two files and the sharing rule misfires.
- **The Hugging Face cache** — the blobs behind the artifact, their snapshot
  links, and the repository directory once nothing else in it is cached. Blobs
  are found both by the oid llmctl recorded and by resolving the snapshot link,
  so a cache written by `huggingface_hub` is handled as well as llmctl's own.
- **FastFlowLM** — the model directory `flm` gives each model, removed whole.
  `model_dir` returns `None` unless the repository yields a real directory name
  *under* an absolute model root. Two ways it does not: `Entry::url` is
  optional, an absent one leaves the repository empty, and `join("")` on the
  root is the root — which a recursive removal would take out entirely. And a
  root that is not absolute — `FLM_MODEL_PATH` set to nothing, no home
  directory to resolve, or a relative `FLM_MODEL_PATH` — makes the join a bare
  name that passes the "not the root itself" check and then resolves against
  llmctl's own working directory, so the plan would raze a same-named directory
  sitting beside it. Only an absolute root locates storage.

Two rules make the plan safe. **Shared companions survive:** a projector or
dFlash drafter is paired with every quantization of its repository, so it is
deleted only with the last one that uses it. Which siblings are still cached is
read off the snapshot directory rather than off `Model::path`. That field holds
what the last catalog refresh saw, and the cache moves underneath it: a `-hf`
launch fetches its own artifacts, and `huggingface-cli` fills the same
directories from outside llmctl entirely. A sibling that arrived since the
refresh still has an empty path, and reading that as "not cached" would carry
off the companion it now needs.
**Directories are pruned, not razed:** `remove_dir` on an empty directory leaves
anything llmctl did not put there. The one exception is the `Husk` — a Hub
repository directory whose `blobs/` and `snapshots/` are empty, where the
surviving `refs/main` names a revision that no longer exists.

Pruning is a single pass, so the list has to be complete and deepest-first. A
repository that files its quantizations away puts the GGUF several directories
below the snapshot, and every level between the two is llmctl's to clear: one
left behind holds the snapshot open, which holds the repository open, and the
husk never fires. Order matters for the same reason — `remove_dir` refuses a
directory that still holds its child and nothing comes back to it — and the
order blobs happen to be walked in is not it. Both planners do this: the same
cache is reached through the online catalog and through the directory scan, and
a rule that held on only one route would depend on which name the user deleted
the model under.

Model **profiles are kept**. They are cheap YAML, and re-downloading a model the
user had tuned should not cost them the tuning.

A live session serving the model, or an in-flight download of it, blocks the
deletion with a message rather than pulling files out from under a running
server. Both are detected by the *files* involved — the session's recorded
`model_path`, the transfer's target blobs — and not only by name or catalog id,
because the same GGUF reaches the catalog under more than one entry and a
name-only check is bypassed by deleting through the other one. The name answers
only where there is no file to ask about. Letting it answer anywhere else would
block in the opposite direction, refusing to delete a model whose filename
merely matches one being served from another source directory or repository.

Which sessions those are is decided by whether the recorded path is **absolute**,
not by whether it is present. `model_path` holds the process token, and that is
only sometimes a path: a FastFlowLM session records the tag `flm serve` was
given, and a llama.cpp launch that fetches its own artifacts records the
repo-relative filename it asked the Hub for. Both are non-empty and neither
locates anything, so comparing them against an absolute plan matches nothing —
which is a guard that waves every FastFlowLM and native-Hub session through.

The name is a weak handle even where it is the only one, so a session's
**download record** is read as identity too. A launch that fetches its own
artifacts records where each blob is going, in absolute paths, and those are the
files a deletion would take. The name cannot stand in for them: the online
catalog calls a nested artifact `Q4/model.gguf` and the cache scanner that finds
the same file afterwards calls it `model.gguf`, so a rescan hands the user a
second name for a model already being served, and deleting through it would ask
a question the name check was never posed.

So is the session's **command line**, for the same reason one step further out.
A server holds more than its model open: a projector, an MTP sidecar or a dFlash
drafter arrives on its own flag, and a companion that was already cached appears
in neither the process token nor the download record — the transfer is not
fetching it. The share rule spares a companion for the *cached* siblings the
catalog lists, and a quantization being streamed from the Hub is not one of
them, so deleting a cached sibling could unlink a projector a live server is
loading. Every absolute path in the recorded argv therefore counts as in use.
It over-blocks a little — a binary and a log path are paths too — but neither
ever appears in a deletion plan, and a guard should err towards refusing.

A model reachable both by scanning and through the online catalog is one file
under two catalog names, not two models: entries naming the same file are
excluded from the share check, or a model would always look spoken-for by its
own twin and nothing would ever be freed. That comparison is by *name* —
the directory resolved, the final component left alone — not by resolved
target. Two snapshot links onto one blob resolve alike but are two artifacts,
and treating the second as a twin would free the blob out from under it.

Blobs shared **between revisions** get the same protection from the other
direction: `blobs/` is content-addressed, so a repository that changed only its
README leaves two snapshots pointing at one GGUF. Before a blob is scheduled for
removal the repository's snapshot tree is checked for any link, other than the
plan's own, that resolves to it; if one exists the plan takes its link and
leaves the file. The freed figure then reads 0 B, which is the truth.

That leaves an artifact whose blobs are all still cached but which nothing links
any more — absent to the browser, complete to the cache. `d` on it relinks
rather than downloading: there is no byte left to fetch, and a transfer with no
work in it would appear to do nothing at all.

Two rules keep the plan anchored to the filesystem rather than to metadata.
The revision is the one holding the file the user selected — the directory
`model.path` sits in under `snapshots/` — falling back to the cache's own
`refs/main` and only then to the catalog's sha. Each step down is a step
further from the artifact on screen. The catalog's sha is what the Hub reported
at the last refresh, and after an upstream update it names a snapshot that was
never fetched. `refs/main` is at least on disk, but it moves whenever anything
pulls a newer revision — `huggingface-cli`, or a `-hf` launch — and it moves
without the browser noticing, so planning against it would delete the *new*
revision's files and leave the selected model exactly where it was. And a
snapshot link, where
one exists, decides which blob belongs to the artifact — the recorded oid may
name a newer revision's. Candidates are deduplicated by canonicalized identity,
since `../../blobs/<oid>` and the blob's own path are one file spelled two ways
and counting both doubles the size the prompt quotes.

The size is measured once the file list is settled rather than file by file,
because what a file frees is a property of the whole plan. A symlink frees
nothing; the blob behind it counts, and only if the plan names it too. Neither
does a file with several **hard links**, unless the plan holds every one of its
names — the contents survive as long as any name does, and the same GGUF hard
linked into a second model directory would otherwise be quoted as gigabytes
reclaimed by an unlink that frees nothing at all.

A completed download job whose files the deletion removes is dropped from the
Session Manager along with them. A finished transfer is not resumable, so
leaving it listed would make `d` on that model jump to the stale job instead of
downloading it again.

**Consequences:** Removing a model is `D`, symmetric with `d` to download it,
and reports what it freed. A runtime that adds local storage implements one
method. The share-detection reads the catalog, so a companion whose only other
user is a model outside the current catalog view would still be removed — the
catalog is the whole runtime's model list, not the visible subtree, which makes
that narrow to the case of two configured source directories holding the same
sidecar path. `flm remove` stays unused: llmctl downloads FastFlowLM models
itself (ADR-013), so it removes them itself too, and the plan is visible in the
same way as every other runtime's.

---

## ADR-016: Throughput is read from the server's own log

**Status:** Accepted — implemented (`tg`/`pp` columns in the Session Manager)

**Context:** A session should show how fast it is going: token generation (`tg`,
decode) and prompt processing (`pp`, prefill). The obvious source is llama.cpp's
Prometheus endpoint, and the obvious measurement is tokens counted over elapsed
time. Both are wrong here.

`/metrics` is **disabled by default** — a server started without `--metrics`
answers `501 … Start it with --metrics`. Depending on it would mean every user
adding a flag and restarting every session before a number appeared, and llmctl
cannot add it to sessions it merely rediscovered. `/slots` *is* enabled by
default but carries no timings (only `id`, `n_ctx`, `speculative`,
`is_processing`), and `/props` has no device or timing fields either.

**Decision:** Read the per-request timings both runtimes already write to the
session log llmctl creates and owns. llama.cpp prints them on completion:

```text
slot print_timing: id 3 | task 131 | prompt eval time =  1419.87 ms / 348 tokens (…)
slot print_timing: id 3 | task 131 |        eval time = 15444.75 ms / 258 tokens (…)
```

FastFlowLM puts a `usage` object on the closing `ChatCompletionChunk`, with the
token counts and durations behind them. Each runtime parses its own dialect;
`throughput_parser` resolves the parser by runtime *name*, the same exception as
`templates_for` and for the same reason — session records are read off disk long
before any backend is in hand.

What is shown is the **latest** measurement, unaveraged: the runtime's own
summary of the last request it served, which is what the log view would tell you
and what a benchmark would report. llmctl times nothing itself, and could not
usefully — wall-clock timing cannot tell generating from idling, so a server
that produced 20 tokens in a second and then sat quiet would appear to slow
down while doing nothing. Only the runtimes know how much of the elapsed time
was work.

The mid-request progress lines llama.cpp also emits (`n_decoded = 1653,
tg = 18.51 t/s, tg_3s = 19.09 t/s`) are not parsed. They report a rate but no
duration, so they cannot be combined with the completion lines, and the
completion figures already say what the last request achieved.

Reading is incremental (`session::logtail`): the manager polls every tick and
these logs reach tens of megabytes, so a `LogTail` remembers its offset and
returns only whole lines appended since. The first poll primes from the last
64 KB, which is what lets a session rediscovered after an llmctl restart show a
rate immediately instead of waiting for the next request.

**Consequences:** No new flags, no restart, no HTTP polling, and a runtime that
logs its timings needs one function to join in. The figures update when a
request *finishes*, so a long generation shows the previous request's rate until
it completes. Session rows became columnar to carry the new fields — model,
profile, port, size, backend, `tg`, `pp`, uptime — shedding the least useful
first (size, backend, profile, `pp`, uptime) as the pane narrows, rather than
right-to-left; the Detail pane always carries all of them. Columns are separated
by four spaces, enough that the eye reads the row as columns rather than one run
of text. At the pane's 60% share that puts the whole set at a terminal around
190 columns wide; narrower than that the size goes first, which is the least
missed.

Sessions are drawn **grouped under their runtime**: the runtime's name heads its
sessions, which are indented under it. A flat list made every row carry a
backend column to say what it was running under; the heading says it once for
the group, and the shape answers "what have I got up on the NPU?" at a glance.

The grouping is an ordering of the manager's list, not a rearrangement in the
renderer. The cursor is an index into the sessions, and every action — stop,
restart, log view — uses that index, so a displayed order that differed from the
stored one would send the cursor jumping between groups on each keypress. The
manager regroups on launch and on rediscovery, stably, so a group's launch order
survives; the renderer only emits a heading wherever the runtime changes, which
keeps it truthful about a list that arrived ungrouped instead of filing a
session under the wrong name. Headings are rows the cursor never lands on, so
the selected session's row is looked up rather than assumed.

Within a row, no column is ever omitted: a session with no measurement yet shows
`tg --.-- t/s` and `pp --- t/s`, and a record with no size or backend shows a
dash. A cell that disappeared would shift every cell after it out of line with
the rows above and below, which defeats having columns at all. The figures
themselves are right-aligned in a fixed field so their digits stack. The model
name no longer folds in the profile, which is now a column of its own.

Cells are truncated and padded in **terminal columns**, not in `char`s. The
distinction only shows up on text the user supplies — a profile name is typed
into a prompt — but a CJK or emoji glyph occupies two columns, so ten of them
pass a ten-character limit and then draw at twice the width of the field
reserved for them, taking every column after it out of line with the rows above
and below. The modal dialogs are sized the same way, since ratatui wraps in
columns too: a question measured in `char`s gets half the rows it needs, and
what falls off the bottom of a delete confirmation is the footer naming the two
answers.

Padding a fixed field cannot shrink what it is handed, so the *formatter* owes
the layout its bound: `format_rate` is documented and tested never to exceed
the five columns the rate cell reserves. Two values used to escape it — a rate
just under a hundred, which `{:.2}` rounds up to `100.00`, and a prefill rate
past five digits, which small models reach — and either shifted every column
after it.

The name column takes what the names in the pane need — the widest of them,
between `MIN_NAME` and `MAX_NAME` — and columns are dropped until it fits, so a
name is cut only when it is longer than the cap or the pane is genuinely tiny.
It used to ask for `MIN_NAME` and then absorb everything left over, which failed
at both ends: a 106-column pane cut a twenty-one character name while keeping a
backend that never changes, and a 200-column pane put sixty blanks between the
name and the profile, leaving the row reading as two unrelated halves. One plan
is computed for the whole list rather than per row, because rows that sized
their own name columns would stop lining up. What the drop leaves over is
bounded by the column it dropped: if the slack were enough to keep that column,
it would not have been dropped.

The size and compute backend shown per session are recorded at launch
(`SessionRecord::size_bytes` and `device`), because neither can be recovered
afterwards: the backend appears in no endpoint and, when `device` is left at
`default`, in no argv either. `RuntimeBackend::device_label` resolves it — the
selected device with its ordinal stripped (`ROCm0` → `ROCm`), else the first
device the runtime discovered, which is the one llama.cpp itself would pick.
`gpu-layers` overrules both: offloading zero layers runs the model on the CPU
whatever `--device` names, and a CPU-only profile that reported `ROCm` would be
reporting the accelerator it deliberately declined to use.

Running on the CPU is also a device choice in its own right: llama.cpp's
`--list-devices` lists only accelerators, so the llama.cpp backend appends a
synthetic `CPU` entry after them (last, so `default` still resolves to the
accelerator llama.cpp picks first). Profiles store `CPU`, the schema's
`cli_value` emits it as `--device none` (llama.cpp's "don't offload"), and
`gpu-layers` can stay at 999: with no device there is nowhere to offload to.

A restart keeps the session's slot but not its figures. The replacement is a new
process writing a new log from byte zero, so the rates and the `LogTail` offset
are reset with the pid — carrying either across would show the old process's
throughput as the new one's until the first request completed.
Records written by an older llmctl carry neither and show nothing rather than a
guess.

## ADR-017: The session log tails beside the list, from lines already read

**Status:** Accepted — implemented (`l`/`→` in the Session Manager)

**Context:** `L` opened the log full screen, which hides the session list
entirely. That is the right shape for reading back through a startup failure and
the wrong one for the question actually asked while a server runs — what is this
thing doing right now? — because answering it meant leaving the view that shows
every other session, then coming back.

**Decision:** `l` / `→` swaps the Session Manager's right-hand column between
the Detail pane and a live tail of the selected session's log; the same key
swaps back, and `L` still gives the log the whole screen.

The pane reads no files. `SessionManager::refresh` already polls every session's
log each tick through a `LogTail` — that is where the `tg`/`pp` rates come from
(ADR-016) — and until now it parsed those lines and dropped them. It now also
keeps the last `RECENT_LINES` of them per session, so the pane costs one
`VecDeque` push per new line and nothing at all per frame. Re-reading the file
instead, the way the full-screen view does, would mean `read_log_tail` over tens
of megabytes on every tick the pane is open; the full-screen view can afford it
because nothing else is on screen and it is open briefly.

Lines are cleaned on the way into the buffer rather than on the way out. A
progress bar redrawn a thousand times is one line holding a thousand states
(`logtail::visible_line`), and reducing it on every frame would be work repeated
for an answer that never changes. Those helpers moved from `app` to
`session::logtail` for this: both readers now share one definition of what a
terminal would have shown.

The pane always shows the end of the log and cannot be scrolled, because `j`/`k`
still move between sessions — there is no second cursor, and inventing one would
make the arrow keys mean different things depending on an invisible focus. `L`
opens the view that does scroll. The rows are wrapped by `wrap_hard` rather than
ratatui's `Wrap`, because bottom-anchoring needs an exact row count and word
wrapping yields one only after the fact; a log line is mostly paths and figures
anyway, which break at spaces badly.

A download has no log, so its Detail pane holds the column whatever the toggle
says, and toggling on a selected download does nothing rather than blanking the
pane.

The column takes 43% of the body, and disappears below the 44 columns it needs
to say anything — around a 102-column terminal. Narrower than that, every Detail
line wraps into fragments and a log tail shows a few characters per row, so the
pane stops answering questions while still taking width from the list, which is
the one thing on the screen that has to stay legible. The jobs list then spans
the whole body, and `l` opens the log full screen rather than doing nothing,
since that is the only place a log can go on a terminal that size.

**Consequences:** The Detail pane now has a peer, which sharpens how much of it
is duplication: nine of its fifteen facts are already in the row beside it. What
it keeps that nothing else shows — PID, CPU, memory, endpoint, the tokens and
seconds behind each rate, the command line — is the shape a trimmed pane would
have. That rework stays on the roadmap; this change does not depend on it.

## ADR-018: Below 80x24, llmctl says what it needs instead of drawing

**Status:** Accepted — implemented (`render_too_small`)

**Context:** The interface degrades as the terminal narrows: session rows shed
their least useful cells, and under about 102 columns the pane beside the list
goes entirely (ADR-017). Degradation has a bottom, though. At 40x12 the browser
is three panes about ten characters wide; at 24x8 it shows `hug` and `lms` and
nothing else. Popups fare worse — the delete confirmation once panicked on a
`clamp` below 48 columns — because they size themselves to their content and
have nowhere to open.

**Decision:** Below 80 columns or 24 rows, llmctl draws one centred message
naming what it needs and what it has (`80x24 needed - 62x18 now`) and nothing
else. 80x24 is the classic terminal size and the point where the three-column
browser still reads as three columns; the app is expected to work at it, not
merely start.

The message is plain centred lines with no border, because it has to survive
sizes where a bordered popup would have nothing left inside it — it is drawn and
tested down to a 1x1 terminal. It is checked per frame, so a resize in either
direction is picked up on the next tick with no state to reset.

A floor is a worse answer than degradation everywhere above it, which is why it
sits this low. A gate at, say, 120x30 would refuse terminals llmctl is entirely
usable in — the session manager reads well at 60x18 — and llmctl is exactly the
app people keep in a narrow split beside a server log.

**Consequences:** The help overlay is ~44 rows of content and is clipped at
24 rows, which is now a supported size: the sections past Options do not fit.
Either it scrolls or it lays out in two columns when the terminal is short.


## ADR-019: Explicit state and resource ownership at runtime boundaries

**Context:** Runtime catalogs and modal state were coordinated through unrelated
fields, resolved options cloned static metadata, and command constructors relied
on positional arguments. Blocking scans/readiness probes ran on the input loop.
Detached sessions changed SIGCHLD for the entire process, interfering with
subprocess capture and failed exec handling.

**Decision:** Keep the synchronous terminal loop and use standard worker threads
for scans and readiness. Catalog workers serialize per runtime and coalesce
requests; readiness workers are bounded and identify the exact session process
and endpoint. Split browser, transfer, session-view, and modal state into owners,
with one active input modal. Use explicit catalog entry/source variants behind a
compatibility DTO, stable runtime IDs, and backend-owned transfer capabilities.

The supervisor retains and reaps its own `Child` handles. It never changes
SIGCHLD; dropping it hands remaining waits to background threads without killing
servers. Runtime command constructors accept named requests, and resolved option
rows borrow static domain metadata while owning model-specific values/defaults.
Profile/session writes report errors and use atomic replacement; numeric values
are validated before launch, including values loaded from disk.

**Consequences:** Existing profile keys and cache formats remain readable. Local
process lifecycle tests can run in parallel; inference/hardware/network tests
remain opt-in. Initial discovery still runs before the first frame, and the UI
may briefly display its previous catalog while a refresh is pending. No Tokio
runtime or supervisor daemon is required. Formatting, build, tests, and strict
Clippy checks run in CI to preserve the verified baseline.

---

## ADR-021: The Session Manager's Monitor replaces the Detail pane

**Status:** Accepted (2026-10-24); machine figures removed (2026-10-26).

**Context:** The Detail pane beside the session list mostly restated the row it
sat next to (see the roadmap). `strata monitor` showed what a live view of a
server could be instead: tiles with a current value and a minute of history,
then how full the machine is, then the latest requests. It is a full-screen
monitor fed by Strata's own `/metrics`. llmctl's servers have no such endpoint,
and the session list should stay visible.

**Decision:** The column beside the list becomes a **Monitor**. `l`/`→` still
swaps it for the log tail. The pane is titled ` Monitor │ Log ` with the view on
screen highlighted, so the key reads as a switch between two named views. A
download gets a Monitor of its own (see *Downloads* below).

*Layout.* Tiles are boxed, with the title in the border, so the pane reads as
panels rather than loose text. One header line, as `strata monitor` heads its view: `● Running ·
http://127.0.0.1:8000/v1 · gemma-4-e4b 16K · 38m 32s`. That is status, the
endpoint (what one copies out to point a client at the server), the model with
its context size, and uptime. The model name truncates first when the pane is
narrow. The compute backend is a column of the row beside it, and the PID is to
become one. A narrow pane sheds the uptime and then the name, which the list
shows, before it wraps. Next come the decode and prefill tiles and the
context-fill bar. The log path and command are
left out: `L` and `y` reach them. A list of recent requests was tried and
dropped; it belongs in a Requests view.

*Sources.* Everything comes from the server's own log:

- Per-session rates come from the throughput samples already parsed from the
  log (ADR-016). `Throughput` now keeps its last sixty measurements and pairs
  a prefill followed by a decode into one request. Both runtimes report them in
  that order.
- Live progress comes from the log as well. While a request runs, llama.cpp
  prints `prompt processing, n_tokens = 2048, progress = 0.76, t = 7.47 s /
  274.25 tokens per second`, then `n_gen = 865, tg = 34.99 t/s, tg_3s = 29.75
  t/s` (older builds: `n_decoded = …, tg = …`), about every three seconds.
  These drive the header's status (`▶ Reading 76%` / `▶ Generating 781
  tokens` in place of `● Running`, with no rate), the live
  decode and prefill tiles, and the Session Manager's `tg`/`pp` columns, which
  show a live figure in green. The three-second `tg_3s` is preferred over `tg`,
  which averages back to the start of the request. A live reading lapses after
  ten seconds without another, so a cancelled request cannot leave a session
  looking busy.
  - FastFlowLM 1.0.10 reports stages, not progress: `Start prefill...`,
    `Prefill chunk 2/4 with 512 tokens`, `Start generating...`, and `NPU Lock
    Released!` after every request, cancelled ones included. So the header
    reads `▶ Reading` (with a percentage for a prompt of several chunks), then
    `▶ Generating` with no token count, and the tiles keep the last finished
    rate, since no live rate exists. Decoding prints nothing until it ends, so
    these readings stand until the release line rather than lapsing after ten
    seconds (`Live::until_done`, `LogParsers::ends`).
  - Live readings are kept per server slot (llama.cpp's `id N` on every slot
    line), and a summary ends only the request in its own slot. Parallel
    slots interleave their lines in one log, and one request finishing must
    not make another still generating read as idle. With several running,
    the one that reported last speaks for the session.
- Context size and use come from the log too, through a second per-runtime
  parser beside the throughput one (`runtime::context_parser`).
  - llama.cpp gives the per-slot size at load (`n_ctx_slot = 16384`) and the
    slot's whole context when a request releases it (`stop processing:
    n_tokens = 97`). That count includes the cached prefix, which the
    `prompt eval` count leaves out.
  - FastFlowLM gives both in each closing usage chunk (`active_kv_tokens` of
    `max_kv_token_capacity`).
  - No HTTP is needed. A rediscovered session's log tail resumes near the end
    of the file, past llama.cpp's one-off load line, so its capacity is read
    from the first 256 KiB of the log instead (`context::capacity_from_head`).

*Cadence.* The tick stays at 250 ms. Rate histories advance per request, not
per second, sixty deep, so an idle server's sparkline does not decay to zero.

*Rendering.* The Monitor is text. Sparklines and bars are block characters
built by pure functions in `ui/monitor.rs`, so widths are unit-tested against
the narrowest pane rather than eyeballed. Sparklines are two rows tall
(`SPARK_ROWS`, sixteen levels); one row of eight flattened every history into a
strip. Tiles go two to a row from 38 columns and one below that.

*Mouse (2026-10-26).* llmctl captures the mouse so the wheel scrolls what is
under the pointer: the browser's current column, the session list, the Log pane
beside it (which keeps its last 200 lines and otherwise follows the tail, with
`↓ N more rows` on its border while scrolled back), and the full-screen log.
Without capture, terminals turn the wheel into arrow keys, which moved the
session list whatever the pointer was over. The browser's parent and preview
columns ignore the wheel: they are not always lists (root, catalog parent,
option detail), and moving one would rebuild the column in focus or change a
selection out of view. Clicks are not used, and an open popup ignores the wheel. Capture is released around foreground tools (chat,
benchmark), on exit, and by a panic hook. The cost is the usual one: selecting
text with the mouse needs Shift held.

*Machine figures: tried and removed (2026-10-26).* The first cut also showed
the session's CPU and RSS, the GPU (busy, clock, power, temperature), VRAM/GTT
and RAM bars, and PCIe link and throughput. All of it went: it duplicated what
nvtop and btop already do better, across vendors, and it had no answer for
several GPUs — tiles per GPU push the session off the pane, and following one
hides where a split model sits. The Monitor keeps only what the server itself
reports, which no system monitor can see. What was learned, for whoever
revisits it:

- NVIDIA's driver publishes none of `amdgpu`'s sysfs files. `nvidia-smi
  --query-gpu` costs tens of milliseconds a call (so a worker thread), and
  `nvidia-smi dmon -s t -c 1` gives PCIe MB/s each way. Inside a distrobox the
  driver is visible but `nvidia-smi` usually is not; the host's runs through
  `distrobox-host-exec` in about 80 ms.
- AMD discrete cards report their link in sysfs (`current_link_speed`/`width`)
  but RDNA has no throughput counter; `pcie_bw` is Vega and older and sleeps a
  second per read. An APU's link is the bridge inside the chip (Strix Halo:
  `00:08.1`, Gen4 x16), told apart by a `gpu_metrics` format revision of 2 or 3.
- Strix Halo's `gpu_metrics` v3.0 DRAM read/write counters read about 52 GB/s
  against a `llama-bench` decode moving about 150 GB/s of weights. They cover
  the whole SoC, and as 16-bit MB/s fields cannot pass 65.5 GB/s.

*Downloads (2026-12-01).* A selected download gets a Monitor of its own,
titled ` Monitor ` alone since a transfer has no log. The header has the
session's shape: `⇩ Downloading 46% · <repo/file> · 3m 12s left`, in the
glyphs and colours the list uses for the same states. A narrow pane sheds the
time left first, then truncates the name from the left, keeping the file and
quantization. Below it, one full-width Speed tile (current speed and the
average over time spent downloading) and a `Downloaded` bar; a finished,
cancelled or failed transfer then says where it landed, how to resume it, or
why it failed.

- Unlike a session's per-request rates, transfer speed is a flow, so
  `downloads::TransferRate` samples it on the 250 ms poll over fixed one-second
  windows, 240 deep. A stalled transfer then reads as zero rather than its last
  figure. Time paused (cancelled, interrupted, waiting for `R`) is not counted.
  The displayed speed averages the last three windows; the time left uses the
  last ten, so it does not jump with each stall.
- The Hub downloader reported progress only every 8 MB, which on a slow link is
  one report per several seconds — a chart of zeros and spikes. It now also
  reports every 250 ms (`hf::PROGRESS_PERIOD`).

**Consequences:** No new dependencies, endpoints, or launch flags. llama.cpp's
`/slots` (serving state) is a follow-up. Request statistics drawn from the same
log are the natural next addition. The other views Strata offers (Requests,
Connect, Engine, …) are on the roadmap. Whether a model fits the GPU is a
question for launch time, not for a live bar.

## ADR-022: Debug sessions record requests through a relay on the public port

**Status:** Accepted (2026-12-01).

**Context:** Debugging an agent or a chat client against a local model means
seeing what it actually sent — the system prompt, the history, the tools — and
what the model did with it, reasoning included. Neither runtime says. Checked
against llama.cpp b12359:

- `-v` logs every streamed chunk and the parsed final message (reasoning and
  answer), but not the request's messages, and wrote ~2,700 lines (940 KB) for
  one 119-token reply. Parsing that is not viable, and it slows the server.
- `--log-prompts-dir` writes the templated prompt only — no answer, no
  reasoning, and the messages already flattened into chat-template tokens.
- `/slots` carries token counts, no text.

So the wire is the only place a conversation can be read whole, and that works
the same for FastFlowLM.

**Decision:** A per-profile `debug` option (`off` by default, both runtimes) puts
a recording relay in front of the server.

- *The option is llmctl's own.* `OptionSpec.cli` is empty, which
  `Command::append_options` skips, so it never reaches a command line. It is
  one shared `runtime::DEBUG_OPTION` in both runtimes' tables.
- *The relay is a process, not a thread.* Sessions outlive the TUI (ADR-005),
  so recording has to as well. The relay is the llmctl binary itself,
  `llmctl relay --host H --port P --upstream U --transcript F --watch PID`,
  spawned detached by the same supervisor. It exits when the server is gone:
  it watches the pid llmctl spawned and, if that was a launcher that handed off
  and exited, re-acquires the real server from `/proc` by binary, model token
  and private port (`--server-binary`/`--server-token`, the same
  `proc::find_server` the Session Manager uses), leaving only after three
  seconds with neither. llmctl also stops it on stop, kill, restart, a crash
  seen by refresh, and when rediscovery prunes a dead record.
- *Identity stays with the server.* The relay and the server are two sessions
  of one record: `SessionRecord.relay` (`pid`, `upstream_port`, `transcript`)
  is added beside the server's own fields, which keep meaning what they always
  did. `port` stays the public port (endpoint, list column, health probe — which
  therefore checks the whole path), and `server_port()` gives the private one
  for `/proc` re-acquisition. Wrapping the server in the relay was rejected:
  with the distrobox `llama-server` wrapper, killing the launcher leaves the
  in-container server running, and llmctl already knows how to find and signal
  that process directly. A relay is recognized by its transcript path on its
  command line, so a recycled pid is never signalled.
- *Ports.* The server gets `--host 127.0.0.1 --port <kernel-chosen>`; the relay
  binds the profile's host and the port `resolve_port` picked, as a server would.
- *Forwarding.* Plain std threads and HTTP/1.1, no new dependencies. Each
  request goes upstream on its own connection with `Connection: close`, so the
  end of the server's bytes is the end of its reply and the relay never frames a
  response. Bytes are written to the client as they arrive (streaming is not
  delayed) and decoded from a copy: chunked encoding, then SSE `data:` lines.
  A client `Expect: 100-continue` is answered by the relay. An unreachable
  server is a 502, which the health probe reads as still loading. A request
  body is read into memory as it arrives, never sized from the client's
  `Content-Length`, and one over 128 MiB (declared or chunked) is answered 413
  rather than read: the relay may face a network, and must not be the weak
  point that takes the endpoint down. Every line read is bounded as it is
  read, not after it ends: a request head to 64 KiB in all, a chunk-size or
  trailer line to 4 KiB. At most 128 clients are served at once (one more gets a
  503 without a thread), a client quiet for 60 s or not reading a reply for
  120 s is let go, and a worker that cannot be started drops its connection
  rather than the relay.
- *Cancellation.* While the relay waits on the server — a non-streamed reply
  or a long prefill writes nothing for a while — a thread peeks at the client
  socket (`MSG_PEEK`, so a keep-alive client's next request is not consumed).
  A close shuts the server connection, which llama.cpp takes as a cancel
  (`cancel task`, slot released), and the request is recorded as 499. A client
  that half-closes its side after sending a request would be read as leaving;
  HTTP clients do not do that.
- *What is recorded.* POSTs to `…/chat/completions`, `…/completions`,
  `/completion`, `…/messages` and `…/responses`; everything else passes through
  unrecorded. The transcript is JSONL: a `request` event (body as JSON, with
  encoded payloads elided to their size — base64 `data:` URLs, and base64
  `data`/`file_data` members; text is never judged binary by its looks), a
  `delta` event at most every 200 ms while a reply streams, and a `reply` event
  with the whole reply, status, time and error. `Assembler` recognizes each API
  dialect by its fields rather than by the endpoint. Over 32 MB the file is
  rotated to `.1`; the Debug pane reads the newest 8 MB and keeps 100 requests.
  Restarts append to the same transcript; removing the session deletes it.
- *The view (revised 2026-12-02).* A recorded request is shown as turns:
  settings line, system/user/assistant/tool, thinking dimmed, answer, tool
  calls, finish reason, following its streaming tail. The first cut put this in
  a third per-session tab (`l` cycling Monitor → Log → Debug) with `[`/`]` to
  step between requests; finding a request that way was the hard part. It is
  now a **Requests** pane in the jobs column, below Downloads:
  - *Across sessions.* One list, newest first, of every recording session's
    requests, running or stopped (a stopped session's transcript lasts until
    `d`). The selection is shared with Sessions and Downloads, so while it is on
    a request no session is selected and a per-session filter would have
    nothing to follow; one timeline also suits an agent using two models. Each
    row: status glyph, time, model, the last thing the client said (user
    message, tool result, or prompt), and duration — or the status code on
    failure. A recording session that is running shows `◉` in place of `●`
    (`◉ Running · recording` in the Monitor header); other states keep their
    own glyphs, since there the server is not serving. A separate marker column
    was tried first and dropped: it cost two columns on every row.
  - *Order and the cursor.* The shared selection runs Sessions, Downloads, then
    Requests. Requests come last because new ones arrive at the top of their
    list, and anything ordered after them would shift under the cursor; the
    pane is drawn last too. A selected request is pinned by id as newer ones
    arrive, except the newest, which the cursor follows, so a live session can
    be watched hands-free. `Tab` jumps to the next pane with rows.
  - *Layout.* Without a recording session nothing changes (Sessions 70%,
    Downloads 30%). With one: Sessions 40%, Downloads sized to their rows (3 to
    8), Requests the rest.
  - Selecting a request puts it in the column beside the list, titled ` Debug `;
    `PgUp`/`PgDn` and the wheel scroll it, and `L` opens it full screen, where
    `[`/`]` move to older and newer requests.

**Consequences:** One extra process and one loopback hop per debug session; the
hop costs far less than a token. The session command `y` yanks is the server's,
on its private port. Every recorded conversation is on disk in clear text,
which is why the option is off by default and the file goes with the session.
Transcripts and session logs (FastFlowLM logs request bodies) are created
owner-only (`0600`, existing files narrowed on open), and the log directory is
set to `0700` at startup, whatever the umask.
Follow-ups: tool-call arguments stream only at the end of a reply, and there is
no search across requests or "copy as curl" yet.

## ADR-023: Hub downloads use parallel ranges over HTTP/2

**Status:** Accepted (2026-12-04).

**Context:** Model downloads ran at about 1 MB/s on a link that carries far
more. Measured on 2026-12-04 from a machine whose traffic leaves through a
VLESS/Vision proxy tunnel: one HTTP/1.1 stream from the Hub's CloudFront CDN ran
at 0.5–1 MB/s, while one HTTP/2 stream from the same edge ran at 6–7 MB/s.
HTTP/1.1 was fast from the tunnel's far end and from the ISP directly, so the
tunnel is what slows it. ureq 2.x speaks only HTTP/1.1. Separately, a single
stream of either kind is held to whatever its CDN edge gives, and edges varied
from 1 to 8 MB/s between requests.

**Decision:**
- *HTTP/2 for transfers.* `hf::download_file` fetches through reqwest's blocking
  client (`http2`, `rustls-no-provider`), with `ring` installed as the rustls
  crypto provider: ureq already links it, and reqwest's default aws-lc-rs added
  ~5 MB to the binary. Its blocking `timeout` bounds each read, so it
  keeps the 120 s stall detection. The small API calls (`tree`, the catalog)
  stay on ureq: they are not throughput-bound, and moving them gains nothing.
  reqwest runs a tokio runtime on a thread of its own; nothing else in llmctl
  becomes async (ADR-007 relaxed).
- *Parallel ranges.* A file of at least 64 MiB is fetched as up to four byte
  ranges (each at least 32 MiB), each with its own client and so its own
  connection. The first range grows the scratch file the caller gave; every
  other range grows a side piece `<scratch>.from-<offset>`. The pieces are
  appended in order once all are in. The scratch file's length therefore only
  ever counts real bytes from offset zero, and the callers' existing rule —
  "the scratch file has the expected size, so it is complete" — still holds.
- *Resume.* The offset in each piece's name is the whole record of the split: a
  resume keeps the earlier boundaries, asks only for each range's missing
  bytes, and first appends any piece that already continues the scratch file
  (one appended before a crash but never deleted is dropped, one that overlaps
  is trimmed).
- *Work stealing* (added 2026-12-04, after the first real use). Fixed ranges
  let the slowest connection set the pace for the end of a download: on a
  21 GB file one of four streams fell to 270 KB/s and held the transfer back by
  an hour, while a fresh connection to the same bytes got 10 MB/s. Now a stream
  that finishes takes over the back half of the range with the most left (if
  that half is at least 1 MiB), on a new connection, and the victim stops at
  its new end. At most four streams run at once, also when a resume finds more
  pieces than that.
- *Replacing slow connections.* Connections to the CDN differ wildly and
  degrade — four opened together ran at 4.7 MB/s, 2.5 MB/s, 1 MB/s and 50 KB/s,
  and later every open one sank to 60–275 KB/s while fresh ones got 2–6.5 MB/s.
  Each stream measures its speed over 10 s windows; one 8× slower than the best
  any stream has reached in this transfer (now or earlier, so streams that
  degrade together are still caught) drops its connection and resumes on a new
  one. A read that fails or stalls (30 s read timeout) after the attempt
  delivered data does the same. Neither counts as a failed attempt, and each
  needs progress first, so neither can loop.
- *Fallback.* A ranged request answered with 200 means the server ignores
  `Range`; the pieces are deleted and the file is fetched as one stream, as
  before.
- Callers count progress with `hf::partial_bytes` (the scratch file plus its
  pieces), and delete or protect the pieces wherever they delete or protect the
  scratch file.

**Consequences:** On the measured path a 1.6 GB GGUF went from ~1 MB/s (21–31
min) to 8.6 MB/s on average (3 min), byte-identical by SHA-256. Merging copies
the pieces once at the end, a few seconds of disk work per gigabyte. reqwest
(hyper, h2, tokio) grows the release binary from 7.9 MB to 10.1 MB, and a second
HTTP client sits beside ureq. The stream count is a constant, not a config option, until
something needs it tuned.

## ADR-024: Loom as a package-addressed runtime, launched through a deployment document

**Status:** Accepted (2026-12-07). Phase 0 spike, Phase 9.1 (running
installed packages) and Phase 9.2 (online catalogs and downloads).

**Context:** [Loom](https://rocm.github.io/hrx-system/loom/) (`hrx-loom`,
PyPI) is AMD's experimental compiler + runtime; `loom-serve` hosts models
over an OpenAI-compatible HTTP API on CPU (`task`), AMD GPU (`amdgpu`), XDNA NPU
(`xdna`) or Vulkan. A model is a **package** — a directory holding `model.json` (the
card: programs, services, variants, named presets with `execution` capacities),
`.loom` programs JIT-compiled at load, a tokenizer, and weights (usually an
upstream GGUF). Community ports live on the Hub as `loom-fun/<owner>-<model>-loom`
(76 repos on 2026-12-07, each with an `info.json` holding the card's features,
native context, `memory_bytes` and per-device test gates); `loom-fetch --list
--json` lists a separate curated catalog pinned to the installed SDK (6 models).

The spike ran SDK 0.3.0 (`~/.local/bin/loom-*`, distrobox wrappers into
`loom-box`, like `llama-server`) on Strix Halo (Radeon 8060S) and established:

- `loom-fetch <src> --preset=P --output=DIR --no-input --json` installs a package.
  A preset **must** be named under `--no-input` (else "select explicitly").
  `model.json.lock` lists every payload file with `size` and `sha256`, so
  progress can be measured against expected bytes. `--dry-run --json` gives the
  plan without fetching. `--origin=checkpoint=<hf snapshot dir>` reuses a GGUF
  already in the HF cache; `--materialize=share` installs symlinks into the
  HF cache's content store (`hub/blobs/<xx>/<hash>`) instead of copies.
- Packages built and gated under hrx-loom 0.1.0 served unchanged on 0.3.0. Cards
  and `info.json` carry no minimum SDK version.
- `loom-serve --device=amdgpu --listen=H:P --model=<dir>`: listener up in
  ~0.5 s, the 0.6B model ready in ~1.5 s. The `{"event":"ready"}` line goes to
  **stderr** (the docs say stdout), and means only "listener up".
- Readiness: `/healthz` = listener; `/v1/ready` = 200 only once the model admits
  inference. A registration that fails *after* startup (e.g. a context above the
  model's limit: "llm requires … a context of at most 40960") leaves the process
  running with `/v1/ready` at 503 forever — the error is only in `/v1/status`
  (`data[].loom.registration == "failed"`, `data[].loom.error.message`). Failures
  at startup (bad pool backing) exit with the reason on stderr.
- Context is not a CLI flag. A deployment document passed as `--model=serve.json`
  overrides it: `{"name": "<id>", "model": {"path": "<pkg>/model.json", "preset":
  "chat"}, "definition": {"kind": "text", "context_capacity": 8192, "rows": 2,
  "prefill_capacity": 2048, "max_tokens": 1024}}` — `/v1/models` then reports
  `context_length: 8192`. `name` becomes the request model id; `/` is allowed,
  so it can stay the card's `model.id`.
- Throughput: `--heartbeat_ms` prints nothing to stdout/stderr, and no flag
  makes the server log requests. `GET /logz` (with `X-Loom-Model` for one
  model's records, `X-Loom-Cursor` to resume) returns JSONL: `epoch` records
  time every scheduling step (`model_ns` for `prefill_tokens` or
  `decode_tokens`), `request_stats` summarizes each finished request
  (`first_token_ns`, `duration_ns`, `queue_ns`, `position`, its token
  counters), and a `counters` snapshot closes each batch. The ring holds only
  128 records — about 60 decoded tokens at 270 t/s — and lags the snapshot: a
  request's last steps can arrive after `counters` already counts it finished.
- `loom-serve` drops an HTTP/1.0 request without answering. llmctl's readiness
  probe spoke HTTP/1.0 and now sends HTTP/1.1 with `Connection: close`.
- Streaming chat with `stream_options.include_usage` ends with an OpenAI-style
  usage chunk; the debug relay (ADR-022) needs no Loom dialect.
- Process identity: the wrapper's pid is `podman exec`; the real
  `/opt/loom/bin/loom-serve` runs under conmon in its own session, its cmdline
  carrying the original argv (so the package/deployment path works as the
  `/proc` token). SIGTERM to its process group shuts it down in < 0.5 s and the
  wrapper exits with it.
- Two `amdgpu` servers run side by side fine. On `xdna`, the default `elastic`
  pool fails at startup ("no native memory route supports the complete pool
  scope") — NPU needs `--pool_backing=fixed`. With it, the SDK's NPU model
  (Qwen3-Embedding-0.6B) still failed to register on this box ("XDNA image does
  not match the admitted native context"), alone or in pairs, so NPU concurrency
  is unverified.
- `loom-benchmark` benchmarks `.loom` kernels, not a served model. There is no
  chat CLI.

**Decision:**
- *Backend.* `src/runtime/loom.rs`, `LoomBackend`, behind `RuntimeBackend`
  (ADR-011). Binaries `loom-serve` and `loom-fetch` found as llama.cpp's are;
  version parsed from the `loom-serve X.Y.Z (commit …)` line, tolerating
  distrobox banners.
- *Packages live in llmctl's tree:* `~/.config/llmctl/models/loom/<owner>/<repo>/`
  holds `package/` (what `loom-fetch` installed, found by its `model.json`),
  `profiles/` and `serve/` (generated deployments). One package per repository.
- *Launch via a generated deployment document,* not bare `--model=<dir>`, so
  context / rows / prefill / max_tokens are ordinary profile options. llmctl
  writes it beside the session record, with `name` = the card's `model.id`, and
  clamps `context_capacity` to the native context (`info.json`
  `card.features.context.value.native`, else the preset's) before launch.
  `--preset` is a per-model enum read from the card.
- *Readiness* is `/v1/ready`. Until the model is ready, the telemetry poll
  reads `/v1/status`; a `failed` registration writes `llmctl: the model failed
  to load: <Loom's message>` into the session log and stops the server, so the
  session ends Crashed with the reason in its Log pane and the device is freed.
- *Throughput* comes from `session::telemetry`: for a runtime named in
  `runtime::telemetry`, the session manager polls the server every 500 ms on a
  worker thread, one poll in flight per session, straight to the server past
  any debug relay. ADR-016's rule holds — the figures are the server's own,
  fetched instead of tailed. Measurements and context used come from
  `request_stats` (prompt = input − output tokens over the time to first token;
  the rest of the output over the remaining time, queueing excluded). The live
  rate comes from the batch's `epoch` records, and whether a request is
  running from the `counters` snapshot alone, so late steps cannot revive a
  finished request. Context size comes from `/v1/status`'s `context_length`.
- *Endpoint and identity in Loom's spelling.* Flags are `--flag=value`;
  `--device x` is rejected. `session::proc` accepts a model token as the value
  of a `--flag=` argument and a port at the end of a `--flag=host:port`, and the
  launch path rewrites `--listen=HOST:PORT` for port resolution and the debug
  relay.
- *Downloads split the work* (revised in 9.2 from "all through `loom-fetch`").
  `loom-fetch` fetches weights through `huggingface_hub`, one HTTP/1.1 stream:
  measured 2026-12-07 at 0.25–1.3 MB/s, a 45-minute ETA for a 769 MiB GGUF,
  with no progress llmctl could read. So a transfer (`loom/transfer.rs`) reads
  the card and lock at the source's revision, picks the preset's files (the
  strings under its variant and service that name lock entries), downloads each
  Hub origin's blobs with `online::download_model` — parallel ranges, resume,
  real progress (ADR-023) — into the standard Hugging Face cache, then runs
  `loom-fetch <source> --preset=P --output=<repo>/package.part
  --origin=<name>=<snapshot> --materialize=share --no-input --json --quiet`.
  `loom-fetch` still owns verification, origins, `.xz` unpacking and the card;
  it links the cached weights instead of downloading them. The scratch
  directory is renamed to `package/` only on success, so a half-installed
  package is never scanned. Measured: 806 MB in 68 s, 1.1 GB in 31 s; an
  interrupted transfer resumed. Cancelling stops `loom-fetch`, including the
  real process behind a distrobox wrapper (found by its `--output=` argument).
  When a card pins a commit the publisher has since squashed away (unsloth,
  2026-12: every pinned URL a 404), the transfer moves that origin to the
  repository's head, but only if each blob it needs has the lock's sha256
  there; otherwise it fails naming the changed file.
- *Preset* (revised 2026-12-07, 9.3): a card with more than one preset opens a
  picker on `d` (`RuntimeBackend::transfer_variants`), each preset with its
  download size and context, the transfer then carrying the choice
  (`ModelTransfer::variant`). The cursor starts on the preset the publisher's
  `info.json` quick start names for this GPU, else `chat`, else the first by
  name (serde_json sorts keys, so the card's own order is lost). A transfer
  already under way is revealed or resumed as it stands, without asking.
- *What the publisher says is shown* (9.3, `loom/info.rs`): hovering a package
  splits the preview into its profiles and a Details panel — presets,
  `card.features` (context, images, tools, thinking, MTP depth) and, for this
  machine's GPU, the test gates passed or failed, the memory needed, and the
  latest measured decode/prefill speeds. `info.json` names device records
  after products (`strix-halo`, `radeon-r9700`) or a gfx target with a memory
  size (`gfx1201-16gb`); the kernel's KFD topology names the GPU only by its
  `gfx_target_version` (110501 → gfx1151) and memory banks, so a small table
  maps one to the other (a 24 GB+ gfx1201 is an R9700), falling back to the
  bare gfx name. A GPU with no record reads "not on gfx…; only …".
- *Device is an option, not a template.* `device` is an enum of the four Loom
  drivers, edited in the selector; the app's probed-device list
  (`--list-devices`) applies only to a free-form `device` like llama.cpp's. The
  NPU's `pool_backing=fixed` is added by `build_command` when the profile leaves
  `pool-backing` at `default`, so no per-device templates are needed.
- *Catalogs* (`loom/catalog.rs`): `online ▸ <owner>` from the Hub's `loom` tag
  or the configured `runtime.loom.hub_authors` list. The listing includes files
  and commits so repositories without a root `model.json` can be skipped.
  A package needs a model id and at least one preset. The card, lock and
  `info.json` are read at the listed commit and reused
  until it changes, cached in `~/.cache/llmctl/loom-catalog.json`. The SDK's own
  catalog (`loom-fetch --list --json`, six models pinned to the SDK, mostly
  embedding, speech and image) was offered as `online ▸ sdk` at first and
  dropped (2026-12-07): too few chat models to earn a second source.
  The startup read (before the first frame) serves only the cache; a catalog
  worker refreshes it right after startup when it is missing or older than six
  hours, when the author list changes, and on `F5`. If the Hub cannot be read, the previous
  entries stay. An installed package is listed under `local` only, and takes its
  source from the catalog (else from its card's `document` origin).
- *Deletion* removes `package/` and `serve/`, keeping `profiles/`. The weights
  stay in the Hugging Face cache: llama.cpp's `huggingface` source lists them
  and deletes them with its share-aware plan (ADR-015), and another package
  may link the same blob.
- `chat_argv` and `bench_argv` are `None`. `single_session()` is false: the
  trait cannot see the chosen device, and the NPU could not be exercised here.
- Non-text packages (embeddings, speech, images) are served from the package
  directory with `--preset=`; a deployment's `definition` is only known for
  `kind: text`.

**Consequences:** llmctl depends on `loom-fetch`'s CLI and JSON and on the
card/lock layout to pick a preset's files; an SDK update can break either. A
lock entry without a `sha256`, or an origin that is not a Hub repository, is
left to `loom-fetch` and its slow path. A new product-named device record in
`info.json` needs a row in `loom/info.rs`'s table before its gates show. NPU
support stays unverified until a Loom NPU model registers on this hardware.
