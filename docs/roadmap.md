# Roadmap

Living status of the build. Update this when phases complete or scope shifts
(see the context-compaction companion in [CLAUDE.md](../CLAUDE.md)).

## Status at a glance

| Phase | Title | Status |
|-------|-------|--------|
| 0 | TUI skeleton + Yazi navigation | ✅ Done |
| 1 | Runtime & GGUF model discovery | ✅ Done |
| 2 | Profiles & options | ✅ Done |
| 3 | Launch & sessions (MVP milestone) | ✅ Done |
| 4 | Log search & startup-failure classification | ◻ Post-v0.1.0 |
| 5 | Search/filter & polish | ◻ Post-v0.1.0 |
| 6 | Source-aware model catalog | ✅ Done |
| 7 | Online Hugging Face catalog | ✅ Done |
| 8 | Runtime backends + FastFlowLM (AMD NPU) | ✅ Done |
| 9 | Loom runtime (ADR-024) | 🔶 9.1–9.3 done (v0.7.0); 9.4 open |

**v0.1.0 released** — Phases 0–3 (the MVP), plus extra launch options
(`--no-mmap`, `--cache-type-k`/`-v`, speculative decoding) and a README, were
merged via the `feature/v0.1.0` umbrella and tagged `v0.1.0` on `main`. Phases 4
and 5 are deferred to a future release; the roadmap will be revisited then.

**v0.1.1 released** — option defaults & template controls (see the Done section
below), tagged `v0.1.1` on `main`. The release workflow now creates the GitHub
Release itself on tag push and attaches the prebuilt Linux binaries.

**v0.2.0 — source-aware model catalog** — replaces the flat filename list with
a physical source/provider/repository/artifact tree, moves profiles beside each
model as YAML, adds global model search, and generates an explicit standard-source
configuration on first run. See [release notes](release-notes-v0.2.0.md).

**v0.2.1 — device selection and benchmarking** — adds profile-level llama.cpp
device selection populated by `llama-server --list-devices`, plus optional
`llama-bench` discovery and the `b` benchmark shortcut. See
[release notes](release-notes-v0.2.1.md).

**v0.3.0 — online Hugging Face catalog** — adds a lazy virtual
`online ▸ huggingface` source, Trending/Most likes/Most downloads views,
scoped Hub search, remote model profiles and llama.cpp-native launch, plus
concurrent resumable downloads that survive restart. See
[release notes](release-notes-v0.3.0.md).

**v0.3.1 — MTP and multimodal companions** — detects integrated and sidecar
MTP models, launches them with model-aware speculative-decoding defaults, pairs
multimodal projectors with compatible base models, and preserves companion
relationships across Hugging Face discovery, downloads, and cached launches.
See [release notes](release-notes-v0.3.1.md).

**v0.4.0 — runtime backends and FastFlowLM** — replaces the string-literal
runtime dispatch with a `RuntimeBackend` trait (ADR-011), deletes the vLLM
navigation stub, and adds FastFlowLM as a real second runtime running models on
an AMD XDNA2 NPU (ADR-012): curated `flm list` catalog grouped by capability
label, NPU-specific option set and templates, `flm serve` sessions with
`/v1/models` readiness, resumable llmctl-owned downloads on `d` (ADR-013),
`flm run` chat, and `flm bench` benchmarking. The NPU's single hardware context
is modelled as `RuntimeBackend::single_session`. See
[release notes](release-notes-v0.4.0.md).

**v0.4.1 — Muse Glimmer 30B and dFlash speculative decoding** — adds support for
Meta's Muse Glimmer 30B (drafter and projector attached automatically, launched
with speculation on by default; needs llama.cpp b10353+), via llama.cpp's
`draft-dflash` speculation with `dflash-*.gguf` drafters paired as companions of
the model they draft for (ADR-014). Defaults `spec-draft-n-max` to the drafter's block size
(~2.5x undrafted on a 30B target), exposes `split-mode`, `tensor-split`,
`parallel`, and `sleep-idle-seconds`, and replaces the deprecated `--no-mmap`
with `load-mode`. See [release notes](release-notes-v0.4.1.md).

**v0.5.0 — model storage, live throughput, and the session log** — `D` removes a
model's files from disk behind a one-line confirmation, planned against files
rather than names so a Hugging Face blob, a shared companion, and a live session
are each handled for the right reason (ADR-015). The Session Manager reports
`tg`/`pp` rates read from the timings the runtimes already log (ADR-016), in
aligned columns grouped under each runtime, and `l`/`→` swaps the Detail pane for
a live tail of the selected session's log, fed by the lines that refresh already
reads (ADR-017). Below 80x24 llmctl draws the size it needs instead of an
interface (ADR-018). See [release notes](release-notes-v0.5.0.md).

**v0.5.1 — reliability, responsiveness, and safer persistence** — makes profile,
download, and session-record writes atomic; validates saved numeric options at
the launch boundary; moves catalog refreshes and readiness probes off the input
loop; and explicitly owns detached child processes without changing the
process-wide SIGCHLD policy. It also fixes interrupted Hugging Face retries,
FastFlowLM default-profile launches, catalog/profile recovery, and Session
Manager alignment. See [release notes](release-notes-v0.5.1.md).

**v0.5.2 — the Session Monitor, CPU-only llama.cpp, and download charts** —
replaces the Session Manager's Detail pane with a Monitor (live status,
decode/prefill tiles with history, context fill) read from the server's own log
(ADR-021), gives downloads the same treatment with a speed chart and time left,
adds a `CPU` device that launches llama.cpp with `--device none`, scrolls the
pane under the mouse pointer, commits FastFlowLM model updates atomically, and
fixes `llama-cli` chat on current llama.cpp. See
[release notes](release-notes-v0.5.2.md).

**v0.6.0 — the Debug view: requests as conversations** — an opt-in per-profile
`debug` option records every generation request a session serves through a
detached `llmctl relay` on the public port, the server moved to a private
loopback port (ADR-022). A Requests pane lists them across sessions, newest
first, and shows the selected one as a conversation — reasoning, answer and tool
calls, streaming live. Works for both runtimes; the relay is hardened for a
network-facing endpoint. See [release notes](release-notes-v0.6.0.md).

**v0.6.1 — faster Hugging Face downloads** — Hub transfers fetch large files as
up to four byte ranges in parallel over HTTP/2 and resume without redoing the
split (ADR-023); a 1.6 GB GGUF went from ~1 MB/s to 8.6 MB/s through a proxy
tunnel. See [release notes](release-notes-v0.6.1.md).

**v0.6.2 — downloads that keep their speed to the end** — a stream that
finishes takes over half of the slowest remaining range, and a connection 8×
slower than the best the transfer has reached is replaced on the spot
(ADR-023). A 21 GB GGUF held ~13.5 MB/s through a proxy tunnel, with six slow
connections replaced along the way. See [release notes](release-notes-v0.6.2.md).

**v0.7.0 — Loom: AMD's model packages as a third runtime** — Loom packages
run from profiles through a generated deployment document, with Monitor figures
polled from `/logz` (ADR-024). `online ▸ loom-fun` lists the Hub ports; `d`
picks a preset (the publisher's quick start for this GPU preselected), weights
come through the parallel Hub downloader before `loom-fetch` installs the
package, and a Details panel shows `info.json`'s features, test gates and
measured speeds for the local GPU. See [release notes](release-notes-v0.7.0.md).

Branching: each remaining phase is built on its own `feature/<task>` branch.
When a batch is ready to ship, the feature branches merge into a release umbrella
(e.g. **`feature/v0.1.0`**), which then merges to `main` and is tagged. (Early
`phase-*`/`docs` branches predate this policy and are grandfathered.)

## Done

### Phase 0 — Skeleton
Cargo project (Rust 2024), XDG config + `Paths`, domain types, ratatui shell,
Yazi sliding three-column navigation (`hjkl`, `g/G`, drill/back), per-level
nerd-font icons, breadcrumb, help overlay, file-based tracing, vLLM stub runtime.

### Phase 1 — Discovery
GGUF header parser (arch, ctx length, file_type, chat-template); recursive model
scan of configured + well-known dirs (LM Studio, llama.cpp cache, HF hub,
`~/models`) with size/mtime cache and `F5` rescan; multi-shard dedup + name
cleanup + summed sizes; `mmproj` projector filtering; filename-first quant
labels; runtime discovery (`llama-server` path/version, cached `--help`);
two-line→three-line status bar with left-truncated path.

### Phase 2 — Profiles & options
Static option registry (12 options + an enum example); built-in templates;
model-scoped instance store with auto-save; resolution layering; option editing
(`e` text prompt with live validation; bool/enum cycle in place); inline adjust
(`+`/`-`/`[`/`]` by per-option step, clamped) and `Home`/`End` min/max;
model-aware `ctx-size` (max = model context length); profile CRUD (`a` create,
`r` rename custom, `D` duplicate, `d` delete custom / reset built-in, `f`
favorite); context-aware footer hotkeys; 10 unit tests.

### Phase 3 — Launch & sessions (MVP success milestone)
Command builder from resolved options (`session/command.rs`, bool flags emitted
only when on); `y` yank with a launch-command preview modal + OSC 52 clipboard
copy; `SessionSupervisor` trait + `DetachedSupervisor` (`setsid`, stdio→log file,
`SIGCHLD` auto-reap, group signalling) per ADR-005/007; `s` launch with auto
port-conflict resolution; Session Manager screen (`t`) with status glyphs,
PID/port/uptime and `/proc` CPU+memory; `/health` TCP probe promoting
Starting→Running; rediscover + prune `session-<id>.json` on startup; `x`/`K`/`R`
stop/kill/restart; `c` copy endpoint; tailing `L` log view; periodic poll-tick
refresh. 21 tests (incl. ignored real-process integration tests).

### v0.1.0 release polish
Extra `llama-server` launch options: `mmap` (emits the bare `--no-mmap` flag when
off, for ROCm/AMD), KV `--cache-type-k`/`--cache-type-v` (enum with an in-band
`default` that omits the flag), and speculative decoding (`--spec-type`,
`--spec-draft-n-max`, `--spec-draft-n-min`, available for all models). Added a
top-level `README.md`.

### v0.1.1 — option defaults & template controls
The `default` omit sentinel extended to `ctx-size` and all sampling params
(`temperature`, `top-p`, `top-k`, `min-p`, `repeat-penalty`) — at `default` the
flag is dropped and llama.cpp's own default applies; new profiles start sampling
params there. `ctx-size` still starts at the ctx/8 heuristic (its `default` =
the model's full trained context); `host`/`port` stay always-emitted (llmctl
needs the concrete endpoint). New options: `reasoning-effort` (delivered as
`--chat-template-kwargs '{"reasoning_effort":…}'`), `chat-template` (enum of the
54 built-in template names), `jinja` (bare `--no-jinja` when off). Editing: `d`
resets an option to its resolved default; `Home`/`End` are pure min/max; `Enter`
edits in Options; enums with >8 variants open a filterable selector popup
instead of cycling. Bugfix: the base snapshot that seeds a profile instance on
first edit/favorite/create is now model-aware, so materializing no longer reset
unedited options (ctx-size silently fell from the ctx/8 default back to the
global 4096).

### Phase 6 — Source-aware model catalog
Managed `~/.config/llmctl/models` tree with ownership manifests and model
symlinks; LM Studio and Hugging Face parsing plus arbitrary configured-source
fallbacks; variable-depth Miller navigation; per-model YAML profiles with
legacy JSON migration and write-failure fallback; incremental global model
search with atomic jump-to-result. Prefix collisions, Hugging Face snapshot
selection, and catalog/profile write amplification are covered by regression
tests. First run creates an editable `config.toml` with the four standard model
sources while retaining any legacy `config.yaml` as an ignored backup.

### v0.2.1 — device selection and benchmarking
Profile-level `device` selection discovers accelerator identifiers such as
`ROCm0` and `Vulkan0`, persists the choice, emits `llama-server --device`, and
supports selector or inline hotkey cycling. When `llama-bench` is installed,
`b` benchmarks the selected model in the foreground and forwards concrete
profile device and GPU-layer settings.

### Phase 7 — Online Hugging Face catalog
Virtual `online ▸ huggingface` hierarchy with cached 30-model Trending,
Most likes, and Most downloads views across text and multimodal pipelines; lazy
repository file/metadata fetches; debounced `/` Hub search; split-shard
grouping; remote profile identity; `HF_TOKEN`-safe `--hf-repo`/`--hf-file`
launch; clean-layout `F5`; and automatic linking to the standard Hugging Face
cache after download. Sessions track known LFS blobs in that cache and display
`Downloading (N%)` before the model-loading `Starting` phase. Uncached GGUF
artifacts can also be downloaded directly with `d`, with resumable aggregate
shard progress displayed as concurrent jobs in a Downloads pane below Sessions;
selected downloads support cancellation and resume. Incomplete download jobs
survive restart as explicitly resumable `Interrupted` rows.

### v0.3.1 — Local MTP discovery and launch
Integrated MTP heads are detected from GGUF `nextn_predict_layers` metadata,
with an MTP filename-token fallback for older converters. Officially named
`mtp-*.gguf` sidecars are hidden as standalone models and paired with their
same-directory base GGUF, including sidecar names that omit the base artifact's
quantization suffix. Paired and integrated models default `spec-type` to
`draft-mtp`; local llama-server and llama-cli commands add
`--spec-draft-model` for the sidecar form. The managed manifest and model status
preserve and display the discovered relationship.

### v0.3.1 — GGUF companions and online discovery follow-up
Local and online `mmproj-*.gguf` files are hidden as auxiliary projector
artifacts and associated with compatible base models. Online `mtp-*` files are
likewise paired instead of exposed as standalone models; root publisher aliases
win over nested precision variants. Direct downloads include selected
companions, native Hub launches use llama.cpp auto-discovery, and cached/local
launches pass explicit companion paths. The default Hub repository page was
raised from 20 to 30 models; pagination remains deferred because Hub-wide search
already covers models outside the initial page.

### Phase 8 — Runtime backends and FastFlowLM
Runtime-specific behavior moved behind a `RuntimeBackend` trait in
`src/runtime/` (ADR-011): binary discovery, option schema, templates, model
enumeration, command/chat/benchmark argv, readiness path, `/proc` identity, and
per-launch capability checks. The option tables moved from `profiles/` to their
backends, leaving `profiles/registry.rs` as the generic option model plus the
`OptionSchema` that binds a table to its CLI dialect. `LaunchRequest` now
carries a finished command and health path, so `SessionManager` no longer knows
any runtime's flags. The vLLM navigation stub and every `"llama.cpp"`/`"vLLM"`
string branch are gone; `Model` carries its runtime, which also fixed profiles
being attributed to llama.cpp regardless of origin.

FastFlowLM (`flm`) is the first backend added through that seam (ADR-012),
running models on an AMD XDNA2 NPU. Its curated `flm list --json` catalog covers
installed and available models in one call and is grouped by capability label
(`reasoning`, `vision`, `tool-calling`, `audio`, `embeddings`) with `chat` and
`installed` groups; because labels overlap, identity is the tag rather than the
tree position. NPU-specific options (`--ctx-len`, `--pmode`, `--prefill-chunk-len`,
`--q-len`, `--socket`, `--preemption`, …) and templates including Low Power;
`flm serve` sessions with `/v1/models` readiness on port 52625; `flm run` chat
on `C`; `/` filtering the catalog in place and `s` switching between the
Categories and Flat arrangements. `flm
validate` gates launching and explains an unready NPU stack in the status line.
Sessions survive `flm` being a launcher wrapper (a distrobox entry point, for
instance) via the existing `/proc` re-acquisition. Because the XDNA driver
grants one hardware context at a time, `RuntimeBackend::single_session` lets a
runtime declare itself exclusive; a second FastFlowLM start (server or chat) is
refused with the name of the session holding the device, instead of spawning one
that dies during model load (ADR-012). For the same reason `R` (restart) is now
two-phase: it signals the old process, shows the session as `Restarting`, and
spawns the replacement from the poll loop once the old one has actually exited
(escalating to SIGKILL after five seconds) — so the replacement inherits a free
port and a free device rather than racing the process it replaced.

The `flm list --json` catalog is memoized on the backend, since it costs ~150 ms
through the launcher script. `CatalogCtx.reload` marks the callers that need
fresh data (`F5`, and a finished download); switching arrangement does not, and
went from ~155 ms to ~60 µs (ADR-012).

### v0.4.1 — Muse Glimmer 30B, dFlash speculative decoding, multi-GPU options
Meta's Muse Glimmer 30B is supported end to end: its dFlash drafter and
multimodal projector are attached automatically, downloaded with the model, and
launched with speculation on by default (llama.cpp b10353+, which is where the
`muse-glimmer` architecture landed upstream).

`--spec-type` gains llama.cpp's `draft-dflash` and `draft-dspark` variants.
A `dflash-*.gguf` drafter is discovered as a companion of the model published
beside it — by directory locally (single model family only, as for a generic
projector) and repository-wide on Hugging Face, so every quantization of e.g.
`unsloth/Muse-Glimmer-30B-GGUF` pairs the one `dflash-kquant.gguf`. It is hidden
as a standalone artifact, downloaded with the model it drafts for, and passed
through `--spec-draft-model`; a cached drafter makes `draft-dflash` the
model-aware `spec-type` default. Because `--spec-draft-hf` accepts only a
`repo[:quant]` selector, an unqualified drafter must be downloaded before use —
`launch_blocker` says so instead of letting llama-server fail (ADR-014).
`spec-draft-n-max` defaults to the drafter's `dflash.block_size` (parsed from
the companion header) instead of llama.cpp's 3 — worth ~12 t/s on a 30B target
(see ADR-014 for the measurements).
New llama.cpp options: `split-mode` (`-sm`), `tensor-split` (`-ts`),
`parallel` (`-np`), `sleep-idle-seconds`, and `load-mode` (`-lm`) replacing the
deprecated `--no-mmap`, with `mmap: off` profiles migrated via the new
`RuntimeBackend::legacy_value` hook.

Measured on the maintainer's Radeon 8060S (llama.cpp b10353): dFlash **aborts on
the Vulkan backend** — `pre-allocated tensor (output.weight) in a buffer
(Vulkan0) that cannot run the operation (NONE)`, with or without
`--spec-draft-ngl 0` — but works on ROCm. Undrafted throughput is the same on
both backends, so the 2.5x is dFlash, not the backend. Not an llmctl bug;
noted here because the failure looks like one.

### v0.5.0 — model deletion, session throughput, and the session log
Merged from `feature/ui-enhancements` (PR #25) and released as v0.5.0: two new
capability areas rather than an extension of an existing one, which is what the
minor bump is for.

`D` in the Model pane removes the selected model from disk, behind a one-line
confirmation quoting the model and the space freed (ADR-015). It covers scanned
GGUFs, the Hugging Face blob cache — where the hash-named files are otherwise
unreadable, and a scanned GGUF is a symlink whose bytes live in the blob behind
it — and FastFlowLM model directories. Companions shared with another stored
quantization survive, and profiles are kept. The plan is anchored to files
rather than to names throughout: to the snapshot the selected artifact was found
in, to what is cached on disk rather than what the last refresh saw, and — for
the live-session guard — to a session's absolute paths, download record, and
argv. `presence-penalty` was added to the llama.cpp option table alongside it.

The Session Manager reports `tg` (decode) and `pp` (prefill) rates read from the
per-request timings both runtimes already write to the session log — no
`--metrics`, no restart, latest measurement unaveraged (ADR-016). Rows became
aligned columns — status · model · profile · port · size · backend · tg · pp ·
uptime — shedding the least useful first on a narrow pane; size and compute
backend are recorded at launch, since neither can be recovered from a running
server. Sessions are grouped under their runtime, with the manager holding the
list in that order so the cursor moves down the pane the way it looks. Cells are
measured and padded in terminal columns, and `format_rate` is bounded by the
field the rate cell reserves.

`l`/`→` in the Session Manager swaps the Detail pane for a live tail of the
selected session's log, and back; `L` still opens it full screen (ADR-017). The
tail costs no reading of its own — the lines are the ones the manager already
polls each tick for the rates, kept in a small per-session ring buffer instead
of dropped, and cleaned once on the way in rather than on every frame. On a
terminal too narrow for a readable pane (under about 102 columns) the jobs list
takes the whole width and `l` opens the log full screen instead. Below
80x24 the interface is replaced by the size it needs (ADR-018), which is where
degrading stops being worth it.

### v0.5.1 — reliability and Rust design refactoring

Merged to `main` through PR #37. Each step was implemented, tested, and reviewed
on its own branch before the consolidated merge.

1. Persistence errors and atomic record writes — implemented on `bugfix/persistence-errors`.
2. Numeric validation and persisted option validation — implemented on `bugfix/numeric-validation`.
3. Runtime-owned catalog and download capabilities — implemented on `feature/runtime-catalogs`.
4. Catalog entries and model-source types — implemented on `feature/model-states`.
5. Smaller application state owners and modal state — implemented on `feature/app-state`.
6. Background readiness/scans and bounded log reads — implemented on `feature/background-refresh`.
7. Explicit child ownership instead of global SIGCHLD policy — implemented on `feature/child-ownership`.
8. Command/option API cleanup, Clippy, and documentation — implemented on `feature/rust-api-cleanup`.

### v0.5.2 — the Session Monitor, CPU-only llama.cpp, and download charts

Merged to `main` through PRs #39, #41, #42, #43 and #44: the session Monitor
and mouse-wheel scrolling (ADR-021, see *Session Monitor* below), atomic
FastFlowLM model updates (ADR-013 amendment), the `llama-cli` chat fix, and the
two entries below.

#### CPU device for llama.cpp — `feature/cpu-device`

The device picker and `[`/`]` cycling offer `CPU` after the discovered
accelerators; it launches `llama-server --device none`, so the whole model runs
on the CPU without also having to zero `gpu-layers`. The Session Manager reports
it as `CPU`.

#### Download Monitor — `feature/download-monitor`

A selected download's pane matches the session Monitor: a status header
(`⇩ Downloading 46% · repo/file · 3m 12s left`), a full-width Speed tile with a
per-second history and average, and a `Downloaded` bar. Hub transfers report
progress at least every 250 ms so slow links chart smoothly. See ADR-021.

### v0.6.0 — the Debug view: requests as conversations

Merged to `main` through PR #46 (`feature/debug-pane`).

An opt-in per-profile `debug` option records every generation request a
session serves through a detached `llmctl relay` on the public port (ADR-022).
A Requests pane below Downloads lists every recorded request across sessions,
newest first; selecting one shows it beside the list as a conversation —
reasoning dimmed, the answer and tool calls, streaming live — and `L` opens it
full screen. `Tab` jumps between panes.

### v0.7.0 — Loom runtime

Merged to `main` through PRs #53 (`feature/loom-runtime`) and #54
(`feature/loom-presets`): Phase 9.1–9.3 below (ADR-024).

### v0.6.2 — work stealing and slow-connection replacement

Merged to `main` through PR #51 (`bugfix/download-stragglers`).

A stream that finishes its range takes over the back half of the slowest
remaining one on a fresh connection, and a stream 8× slower than the best the
transfer has reached reconnects, so a connection that slows down no longer
holds back a download (ADR-023).

### v0.6.1 — Parallel Hub downloads over HTTP/2

Merged to `main` through PR #49 (`feature/parallel-downloads`).

`hf::download_file` now fetches a large file as up to four byte ranges at once,
each on its own HTTP/2 connection (reqwest), and assembles them; resume keeps
the split and fetches only what is missing (ADR-023). Through a VLESS tunnel
that made one HTTP/1.1 stream crawl, a 1.6 GB GGUF went from ~1 MB/s to
8.6 MB/s on average.

## Next (post-v0.3.1)

### Online Hugging Face follow-ups
- [ ] Recent sorting and size/quantization filters
- [ ] Optional per-model MTP/projector precision selector; discovery currently
      follows the publisher's root default and deterministic precision fallback

### Session log retention
Every launch and restart writes `~/.local/state/llmctl/logs/session-<id>.log`
(`<id>` is `<launch unix time>-<counter>`), and nothing deletes them — 379
files / 30 MB after a few months. Removing a session with `d` deletes its record
and debug transcript, but not its log.
- [ ] A configurable retention, e.g. `[logs] keep_days = 30` in `config.toml`
      (`0` = keep forever): at startup, delete session logs, rotated debug
      transcripts (`*.debug.jsonl.1`) and orphaned transcripts older than that.
      Never touch the files of a session that is still tracked (live, or
      stopped but not yet removed)
- [ ] Delete a session's `.log` together with it on `d`, as its transcript
      already is

### Help overlay on a short terminal
- [ ] The help popup is ~44 rows of content and 24 rows is now a supported
      terminal (ADR-018), so everything past Options is clipped — including the
      log-pane keys. Either scroll it (`j`/`k`, which the overlay has no state
      for today) or lay it out in two columns when the terminal is short: at 80
      columns two columns of ~22 rows fit a 24-row terminal exactly. Its width
      now follows its longest row, so a two-column layout has that much less to
      find.

### Session Monitor (ADR-021)
The Detail pane is replaced by a Monitor modelled on `strata monitor`'s
Overview. Strata's monitor has seven views (Overview, Serving, Requests,
Engine, Hardware, Logs, Connect); llmctl has the first and, in the log tail,
the sixth. Hardware is left to nvtop and btop.
- [x] Overview prototype: decode/prefill tiles with sparklines
- [x] One-line header (status · endpoint · model + context size · uptime) and
      a context-fill bar, both from the server's log
- [x] Live activity in the header's status (Reading with progress /
      Generating with tokens) and live decode/prefill rates in tiles and list,
      from llama.cpp's progress lines; boxed tiles; the Recent requests list
      removed for a future Requests view
- [ ] Busy-slot count across parallel requests (`/slots`, through a background
      worker like the health probe). The log's activity follows whichever
      slot reported last
- [x] PID as a Session Manager column (dropped from the Monitor); it goes
      after the profile and before the rates when a narrow pane sheds columns
- [x] Machine figures removed: session CPU/RSS, GPU tiles (amdgpu sysfs and
      `nvidia-smi`, distrobox included), VRAM/GTT/RAM bars and PCIe. They
      duplicated nvtop/btop and did not scale to several GPUs; what was learned
      is kept in ADR-021
- [ ] Request statistics from the log (see the ideas below)
- [ ] More views, switched inside the pane: Requests (a table of the parsed
      samples), Connect (client settings for OpenCode, Claude Code, …), Engine
      (the command line and `/props`)
- [x] A download gets a Monitor of its own: status header, a speed tile with
      a per-second history, and a progress bar (v0.5.2)
- [x] Debug view: recorded requests as conversations, via an opt-in relay
      (ADR-022)
- [x] A Requests pane across all recording sessions (ADR-022, revised)
- [ ] Debug follow-ups: live tool-call arguments, search or a per-model filter
      across recorded requests
- [ ] Debug: copy out of the view (undecided). Mouse capture means terminal
      selection needs Shift and copies a screen rectangle — borders, the list
      beside it, hard breaks where text wrapped. Cheap option: keys that copy
      over OSC 52 (`y` the answer, `Y` the whole conversation as text, `J` the
      raw request JSON, for replaying with curl) plus a borderless full-screen
      view so a Shift-drag selection is clean. Bigger options: a keyboard
      selection mode (`v`, `j`/`k`, `y`; about half a day), or mouse-drag
      selection inside llmctl (more, only if the keys fall short)
- [ ] Debug: Markdown rendering with a raw/formatted toggle (undecided). `m`
      switches; formatted by default — headings and bold, italics, inline code
      and fenced blocks in their own colour with the language shown, list
      bullets, link text with the URL dimmed; tables and LaTeX stay as written.
      Applies to answers, thinking and request messages. Needs `pulldown-cmark`
      (small, pure Rust) and a style-preserving word wrap, which is most of the
      work; about half a day

Ideas for the Monitor's lower half, each for its own branch. Checked against
real llama.cpp logs (build 620d222, 2026-10-26). The server logs at
`verbosity = 3` by default: per request only the slot pick, launch, timings,
release, live progress, draft statistics and reasoning-budget lines; no load
details and no HTTP access lines. FastFlowLM gets what its log carries.

From the default log:
- [ ] Recent requests table: age, slot, live/finished, prompt and generated
      tokens, pp/tg, context. The running request's row updates live. Source:
      `launch_slot_`, `prompt eval time = 1287.34 ms / 97 tokens`, `eval time =
      35447.91 ms / 302 tokens`, `release: … n_tokens = 3180, truncated = 0`.
      Columns worth adding:
  - Prefill/decode time split, from the same two timing lines
  - Prompt cache reuse: release `n_tokens` minus the tokens `prompt eval`
    processed, or `f_keep` from `selected slot by LCP similarity, f_sim_best =
    1.000, f_keep = 0.958`; `/slots` also gives `n_prompt_tokens_cache`
  - Draft acceptance per request: `draft acceptance = 0.64753 (643 accepted /
    993 generated)`
  - Truncated: `truncated = 1` on release. Never seen in 17,096 logged
    requests, so a marker, not a column
- [ ] Time to first token: `prompt eval time` gives prefill. A request queued
      for a busy slot is not logged, so queue time cannot be shown
- [ ] Session totals since start: requests served, prompt and generated
      tokens, average decode rate, requests per minute (from line timestamps)
- [ ] Idle time since the last request, from line timestamps (time since
      server start)
- [ ] Decode rate against context length: each request's `tg` against its
      release `n_tokens`, e.g. `tg 74 t/s @1K → 51 t/s @7K`
- [ ] Speculative decoding tile: per-request `draft acceptance` with a
      sparkline; MTP also logs running totals (`statistics draft-mtp: #gen
      drafts = 129, #acc drafts = 120, #gen tokens = 387, #acc tokens = 331`)
- [ ] Slots strip: each parallel slot's state from the per-slot live tracking
      (`0 ▶ 781 tok  1 ○ 1.2K  2 ○ —`), or `/slots` (`is_processing`,
      `n_decoded`, `max_tokens`)
- [ ] Warnings and errors: a count of `W`/`E` lines and the latest one. Real
      ones: `E srv send_error: … failed to parse grammar`, `W srv operator():
      got exception: {"code":500,"message":"…does not match the expected
      peg-native format"}`, `cudaMalloc failed: out of memory`. Cancelled
      requests: `W srv stop: cancel task`
- [ ] Host prompt cache: `cache state: 3 prompts, 2077 MiB (limits: 8192
      MiB)`, evictions (`cache size limit reached, removing oldest entry`) and
      `prompt state size 10765 MiB exceeds cache size limit, skipping`, which
      explains slow prefill on long agent prompts. Hybrid/SWA models also log
      `erased invalidated context checkpoint` on a cache miss
- [ ] Thinking time: `reasoning-budget: activated` / `deactivated` are
      timestamped (`thought 19 s of 37 s`). They carry no slot id, so only
      attributable with one request in flight
- [x] FastFlowLM rates and context fill on flm 1.0.10: the closing chunk no
      longer carries `usage`; a separate `Usage: {…}` line follows it, for
      every streamed request in the logs checked. Both forms are read
- [ ] FastFlowLM non-streamed requests: none in the logs checked, so whether
      they log usage is unknown (earlier versions logged rates only for
      streamed requests; upstream ROCm/FastFlowLM#841)

Needs `-lv 4` (agreed 2026-10-26: llmctl may launch llama.cpp at that level):
- [ ] Launch llama.cpp with `-lv 4`. Measured cost: the load section grows to
      ~230 lines (mostly model metadata), a request adds ~39 lines, no
      per-token output and still no HTTP access lines
- [ ] Where the model landed: a static block read once from the load log,
      one row per device, so several GPUs fit. Source: `offloaded 49/49 layers
      to GPU`, `ROCm0 model buffer size = 6637.69 MiB`, `ROCm0 KV buffer size =
      128.00 MiB`, and `common_memory_breakdown_print` (`ROCm0 (8060S Graphics) |
      126976 = 119149 + (8338 = 6637 + 1568 + 132)`: total, free, model,
      context, compute), plus `projected to use 8338 MiB of device memory vs.
      119149 MiB of free device memory`

Not available: HTTP status codes and per-endpoint counts (no access log at any
level; only the errors above). `/metrics` needs `--metrics`. `/props` (model
quantization, modalities, template tool/reasoning support, build,
`is_sleeping`) belongs in a future Engine view.

### Phase 9 — Loom runtime (ADR-024; 9.1–9.3 released in v0.7.0)
- [x] Phase 0 spike: fetch, serve, readiness, deployment overrides, `/logz`
      throughput, `/proc` identity, shutdown, GPU concurrency (findings in ADR-024)
- [x] 9.1 Run installed packages: `LoomBackend`, version discovery, package
      scan under `models/loom/<owner>/<repo>/package`, schema and templates,
      generated deployment document (context/rows/prefill/max-tokens),
      `/v1/ready` readiness, failed registrations stopped with Loom's reason,
      HTTP telemetry (`session::telemetry`) for the Monitor, HTTP/1.1 probe,
      `--flag=value` / `--listen=` in `/proc` matching and port rewriting
- [x] 9.2 Catalogs and downloads: `online ▸ loom-fun` (Hub listing, cards
      cached per commit), disk-cached and refreshed on a worker; downloads
      fetch the preset's weights through llmctl's Hub downloader, then
      `loom-fetch --origin=…` installs the package; deletion of `package/` and
      `serve/`
- [x] 9.3 Debug relay smoke-tested with a Loom session; a preset picker on
      `d` (sizes, context, the publisher's quick-start preset for this GPU
      preselected); a Details panel in the preview from `info.json` (features,
      gates, memory and measured speeds for the local GPU, matched through
      the KFD topology)
- [ ] 9.4 Follow-ups: update an installed package when its source moves on;
      NPU on this box (registration fails with "XDNA image does not match the
      admitted native context" on SDK 0.3.0) and NPU concurrency

### Diffusion model support
- [ ] Discover `llama-diffusion-cli` beside `llama-server` and on `$PATH`,
      including its version/help and supported launch flags.
- [ ] Detect diffusion GGUF architectures (initially DiffusionGemma) and expose
      them as launchable only when a compatible `llama-diffusion-cli` is found;
      keep them out of the regular `llama-server` launch path.
- [ ] Add a foreground diffusion chat workflow, suspending/restoring the TUI as
      for `llama-cli`, with profile options for output length, GPU offload,
      entropy-bounded sampling, prompt KV cache, and optional live canvas view.
- [ ] Defer detached sessions, health checks, and OpenAI-compatible endpoints
      until the upstream diffusion runtime provides a stable server interface.

### FastFlowLM follow-ups
- [ ] `DownloadRecord::Directory` variant, replacing the sentinel `complete_file`
      used to track `flm serve`'s own native downloads (ADR-013)
- [x] Removing an installed model — done by llmctl rather than by `flm remove`,
      for the same reason it downloads them itself (ADR-013, ADR-015)
- [ ] Surface `think` / `think_toggleable` from the catalog as a profile option
- [x] `flm bench` — it was a hidden subcommand of v0.9.45 all along, not a
      missing one; `b` now benchmarks the selected FastFlowLM model (ADR-012)
- [ ] Per-model gating of `--asr` / `--embed` / `--img-pre-resize` by the
      catalog's `asr` / `vlm` flags, rather than offering them for every model

### Phase 4 — Log search & startup-failure classification
- [ ] Log view search / filtering (`L` already tails + scrolls)
- [ ] Startup-failure classification (port in use, model missing, OOM, GPU/Vulkan/
      CUDA init, unsupported arg) via a regex rule table → drives the `Crashed`/
      `Unknown` distinction and a failure banner
- [ ] Configurable stop timeout (SIGTERM → escalate to SIGKILL)
- [ ] Optional `--print-command` subcommand (headless dry-run)

### Phase 5 — Search/filter & polish
- [ ] Incremental `/` search + `n`/`N` in every pane
- [ ] Structured filters (`name:`, `quant:`, `size:>10GB`, `favorite:`, `recent:`,
      session `running`/`port:`)
- [ ] Favorites/recents surfacing; theming; startup doctor (binary, paths, GPU
      backend); VRAM/RAM pre-flight fit estimate

## Deferred / out of MVP scope

- Additional runtimes (vLLM, Ollama, LM Studio, SGLang, ExLlamaV2). The
  `RuntimeBackend` trait (ADR-011) is the extension point: add a module under
  `src/runtime/` and one entry in `runtime::discover`.
- macOS / Windows support.
- Supervisor daemon / auto-restart-on-crash (see ADR-005).
- Chat mode (server mode only for now).
