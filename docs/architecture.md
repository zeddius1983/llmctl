# Architecture

Component structure and application design for `llmctl`. See
[decisions.md](decisions.md) for the rationale behind these choices and
[requirements.md](requirements.md) for the product spec.

## Overview

`llmctl` is a single-binary Rust TUI built on ratatui + crossterm. It runs a
synchronous draw/input loop; since Phase 3 a short `event::poll` timeout adds a
periodic tick that refreshes live session status without an async runtime
(ADR-007). `App` coordinates browser, download, session-view, and modal state
owners; rendering reads that state. Scans and readiness probes report worker
completions to the event loop.

```
            ┌──────────────┐   draw(&App)   ┌──────────────┐
            │   ui (render)│◀───────────────│              │
            └──────────────┘                │     App      │
            ┌──────────────┐   on_key(ev)   │  (app/)      │
 crossterm ─▶│  event loop  │───────────────▶│              │
            └──────────────┘                └──────┬───────┘
                                                   │ reads
              ┌────────────────────────────────────┼────────────────────┐
              ▼                    ▼                ▼                     ▼
         config/             discovery/         profiles/            domain/
       Config, Paths     gguf, models,      registry, templates,   pure types,
       (config.toml,     online, hf         store, resolution      helpers,
        XDG dirs)        (scan + cache)      (per runtime+model)    option kinds
```

## Modules

- **`main.rs`** — resolves XDG `Paths`, ensures dirs, initializes file-based
  tracing, loads `Config`, constructs `App`, runs the ratatui loop.
- **`config/`** — `Config` (deserialized from `config.toml`; a documented
  standard-source file is generated on first run) and `Paths`
  (config/state/cache/log/sessions locations).
- **`domain/`** — IO-free types: `Runtime`, `Model`, `CatalogEntry`, `ModelSource`,
  `Profile`, `OptionItem`; helpers (`human_size`, `format_unix_date`); static
  `OptionSpec` metadata and `OptionKind` validation/adjustment in `options.rs`.
  `wire.rs` isolates compatibility with existing serialized model caches.
- **`discovery/`**
  - `catalog.rs` — normalize known/custom source layouts and reconcile the
    managed directory tree, identity manifests, and model symlinks.
  - `gguf.rs` — minimal GGUF header reader. Parses only the KV metadata section
    (token arrays skipped via buffered skipping, never loaded) to extract
    architecture, context length, `general.file_type`, and chat-template presence.
  - `models.rs` — recursive scan of configured/default dirs; multi-shard dedup
    (first shard only, suffix stripped, sizes summed); projector (`mmproj`)
    filtering; filename-first quant detection; cache to `models.json` keyed by
    size+mtime; `F5` rescan.
  - `online.rs` — lazy `online ▸ huggingface` virtual source. Background HTTPS
    requests fetch trending repositories and repository GGUF details; cached
    metadata is exposed as flat `provider/repository` rows followed by GGUF
    artifacts, and profile leaves are materialized below the managed catalog.
    Downloaded files are detected in the standard Hugging Face cache. Online
    search is Hub-wide and transient from the repository list, persisting only
    the result selected with Enter; it is artifact-local after a repository is
    entered. View state maps Trending/Most likes/Most downloads to
    `trendingScore`/`likes`/`downloads`; switching view or online `F5`
    invalidates in-flight responses and rebuilds generated online metadata
    while preserving profiles and downloaded files. Independently identified
    download workers stream `d`-selected artifacts into the standard Hub
    blob/snapshot layout and report aggregate shard progress to `App` over a
    shared channel. Per-job cancellation tokens preserve partial blobs for a
    later `R`/`d` resume. Minimal job records are atomically persisted beneath
    `online/huggingface/.downloads`; startup restores unfinished jobs as
    `Interrupted` and recomputes progress from cached blob sizes. Catalogue
    cleanup preserves those records. The left jobs column stacks Sessions over Downloads
    with a 70/30 split; both panes map into one continuous selection index and
    share the right-hand Monitor pane. A download's Monitor charts its speed,
    sampled per second by `downloads::TransferRate`.
- **`relay/`** — the debug relay (ADR-022). `mod.rs` runs as `llmctl relay …`,
  a detached HTTP/1.1 forwarder on a debug session's public port: one thread
  per client connection, a fresh `Connection: close` upstream connection per
  request, bytes copied through as they arrive and decoded from a copy.
  `transcript.rs` is the JSONL format (`request` / `delta` / `reply` events) and
  the dialect-agnostic `Assembler` that rebuilds reasoning, answer, tool calls
  and token counts from SSE chunks or a whole body. `session/debug.rs` follows
  a transcript for the Session Manager; `ui/debug.rs` renders an exchange as
  turns.
- **`runtime/`** — `RuntimeBackend` capabilities and stable `RuntimeId` keys.
  `llama_cpp.rs` and `flm.rs` own discovery, schemas, templates, model enumeration,
  downloads, launch commands, and readiness/identity conventions.
  `llama_cpp/command.rs` builds local and Hub commands from named requests.
- **`profiles/`**
  - `registry.rs` — `OptionSchema` couples each backend's static option table to
    its omission, flag, and value-encoding rules.
  - `templates.rs` — template type and lookup; each backend owns its table.
  - `store.rs` — `ProfileStore`: model-scoped instances persisted as YAML in
    each catalog leaf; create/rename/delete/favorite/set-value, auto-saved.
  - `mod.rs` — resolution: `list_profiles`, `resolve_options`,
    `current_values`, and validation through the backend's model-aware bounds.
- **`session/`**
  - `command.rs` — generic argv, schema-driven option emission, and shell-quoted
    display; runtime-specific prefixes live with their backends.
  - `supervisor.rs` — `SessionSupervisor` trait + `DetachedSupervisor` (`setsid`
    pre-exec, stdio→log file, owned `Child` handles, nonblocking reaping, and
    process-group/descendant signals); plus the
    OSC 52 base64 helper used for clipboard yank.
  - `record.rs` — `SessionRecord` persisted as `session-<id>.json`; load/prune.
  - `proc.rs` — `/proc` liveness, cmdline match (PID-reuse guard), launcher descendants.
  - `health.rs` — bounded readiness worker queue and TCP probe; bindable-port check.
  - `mod.rs` — `SessionManager`: launch, rediscover + prune, refresh
    (status, log-derived rates and context), stop/kill/restart, port-conflict resolution.
- **`ui/`** — all rendering: the browser's three columns + footer, the Session
  Manager (list + detail), the log-tail view, the modal prompt/message overlays,
  and the help overlay.

## Navigation model (Yazi sliding three-column)

The UI shows **Parent | Current | Preview** over `root ▸ Runtime ▸ model
catalog… ▸ Model ▸ Profile ▸ Options`. The catalog has variable depth and
normally reads `source ▸ provider ▸ repository ▸ artifact`; arbitrary configured
directories preserve their relative hierarchy. Drilling in (`l`/`→`) slides
columns left; `h`/`←` slides right. The Preview column shows the hovered item's children; at the Options
leaf it becomes the option detail/editor.

| Current | Parent (left) | Current (middle) | Preview (right)   |
|---------|---------------|------------------|-------------------|
| Runtime | root (virtual)| runtimes         | models            |
| Catalog | previous level| directories      | children          |
| Model   | repository    | model artifacts  | profiles          |
| Profile | models        | profiles         | options (values)  |
| Options | profiles      | options          | option detail     |

Child lists are **derived from the parent selection**: moving the cursor in the
current column rebuilds/resets all descendant levels (new parent → fresh
subtree). The app tracks the current level in `App.focus`; `rebuild_below`
recomputes descendant lists.

## Option resolution

For a `(runtime, model, profile)`, each option's value is resolved by layering:

```
instance override (store) → template override → config default → registry default
```

`ctx-size` is model-aware: `effective_kind` sets its max to the model's trained
context length (from the GGUF header), and the resolved value is clamped down so
a default never exceeds what the model supports.

## Persistence & paths (XDG)

- `~/.config/llmctl/config.toml` — generated first-run config (model sources,
  runtime binary, default host/port); user editable.
- `~/.config/llmctl/config.yaml` — ignored legacy config from the former
  implementation; retained for manual preset migration/backup.
- `~/.cache/llmctl/models.json` — model scan cache; `llama-server.help.txt`.
- `~/.config/llmctl/models/` — managed source-aware tree; each model leaf has
  `.llmctl.yml`, `model.gguf`, and YAML files below `profiles/`.
- `~/.local/state/llmctl/profiles.json.bak` — backup made when migrating the
  former flat profile store (offline models remain in JSON until seen).
- `~/.local/state/llmctl/logs/` — app log + (Phase 3) per-session server logs.
- `~/.local/state/llmctl/sessions/` — (Phase 3) session metadata for rediscovery.

## Process management (Phase 3, implemented)

Lifecycle is hidden behind a `SessionSupervisor` trait. The MVP
`DetachedSupervisor` spawns `llama-server` via `setsid()` in its own session/
process group (survives TUI exit, ignores tty signals), redirects stdio to a
per-session log file. It retains each `Child` and reaps exited children with
`try_wait` during session polling, without changing signal dispositions.
Dropping a manager transfers outstanding waits to background threads; it never
kills detached servers, and process exit reparents servers still running.
Each launch writes `session-<id>.json` (id, name, pid, host, port, full argv,
model/profile, log path, optional Hub download blobs, start time). On startup `SessionManager::rediscover`
keeps sessions whose PID is alive *and* whose `/proc/<pid>/cmdline` still
contains the model path (PID-reuse guard), deleting the JSON for the rest.

`SessionManager::refresh` (called on the ≈1 s tick) derives status —
`Downloading (N%)` while known Hub blobs are incomplete, `Starting` while the
model loads, then `Running` after `GET /health` returns 200; `Stopped` if the
user asked it to stop and the process is gone, else `Crashed` — and reads the
newly appended log for rates and context fill. Launch resolves a bindable port (skipping ports held by other live
sessions) before spawning. A future `DaemonSupervisor` or `systemd-run` backend
can implement the same trait. See ADR-005 and ADR-007.

## Testing strategy

- **Unit tests** for pure logic: option resolution, validation, adjust/clamp/
  cycle, extremes, model-aware ctx-size, command building, session
  naming/uptime, port resolution, OSC 52 base64.
- **Local integration tests** in `session/` use `sleep`, `sh`, and a Python
  HTTP server to exercise spawn, reaping, concurrent output capture, and the
  full launch → Running → rediscover → stop lifecycle in the default suite.
  Installed inference binaries, hardware, and downloads remain opt-in tests:
  run with `cargo test -- --ignored --test-threads=1`.
- **PTY smoke tests** for the TUI via a Python driver (per-key delays; the pty
  must be given a window size via `TIOCSWINSZ` or crossterm renders blank).
  Multi-byte escape sequences (Home/End/arrows) are split by the driver, so
  those bindings are verified by unit tests instead.

## Runtime catalog ownership

`App` stores catalogs by stable `RuntimeId`. Each registered backend enumerates
its own models and prepares its own optional `ModelTransfer`, including target
paths and worker behavior. Refresh and download completion address the owning
runtime explicitly. Hugging Face browsing metadata is a shared source overlay;
updates are applied only to backends advertising that browsing capability.
Unknown runtime names have no built-in templates or throughput parser.

Catalog rows retain shared display and persistence metadata in `Model`, with an
explicit `CatalogEntry` payload: a directory (optionally a Hub repository), or
a `ModelSource` (GGUF with optional remote identity, or FastFlowLM). Only the
compatibility DTO in `domain/wire.rs` interprets legacy empty paths and optional
identity fields. `LaunchContext::new` rejects directory entries. Serialized
scan caches retain their original flat format and profile keys are unchanged.

## Application state owners

`App` coordinates effects across `BrowserState` (lists, selection, directory
history), `DownloadManager` (jobs, cancellation, attempt IDs, worker events),
`SessionViewState` (jobs cursor and log presentation), and `Modals` (one active
input dialog plus an independent notification). These live under `app/` in
separate modules. Navigation and transfer transitions are tested without a TUI,
network requests, real inference binaries, or process-wide signal changes.

## Background refresh and bounded log input

Readiness probes run in at most four workers. Requests are deduplicated and
queued fairly; completions carry session ID, PID, and endpoint so a stale
response cannot promote a replacement process. Catalog refreshes run one worker
per runtime, coalescing queued requests to the latest view while preserving
forced reloads. The terminal continues displaying its current catalog until a
replacement is ready, then restores its model or nearest surviving directory.
Startup discovery still runs before the event loop.

Log tails enforce a 256 KiB read budget at the reader, buffer partial lines up
to 64 KiB, and discard oversized lines through their next newline. Device/inode
identity detects replacements even when the new log is larger. Catalog workers
use standard subprocess output capture; child ownership keeps these independent
of detached server lifecycle management.

## Command and option boundaries

`LocalCommand` and `HuggingFaceCommand` name binary, model identity, and companion
inputs; their `build` methods use the llama.cpp schema. Cached companion paths
continue to take precedence over remote references. `session::command::Command`
only knows generic argv, option emission, and shell display.

`OptionItem` borrows its static `OptionSpec`, sharing key, CLI flag, description,
and kind. Current value, model-aware default, and displayed range remain owned
per resolved row. Persistence still writes only string keys and values, so
existing profiles and caches require no migration. CI runs formatting, build,
tests, and Clippy with warnings denied on each pull request.
