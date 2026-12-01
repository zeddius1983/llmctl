# v0.5.2 — the Session Monitor, CPU-only llama.cpp, and download charts

v0.5.2 replaces the Session Manager's Detail pane with a live **Monitor** that
shows what each server is doing right now, gives downloads the same view with a
speed chart, and lets llama.cpp profiles run a model entirely on the CPU. It
also scrolls the pane under the mouse pointer, makes FastFlowLM model updates
safe to interrupt, and fixes `llama-cli` chat on current llama.cpp builds.

Existing profiles, caches, download records, and session records remain
compatible, with no migration or configuration changes needed.

## The Session Monitor

The column beside the session list is now a Monitor, titled ` Monitor │ Log `;
`l`/`→` still swaps it for the log tail.

- **One header line** with the session's status, endpoint, model, context size,
  and uptime: `● Running · http://127.0.0.1:8000/v1 · gemma-4-e4b-it 16K · 38m 32s`.
  While a request runs, its progress takes the status's place —
  `▶ Reading 76%` while the prompt is processed, `▶ Generating 781 tokens`
  while it decodes. A narrow pane drops the uptime, then the model name, rather
  than wrapping.
- **Decode and prefill tiles** with the current rate and a two-row sparkline of
  recent requests. While llama.cpp is mid-request, the tiles and the list's
  `tg`/`pp` columns show the live rate in green.
- **Context fill**: how much of the context window the last request used.

Everything comes from the server's own log, so it works for rediscovered
sessions and needs no extra endpoint or launch flag. Parallel llama.cpp slots
are tracked separately, so one request finishing no longer makes another look
idle. FastFlowLM reports its stages (Reading, chunk progress, Generating) and
its token usage from flm 1.0.10's separate `Usage:` line.

The session list gains a **PID** column. Machine-wide figures (GPU, VRAM, RAM,
per-process CPU and memory) are intentionally left to `nvtop` and `btop`.

## Download Monitor

A selected download now has a Monitor of its own:

```text
⇩ Downloading 4% · …/MiniCPM5-2B-GGUF/MiniCPM5-2B-Q4_K_M.gguf · 21m 36s left
╭ Speed ● ──────────────────────────────────────────────╮
│ 1.2 MB/s  avg 1.0 MB/s                                │
│                             ▇▇▇▇▃▆▆▇▇▇▇▆███▇▇         │
│                           ▁▃█████████████████         │
╰───────────────────────────────────────────────────────╯
Downloaded                              64.9 MB / 1.6 GB  4%
███░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
```

Speed is sampled once a second while the transfer runs: a stall reads as zero,
and time spent cancelled or interrupted is not counted in the average. A
finished, cancelled, or failed download still says where it landed, how to
resume it, or why it failed. Hugging Face transfers now report progress at
least every 250 ms, so slow links chart smoothly.

## Run llama.cpp on the CPU

The llama.cpp `device` option offers **CPU** after the discovered accelerators,
in the picker and when cycling with `[`/`]`. It launches `llama-server
--device none`, so the whole model stays on the CPU without having to zero
`gpu-layers`; benchmarks (`b`) pass the same to `llama-bench`. The Session
Manager reports these sessions as `CPU`.

A CPU session can run next to a GPU one. On machines where the CPU and an
integrated GPU share memory (such as Strix Halo), both compete for the same
bandwidth, so expect each to slow down while both are busy.

## Mouse wheel

llmctl now captures the mouse, and the wheel scrolls whatever is under the
pointer: the browser's current column, the session list, the Log pane (back
through its last 200 lines, with `↓ N more rows` on the border), and the
full-screen log. Popups ignore the wheel, and capture is released around chat
and benchmark.

## Runtime fixes

- **FastFlowLM updates are atomic.** An interrupted update could leave new
  metadata over old weights, so flm listed the model as installed and then
  failed to load it. All changed files now download under scratch names and
  move into place together, `config.json` last. An unfinished transfer offers
  `d` to resume, and launching it is refused with that instruction.
- **FastFlowLM is listed only where it can run**: where the `amdxdna` driver has
  an NPU bound or `flm` is installed. A listed but unusable runtime is dimmed,
  with the reason on the status line.
- **`llama-cli` chat** (`C`) works again on llama.cpp builds that removed the
  `-cnv` switch; chat is now the CLI's default mode.
- A restarted session no longer shows the previous process's context fill.

## Upgrade notes

- No profile, cache, download-record, or session-record migration is required.
- Because llmctl captures the mouse, selecting text in its window now needs
  **Shift** held, as in most mouse-aware terminal apps.
- A profile saved with `device: CPU` passes `--device CPU` to llama-server if
  opened with an older llmctl; set the device back to `default` before
  downgrading.

## Install

Download a prebuilt Linux binary from the GitHub release (the musl build is
fully static), or install from source with `cargo install --path .`.

## Known limitations

- The help overlay is still clipped on a 24-row terminal.
- With several parallel requests, the Monitor's live status follows whichever
  slot reported last; a busy-slot count is a follow-up.
- Removing a download (`d`) deletes llmctl's record but leaves its partial file
  in the Hugging Face cache.
- Linux only: detached sessions depend on `setsid`, `/proc`, and POSIX signals.
- Phases 4 and 5 (log search, startup-failure classification, and broader pane
  filtering) remain deferred.

---

**Full changelog:** https://github.com/zeddius1983/llmctl/compare/v0.5.1...v0.5.2
