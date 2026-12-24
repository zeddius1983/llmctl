# llmctl

A keyboard-driven terminal UI for discovering, configuring, launching, and
watching local LLM inference servers — in the style of
[Yazi](https://github.com/sxyazi/yazi), [Lazygit](https://github.com/jesseduffield/lazygit),
and `systemctl`. **Never hand-type a complex inference-server command again.**

> **Status:** v0.7.0, Linux. Runtimes: **llama.cpp + GGUF** (CPU/GPU),
> **FastFlowLM** (`flm`, AMD XDNA2 NPU) and **Loom** (`loom-serve`, AMD GPU
> model packages).

![The session manager: a recording session, its live Monitor, and the requests it served](docs/media/sessions.png)

## Features

- **One workflow for every runtime** — browse, configure, launch and monitor
  llama.cpp, FastFlowLM and Loom the same way.
- **Yazi-style browser** — `Runtime ▸ source ▸ repository ▸ Model ▸ Profile ▸ Options`,
  all from the keyboard, with recursive search (`/`).
- **Model discovery** — scans llama.cpp, Hugging Face, LM Studio and `~/models`;
  reads GGUF headers and pairs MTP, dFlash and projector companions with their model.
- **Online Hugging Face catalog** — trending or searched GGUF repos; launch
  straight from the Hub or download first, resumable.
- **Profiles** — built-in templates that fork per model on first edit; options
  validated live and auto-saved.
- **Detached sessions** — servers outlive llmctl and are rediscovered on start;
  ports are resolved automatically.
- **Session manager** (`t`) — live status, decode/prefill rates, uptime, a
  Monitor with history and context fill, and the server log beside the list.
- **Debug view** — record a session's chat requests and read each as a
  conversation, reasoning included (below).
- **Storage** — `D` deletes a model's files, Hub blobs included, and says how
  much it frees.

## Debug view

Set a profile's `debug` option to `on`. The session's requests then appear in a
**Requests** pane, newest first and live while they stream; select one to read
the system prompt, messages, the model's thinking, its answer and tool calls.

![A recorded request shown as a conversation beside the Requests pane](docs/media/debug.png)

- Works with OpenAI chat/completions, llama.cpp `/completion`, Anthropic
  `/v1/messages` and OpenAI `/v1/responses`, on both runtimes.
- Clients keep the same endpoint: a small relay takes the port and records
  traffic, and the server moves to a private loopback port.
- Transcripts are JSONL beside the session log
  (`~/.local/state/llmctl/logs/session-<id>.debug.jsonl`), owner-only, and are
  deleted with the session.

How it works: [ADR-022](docs/decisions.md).

## Requirements

- Linux, and a terminal of at least 80×24.
- At least one runtime on `$PATH` (each is optional and detected on its own):
  - [llama.cpp](https://github.com/ggml-org/llama.cpp) — `llama-server`;
    `llama-cli` and `llama-bench` beside it enable chat (`C`) and benchmark (`b`).
  - [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM) — `flm` and an AMD
    XDNA2 NPU. One model at a time: the NPU admits a single client.
  - [Loom](https://rocm.github.io/hrx-system/loom/) — `loom-serve` and
    `loom-fetch` (`pip install 'hrx-loom[hf]'`). Browses and downloads
    [Loom packages on Hugging Face](https://huggingface.co/models?other=loom),
    with preset selection and GPU test results where available.
- Rust (edition 2024) to build from source.

## Install

Download a prebuilt binary from the
[releases](https://github.com/zeddius1983/llmctl/releases) (the musl build is
fully static), or build from source:

```sh
git clone https://github.com/zeddius1983/llmctl.git
cd llmctl
cargo install --path .
```

## Usage

Run `llmctl`, walk to a model and profile, tune its options, then `s` to start
the server (or `y` to copy the command). `t` opens the session manager; `?`
shows every key.

![Browsing the model catalog](docs/media/catalog.png)

![Editing a profile's options](docs/media/options.png)

### Keys

| Key | Action |
|-----|--------|
| `h` `j` `k` `l` / arrows | Navigate |
| `g` / `G` | First / last item |
| `/` | Search models |
| `F5` | Rescan / reload |
| **Models** | |
| `d` / `D` | Download / delete from disk |
| `s` | Sort online models (trending, likes, downloads) |
| **Profiles & options** | |
| `a` / `r` / `D` / `d` | New / rename / duplicate / delete or reset profile |
| `f` | Favorite |
| `e` | Edit or cycle a value |
| `-` `+` / `[` `]` | Adjust a value |
| `Home` / `End` | Default·min / max |
| **Launch** | |
| `s` | Start server |
| `C` / `b` | Chat in terminal / benchmark |
| `y` | Copy the launch command |
| **Session manager** (`t`) | |
| `x` / `K` / `R` | Stop / kill / restart (cancel / resume a download) |
| `l` / `L` | Log beside the list / full screen (a selected request full screen) |
| `Tab` | Jump between Sessions, Downloads and Requests |
| `PgUp` / `PgDn` | Scroll a selected request |
| `c` / `y` / `d` | Copy endpoint / copy command / remove |
| `?` / `q` | Help / quit |

## Configuration

Zero setup: the first run writes `~/.config/llmctl/config.toml` listing the
standard model locations. Add your own:

```toml
[[models.sources]]
name = "nas"
path = "/mnt/nas/llms"
layout = "directory" # auto, directory, flat, lm-studio, or hugging-face

[runtime.llama_cpp]
binary = "llama-server" # name on $PATH, or an absolute path

[runtime.fastflowlm]
binary = "flm"

[runtime.loom]
binary = "loom-serve"
fetch_binary = "loom-fetch"
# Optional: browse these authors instead of the Hub-wide loom tag.
# hub_authors = ["loom-fun", "zeddius1983"]

[defaults]
host = "127.0.0.1"
port = 8000
```

Loom groups online packages by publisher. By default it searches the Hugging
Face `loom` tag and checks for a root `model.json` with a model ID and at least
one preset. Set `hub_authors` in `[runtime.loom]` to browse only those accounts,
including untagged packages. Omit it or use `[]` for tag discovery. The first
refresh runs in the background. Press `F5` to refresh manually.

| Path | Holds |
|------|-------|
| `~/.config/llmctl/` | `config.toml`; the model catalog and per-model YAML profiles |
| `~/.local/state/llmctl/` | Session records, server logs, debug transcripts |
| `~/.cache/llmctl/` | Scan caches |

Set `HF_TOKEN` for gated or private Hugging Face models; llmctl never stores it.

More: [architecture](docs/architecture.md) · [design decisions](docs/decisions.md) ·
[roadmap](docs/roadmap.md).

## License

[MIT](LICENSE)
