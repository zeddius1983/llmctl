# v0.6.0 — the Debug view: requests as conversations

v0.6.0 lets you see what a model was actually asked and what it answered. Turn
on a profile's new `debug` option and llmctl records every chat request the
session serves — the system prompt, the history, the tools, the model's
reasoning, its answer and its tool calls — and shows each one as a readable
conversation in the Session Manager, live as it streams.

Existing profiles, caches, download records, and session records remain
compatible. Nothing changes until `debug` is switched on.

## Recording requests

Neither llama.cpp nor FastFlowLM logs the messages it is sent (llama.cpp's `-v`
logs the reply but not the request, at about a megabyte of log for one short
answer), so llmctl reads them off the wire. With `debug: on`, a small relay —
the same `llmctl` binary, detached like the server — listens on the session's
port and the server moves to a private loopback port. Clients connect exactly as
before, and replies pass through as they arrive, token by token.

- **What is recorded:** OpenAI chat and text completions, llama.cpp's
  `/completion`, Anthropic `/v1/messages`, and OpenAI `/v1/responses`, streamed
  or not. Health checks, model lists and the like pass through unrecorded.
- **Both runtimes:** the relay knows nothing of either, so FastFlowLM sessions
  record just as llama.cpp ones do.
- **Cancellation still works:** a client that gives up mid-request closes the
  server connection too, so the abandoned request stops (recorded as 499).
- **Errors are errors:** a failure reported in a reply's body is recorded as
  one, whatever the HTTP status. FastFlowLM, for instance, answers a model it
  cannot load with HTTP 200 and `{"error":"Failed to load … model!"}`.

## The Requests pane

Once a session records, a **Requests** pane appears below Downloads: every
recorded request across all sessions, running or stopped, newest first.

```text
╭ Requests (14) ────────────────────────────────────────────────────────────────╮
│▌ ▶ 09:33:02  gemma-4-e4b-it-ud-iq2_m  Write a 150-word story about a light…  4s │
│  ✓ 09:32:58  gemma-4-e4b-it-ud-iq2_m  What is 17*3? Think first.           4.3s │
│  ✓ 09:28:50  qwen3-8-27b-q4_k_m       ← "HTTP 200 …                       37.7s │
│  ✖ 09:27:12  qwen3-8-27b-q4_k_m       Name the capital of France.           499 │
╰───────────────────────────────────────────────────────────────────────────────╯
```

Each row has its status (`▶` generating, `✓` done, `✖` failed or cancelled),
time, model, the last thing the client said, and how long it took. Select one
and the column beside the list shows it as a conversation: the request's
settings (model, sampling, tools), then each `system`, `user`, `assistant` and
`tool` turn, the model's **thinking** dimmed, its answer, and its tool calls.

- On the newest request the cursor follows new ones as they arrive, so a live
  agent can be watched hands-free; on an older one it stays put.
- `PgUp`/`PgDn` and the wheel scroll the conversation; `L` opens it full
  screen, where `[`/`]` step to older and newer requests.
- `Tab` jumps between Sessions, Downloads and Requests.
- A recording session shows `◉` in place of `●` while it runs, and
  `◉ Running · recording` in its Monitor.

## Where transcripts live

Each recording session appends to a JSONL transcript beside its log,
`~/.local/state/llmctl/logs/session-<id>.debug.jsonl`: a `request` line with the
full body, `delta` lines while a reply streams, and a `reply` line with the
whole reply, status and timing. Easy to read with `jq`.

- A restart keeps writing to the same transcript; removing the session with `d`
  deletes it.
- Past 32 MB the file is set aside as `.debug.jsonl.1` and a new one begins.
- Attached images, audio and files are recorded as their size, not their bytes.
- Transcripts and session logs are readable by their owner only, and the log
  directory is made owner-only at startup.

## Hardened for a network

A debug endpoint may be reachable from other machines, so the relay is built to
stay up whatever a client sends: request bodies are capped at 128 MiB (413 past
that) and read as they arrive rather than sized from the client's word, header
and chunk lines are bounded as they are read, at most 128 clients are served at
once, and idle clients are let go after 60 s.

## Upgrade notes

- No profile, cache, download-record, or session-record migration is required.
  Session records gain an optional `relay` entry.
- `debug` is off by default. A transcript holds whole conversations in clear
  text; turn it on where that is acceptable.
- While a session records, the command `y` yanks is the server's, on its private
  port; clients should keep using the session's endpoint.

## Install

Download a prebuilt Linux binary from the GitHub release (the musl build is
fully static), or install from source with `cargo install --path .`.

## Known limitations

- Tool-call arguments appear when a reply finishes, not while it streams.
- No search or per-model filter across recorded requests yet, and no copy out of
  the Debug view beyond the terminal's own selection (hold Shift); Markdown is
  shown as written. Both are on the roadmap.
- Session logs accumulate in the log directory; configurable retention is on the
  roadmap.
- The help overlay is still clipped on a 24-row terminal.
- Linux only: detached sessions depend on `setsid`, `/proc`, and POSIX signals.

---

**Full changelog:** https://github.com/zeddius1983/llmctl/compare/v0.5.2...v0.6.0
