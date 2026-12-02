# v0.6.0 — the Debug view: requests as conversations

See what a model was actually asked and what it answered. Turn on a profile's
new `debug` option and the Session Manager records every chat request the
session serves, showing each as a readable conversation, live as it streams.

## Debug view

- **Requests pane** below Downloads: every recorded request across sessions,
  newest first, with status (`▶` generating, `✓` done, `✖` failed), model,
  what was asked, and duration.
- **Conversation view** for the selected request: system prompt, messages, the
  model's thinking (dimmed), its answer and tool calls. `L` opens it full
  screen, `Tab` jumps between panes.
- Recording sessions show `◉` instead of `●`.
- Works on both runtimes, with OpenAI chat/completions, llama.cpp `/completion`,
  Anthropic `/v1/messages` and OpenAI `/v1/responses`.

Clients keep the same endpoint: a small relay takes the session's port and the
server moves to a private loopback port. Errors a server reports in a 200 reply
(FastFlowLM's failed model loads) are shown as errors.

Transcripts are JSONL beside the session log
(`~/.local/state/llmctl/logs/session-<id>.debug.jsonl`), owner-only, rotated at
32 MB, and deleted with the session.

## Upgrade notes

- No migration needed; `debug` is off by default.
- Transcripts hold whole conversations in clear text; enable `debug` where
  that is acceptable.
- While recording, `y` copies the server's command on its private port; clients
  should keep using the session endpoint.

## Known limitations

- Tool-call arguments appear when the reply finishes, not while it streams.
- No search or filter across requests, no copying out of the Debug view
  (beyond Shift-select), and Markdown is shown as written.
- Session logs are never pruned; retention is on the roadmap.
- Linux only.

---

**Full changelog:** https://github.com/zeddius1983/llmctl/compare/v0.5.2...v0.6.0
