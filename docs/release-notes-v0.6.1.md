# v0.6.1 — faster Hugging Face downloads

Hub downloads are much faster, especially through a VPN or proxy. A 1.6 GB GGUF
that took 25 minutes at ~1 MB/s now takes 3 minutes at ~8.6 MB/s.

## Downloads

- **Parallel ranges.** Files of 64 MiB or more download as up to four parts at
  once, each on its own connection, and are joined when all are in.
- **HTTP/2.** Transfers now use HTTP/2. Through some proxy tunnels, HTTP/1.1
  ran several times slower than HTTP/2.
- **Resume** keeps the earlier split and fetches only the missing bytes.
  Servers without `Range` support fall back to a single stream.
- Progress, the speed chart and model deletion account for the parts in
  flight. They sit beside the scratch file as `<file>.from-<offset>`.

## Upgrade notes

- No migration needed. Interrupted downloads from v0.6.0 resume as before.
- The binary is about 2 MB larger (an HTTP/2 client).

---

**Full changelog:** https://github.com/zeddius1983/llmctl/compare/v0.6.0...v0.6.1
