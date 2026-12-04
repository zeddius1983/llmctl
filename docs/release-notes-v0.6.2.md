# v0.6.2 — downloads that keep their speed to the end

v0.6.1 split large Hub downloads into four streams, but the slowest connection
still set the pace at the end: one stream crawling at 200 KB/s could hold a
download back for an hour. Now slow connections are worked around as they
happen. A 21 GB GGUF held ~13.5 MB/s through a proxy tunnel.

## Downloads

- **Free streams help out.** A stream that finishes its part takes over half of
  the part with the most left, on a new connection, so all four stay busy
  until the end.
- **Slow connections are replaced.** A stream running 8× slower than the best
  speed this download has reached drops its connection and continues on a
  fresh one from the same byte.
- **Stalls recover sooner.** A connection that goes silent is given up after
  30 s instead of 120 s. Neither this nor a slow-connection replacement counts
  as a failed retry.

## Upgrade notes

- No migration needed. Downloads interrupted on v0.6.1 resume as before.

---

**Full changelog:** https://github.com/zeddius1983/llmctl/compare/v0.6.1...v0.6.2
