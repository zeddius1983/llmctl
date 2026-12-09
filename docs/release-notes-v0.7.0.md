# v0.7.0 — Loom: AMD's model packages as a third runtime

[Loom](https://rocm.github.io/hrx-system/loom/) joins llama.cpp and FastFlowLM.
Browse the [loom-fun](https://huggingface.co/loom-fun) ports, see how each was
tested on your GPU, download one with the preset that suits it, and run it
from a profile like any other model.

## Loom runtime

- **Run installed packages.** `loom-serve` is found like `llama-server`.
  Context, rows, prefill and max tokens are profile options, written into a
  generated deployment document. Context is capped at the model's native size.
- **Failed loads end the session.** A model that fails to register after startup
  is stopped, and Loom's reason appears in its Log pane, so the GPU is freed.
- **Live Monitor figures.** Decode and prefill rates and context use come from
  the server's `/logz` and `/v1/status`, polled every 500 ms.
- **Debug recording works.** The `debug` relay records Loom sessions like the
  other runtimes.

## Browsing and downloads

- **`online ▸ loom-fun`** lists the Hub ports, cached on disk and refreshed in
  the background. A repository that cannot be read keeps its last entry.
- **A Details panel** beside a package's profiles shows what its `info.json`
  says: context, tools, thinking and MTP depth, plus for your GPU the test gates
  passed or failed, the memory needed and the latest measured speeds. Your GPU
  is read from the kernel's KFD topology.
- **A preset picker on `d`** lists each preset with its download size and
  context, with the publisher's quick-start preset for your GPU preselected.
- **Fast weight downloads.** Weights come through llmctl's parallel, resumable
  Hub downloader into the Hugging Face cache, and `loom-fetch` then installs
  the package from there. A 806 MB package took 68 s, where `loom-fetch`
  alone ran at 0.25–1.3 MB/s.

## Upgrade notes

- No migration needed. Install the SDK (`pip install 'hrx-loom[hf]'`) to enable
  the runtime. Binaries can be set under `[runtime.loom]` in `config.toml`.
- Packages live under `~/.config/llmctl/models/loom/<owner>/<repo>/`.

## Known limitations

- Installed packages are not updated when their source changes.
- NPU (`xdna`) models fail to register on this SDK (0.3.0), so NPU use is
  untested.
- No chat (`C`) or benchmark (`b`) for Loom: the SDK has neither for served
  models.
- Linux only.

---

**Full changelog:** https://github.com/zeddius1983/llmctl/compare/v0.6.2...v0.7.0
