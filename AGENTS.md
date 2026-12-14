# llama-cuda102 (oldcard-lab)

Public-facing repository for the Kepler (sm_30) llama.cpp patch series. It is prepared for publishing by the owner:
nothing here may contain private details (host names, user paths, tracker URLs, credentials).

- `patches/`: `git format-patch` series on llama.cpp v1.0.0 (b1b770d9). Regenerate from the development branch that
  carries all thirteen patches (the maintainers' notes name it), never hand-edit a patch.
  `patches/MANIFEST.json` must match (see below).
- `scripts/`: install-cuda-10.2.sh, build.sh, build-whisper.sh/.ps1 (whisper.cpp v1.9.5 against the same ggml), build-sd.sh/.ps1 (stable-diffusion.cpp against a second copy of the same ggml built with GGML_MAX_NAME=160), png_psnr.py (image comparison for test.sh), test.sh: standalone, generic paths only.
- `tools/mmvk-check.cpp`: strict kernel checker used by scripts/test.sh.
- `docs/`: RESULTS.md (numbers must come from a gated release), PROVENANCE.md, AI-USAGE.md, ARCH-CONSTRAINTS.md.

Hardware-constraints-first rule: before writing or tuning any GPU kernel for a target card, read `docs/ARCH-CONSTRAINTS.md` (and if the target arch is not yet cached there, pull its official Architecture Tuning Guide + live `nvidia-smi`/`deviceQuery` or `rocminfo` limits and record them first). Treat register ceilings, shared-memory/LDS limits, slow/missing instructions, and OS/WDDM/toolchain quirks as hard constraints, and verify emitted ISA (`cuobjdump` / `llvm-objdump`, `STACK: 0`) before benchmarking.

Rules: the series must stay byte-identical in result to a gated release (see docs/PROVENANCE.md).
`patches/MANIFEST.json` pins the upstream commit, each patch's SHA-256 and the source tree the series produces;
`python3 scripts/check_series.py` verifies it, and a release is built only from that tree. When the series changes,
regenerate the patches, then the manifest (`python3 scripts/check_series.py --update`), in the same commit.
Before every commit run `python3 scripts/check_repo.py` (no GPU, no network) and the maintainers' private-detail scan.
Publishing to GitHub goes only through the maintainers' gated publish process (reviewed and merged commits only,
fast-forward, content scan), never a plain `git push`. A first publish to a new public repository is the owner's.
