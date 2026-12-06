# GeForce GTX 650 Ti and GTX 680 benchmark results

## Linux throughput, 2026-11-30

The 1 GB GTX 650 Ti generated **97.86 tokens/s** on LFM2.5-350M Q4_K_M and **24.29 tokens/s** on Qwen3-1.7B Q3_K_S-hq4. All 29 generation tests and six prompt tests used the same card and release. Each row reports the median of three warmed repetitions in one process. TG128 generates 128 tokens from depth zero. PP256 processes a 256-token prompt.

The i7-4770 system ran Linux 7.0.0-44-generic, BIOS A14, driver 470.256.02, CUDA 10.2 and release v1r4. The GPU and root port both read x16 with PCIe L0s and L1 disabled before every timed process. CPU turbo was enabled with the schedutil governor and normal idle policy. Continuous GPU sampling and the temporary telemetry display were off to preserve VRAM. All rows used CUDA0, 99 requested GPU layers, one CPU thread, batch 2048, and flash attention and CUDA graphs off.

[Individual timings and GGUF hashes](benchmark-data/linux-650ti.csv) · [Hardware settings and build hashes](benchmark-data/linux-650ti.json) · [Telemetry policy](BENCH-TELEMETRY.md)

To reproduce a row, match its GGUF SHA-256, release and link settings. Set `MODEL` to the GGUF path and `UB` to its table microbatch. Use a fresh results directory for each invocation. The example measures generation. For prompt processing, use `-p 256 -n 0`.

```sh
OLDCARD_BENCH_MODE=benchmark python3 scripts/bench_telemetry.py --out run.telemetry.jsonl -- llama-bench -m "$MODEL" -ngl 99 -dev CUDA0 -t 1 -fa 0 -b 2048 -ub "$UB" -p 0 -n 128 -r 3 -o json > run.json
```

The same installation passed its native v1r4 release gate with the original manifest and thresholds. All 15,145 backend-op cases that fit passed, with four cases over the card’s memory budget. The FP64 checker passed all 597 cases in each of its two modes. The gate checked perplexity and greedy completion on all 29 models, verified FunctionGemma’s parsed arguments, and recorded zero new NVIDIA Xid faults. [Per-model perplexity](benchmark-data/linux-650ti-correctness.csv) · [Independent prompt-dispatch checks](PROMPT-DISPATCH.md)

The gated Whisper transcription of the 11-second JFK clip took **1.12 s** with base.en-q8_0 and **2.43 s** with small.en-q8_0 after a warm-up. Each timing is one wall-clock measurement.

A logging connection dropped during the release gate. Its native pass verdict was preserved. The 5 missing per-model records were measured again on the same boot with the original model checks and thresholds; the correctness CSV identifies those rows. The 105 throughput samples were already saved on the worker.

### Token generation

| GGUF | Microbatch | Median tokens/s |
|---|---:|---:|
| LFM2.5-350M-Q4_K_M | 512 | 97.86 |
| functiongemma-270m-it-Q8_0 | 128 | 71.38 |
| gemma-3-270m-it-Q4_K_M | 512 | 70.85 |
| LFM2.5-350M-Q8_0 | 512 | 64.04 |
| granite-4.0-350m-Q8_0 | 128 | 53.82 |
| Qwen3-0.6B-Q4_K_M-from-Q8_0 | 512 | 50.24 |
| SmolLM2-360M-Instruct-Q8_0 | 512 | 49.98 |
| Qwen2.5-Coder-0.5B-Instruct-Q8_0 | 128 | 42.28 |
| Qwen2.5-0.5B-Instruct-Q8_0 | 512 | 42.25 |
| Qwen3.5-0.8B-Q4_K_M-from-Q8_0 | 128 | 38.76 |
| TinyLlama-1.1B-Chat-v1.0-Q4_K_M | 512 | 37.05 |
| Qwen3-0.6B-Q8_0 | 128 | 35.14 |
| rStar-Coder-Qwen3-0.6B.Q8_0 | 128 | 35.12 |
| LFM2-1.2B-Extract-Q4_K_M | 512 | 34.15 |
| LFM2-1.2B-Tool-Q4_K_M | 64 | 34.14 |
| LFM2.5-1.2B-Instruct-Q4_K_M | 512 | 34.14 |
| Qwen3-0.6B-Q5_K_M-from-Q8_0 | 128 | 31.73 |
| Llama-3.2-1B-Instruct-Q4_K_M | 128 | 30.26 |
| OLMo-2-0425-1B-Instruct-Q4_K_S | 128 | 29.35 |
| Qwen2.5-Coder-1.5B-Instruct-Q3_K_S-hq4 | 32 | 25.07 |
| Qwen2.5-1.5B-Instruct-Q3_K_S-hq4 | 128 | 25.07 |
| granite-4.0-h-1b-Q3_K_S-hq4 | 128 | 24.83 |
| SmolLM2-1.7B-Instruct-Q3_K_S-hq4 | 128 | 24.47 |
| Qwen3-1.7B-Q3_K_S-hq4 | 64 | 24.29 |
| granite-4.0-1b-Q3_K_S-hq4 | 128 | 23.85 |
| NuExtract-2.0-2B-Q3_K_M | 128 | 23.45 |
| LFM3-1.7B-Q3_K_M-hq4 | 32 | 23.19 |
| gemma-3-1b-it-Q4_K_M-from-Q8_0 | 64 | 21.19 |
| LFM3-1.7B-IQ3_XXS-pure | 128 | 13.91 |

### Prompt processing

| GGUF | Microbatch | Median tokens/s |
|---|---:|---:|
| LFM2.5-350M-Q4_K_M | 128 | 625.52 |
| Qwen3-0.6B-Q8_0 | 128 | 324.72 |
| LFM2.5-1.2B-Instruct-Q4_K_M | 64 | 96.80 |
| Qwen2.5-Coder-1.5B-Instruct-Q3_K_S-hq4 | 32 | 47.34 |
| LFM3-1.7B-Q3_K_M-hq4 | 32 | 41.96 |
| Qwen3-1.7B-Q3_K_S-hq4 | 32 | 41.75 |

### What changed the generation rate?

A separate crossover on the same card, motherboard, Linux build and GGUFs changed only the GPU link’s PCIe Active State Power Management (ASPM) settings. Disabling L0s reproduced the generation speedup. L1 alone had little effect on these two models. Both ends of the link were checked before and after each block, the settings were reversed, and model order alternated. The figures are pooled medians of three warmed repetitions per block. LFM2.5-350M used microbatch 128 and LFM2.5-1.2B used 512 for generation.

| L0s | L1 | 350M PP256 | 350M TG128 | 1.2B TG128 |
|---|---|---:|---:|---:|
| On | On | 616.10 | 88.86 | 32.57 |
| On | Off | 616.18 | 88.90 | 32.57 |
| Off | On | 625.49 | 97.78 | 34.13 |
| Off | Off | 625.57 | 97.79 | 34.13 |

The two models gained about 10% and 4.8% in generation when both states were disabled. The smaller model’s prompt rate rose about 1.5%. These are within-host, workload-specific effects. [Crossover repetitions](benchmark-data/linux-650ti-aspm.csv)

## Windows 11 qualification, 2026-11-30

The same 1 GB GTX 650 Ti ran the W8 build on driver 456.71 with the Windows AC PCIe link power setting off and continuous GPU sampling disabled. Windows exposed the power-plan setting. The effective link registers at both ends were verified only on Linux.

The Windows matrix completed 22 of 29 generation cases and four of six prompt cases. The other nine full-offload workloads failed CUDA allocation. CUDA reported 815 MiB free at startup. The native gate passed 15,145 backend-op cases and both sets of 597 FP64 checks, then failed model and prompt checks. It recorded zero new GPU faults. The current published throughput baseline above covers Linux. Earlier Windows results below retain their original qualification and settings.

## Windows and Ubuntu release gates, 2026-12-01

The same card ran the full native gate on both operating systems on December 1 with PCIe link power saving disabled for the run and restored afterwards.

Ubuntu passed the complete v1r4 gate again. That covered all 15,145 backend-op cases that fit in 1 GB, 597 plain and 597 weight-buffer FP64 cases, all 29 model rows, all six PP256 rows, both Whisper rows and the FunctionGemma tool-call check, with zero new GPU faults.

Windows ran the W8 build on driver 456.71. Its gate manifest changed the microbatch of five rows and nothing else. **The Windows gate verdict is FAIL because six models do not fit in the GPU memory Windows gives one process, not because anything computed wrongly.** The Windows WDDM driver model caps one CUDA process at about 815 MiB of the card's 1 GB, even with no display attached; Linux leaves about 981 MiB.

- **Correctness passed in full:** all 15,145 backend-op cases that fit in 1 GB, including 2,436 MUL_MAT and 1,033 MUL_MAT_ID; 597 plain and 597 weight-buffer FP64 cases; zero new GPU faults.
- **Every model that fit passed:** 23 of 29 model rows, four of six PP256 rows and both Whisper rows (base.en-q8_0 1.25 s, small.en-q8_0 2.65 s), with the same perplexity checks as Linux.
- **The six that failed ran out of memory:** Llama-3.2-1B Q4_K_M, OLMo-2-1B Q4_K_S, Qwen3-1.7B Q3_K_S-hq4, SmolLM2-1.7B Q3_K_S-hq4, LFM3-1.7B Q3_K_M-hq4 and NuExtract-2.0-2B Q3_K_M. The gate log records CUDA allocation failures for their batched perplexity, greedy generation at the original context, or model load. None produced a wrong value. Qwen3-1.7B and LFM3-1.7B Q3_K_M also could not allocate their PP256 runs. All six pass the Ubuntu gate on the same card.

On the 22 model rows that passed with the same TG128 microbatch on both systems, Windows generated at a median **0.967** of the Ubuntu rate (range 0.934 to 0.982). gemma-3-1b used a different microbatch on each system and has no ratio. The four passing PP256 rows ran at 0.977 to 0.990 of Ubuntu. Each rate is the gate's three-sample average.

[Both gates, row by row](benchmark-data/windows-650ti-2026-12-01.csv)

## Windows gate on the public build, 2026-12-02

**The Windows gate passed in full** on a build made with this repository's `scripts\build.ps1` and patches 0001-0009
(as of the branch commit that adds the OpenMP fix to `build.ps1`). The card, driver 456.71, gate manifest and floors
were the same as on December 1, with PCIe link power saving off for the run and restored afterwards.

- **Correctness:** all 15,145 backend-op cases that fit in 1 GB (the same four cases are too big, as before), including
  2,436 MUL_MAT and 1,033 MUL_MAT_ID; 597 plain and 597 weight-buffer FP64 cases with a worst relative error of
  1.9e-7; zero new GPU faults.
- **All 29 model rows, all six PP256 rows, both Whisper rows** (base.en-q8_0 1.25 s, small.en-q8_0 2.66 s) and the
  FunctionGemma tool-call check.
- **The six models that ran out of memory on December 1 passed with their
  [frozen memory profiles](WINDOWS-PROFILES.md)**: the patch 0008 switches, a fixed arena size and, for most runs, a
  layer split across two processes on the same card. Each of the 32 profile runs was checked to have placed every
  layer on the GPU. Their TG128 rates were Llama-3.2-1B 29.71, OLMo-2-1B 26.53 (floor 26.4), Qwen3-1.7B 23.83,
  SmolLM2-1.7B 23.77, LFM3-1.7B Q3_K_M 21.82 and NuExtract-2.0-2B 22.13 tokens/s, each above its floor. These rows
  use other settings than Linux, so they have no Windows/Ubuntu ratio.

On the 22 model rows that ran with the default settings and the same TG128 microbatch on both systems, Windows
generated at a median **0.970** of the Ubuntu rate (range 0.937 to 0.983). The four PP256 rows without a profile ran at
0.988 to 0.994 of Ubuntu.

It took three runs on the public build. The first failed on memory (one row could not allocate and three rows fell
below their floors) because the build lacked the lean module that the private Windows build had; patch 0009 adds it.
It also hit the time limit described next. The second failed only on the time limit of the full backend-op test: outside a Visual Studio developer shell, CMake
did not find OpenMP and built the CPU backend without it (about 1,220 s against 577 s with OpenMP). `build.ps1` now
finds `libomp.lib` itself and stops if OpenMP is off. The third run is the one reported here.

[Windows gate on the public build, row by row](benchmark-data/windows-650ti-2026-12-02.csv)

## GeForce GTX 680 on Linux, 2026-12-02

The 2 GB GTX 680 (GK104) ran in the same i7-4770 system, on the same driver 470.256.02 and Linux setup as the GTX
650 Ti rows above.

**Throughput.** The run repeated the 2026-11-30 Linux throughput matrix unchanged: release v1r4, the same GGUFs
(matching SHA-256), the same microbatches and `llama-bench` arguments, three warmed repetitions, and PCIe L0s and
L1 off. All 35 rows completed. Compared row by row with the GTX 650 Ti:

| | Rows | GTX 680 / GTX 650 Ti, median | Range |
| --- | ---: | ---: | ---: |
| TG128 | 29 | 2.05x | 1.89x to 2.18x |
| PP256 | 6 | 2.14x | 1.76x to 2.31x |

The GTX 680 generated **192.29 tokens/s** on LFM2.5-350M Q4_K_M (650 Ti: 97.86) and **50.39 tokens/s** on Qwen3-1.7B
Q3_K_S-hq4 (650 Ti: 24.29). It processed a 256-token prompt at 1,333 tokens/s on LFM2.5-350M Q4_K_M (650 Ti:
626). The microbatch and context settings are the ones chosen for the 1 GB card. The 680's 2 GB may allow larger
values; those were not tested.

**Release gate.** The unmodified v1r5 release gate passed on the GTX 680 with the original manifest and thresholds:

- All 15,149 backend-op cases passed, including 2,436 MUL_MAT and 1,033 MUL_MAT_ID. None was too big for 2 GB.
- 597 plain and 597 weight-buffer FP64 cases passed, with a worst relative error of 1.6e-7.
- All 29 model rows matched their expected perplexity and produced greedy text, at TG128 rates about 2.2x their
  floors.
- All six PP256 rows passed, as did both Whisper rows (base.en-q8_0 0.87 s, small.en-q8_0 1.52 s) and the
  FunctionGemma tool-call check.
- There were zero new GPU faults.

The floors were set on the GTX 650 Ti, so on this card they check correctness and gross regressions, not
GTX 680 speed.

**Release v1r6, built from this repository's patches (2026-12-04).** v1r5's source differed from patches 0001-0009 in
three build files (the lean CUDA module, off on Linux). v1r6 was built from exactly the source tree that
`patches/MANIFEST.json` records and passed the full release gate on the same GTX 680 and setup:

- All 15,149 backend-op cases passed, including 2,436 MUL_MAT and 1,033 MUL_MAT_ID.
- 597 plain and 597 weight-buffer FP64 cases passed, with a worst relative error of 1.6e-7.
- All 29 model rows and all six PP256 rows passed, as did both Whisper rows (base.en-q8_0 0.90 s, small.en-q8_0
  1.55 s) and the FunctionGemma tool-call check.
- All 72 Kepler kernels in the released library stay within 63 registers with no local-memory spills.
- There were zero new GPU faults.

[GTX 680 throughput, row by row](benchmark-data/linux-680-2026-12-02.csv)

## GeForce GTX 680 on Windows 11, 2026-12-02

The same GTX 680 and system booted into Windows 11 Pro x64 on driver 456.71 (WDDM). The gate ran the build from this
repository's `scripts\build.ps1` with patches 0001-0009, the same build, Windows gate manifest and floors as the
GTX 650 Ti's Windows gate on the public build above. PCIe link power saving was off for the run and restored
afterwards. **No memory profile was used: every model ran with the manifest's default settings in one process.**

**The Windows gate passed in full** in 41 minutes:

- All 15,149 backend-op cases passed, including 2,436 MUL_MAT and 1,033 MUL_MAT_ID. None was too big for 2 GB.
- 597 plain and 597 weight-buffer FP64 cases passed, with a worst relative error of 1.9e-7.
- All 29 model rows passed, including the six that need memory profiles on the 1 GB card under Windows
  (Llama-3.2-1B, OLMo-2-1B, Qwen3-1.7B, SmolLM2-1.7B, LFM3-1.7B Q3_K_M and NuExtract-2.0-2B).
- All six PP256 rows passed, as did both Whisper rows (base.en-q8_0 0.96 s, small.en-q8_0 1.72 s) and the
  FunctionGemma tool-call check.
- There were zero new GPU faults.

On the 28 model rows that used the same TG128 microbatch as the Linux GTX 680 gate, Windows generated at a median
**0.966** of the Ubuntu rate (range 0.916 to 0.987; the lowest is gemma-3-270m). gemma-3-1b used a different
microbatch on each system and has no ratio. The six PP256 rows ran at 0.992 to 1.001 of Ubuntu. Each rate is the
gate's own measurement on each system. As on Linux, the floors were set on the GTX 650 Ti.

[GTX 680 Windows gate, row by row](benchmark-data/windows-680-2026-12-02.csv)

## Historical measurements

The tables below preserve the earlier v1r3 release, Windows qualification, and the speech, vision and other workload studies. Their recorded settings and dates apply to those results. Use the Linux throughput table above for the current 650 Ti text-generation baseline.

Hardware: GeForce GTX 650 Ti (GK106, compute capability 3.0, 4 SMX, 1 GB GDDR5, ~86 GB/s), Intel i7-4770,
NVIDIA 470.256.02, CUDA 10.2 toolkit, clang 22. Build: this patch series on llama.cpp v1.0.0. Correctness and token
generation are from the v1r3 release gate (2026-11-25), whose source this series reproduces exactly; so are the
"This build" prompt numbers at the gate's micro-batch sizes (32, 64 and 128 below; the gate does not run -ub 64 on
Qwen3-1.7B). On every gated model the v1.0.0 build gives the same perplexity as the v0.8.0
build (r29) and the same speed within 1%. The other sections were measured on earlier builds of the same kernels on
v0.8.0 (2026-11-22). `-ngl 99 -fa off -t 1`.

### Correctness (release gate)

- `test-backend-ops`, every op, CUDA vs CPU: 15145 OK, 0 FAIL (4 cases too large for 1 GB are skipped).
- `tools/mmvk-check` (per-row fp64 reference, NaN-poisoned output, bitwise repeat, weights-buffer mode): 597 cases,
  0 FAIL, worst relative error 1.6e-7 (limit 2e-5), both modes.
- Every model below: perplexity equal to the expected value, greedy text sane, no GPU faults (Xid) during the gate.
- FP8 (`F8_E4M3`) weights, outside the gate (2026-11-25): LFM2.5-350M with every weight matrix set to `f8_e4m3` (requantized from Q8_0; norms stay F32) gives the
  same perplexity on the card as on the CPU (141.16 vs 141.19 batched at `-ub 128`, which goes through the
  row-chunked cuBLAS conversion; 43.74 vs 43.75 at `-ub 1`, the FP8 matrix-vector kernel), with no GPU faults. It is slow here: 17 t/s generation
  against 88 for Q4_K_M, because Kepler has no FP8 hardware and no tuned kernel for it. Use Q4_K/Q8_0 instead.

### Token generation (tg128, tokens/s)

| Model | Quant | t/s |
|---|---|---:|
| LFM2.5-350M | Q4_K_M | 88.9 |
| gemma-3-270m-it | Q4_K_M | 64.6 |
| FunctionGemma-270M | Q8_0 | 65.0 |
| LFM2.5-350M | Q8_0 | 59.6 |
| granite-4.0-350m | Q8_0 | 47.9 |
| Qwen3-0.6B | Q4_K_M | 45.8 |
| SmolLM2-360M-Instruct | Q8_0 | 44.8 |
| Qwen2.5-0.5B-Instruct | Q8_0 | 38.8 |
| Qwen2.5-Coder-0.5B-Instruct | Q8_0 | 38.8 |
| Qwen3.5-0.8B | Q4_K_M | 35.6 |
| TinyLlama-1.1B-Chat | Q4_K_M | 34.8 |
| Qwen3-0.6B | Q8_0 | 32.6 |
| LFM2.5-1.2B-Instruct | Q4_K_M | 32.6 |
| LFM2-1.2B-Tool | Q4_K_M | 32.6 |
| Qwen3-0.6B | Q5_K_M | 30.0 |
| Llama-3.2-1B-Instruct | Q4_K_M | 29.0 |
| OLMo-2-0425-1B-Instruct | Q4_K_S | 28.1 |
| Qwen2.5-Coder-1.5B-Instruct | Q3_K_S (imatrix) | 23.8 |
| Qwen2.5-1.5B-Instruct | Q3_K_S (imatrix) | 23.8 |
| SmolLM2-1.7B-Instruct | Q3_K_S (imatrix) | 23.5 |
| Qwen3-1.7B | Q3_K_S (imatrix) | 23.2 |
| granite-4.0-h-1b | Q3_K_S (imatrix) | 22.8 |
| LFM3-1.7B | Q3_K_M (imatrix) | 22.2 |
| granite-4.0-1b | Q3_K_S (imatrix) | 22.2 |
| NuExtract-2.0-2B | Q3_K_M | 22.2 |
| gemma-3-1b-it | Q4_K_M | 20.1 |
| LFM3-1.7B | IQ3_XXS | 13.4 |

#### Kepler kernels vs the stock CUDA kernels (same build, `GGML_CUDA_KEPLER_MMV=0` for stock; tg64, t/s)

| Model | Stock | Kepler | Gain |
|---|---:|---:|---:|
| LFM2.5-350M Q8_0 | 32.8 | 59.6 | 1.8x |
| Qwen3-0.6B Q8_0 | 18.6 | 32.7 | 1.8x |
| Qwen2.5-Coder-0.5B Q8_0 | 26.7 | 38.7 | 1.4x |
| Qwen3-1.7B Q3_K_S | 7.1 | 23.2 | 3.3x |

### Prompt processing (llama-bench pp256, tokens/s)

| Model | -ub | Stock path (`GGML_CUDA_KEPLER_PP=off`) | Legacy cuBLAS (`pad`) | This build (`auto`, patch 0007) |
|---|---:|---:|---:|---:|
| LFM2.5-350M Q4_K_M | 16 | - | 76.0 | 93.7 (+23.3%) |
| LFM2.5-350M Q4_K_M | 32 | - | 149.8 | 197.4 (+31.8%) |
| LFM2.5-350M Q4_K_M | 64 | - | 291.5 | 291.5 |
| LFM2.5-350M Q4_K_M | 128 | 615.8 | 616.2 | 616.2 |
| Qwen3-0.6B Q4_K_M | 16 | - | 51.5 | 57.4 (+11.5%) |
| Qwen3-0.6B Q4_K_M | 32 | - | 98.9 | 113.1 (+14.3%) |
| Qwen3-0.6B Q8_0 | 16 | - | 46.7 | 72.7 (+55.8%) |
| Qwen3-0.6B Q8_0 | 32 | - | 90.0 | 135.6 (+50.7%) |
| Qwen3-0.6B Q8_0 | 128 | 321.6 | 321.8 | 321.8 |
| LFM2.5-1.2B Q4_K_M | 64 | 41.6 | 95.4 | 95.4 |
| Qwen2.5-Coder-1.5B Q3_K_S | 16 | - | 16.3 | 21.1 (+29.4%) |
| Qwen2.5-Coder-1.5B Q3_K_S | 32 | 26.2 | 32.3 | 45.9 (+42.3%) |
| Qwen3-1.7B Q3_K_S | 16 | - | 16.4 | 19.5 (+19.1%) |
| Qwen3-1.7B Q3_K_S | 32 | 26.7 | 32.3 | 40.6 (+25.8%) |
| Qwen3-1.7B Q3_K_S | 64 | 29.3 | 62.7 | 62.7 |

Patch `0007` (`mmgk`, 2026-11-27) replaces dequantize + cuBLAS at `N = 2..32` (`GGML_CUDA_KEPLER_PP=auto`, default
`GGML_CUDA_KEPLER_PP_MAX_N=32`) for `Q4_K`, `Q3_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, and `Q5_0` with zero register
spills (`REG <= 63`, `STACK: 0`, `LOCAL: 0` across all 28 kernels on both Linux and Windows). Correctness on both
Linux and Windows GTX 650 Ti: `test-backend-ops` `MUL_MAT` `2436/2436` OK (both `auto` and `gemm`), `MUL_MAT_ID`
`1033/1033` OK, `mmvk-check` `512/512` plain & `--weights` (`0` FAIL, worst `6.70e-8`), GPL-3 4-chunk perplexity within
`0.001%-0.009%` across Linux/Windows and `pad`/`auto`/`gemm`, and `0` GPU faults (Xid / TDR).
With `GGML_CUDA_KEPLER_PP=gemm`, eliminating the ~31 MiB cuBLAS context + FP32 dequant scratch lets
`Qwen3-1.7B-Q3_K_S` run at `-c 1024 -b 64 -ub 64` with full `f16` KV cache on 1 GB Linux (`42.34 t/s` prompt eval,
`23.08 t/s` generation), where the legacy `pad` path OOMs. On Windows 11 WDDM (`815 MiB` per-process cap), patch 0007
delivers matching/larger prompt gains (`LFM2.5-350M` `-ub 32`: `148.1 -> 197.8 t/s`, +33.5%; `Qwen3-0.6B Q8_0` `-ub 32`:
`87.0 -> 131.4 t/s`, +51.1%; `Qwen2.5-Coder-1.5B` `-ub 32`: `32.0 -> 46.6 t/s`, +45.5%) while keeping CUDA 10.2 graphs
enabled for batched prompts; `Qwen3-1.7B` still hits WDDM's 815 MiB cap during `graph_reserve` before prompt execution.

### Agent-style calls (prompt of N tokens + 128 generated, modelled from measured pp and tg at depth)

| Model | -ub | Call | Seconds |
|---|---:|---|---:|
| LFM2.5-350M Q4_K_M | 128 | 2048 + 128 | 5.3 |
| Qwen3-0.6B Q8_0 | 128 | 1024 + 128 | 8.6 |
| LFM2.5-1.2B Q4_K_M | 64 | 2048 + 128 | 26.5 |
| Qwen3-1.7B Q3_K_S | 32 | 768 + 128 | 30.2 |
| Qwen2.5-Coder-1.5B Q3_K_S | 32 | 1024 + 128 | 38.2 |
| LFM3-1.7B Q3_K_M | 32 | 2048 + 128 | 73.0 |

### Speech (whisper.cpp 1.9.5 built against this ggml, `-nfa -bs 1 -bo 1`, 11 s clip)

| Model | Wall time |
|---|---:|
| base.en q8_0 | 1.2-1.4 s |
| small.en q8_0 | 2.6-3.0 s |

The v1r3 gate measured base.en 1.32 s and small.en 3.05 s. (CPU build on the same machine: small.en 5.4 s. Whisper runs single-threaded here, so its wall time moves with
other CPU load.)

### Images (stable-diffusion.cpp 6f3aac65 built against this ggml with GGML_MAX_NAME=160)

GeForce GTX 680 2 GB on Ubuntu 26.04, 2026-12-05. SD-Turbo, 512x512, seed 42, `euler_a`, `--cfg-scale 1.0`,
`--flash-attn off`, weights quantized at load; wall time includes loading the 5.2 GB model file.

| Run | Text encoder | Diffusion | Image decode | Wall time | GPU memory |
|---|---:|---:|---:|---:|---:|
| CPU, 3 threads, q8_0, full decoder | 0.96 s | 7.21 s | 27.7 s | 38.1 s | - |
| GPU, q8_0, full decoder (tiled after running out of memory) | 1.15 s | 1.66 s | 8.81 s | 15.8 s | 1,461 MiB |
| GPU, f16, full decoder `--vae-tiling` | 0.79 s | 1.66 s | 8.77 s | 14.7 s | 1,485 MiB |
| GPU, q8_0, TAESD decoder, 1 step | 0.85 s | 1.65 s | 0.81 s | 7.6 s | 1,475 MiB |
| GPU, q8_0, TAESD decoder, 4 steps | 1.04 s | 6.00 s | 0.81 s | 12.1 s | 1,477 MiB |
| GPU, q8_0, full decoder tiled, 4 steps | 0.86 s | 6.01 s | 8.77 s | 19.9 s | 1,475 MiB |

Correctness, by PSNR between images (higher is closer): GPU text encoder and diffusion with the decoder on the CPU
against the all-CPU image, both untiled, 32.5 dB (mean difference 2.7 of 255), so the GPU agrees with the CPU up to
float rounding. Tiled decoding alone moves the CPU image by about as much (27.4 dB against untiled), which is why
`scripts/test.sh` decodes both images in tiles before comparing them. The untiled full decoder wants a 1,664 MiB
buffer on top of the weights and does not fit in 2 GB. The `scripts/test.sh` image step (2026-12-06) measured
31.4 dB (mean difference 3.0 of 255) between the tiled GPU and tiled CPU images, against its 28 dB floor.

**Windows 11, same GTX 680** (driver 456.71 WDDM, 2026-12-06): `scripts\build-sd.ps1` and the `scripts\test.ps1` image
step pass with the same 31.4 dB; the GPU image takes 17.5 s warm (25.6 s on the first run, which reads the model
from disk), and the GPU fault check logs no events.

**GeForce GTX 650 Ti 1 GB** (Ubuntu, i5-6402P, 2026-12-06): SD-Turbo does not fit on the card, and
stable-diffusion.cpp moves weights onto it piece by piece as each part runs (its log reports this as memory
prechecks and "model manager" lines). The image step of `scripts/test.sh` passes at 31.4 dB. Warm wall time is
34 s: text encoder 3.3 s, diffusion 3.5 s, tiled image decode 20 s; the full decoder dominates. With the TAESD
decoder (same prompt and seed, q8_0, untiled):

| Run | Text encoder | Diffusion | Image decode | Wall time | GPU memory |
|---|---:|---:|---:|---:|---:|
| CPU, 3 threads, TAESD, 1 step | 1.17 s | 7.19 s | 2.94 s | 15.3 s | - |
| GPU, TAESD, 1 step | 2.77 s | 3.49 s | 1.50 s | 15.4 s | 837 MiB |
| GPU, TAESD, 4 steps | 3.38 s | 13.71 s | 1.51 s | 25.5 s | 837 MiB |

TAESD cuts the GPU image from 34 s to 15.4 s and agrees with the CPU's TAESD image at 30.0 dB (mean difference 3.9
of 255); two GPU runs give identical images. On this card the GPU is no faster than the CPU end to end: diffusion
runs 2.1x the CPU and the decode 2x, but moving weights onto the card makes the text encoder slower than on the
CPU, and loading the model takes the rest. Building needs more than 4 GB of RAM for one stable-diffusion.cpp source
file (`vocab.cpp`, which embeds about 140 MB of tokenizer tables), so on a machine with 8 GB build it with
`JOBS=1`.

### Vision (YOLO-class detection, 416x416, one stream, inference only)

| Detector | This build (ggml, GPU) | OpenCV 4.12 + cuDNN 7.6.5 (GPU) | OpenVINO 2026.4, 3 CPU cores |
|---|---:|---:|---:|
| YOLOv3-tiny | 26.8 fps | 54 fps | - |
| YOLOv4-tiny | - | 42 fps | - |
| YOLOX-Tiny | 15.6 fps (before the im2col patch) | 17.6 fps | 21.7 fps |
| YOLOX-Nano | 33.0 fps (before the im2col patch) | 33.9 fps | 73 fps |

The ggml YOLO numbers use ggml's `examples/yolo` with batch norm folded into the weights and a 32-bit im2col graph;
the YOLOX ggml graph is a separate port (not part of this patch series). cuDNN is proprietary and is not part of
this project; it is listed as a comparison.

### Windows 11 parity (same GTX 650 Ti, driver 456.71 WDDM, patch 0006)

Measured on the same GeForce GTX 650 Ti and i7-4770 booted into Windows 11 Pro x64 (build 26300, driver 456.71 WDDM,
CUDA 10.2.89, clang 22.1.8, `-DGGML_CUDA_GRAPHS=ON`). With a logged-in desktop, `nvidia-smi` reports 112-125 MiB
used (~900-912 MiB free); after signing out, idle use falls to 63 MiB (961 MiB free). Direct `cudart64_102.dll`
`cudaMemGetInfo` and cumulative/contiguous `cudaMalloc` probes nevertheless measured a WDDM 2.x single-process
allocation ceiling of 815.9 MiB (~815 MiB), about 80% of the card's 1 GB, even headless. Every tested model and
workload that fits within that CUDA allocation budget passes with zero `nvlddmkm` or Display 4101 TDR events:

- **Correctness:** `test-backend-ops` ALL ops: `15145 OK, 0 FAIL` (same 4 cases too large for 1 GB as Linux);
  `tools/mmvk-check`: `597/597` plain (worst relative error `1.21e-7`) and `597/597` `--weights` (`1.88e-7`); all 18
  gated models that fit under WDDM's ~815 MiB CUDA allocation cap match Linux perplexity to 4 decimal places (`0.0000%-0.005%` difference) and match
  `-ub 1` decode vs batched perplexity within `0.02%`.
- **Token generation (`tg128`, tokens/s):** LFM2.5-350M Q4_K_M `84.9` (`tg64 86.6`, up from `27.9` before patch 0006;
  Linux `88.9`), LFM2.5-350M Q8_0 `58.2` (Linux `59.6`), Qwen3-0.6B Q4_K_M `44.9` (Linux `45.8`), Qwen3-0.6B Q8_0
  `32.3` (Linux `32.6`), Qwen3.5-0.8B Q4_K_M `35.0` (Linux `35.6`), LFM2.5-1.2B Q4_K_M `32.5` (Linux `32.6`),
  TinyLlama-1.1B Q4_K_M `34.5` (Linux `34.8`), SmolLM2-360M Q8_0 `43.8` (Linux `44.8`), granite-4.0-350m Q8_0 `46.8`
  (Linux `47.9`), Qwen2.5-Coder-1.5B Q3_K_S `23.4` (Linux `23.8`), granite-4.0-h-1b Q3_K_S `22.4` (Linux `22.8`).
- **Prompt processing (`pp256`, tokens/s):** LFM2.5-350M Q4_K_M `-ub 128`: `615.4` (Linux `616.2`); Qwen3-0.6B Q8_0
  `-ub 128`: `320.6` (Linux `321.8`); LFM2.5-1.2B Q4_K_M `-ub 64`: `94.9` (Linux `95.4`); Qwen2.5-Coder-1.5B Q3_K_S
  `-ub 32`: `32.2` (Linux `32.4`).
- **Agent-style calls:** LFM2.5-350M `2048 + 128`: `5.4 s` (Linux `5.3 s`); Qwen2.5-Coder-1.5B `1024 + 128`: `38.6 s`
  (Linux `38.2 s`).
- **FP8 (`F8_E4M3`):** LFM2.5-350M GPU vs CPU perplexity `141.1579 vs 141.1882` (`0.0215%` at `-ub 128`) and
  `43.7412 vs 43.7489` (`0.0176%` at `-ub 1`); `pp128 642.2 t/s`, `tg64 17.4 t/s`.
- **Speech (whisper.cpp 1.9.5 built against this ggml, 11 s clip):** `base.en q8_0` `1.31 s` (Linux `1.32 s`),
  `small.en q8_0` `2.70 s` (Linux `3.05 s`).
- **Tool calls, embeddings, reranking, vision, speculative & server soak:** FunctionGemma 4/4 tool-call prompts,
  granite-4.0-350m `--jinja`, `embeddinggemma-300M`, `bge-reranker-v2-m3`, VLM (`SmolVLM2-256M`, `granite-docling-258M`,
  `LFM2.5-VL-450M` at `-c 2048`), `yolox-ggml` (`max abs 0` vs reference), OpenCV 4.12 + cuDNN 7.6.5 YOLOX (identical
  detections to Linux/CPU), n-gram speculative decoding on `Qwen2.5-Coder-0.5B` (`35.4 -> 51.6 t/s`, +46%, bit-identical
  output), and 72-request concurrent `llama-server` soak (`-np 1/2/4`, 72/72 OK) all pass with zero GPU faults.
- **WDDM VRAM limit note:** The 112-125 MiB `nvidia-smi` desktop reading is not the CUDA process budget. Even with
  only 63 MiB used / 961 MiB free after signing out, WDDM caps one CUDA process at about 815 MiB. Thus 1.7B/2B models
  and `-c 4096` 450M-500M VLMs that fit on headless Linux can OOM on Windows; moving the desktop to an integrated GPU
  does not change this cap. Use Linux or a GeForce card with more than 1 GB for those workloads.

### Negative results (kept so nobody repeats them)

- Texture-cache loads of the activation vector at 1 token: no gain. More columns per launch than 4-8: slower.
- ggml's direct convolution (`ggml_conv_2d_direct`) on this card: 2.6 fps on YOLOv3-tiny (unusable).
- Batching camera frames: no per-stream gain on this card.
- Speculative decoding (n-gram) helps 8-bit 0.5B models on edit-style output (+35%) but slows 3-bit 1.7B models.
