# Provenance of the code in this series

## What is in each patch

| Patch | Content | Origin |
|---|---|---|
| 0001 | 6uO's old-GPU CUDA compatibility port, forward-ported to llama.cpp v0.8.0 and then v1.0.0 | 6uO, MIT |
| 0002 | Fixes to the port: BF16 shim, graph compute without CUDA graphs, F32 output rule, and classic FP32 cuBLAS GEMMs below compute capability 5.0 | this project |
| 0003 | Kepler matrix-vector and attention kernels, prompt path, and dispatch | this project |
| 0004 | Kepler im2col path | this project |
| 0005 | FunctionGemma tool-call parser | this project |
| 0006 | Windows Kepler CUDA graphs (guarded for cuBLAS < 11.2), 1 ms timer resolution with Windows 11 power-throttling opt-out, optional device scheduling switch | this project |
| 0007 | Kepler (`sm_30`) dequant-on-the-fly prompt GEMM (`mmgk`) for Q4_K, Q3_K, Q5_K, Q6_K, Q8_0, Q4_0, Q5_0, zero-cuBLAS dispatch, and CUDA 10.2 graph compatibility | this project |
| 0008 | Opt-in Windows fit for 1 GB Kepler cards: tiled `sm_30` strided attention product without cuBLAS (`GGML_CUDA_KEPLER_STRIDED_PRODUCT`), bounded vocabulary projection (`GGML_CUDA_KEPLER_BOUNDED_PROJECTION`), single-allocation arena (`KEPLER_ARENA_MIB`), and single-output-row `llama-completion` / `llama-bench` | this project |
| 0009 | Optional lean CUDA module (`GGML_CUDA_KEPLER_LEAN`, off by default; the Windows build turns it on): leaves out the FlashAttention, mmf and mmq kernels, which `sm_30` never runs with FlashAttention off, and links stubs that report them unsupported | this project |
| 0010 | Faster short prompt passes on Kepler: a 64x16 `mmgk` tile for 9-16-column batches, an unrolled dequantize fill for Q8_0/Q4_0/Q5_0, a flat `pad_f32` kernel, and an opt-in switch for small batches | this project |
| 0011 | Kepler matrix-vector kernels once per column for 2-8-column batches (parallel-slot decoding, short prompts); `GGML_CUDA_KEPLER_MMV_NCOLS` | this project |
| 0012 | CONV_2D as im2col + cuBLAS SGEMM below Maxwell; `GGML_CUDA_KEPLER_CONV2D` | this project |
| 0013 | softmax blocks below Maxwell (`GGML_CUDA_KEPLER_SMAX_BS`); per-type prompt-GEMM limit (48 for Q8_0/Q4_0/Q5_0) | this project |

## How the port was forward-ported

6uO released the original old-GPU CUDA port under the MIT license on 2026-11-23. It targeted ggml 0.25.3; this
series adapts it to llama.cpp v0.8.0 (ggml 0.28.0). Of 142 hunks, 123 applied at fuzz 2 or less. OpenAI Codex
agents adapted the 19 rejected hunks to the newer code. Patch 0001 retains 6uO as its Git author. An Anthropic
Claude agent debugged the forward port and made the fixes in patch 0002.

On 2026-11-24 the series moved from v0.8.0 to llama.cpp v1.0.0 (commit b1b770d, ggml 1.0.0). Patch 0001 had 10
conflicting hunks in 6 files, all where upstream had changed the same lines (mostly its new FP8 support); 0002 and
0003 had one conflict each in `ggml-cuda.cu`; 0004 and 0005 applied unchanged. A Codex agent resolved the 0001
conflicts, a Claude agent resolved the others and fixed what the first build and two independent reviews (Muse Code,
Gemini 4 Neon through AGY) found: an FP8 branch in `mmvf.cu` placed behind a CUDA 11 guard, and FP8 weights missing
from the low-memory conversion chunking for older cards (both checked afterwards with an FP8 model; see RESULTS). A test after the gate found FunctionGemma tool calls
returning empty arguments: v1.0.0's shared Gemma 4 parser now finds argument nodes by tag instead of rule name, so
patch 0005 tags them the same way (the release gate now checks tool-call arguments). These forward-port resolutions are this project's, not
6uO's; the Git author of 0001 stays 6uO because the port itself is 6uO's.

Applied with `git am --keep-cr` to upstream's v1.0.0 tag, patches 0001-0005 produce the source of the v1r3 Linux
release used for the historical v1r3 tables in RESULTS.md (the v1.0.0 snapshot used for development has the
same tree as the tag). The v1r3 gate also matched the earlier v0.8.0 release (r29): same perplexity on all 29
gated models, speed within 1%. A build from this repository on the test card passed the same checks: llama.cpp's
GPU op tests, the strict kernel checker, and matching speed.

On 2026-11-26, Windows 11 x64 support and full parity testing were added on the same GTX 650 Ti (driver 456.71 WDDM,
CUDA 10.2.89 toolkit, clang 22.1.8, VS 2022 Build Tools). Baseline Windows runs matched Linux on correctness and prompt
processing, but token generation was ~3x slower because WDDM launch batching and the default 15.625 ms Windows timer
tick added ~21 ms per token. Patch 0006 enables CUDA 10.2 graphs on Kepler for Windows (`GGML_CUDA_GRAPHS=ON` default in
`scripts/build.ps1`; opt-in on Linux via `GGML_CUDA_KEPLER_GRAPHS=1`), opts out of Windows 11 background timer
throttling via `SetProcessInformation(ProcessPowerThrottling)` before requesting 1 ms timer resolution via `winmm.dll`,
guards `mmvk_q3k_texture` during stream capture, and skips graph capture on cuBLAS < 11.2 whenever a graph contains a
node that invokes cuBLAS (cuBLAS 10.2 lacks `cublasSetWorkspace`, which the Windows release gate caught corrupting
batched perplexity while single-token decode remained bit-exact). Patch 0006 was authored by Codex agents and reviewed
across Muse Code, Grok, Wafer Kimi, and AGY before full hardware verification.

On 2026-11-27, patch 0007 (`mmgk.cuh`, `mmgk.cu`, and `ggml-cuda.cu` dispatch/graph wiring) added custom `sm_30`
dequant-on-the-fly prompt GEMM kernels (`mmgk_wide<8/16>` for `N <= 16`, 256-thread `mmgk_tiled64x32` for `17 <= N <= 32`,
and `LDS.128` 4x4 `mmgk_tiled64x64` for `N >= 33`) covering `Q4_K`, `Q3_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, and `Q5_0`.
Dispatch runs before `ggml_cuda_mul_mat_cublas` so `ctx.cublas_handle()` is never initialized on supported prompt paths
(reclaiming ~31 MiB cuBLAS context + FP32 dequant scratch) and registers with patch 0006's CUDA 10.2 graph guard so
Windows batched prompts retain graph capture. Default `GGML_CUDA_KEPLER_PP=auto` (`GGML_CUDA_KEPLER_PP_MAX_N=32`) pairs
`mmgk` at `N = 2..32` (+12% to +56% over cuBLAS) with patch 0003's cuBLAS fallback above `N = 32` (zero regression at
`-ub 64/128`), while `GGML_CUDA_KEPLER_PP=gemm` forces zero-cuBLAS prompt GEMM for all `N >= 2`. Patch 0007 was authored
with Codex (`gpt-6-luna`), reviewed across Muse Code and Wafer (`DeepSeek-V4-Flash`), and verified on both Linux and
Windows 11 on the GTX 650 Ti (zero register spills across all 28 kernels, `2436/2436` `MUL_MAT` and `1033/1033`
`MUL_MAT_ID` passing on both OSes, 4-decimal perplexity parity, and 0 GPU faults).

## GTX 650 Ti performance baseline, 2026-11-30

The Linux timing matrix used release v1r4, build 0937543. Its CUDA backend SHA-256 matches the archived prompt-dispatch control. The installed release passed its native gate after timing. The release manifest, benchmark and backend digests identify the tested artifacts. [Build and hardware record](benchmark-data/linux-650ti.json) · [Prompt control](prompt-reference-control.json) · [Results](RESULTS.md)

## Source pin, 2026-12-04

`patches/MANIFEST.json` records the upstream commit, each patch's SHA-256 and the Git tree that `git am --keep-cr` of
patches 0001-0013 produces (0001-0009 until 2026-12-13); `scripts/check_series.py` checks it. Release builds now refuse any other source tree, so
a gated release is the published code. The first such release, v1r6, passed the full Linux release gate on the GTX
680 ([results](RESULTS.md#geforce-gtx-680-on-linux-2026-12-02)). The earlier v1r5 Linux build differed from patches
0001-0009 in three build files of the optional lean CUDA module, which is off on Linux.

## History

The original port's license was unknown, so patches 0001-0002 were first developed as a clean-room rewrite. After
6uO granted the port under MIT, the owner chose to build on 6uO's port, the base this project had been developed
and tested on from the start, and retired the rewrite. The rewrite remains in this repository's Git history.

## Third-party components

- 6uO's port in patch 0001: MIT; see NOTICE.
- llama.cpp / ggml (MIT): the upstream code this series patches; see NOTICE.
- The test tool `tools/mmvk-check.cpp` is this project's own; its approach follows Wafer.ai's published guards
  against reward-hacked AI-written kernels (no code taken).
- No model weights, CUDA, cuDNN or other binaries are distributed here.
