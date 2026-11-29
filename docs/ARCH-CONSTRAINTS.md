# GPU Hardware & Toolchain Constraints (Before Writing or Tuning Kernels)

When targeting a specific GPU, pull and verify its hardware and toolchain constraints **before** writing, porting, or tuning kernels. Read the cached target card below first; if a target architecture is not yet listed, fetch its official Architecture Tuning Guide and live device output, record the numbers here, and treat them as hard constraints.

See the [development and test references](../REFERENCES.md) for profiling methods and candidate experiments.

**Never assume modern (Ampere / Hopper / RDNA3+) behavior on older cards.**

---

## Pre-Kernel Checklist

For each new entry, record the card and toolchain, units, source revision or measurement date, and a small test that could disprove it. Accept vendor documentation, inspected source at a pinned revision, or a measurement on the stated configuration. Reopen the citation before using the claim in code. Resolve conflicting measurements before adding the entry and remove machine identifiers and local paths from published evidence.

### NVIDIA
- Identify compute capability (`sm_XX`), CUDA toolkit version, driver branch, and host OS (Linux vs Windows WDDM).
- Pull from the official Architecture Tuning Guide / CUDA Programming Guide for that generation (Fermi / Kepler / Maxwell / Pascal / etc.):
  - Registers per SM and **max registers per thread** before spilling to local memory (`STACK > 0`) or dropping occupancy.
  - Shared memory per SM and per thread block, warp size, max resident threads/warps per SM.
  - Instruction throughput differences and slow-pipe ops (`SHL`/`SHR`/`PRMT`/`SHFL`/`IMUL`/`I2F`/`F2I`/`POPC`/`ISCADD`).
  - Missing or emulated instructions (e.g. no `__shfl` on `sm_2x`, no fast FP16 or `__dp4a` below `sm_61`, no Tensor Cores below `sm_70`, no cooperative grid sync on `sm_2x`/`sm_3x`).
- Capture live `nvidia-smi` + `deviceQuery` / `cudaMemGetInfo` output on the real box for actual SM count, memory bandwidth, driver version, and usable `cudaMalloc` headroom (e.g. Windows WDDM ~80% per-process VRAM cap).
- **Close the loop after compiling:** run `cuobjdump --dump-resource-usage` and `cuobjdump -sass` on the compiled library to verify `STACK: 0` (no local-memory spills), register count within occupancy budget, and no unintended slow-pipe bloat or compiler miscompiles before benchmarking.

### Radeon (AMD)
- Identify architecture (GCN / RDNA / CDNA), `gfxXXXX` target, ROCm/HIP version, and host OS.
- Pull from the AMD GPU ISA Reference and ROCm tuning notes for that generation:
  - VGPR / SGPR register file size and occupancy steps.
  - LDS (Local Data Share) limits per CU and per workgroup.
  - Wavefront size (64 on GCN/CDNA vs 32/64 on RDNA).
  - Instruction issue rates and missing/slow ops (e.g. missing `DP4A` / dot-product instructions, packed FP16 `HFMA2` rates).
- Capture live `rocminfo` / `clinfo` / `amd-smi` output for actual CU count, memory bandwidth, usable VRAM, and ROCm/driver version.
- **Close the loop after compiling:** inspect the emitted ISA (`llvm-objdump` / `roc-obj-ls`) for scratch/spill usage (`ScratchSize == 0`), VGPR/SGPR occupancy limits, and unexpected emulated ops before benchmarking.

---

## Cached Legacy NVIDIA Architecture Matrix

Verified against NVIDIA CUDA Programming Guide & Architecture Tuning Guides (plus empirical measurements on this project's test hardware):

| Target | Arch (Example Cards) | Max Regs / SM | Max Regs / Thread | Max Shared Mem / SM (Per Block) | Max Threads / SM | Warp Size | Max CUDA / Driver | Key Missing / Slow Instructions |
|---|---|---:|---:|---|---:|---:|---|---|
| **`sm_21`** | Fermi (`GTX 560 Ti`) | 32,768 | **63** | 48 KB (48 KB) | 1,536 | 32 | CUDA 8.0 / R390–391 | **No `__shfl` warp shuffles**; no fast FP16; no `__dp4a`; small `maxGridDimX` (`65535`); no CUDA Graphs / VMM / cooperative launch |
| **`sm_30`** | Kepler 1.0 (`GTX 650 Ti`, `GTX 680`, `GTX 760/770`) | 65,536 | **63** | 48 KB (48 KB) | 2,048 | 32 | CUDA 10.2 / R470–475 | **63-reg/thread hard ceiling** (64+ spills to local mem); no fast FP16; no `__dp4a`; no `__ldg` read-only cache (`sm_35`+); low throughput on `SHL`/`SHR`/`PRMT`/`SHFL`/`IMUL`/`I2F`/`F2I`; no Tensor Cores; no cooperative grid launch |
| **`sm_35`** | Kepler 2.0 (`GT 710/730 GK208`, `GTX 780/780 Ti`, `Titan`, `Quadro K5200/K6000`) | 65,536 | **255** | 48 KB (48 KB) | 2,048 | 32 | CUDA 11.8 / R470–475 | Adds `__ldg` and 255 regs/thread (still capped by 64K/SM occupancy); still no fast FP16, no `__dp4a`, no Tensor Cores, slow integer/shift pipes |
| **`sm_50`** | Maxwell 1.0 (`GTX 750 Ti`, `Quadro K620/K2200`) | 65,536 | **255** | 64 KB (48 KB) | 2,048 | 32 | CUDA 12.x / R580 | No native FP16 compute; **no `__dp4a`**; improved integer/shift vs Kepler, but still bandwidth-bound on dequantized matvec/GEMM |
| **`sm_61`** | Pascal (`Quadro P400`, `GTX 1050 Ti / 1060 / 1080 Ti`) | 65,536 | **255** | 96 KB (48 KB) | 2,048 | 32 | CUDA 12.x / R580 | Adds `__dp4a` (INT8 dot product); FP16 compute is 1:64 rate (treat as FP32 for matmul); no Tensor Cores |

---

## Verified Empirical Constraints: Kepler `sm_30` + Clang + CUDA 10.2

Measured on GeForce GTX 650 Ti (GK106, 4 SMX, `86.4 GB/s`, 1 GB VRAM) across Linux (Driver `470.256.02`) and Windows 11 (Driver `456.71` WDDM):

1. **63-register spill cliff:** Every `mmvk` and `mmgk` kernel must stay at **`REG <= 63`** and **`STACK: 0`** in `cuobjdump --dump-resource-usage`. Even 4 bytes of local-memory spill destroys bandwidth-bound throughput.
2. **Slow-pipe pressure:** On `sm_30`, integer shifts (`SHL`/`SHR`), byte permutes (`PRMT`), shuffles (`SHFL`), and 32-bit `IMUL` run at reduced throughput relative to `FFMA`. Prefer `FMA` unpacking and pre-packed scale/mask loads over extra bit-twiddling; verify slow-pipe counts in `cuobjdump -sass`.
3. **Prompt GEMM tiling (`mmgk`, Patch `0007`):**
   - `N = 2..16`: wide matvec (`mmgk_wide<T, 8/16>`) avoids shared-memory staging overhead.
   - `N = 17..32`: 256-thread `mmgk_tiled64x32` (8 warps, `4x2` tile) beats 128-thread `4x4` by ~1.6x at `N = 32` due to higher occupancy and register-budget fit (`REG <= 63`).
   - `N >= 33`: 256-thread `LDS.128` `4x4` `mmgk_tiled64x64` wins over `4x2` (8/8 `LDS.128` loads verified in SASS) and provides zero-cuBLAS prompt execution (`GGML_CUDA_KEPLER_PP=gemm`), reclaiming ~31 MiB cuBLAS context + FP32 dequant scratch on tight VRAM.
4. **Clang + CUDA 10.2 toolchain quirks:**
   - Guard against `ISUB Rx, Ry, Ry` SASS miscompiles in `cuobjdump -sass` lint.
   - `block_q4_K` / `block_q5_K` under CUDA 10.2 headers + Clang do not expose anonymous `.d`/`.dmin` fields; load `dm` via `half2` + `memcpy` + `__half22float2`.
   - `nvprof` on Linux 470 + modern kernels requires `--unified-memory-profiling off` (and avoid `cuda-memcheck` on that driver/kernel combo).
5. **cuBLAS `< 11.2` + CUDA 10.2 Graphs (Patch `0006`):**
   - cuBLAS 10.2 lacks `cublasSetWorkspace`; capturing a cuBLAS node inside a CUDA 10.2 graph corrupts batched outputs. Skip graph capture whenever a graph invokes cuBLAS (custom `mmvk`/`mmgk` graphs capture cleanly).
6. **Windows WDDM constraints (Patch `0006`):**
   - WDDM 2.x hard-caps per-process `cudaMalloc` / `cudaMemGetInfo` at **~80% of physical VRAM** (`~815 MiB` on a 1 GB card) regardless of `nvidia-smi` free memory.
   - WDDM per-launch batching + Win11 default 15.625 ms timer tick causes ~3x slower token decode unless CUDA Graphs are enabled (`GGML_CUDA_GRAPHS=ON`) alongside `SetProcessInformation(ProcessPowerThrottling)` + `timeBeginPeriod(1)`.

---

## AMD Radeon Template (Populate Before Targeting GCN / RDNA)

When adding an AMD target, copy and fill one entry from the official ISA Reference + live `rocminfo` before writing kernels:

```text
Target:         gfxXXXX (e.g. gfx803 Polaris / gfx900 Vega / gfx1030 RDNA2)
ROCm / Driver:  <version> on <Linux / Windows>
CUs / Mem BW:   <count> CUs, <GB/s> measured, <VRAM> usable
Wavefront:      64 (GCN/CDNA) or 32 (RDNA)
VGPR / SGPR:    <per SIMD/CU>, max per thread for target occupancy
LDS:            <KB per CU>, <KB max per workgroup>
ISA quirks:     <DP4A / dot4 availability, packed FP16 rate, slow ops>
ISA lint cmd:   llvm-objdump / roc-obj-ls (confirm ScratchSize == 0)
```
