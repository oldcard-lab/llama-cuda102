# llama-cuda102: llama.cpp on NVIDIA Kepler (sm_30) GPUs with CUDA 10.2

Part of [oldcard-lab](https://github.com/oldcard-lab), experiments with running current AI models on old graphics
cards. One repository per toolchain: this one covers cards that need CUDA 10.2.

Before porting a kernel to another card, check its [hardware and toolchain constraints](docs/ARCH-CONSTRAINTS.md).

This patch series runs the [llama.cpp](https://github.com/ggml-org/llama.cpp) CUDA backend on Kepler GPUs
with compute capability 3.0. It includes kernels for language, speech and vision models.

## Tested on

| Graphics card | Operating system | Test result |
| --- | --- | --- |
| **GeForce GTX 650 Ti** (GK106, 1 GB) | Ubuntu 26.04 (470.256.02) and Windows 11 x64 (456.71 WDDM) | **Ubuntu: full release gate passed. Windows: full gate passed, all 29 models.** Windows caps one CUDA process at ~815 MiB of the 1 GB; the six largest test models pass there only with their [tested memory profiles](docs/WINDOWS-PROFILES.md), most of them split across two processes on the same card. Where both run with the same settings, Windows generates text at about 97% of the Ubuntu speed. [Results](docs/RESULTS.md) |
| **GeForce GTX 680** (GK104, 2 GB) | Ubuntu 26.04 (470.256.02) and Windows 11 x64 (456.71 WDDM) | **Ubuntu: full release gate passed** (v1r6, built from this repository's patches). With the same models and settings, it generates text at about 2.05x the GTX 650 Ti's speed and processes prompts at about 2.1x. **Windows: full gate passed, all 29 models with the default settings**, no memory profiles needed; Windows generates text at about 97% of the Ubuntu speed. [Linux results](docs/RESULTS.md#geforce-gtx-680-on-linux-2026-12-02), [Windows results](docs/RESULTS.md#geforce-gtx-680-on-windows-11-2026-12-02) |

See [Other cards](#other-cards) for additional GPUs grouped by compute capability.

## What this build adds

Current CUDA releases dropped Kepler long ago. This series builds llama.cpp's CUDA backend with the last toolkit
that supports sm_30 (CUDA 10.2), using clang as the CUDA compiler, on top of the old-GPU CUDA port by 6uO (see
"Credits" below), and adds:

- **Kepler matrix-vector kernels** for token generation (Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q5_0, IQ3_XXS, F16) and the
  attention matvecs, 1.4-3.3x the stock CUDA kernels on this hardware.
- **A faster prompt path** on Kepler: custom `sm_30` dequant-on-the-fly prompt GEMM kernels (`mmgk`, patch 0007) for
  Q4_K, Q3_K, Q5_K, Q6_K, Q8_0, Q4_0, and Q5_0 at `N = 2..32` (+12% to +56% over cuBLAS at `-ub 16`/`-ub 32`, avoiding
  the 31 MiB cuBLAS context and keeping CUDA 10.2 graphs active), paired with row-chunked dequantization and padded
  cuBLAS 10.2 fallback for larger micro-batches (plus opt-in `GGML_CUDA_KEPLER_PP=gemm` for zero-cuBLAS prompt GEMM at
  any `N >= 2`). Patch 0010 (2026-12-13) speeds up short passes: a 64x16 tile for 9-16-token batches, an
  unrolled dequantize fill for Q8_0/Q4_0/Q5_0 and a flat K/V pad kernel. On the GTX 650 Ti a 16-token pass of
  Qwen3-1.7B Q3_K_S runs at 26.5 tokens/s instead of 19.8, and the bge-reranker-v2-m3 Q8_0 reranker at 153 instead of
  98 (`GGML_CUDA_KEPLER_PP_N16=wide`, `GGML_CUDA_KEPLER_PP_FILL=1` and `GGML_CUDA_PAD_FLAT=0` restore the previous
  behavior; opt-in `GGML_CUDA_KEPLER_PP_MIN_N=9` sends 2-8-token batches to the int8-activation matrix-vector path).
  Patch 0011 runs the Kepler matrix-vector kernels once per column for batches of 2-8 columns (parallel-slot decoding, 2-8-token prompt passes), which had fallen through to the slow 8-column prompt kernel: on the GTX 650 Ti, two parallel sequences of Qwen3-0.6B Q4_K_M decode at 51.9 tokens/s in total instead of 11.0 (`GGML_CUDA_KEPLER_MMV_NCOLS=0` restores the previous routing).
  Patch 0012 runs CONV_2D as the backend's own im2col followed by one cuBLAS SGEMM per image on GPUs below Maxwell instead of the direct kernel with one thread per output element: on the GTX 650 Ti, InsightFace SCRFD (det_10g, 640x640) runs in 233 ms per image instead of 1768, and ArcFace (w600k_r50) in 62 ms per face instead of 869, faster than a 3-thread CPU run (462 and 159 ms), with unchanged embeddings; shapes whose scratch would exceed 256 MiB keep the direct kernel (`GGML_CUDA_KEPLER_CONV2D=direct` keeps it always).
  Patch 0013 runs softmax rows of up to about 3000 columns with 128-thread blocks below Maxwell instead of one block of up to 1024 threads per row (a vision encoder's image tile encodes 6% faster with identical output; `GGML_CUDA_KEPLER_SMAX_BS=0` restores the previous launch), and lets the Kepler prompt GEMM take up to 48 columns for Q8_0, Q4_0 and Q5_0 weights when `GGML_CUDA_KEPLER_PP_MAX_N` is unset (Qwen3-0.6B Q8_0: 40-token prompt passes 7% faster, 48-token 3.5%; other types keep the limit of 32).
- **A Kepler im2col** for convolution models (YOLO-class detectors), 18% faster per frame.
- A **FunctionGemma** tool-call parser for `llama-server --jinja`.

On the **GeForce GTX 650 Ti (1 GB)** with an i7-4770 under Linux, LFM2.5-350M Q4_K_M generated **97.86 tokens/s** and processed a 256-token prompt at **625.52 tokens/s**. Qwen3-1.7B Q3_K_S-hq4 generated **24.29 tokens/s**. Each figure is the median of three warmed repetitions with PCIe link power saving and live GPU sampling off. [All 29 models, individual measurements and test settings](docs/RESULTS.md)

## Requirements

- An NVIDIA GPU with compute capability 3.0 (see [Tested on](#tested-on)).
- Linux x86-64 with the NVIDIA **470** driver (the last branch that supports Kepler); see "Driver setup" below.
  Tested on Ubuntu 26.04 (kernel 7.0) with 470.256.02 built as a DKMS module.
- The **CUDA 10.2 toolkit** (toolkit only; do not install its bundled 440 driver): `scripts/install-cuda-10.2.sh`
  installs it into a private prefix without root.
- **clang 22** (clang-22, clang++-22, ld.lld-22), cmake, ninja, git. CUDA 10.2's nvcc only accepts old host
  compilers, so clang compiles the CUDA code. On Ubuntu 26.04: `sudo apt install clang-22 lld-22 libomp-22-dev cmake
  ninja-build git wget`. On older distributions, get clang 22 from the LLVM project's packages (https://apt.llvm.org).
  `libomp-22-dev` gives the CPU backend OpenMP threads; without it `scripts/build.sh` still builds and warns. The Linux
  results in [RESULTS.md](docs/RESULTS.md) were measured on builds without OpenMP (the GPU paths do not use it).

## Driver setup

Kepler's last driver is **470.256.02**. Getting it running is usually the hardest step, and how hard depends on your
kernel:

- **Older kernels:** if your distribution still packages the 470 driver for its kernel (for example
  `nvidia-driver-470` on Ubuntu 22.04), install that package and reboot.
- **Kernel 7.0 (Ubuntu 26.04, current Arch):** NVIDIA's 470.256.02 installer does not build on this kernel by
  itself. We use the community patches from
  [haxllo/nvidia-470xx-linux-7.0](https://github.com/haxllo/nvidia-470xx-linux-7.0) (GPL-2.0, not part of this
  repository); follow its README. Our setup: NVIDIA's `.run` installer for the user-space parts, the patched kernel
  modules registered with DKMS so that kernel updates rebuild them.
- **Secure Boot:** the kernel modules must be signed. With Ubuntu's DKMS, enroll its signing key once
  (`sudo mokutil --import /var/lib/shim-signed/mok/MOK.der`, reboot, confirm in the blue MOK screen), or turn Secure
  Boot off.

Check before building: `cat /proc/driver/nvidia/version` should report 470.256.02, and `nvidia-smi` should list the
card. The 470 driver supports CUDA up to 11.4, so the CUDA 10.2 toolkit runs on it without its own driver.

## Build

```bash
scripts/install-cuda-10.2.sh ~/cuda-10.2        # once: downloads 2.6 GB from NVIDIA, verifies the md5
scripts/build.sh work ~/cuda-10.2                # clones llama.cpp v1.0.0, applies patches/, builds
scripts/test.sh  work ~/cuda-10.2                # correctness checks on the GPU (MODEL=x.gguf adds a model run)
```

The [Oldcard Lab test model index](https://huggingface.co/oldcard-lab/Qwen3-1.7B-Kepler-GGUF/blob/f23c1327f53291e3ef4a371d1df6c5c71b445c51/MODEL-INDEX.md)
lists revision-pinned downloads and SHA-256 checksums for the test files, plus a smoke-test command using `MODEL`.

The binaries are in `work/llama.cpp/build/bin` (`llama-cli`, `llama-server`, `llama-completion`, `llama-bench`).
The series applies to llama.cpp **v1.0.0** (commit `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`) with `git am --keep-cr`
(one file in patch 0003 has CRLF line endings; `scripts/build.sh` does this for you).

### Reviewing a Linux prompt-kernel change

On a GTX 650 Ti, use the LFM2.5-350M Q4_K_M fixture and a fresh results directory. Run once per build, with exclusive use of the GPU.

```sh
MODEL=/path/to/LFM2.5-350M-Q4_K_M.gguf RESULTS_DIR=results/prompt-candidate \
    bash scripts/test.sh --prompt-dispatch work ~/cuda-10.2
```

Attach `results/prompt-candidate/run/summary.json` to the PR, including runs that exit 1. It records candidate hashes, compiled tile resources, observed dispatch, individual timings, free VRAM after decode, and the last-token logit checks. Compare it with a run from the baseline build under matching settings. The retained probe, raw traces and logits allow a reviewer to investigate a failed comparison. [Measured example and CPU-reference control](docs/PROMPT-DISPATCH.md)

For benchmark metadata and optional diagnostic sampling of GPU clocks, activity, temperature and free VRAM, see [benchmark telemetry](docs/BENCH-TELEMETRY.md).

For a single-token matrix-vector change, run the Q4_K and Q8_0 decode check under the same exclusive GPU allocation. It measures each stock and Kepler path against a device-copy baseline and checks every output row. [Decode benchmark and measurements](docs/DECODE-MATVEC.md)

### Speech: whisper.cpp

[whisper.cpp](https://github.com/ggml-org/whisper.cpp) (speech to text) runs on the same Kepler backend without
patches of its own. `scripts/build-whisper.sh` builds v1.9.5 (commit `d1be6fde11ac6e0407606b4e42fe72d34add8037`)
against the ggml from `scripts/build.sh`, instead of the copy bundled with whisper.cpp:

```bash
scripts/build-whisper.sh work ~/cuda-10.2       # after build.sh; installs ggml to work/ggml, builds whisper-cli
wget -P work https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en-q8_0.bin
echo "67a179f608ea6114bd3fdb9060e762b588a3fb3bd00c4387971be4d177958067  work/ggml-small.en-q8_0.bin" | sha256sum -c
WHISPER_MODEL=work/ggml-small.en-q8_0.bin scripts/test.sh work ~/cuda-10.2   # adds a GPU transcription check
work/whisper.cpp/build/bin/whisper-cli -m work/ggml-small.en-q8_0.bin -f audio.wav -nfa
```

Pass `-nfa` (no flash attention, as for llama.cpp). small.en q8_0 transcribes the 11-second sample clip in 2.6-3.0 s
on the GTX 650 Ti and about 1.5 s on the GTX 680, against 5.4 s for the CPU build on the same machine
([measurements](docs/RESULTS.md#speech-whispercpp-195-built-against-this-ggml--nfa--bs-1--bo-1-11-s-clip)).
On Windows, `scripts\build-whisper.ps1` does the same after `build.ps1` and copies the Kepler ggml DLLs beside
`whisper-cli.exe`; like the other executables, it needs `C:\cuda-10.2\bin` on PATH:

```powershell
scripts\build-whisper.ps1 work C:\cuda-10.2
Invoke-WebRequest https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en-q8_0.bin -OutFile work\ggml-small.en-q8_0.bin -UseBasicParsing
(Get-FileHash work\ggml-small.en-q8_0.bin).Hash -eq '67A179F608EA6114BD3FDB9060E762B588A3FB3BD00C4387971BE4D177958067'
$env:WHISPER_MODEL = 'work\ggml-small.en-q8_0.bin'; scripts\test.ps1 work C:\cuda-10.2
```

### Images: stable-diffusion.cpp

[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (text to image) also runs on the Kepler
backend without patches of its own. `scripts/build-sd.sh` builds commit `6f3aac65c75655a78a07201433b9410a669f3040`
(the project has no version tags) in its upstream-ggml mode. stable-diffusion.cpp needs ggml built with
`GGML_MAX_NAME=160`, which changes ggml's binary interface, so the script builds a second copy of the same patched
ggml into `work/ggml160` (with sd-cli, about 16 minutes on 3 cores of an i7-4770 without a compiler cache); the libraries llama.cpp and whisper.cpp use are not
changed. Its own CUDA kernels (CUTLASS, int8) are not built in this mode; everything runs on this repository's
backend.

```bash
scripts/build-sd.sh work ~/cuda-10.2            # after build.sh; builds work/ggml160 and sd-cli
wget -P work https://huggingface.co/stabilityai/sd-turbo/resolve/main/sd_turbo.safetensors
echo "3f067a1b943cf162f2b8f8588f6cf5824bd5b4c7d1d88d87164b9ca123616549  work/sd_turbo.safetensors" | sha256sum -c
SD_MODEL=work/sd_turbo.safetensors scripts/test.sh work ~/cuda-10.2   # adds a GPU-vs-CPU image check (~1 min)
work/stable-diffusion.cpp/build/bin/sd-cli -m work/sd_turbo.safetensors -p "a red vintage car" \
  --steps 1 --cfg-scale 1.0 --type q8_0 --flash-attn off -o car.png
```

On Windows, `scripts\build-sd.ps1` does the same after `build.ps1` and copies the `GGML_MAX_NAME=160` ggml DLLs
beside `sd-cli.exe`; run it with `C:\cuda-10.2\bin` on PATH:

```powershell
scripts\build-sd.ps1 work C:\cuda-10.2
Invoke-WebRequest https://huggingface.co/stabilityai/sd-turbo/resolve/main/sd_turbo.safetensors -OutFile work\sd_turbo.safetensors -UseBasicParsing
(Get-FileHash work\sd_turbo.safetensors).Hash -eq '3F067A1B943CF162F2B8F8588F6CF5824BD5B4C7D1D88D87164B9CA123616549'
$env:SD_MODEL = 'work\sd_turbo.safetensors'; scripts\test.ps1 work C:\cuda-10.2
```

Pass `--flash-attn off`. On the GTX 680 (2 GB), SD-Turbo draws a 512x512 image in one step in 15.8 s with its full
image decoder and 7.6 s with the small [TAESD](https://huggingface.co/madebyollin/taesd) decoder (`--taesd
taesd.safetensors`), against 38 s for the CPU (3 threads) on the same machine; the diffusion step itself is 4.4x the
CPU. It uses about 1.5 GB of GPU memory: the full decoder does not fit untiled, and stable-diffusion.cpp falls back
to tiles by itself (`--vae-tiling` asks for them up front). On the 1 GB GTX 650 Ti the model does not fit, and
stable-diffusion.cpp moves weights onto the card part by part as it runs: the same image takes 34 s and still
matches the CPU image. With TAESD it takes 15.4 s, which on that machine is no faster than its CPU. Windows on the GTX 680 takes 17.5 s. One stable-diffusion.cpp source file needs more than
4 GB of RAM to compile, so build with `JOBS=1` on an 8 GB machine
([measurements](docs/RESULTS.md#images-stable-diffusioncpp-6f3aac65-built-against-this-ggml-with-ggml_max_name160)).
SD-Turbo is under the Stability AI Community License and TAESD under MIT; read the model's terms before using it.

### Windows

Requirements: Windows 10/11 x64; an NVIDIA driver that supports CUDA 10.2 (version 441.22 or newer; the last Kepler
driver branch is 47x); Visual Studio 2022 Build Tools with the C++ workload (x64; `build.ps1` takes `libomp.lib` from
it so the CPU backend builds with OpenMP, and stops if it is missing); LLVM 22; CMake; Ninja; and Git. Running the
binaries needs the OpenMP runtime `libomp140.x86_64.dll` from the Microsoft Visual C++ 2015-2022 x64 redistributable.
Run only the toolkit install in an elevated PowerShell window:

```powershell
scripts\install-cuda-10.2.ps1
```

`scripts\install-cuda-10.2.ps1 [DOWNLOAD_DIR] [LINK]` caches the 2.6 GB installer in `.\cuda-installer` by default,
installs the CUDA 10.2 toolkit subpackages under `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.2` (leaving
your existing NVIDIA driver alone), and creates a space-free directory junction at `C:\cuda-10.2` (CMake splits
`--cuda-path` at spaces, so `build.ps1` and `test.ps1` use the junction path).

In a normal PowerShell window, build and test:

```powershell
scripts\build.ps1 work C:\cuda-10.2
scripts\test.ps1 work C:\cuda-10.2
```

Executables in `work\llama.cpp\build\bin` need `C:\cuda-10.2\bin` on PATH to run; `test.ps1` sets it itself.
For other runs, use `$env:Path = 'C:\cuda-10.2\bin;' + $env:Path`.

On Windows, `scripts\build.ps1` enables `-DGGML_CUDA_GRAPHS=ON` by default (override with `$env:GGML_CUDA_GRAPHS = 'OFF'`).
Patch `0006` enables CUDA 10.2 graphs for Kepler non-cuBLAS decode graphs and requests 1 ms Windows timer resolution
(with Windows 11 power-throttling opt-out), which recovers roughly 3x token-generation throughput lost to WDDM launch
batching and the default 15.6 ms Windows timer tick. Runtime controls: `GGML_CUDA_DISABLE_GRAPHS=1` (graphs off),
`GGML_CUDA_WIN_NO_TIMER=1` (leave system timer resolution untouched), and `GGML_CUDA_SCHED=auto|spin|yield|blocking`.
WDDM 2.x limits a single CUDA process on a consumer GeForce card to about 80% of VRAM: direct `cudaMalloc` probing
measured a ceiling of 815.9 MiB (~815 MiB) on this 1 GB card, even after signing out with 961 MiB free in
`nvidia-smi`. A logged-in desktop uses 112-125 MiB at idle, but moving it to an integrated or secondary GPU does not
raise the per-process cap. Models up to 1.5B at 3 bits fit in one process with the default settings. To make room,
`build.ps1` turns on the lean CUDA module (patch 0009, about 40 MiB back) and builds `ggml-rpc-server`. With the
switches from patch 0008 and a split across two processes on the same card, Llama-3.2-1B, OLMo-2-1B and the 1.7B and
2B test models passed the Windows gate at reduced contexts (256 to 1024 tokens):
[tested profiles and commands](docs/WINDOWS-PROFILES.md). On the 2 GB GTX 680, all 29 test models passed the Windows
gate in one process with the default settings.

## Using it

Run models fully on the GPU (`-ngl 99`) and keep flash attention off (`-fa off`: this build has no flash-attention
kernels for sm_30; "auto" costs about 8%). On a 1 GB card, allow for a modest context within the platform's GPU
budget: about 981 MiB free headless on Linux, or an 815 MiB per-process CUDA allocation cap under Windows WDDM.

```bash
llama-server -m LFM2.5-350M-Q4_K_M.gguf -ngl 99 -fa off -t 1
llama-cli    -m Qwen3-1.7B-Q3_K_S.gguf  -ngl 99 -fa off -c 1024 -ub 32
```

- Models of about 700 MB and up need a smaller micro-batch: `-ub 128`, or `-ub 32` for 1.7B models at 3 bits.
- On Linux, 1.7B models fit at 3 bits per weight (Q3_K_S / Q3_K_M with an importance matrix keep quality close to
  4-bit); under Windows WDDM on a 1 GB card they need one of the [tested profiles](docs/WINDOWS-PROFILES.md).
- `-ctk q8_0` (8-bit K cache) frees enough memory for `-ub 64` at `-c 1024` on 1.7B models: prompt processing
  57 t/s instead of 31, for about +1.2% perplexity and -3% generation speed. With patch 0007,
  `GGML_CUDA_KEPLER_PP=gemm` also lets Qwen3-1.7B Q3_K_S run at `-c 1024 -ub 64` with full `f16` KV cache on 1 GB Linux
  by eliminating the ~31 MiB cuBLAS context and FP32 dequant scratch (~42.3 t/s prompt eval, 23.1 t/s generation).
- Every Kepler path has a switch: `GGML_CUDA_KEPLER_MMV=0` (matvec kernels off), `GGML_CUDA_KEPLER_PP=auto|gemm|pad|chunk|cublas|off`
  (default `auto` uses `mmgk` up to `GGML_CUDA_KEPLER_PP_MAX_N`, default `32`, and cuBLAS fallback above; `gemm` forces
  `mmgk` for all `N >= 2`; `pad`/`chunk` select the legacy cuBLAS path; `cublas`/`off` select stock cuBLAS),
  `GGML_CUDA_KEPLER_IM2COL=off` restores the stock im2col path; `GGML_CUDA_KEPLER_TRACE=1` prints which kernel ran.

## Other cards

| Card | Compute capability | Status |
|---|---|---|
| Other Kepler sm_30 cards (including GTX 660, 670, 760 and 770) | 3.0 | Targeted by this build. Inference unverified. |
| GTX 780 / Titan, GT 710 / 730 (GK208), Tesla K20 / K40 | 3.5 | Not built for yet (CUDA 10.2 supports it; untested) |
| Tesla K80 | 3.7 | Not targeted |
| Maxwell (GTX 750 Ti, 900 series) | 5.0 / 5.2 | Not built for yet (CUDA 10.2 supports it; untested) |

Reports from other cards are welcome as issues. For sm_35 / sm_37 today, see
[babal35/llamacpp-kepler](https://github.com/babal35/llamacpp-kepler) (CUDA 11.x build fixes) and
[theIvanR/llama-on-legacy-gpu](https://github.com/theIvanR/llama-on-legacy-gpu) (compute capability 3.5-6.2).

## Limits

- BF16 operations run on the CPU (CUDA 10.2 has no BF16 support).
- No flash attention. CUDA graphs are enabled by default on Windows for Kepler non-cuBLAS decode graphs (and opt-in on
  Linux via `GGML_CUDA_KEPLER_GRAPHS=1`); batched graphs that invoke cuBLAS 10.2 skip graph capture because cuBLAS
  versions before 11.2 lack `cublasSetWorkspace`.
- The Kepler kernels and the prompt path only run below compute capability 5.0. The compatibility port (patches
  0001-0002) targets old CUDA toolkits and old GPUs; its inference results come from the GTX 650 Ti and GTX 680, so this build
  is not meant for newer cards.

## Credits

- **6uO**: the old-GPU CUDA port this series is built on (patch 0001), from llama.cpp discussion
  [#29961](https://github.com/ggml-org/llama.cpp/discussions/29961), released under the MIT license.
  Forward-ported to v0.8.0 and then to v1.0.0 here.
- **This project (oldcard-lab)**: the fixes to the port (0002), the Kepler kernels and prompt path (0003), the
  im2col path (0004), the FunctionGemma parser (0005), the Windows Kepler CUDA graphs and timer patch (0006), the
  dequant-on-the-fly `sm_30` prompt GEMM kernels (0007), the Windows fit switches for 1 GB cards (0008), the lean CUDA
  module (0009), the scripts and the strict kernel checker.
- **The ggml authors**: llama.cpp and ggml themselves (MIT).

Details per patch: [docs/PROVENANCE.md](docs/PROVENANCE.md). The
[kepler-llama-community-patch](https://github.com/benaiahehud/kepler-llama-community-patch) repository is this
project's earlier development line: the same patches applied to a full llama.cpp tree. It is also where 6uO's
further ports may land.

## How it was made: mostly by AI

AI coding agents did most of the engineering here, arguably all of the heavy lifting: the kernels, the forward port of
6uO's compatibility layer, the test tools and these documents. A human owner set the goals, provided the hardware
and approved each direction. Details, and the safeguards that do not depend on trusting the agents, are in
[docs/AI-USAGE.md](docs/AI-USAGE.md). The strict kernel checks follow Wafer's
[field guide to reward hacking in AI kernel generation](https://www.wafer.ai/blog/reward-hacks-field-guide).

## Security

Pinned to llama.cpp v1.0.0 and end-of-life CUDA 10.2 / driver 470: read [SECURITY.md](SECURITY.md) first.

## License

MIT, like llama.cpp. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
