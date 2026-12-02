# Running larger models on a 1 GB card under Windows

Windows WDDM caps one CUDA process at about 815 MiB of a 1 GB GeForce card. With the stock settings, six of the 29
test models do not fit: Llama-3.2-1B Q4_K_M, OLMo-2-1B Q4_K_S, Qwen3-1.7B Q3_K_S-hq4, SmolLM2-1.7B Q3_K_S-hq4,
LFM3-1.7B Q3_K_M-hq4 and NuExtract-2.0-2B Q3_K_M. Patches 0008 and 0009 give them room. This page lists the settings
under which each of them passed the Windows gate on a GTX 650 Ti (2026-12-02, [results](RESULTS.md)). On the 2 GB
GTX 680 all six passed the Windows gate with the default settings, so a 2 GB card does not need these profiles for
the test models.

These profiles are the tested settings, not general guarantees. A larger context, a larger micro-batch or a
different split may again run out of memory. `llama-server` was not gated in the split layout.

## What makes the room

- **The lean CUDA module (patch 0009).** CUDA 10.2 has no lazy module loading, so every kernel in `ggml-cuda.dll`
  occupies VRAM as soon as the process starts. The Windows build sets `GGML_CUDA_KEPLER_LEAN=ON`, which leaves out the
  FlashAttention, mmf and mmq kernels that `sm_30` never runs with flash attention off. The DLL shrinks from about
  55 MB to 15 MB and the process gets about 40 MiB back. It requires `GGML_CUDA_FA=OFF`.
- **Patch 0008 switches, all off by default:**
  - `GGML_CUDA_KEPLER_STRIDED_PRODUCT=1`: a tiled `sm_30` attention product that needs no cuBLAS workspace.
  - `GGML_CUDA_KEPLER_BOUNDED_PROJECTION=1`: the vocabulary projection runs in bounded slices.
  - `KEPLER_ARENA_MIB=<n>` (1 to 192): the model weight buffer is allocated together with `n` MiB extra in a single
    `cudaMalloc`, and later buffers come from that extra space instead of separate allocations.
  - `GGML_CUDA_KEPLER_PP_MAX_N=<n>`: the largest micro-batch the `mmgk` prompt kernels take before falling back.
- **Two processes on one card.** The 815 MiB cap applies per process. With `ggml-rpc-server` on the same machine,
  llama.cpp's layer split puts part of the model in a second process on the same GPU, and each process has its own
  cap. `scripts\build.ps1` builds with RPC for this.

## Commands

Set the switches in each window first. Each process reads its own environment, so the server and the client can use
different arena sizes.

```powershell
$env:Path = 'C:\cuda-10.2\bin;' + $env:Path
$env:GGML_CUDA_KEPLER_STRIDED_PRODUCT = '1'
$env:GGML_CUDA_KEPLER_BOUNDED_PROJECTION = '1'
$env:GGML_CUDA_KEPLER_PP_MAX_N = '128'
$env:KEPLER_ARENA_MIB = '40'        # the server's arena; the client below uses 96
```

Server (second process on the same GPU). Keep it on `127.0.0.1`: the RPC server has no authentication.

```powershell
ggml-rpc-server --host 127.0.0.1 --port 50052 --device CUDA0
```

Client, in another window with the same switches and its own `KEPLER_ARENA_MIB`:

```powershell
llama-completion -m NuExtract-2.0-2B-Q3_K_M.gguf --rpc 127.0.0.1:50052 -dev RPC0,CUDA0 -sm layer -ts 1,1 `
    -ot "^token_embd[.]weight$=CUDA0" -ngl 99 -t 1 -fa off -ctk f16 -ctv f16 -c 512 -ub 64 `
    -n 32 --temp 0 -no-cnv -p "The three primary colors of light are"
```

- `-ts a,b` gives the server (`RPC0`) `a` parts of the layers and this process (`CUDA0`) `b` parts.
- `-ot "^token_embd[.]weight$=CUDA0"` keeps the token embedding on the GPU in the client process.
- `llama-bench` takes `/` instead of `,` in `-dev` and `-ts` (`-dev RPC0/CUDA0 -ts 7/43`) and `-fa 0`.
- A single-process profile needs no server: the same switches, `-dev CUDA0` and no `--rpc`, `-sm` or `-ts`.

## Gated profiles

Arena sizes are in MiB, client / server. Context is given for the runs that take one; `llama-bench` rows use its
fixed prompt and generation lengths. Every profile also sets `GGML_CUDA_KEPLER_STRIDED_PRODUCT=1`,
`GGML_CUDA_KEPLER_BOUNDED_PROJECTION=1`, `-ngl 99 -t 1`, f16 K and V caches, flash attention off and the token
embedding on `CUDA0`. Perplexity runs use `-c 256 -b 256`; the `-ub 1` row checks single-token decoding.

| Model | Run | Devices, split | `-ub` | `-c` | Arena | `PP_MAX_N` |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-1.7B-Q3_K_S-hq4 | perplexity, 16 chunks | RPC0,CUDA0 1:1 | 128 | 256 | 96 / 40 | 128 |
| Qwen3-1.7B-Q3_K_S-hq4 | perplexity, 2 chunks | RPC0,CUDA0 1:1 | 128 | 256 | 96 / 40 | 128 |
| Qwen3-1.7B-Q3_K_S-hq4 | perplexity, 2 chunks | RPC0,CUDA0 1:1 | 1 | 256 | 96 / 40 | 128 |
| Qwen3-1.7B-Q3_K_S-hq4 | greedy completion | RPC0,CUDA0 1:1 | 32 | 512 | 56 / 48 | 32 |
| Qwen3-1.7B-Q3_K_S-hq4 | llama-bench tg128 | CUDA0 only | 64 | | 96 | 64 |
| Qwen3-1.7B-Q3_K_S-hq4 | llama-bench pp256 | CUDA0 only | 32 | | 96 | 32 |
| Llama-3.2-1B-Instruct-Q4_K_M | perplexity, 16 chunks | RPC0,CUDA0 1:1 | 128 | 256 | 96 / 40 | 128 |
| Llama-3.2-1B-Instruct-Q4_K_M | perplexity, 2 chunks | RPC0,CUDA0 1:1 | 128 | 256 | 96 / 40 | 128 |
| Llama-3.2-1B-Instruct-Q4_K_M | perplexity, 2 chunks | RPC0,CUDA0 1:1 | 1 | 256 | 96 / 40 | 128 |
| Llama-3.2-1B-Instruct-Q4_K_M | greedy completion | RPC0,CUDA0 1:1 | 128 | 1024 | 56 / 48 | 128 |
| Llama-3.2-1B-Instruct-Q4_K_M | llama-bench tg128 | CUDA0 only | 128 | | 96 | 128 |
| OLMo-2-0425-1B-Instruct-Q4_K_S | perplexity, 16 chunks | RPC0,CUDA0 1:1 | 64 | 256 | 96 / 40 | 64 |
| OLMo-2-0425-1B-Instruct-Q4_K_S | perplexity, 2 chunks | RPC0,CUDA0 1:1 | 64 | 256 | 96 / 40 | 64 |
| OLMo-2-0425-1B-Instruct-Q4_K_S | perplexity, 2 chunks | RPC0,CUDA0 1:1 | 1 | 256 | 96 / 40 | 64 |
| OLMo-2-0425-1B-Instruct-Q4_K_S | greedy completion | RPC0,CUDA0 1:1 | 64 | 512 | 56 / 48 | 64 |
| OLMo-2-0425-1B-Instruct-Q4_K_S | llama-bench tg128 | RPC0,CUDA0 1:1 | 128 | | 33 / 36 | 128 |
| SmolLM2-1.7B-Instruct-Q3_K_S-hq4 | perplexity, 16 chunks | CUDA0 only | 64 | 256 | 128 | 64 |
| SmolLM2-1.7B-Instruct-Q3_K_S-hq4 | perplexity, 2 chunks | CUDA0 only | 64 | 256 | 128 | 64 |
| SmolLM2-1.7B-Instruct-Q3_K_S-hq4 | perplexity, 2 chunks | CUDA0 only | 1 | 256 | 128 | 64 |
| SmolLM2-1.7B-Instruct-Q3_K_S-hq4 | greedy completion | RPC0,CUDA0 1:1 | 64 | 512 | 64 / 72 | 64 |
| SmolLM2-1.7B-Instruct-Q3_K_S-hq4 | llama-bench tg128 | CUDA0 only | 128 | | 96 | 128 |
| NuExtract-2.0-2B-Q3_K_M | perplexity, 16 chunks | RPC0,CUDA0 1:1 | 128 | 256 | 96 / 40 | 128 |
| NuExtract-2.0-2B-Q3_K_M | perplexity, 2 chunks | RPC0,CUDA0 1:1 | 128 | 256 | 96 / 40 | 128 |
| NuExtract-2.0-2B-Q3_K_M | perplexity, 2 chunks | RPC0,CUDA0 1:1 | 1 | 256 | 96 / 40 | 128 |
| NuExtract-2.0-2B-Q3_K_M | greedy completion | RPC0,CUDA0 1:1 | 64 | 512 | 56 / 48 | 64 |
| NuExtract-2.0-2B-Q3_K_M | llama-bench tg128 | RPC0,CUDA0 7:51 | 128 | | 30 / 22 | 128 |
| LFM3-1.7B-Q3_K_M-hq4 | perplexity, 16 chunks | RPC0,CUDA0 7:43 | 64 | 256 | 40 / 14 | 64 |
| LFM3-1.7B-Q3_K_M-hq4 | perplexity, 2 chunks | RPC0,CUDA0 7:43 | 64 | 256 | 40 / 14 | 64 |
| LFM3-1.7B-Q3_K_M-hq4 | perplexity, 2 chunks | RPC0,CUDA0 7:43 | 1 | 256 | 40 / 14 | 64 |
| LFM3-1.7B-Q3_K_M-hq4 | greedy completion | RPC0,CUDA0 7:43 | 32 | 1024 | 40 / 14 | 64 |
| LFM3-1.7B-Q3_K_M-hq4 | llama-bench tg128 | RPC0,CUDA0 7:43 | 32 | | 20 / 14 | 64 |
| LFM3-1.7B-Q3_K_M-hq4 | llama-bench pp256 | RPC0,CUDA0 7:43 | 32 | | 40 / 14 | 64 |

The other 23 models run in one process with the default settings ([commands](../README.md#using-it)).
