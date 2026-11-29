# GTX 650 Ti prompt dispatch experiment

For LFM2.5-350M Q4_K_M, automatic dispatch selected the faster observed implementation at all three prompt sizes. At 32 tokens the fused tile took about 163 ms. At 33 and 64 tokens padded cuBLAS took about 215 and 221 ms. These measurements support the existing cutoff for this fixture. The full-model CPU comparison exceeded its threshold at 32 and 64 tokens, so the experiment's overall correctness result is **failed**.

## Measured results

Each entry gives the median warmed prompt latency in milliseconds, followed by the minimum and maximum of nine samples. Every timed invocation used one unmeasured-for-ranking first decode followed by three warmed decodes with cleared model memory. Three fresh processes per mode ran in rotating order. Each decode synchronized before and after timing. Model loading and clearing state are outside these intervals. The machine-readable record includes first-decode latencies, individual warmed samples, byte counts, kernel shapes, and numerical comparisons. [Run data](prompt-dispatch-650ti.json)

| Prompt tokens | Auto | GEMM | Pad |
| ---: | ---: | ---: | ---: |
| 32 | 163.25 (162.81–163.56) | 162.83 (161.50–163.52) | 214.59 (214.24–215.15) |
| 33 | 215.47 (215.30–215.86) | 249.25 (249.17–249.34) | 215.52 (215.44–215.63) |
| 64 | 220.69 (220.49–220.99) | 277.49 (277.41–277.60) | 220.63 (220.46–220.87) |

The untimed trace captured the actual launches. At 32, auto and gemm emitted `mmgk_tiled32` for seven weight type/shape combinations, including Q4_K at M=1024, K=1024, N=32. Forced gemm emitted `mmgk_tiled64` for seven combinations at both 33 and 64. At those two sizes auto followed pad. CUDA 10.2's own cuBLAS logger recorded physical SGEMM N=96 for pad at all three logical sizes and auto at 33 and 64. Four distinct (M,K) pairs were (512,1024), (512,4608), (398,4608) and (114,4608). Raw runs with tracing enabled were separate from all timing runs.

With the model and context still allocated after decode, CUDA reported 655.81 MiB free on the fused path and 644.19 MiB on padded cuBLAS, a difference of 11.62 MiB. These are device-free-memory snapshots. Transient peak usage and the largest successful single allocation were not measured.

The opt-in build check repeated all nine cells with nine warm samples each. Auto took 162.77, 215.57 and 220.78 ms at 32, 33 and 64 tokens. All 14 compiled sm_30 prompt tiles used 63 registers and zero stack bytes. The evidence records the actual loaded backend digest, candidate cache digest and individual measurements. [Build-check summary](prompt-build-check/summary.json)

## Numerical results

The test compared all 65,536 **last-token logits** for each fixed token sequence. Across all modes, all three sizes and every timed process, the GPU and CPU selected token ID 32635. The largest observed GPU-to-pad normalized mean squared error (NMSE) was 2.36e-10 or less. The GPU-to-pad limit was 1e-5. For the CPU reference, the prespecified limit was 1e-3. NMSE is the sum of squared differences divided by the reference's sum of squares.

| Tokens | Auto vs CPU | GEMM vs CPU | Pad vs CPU | CPU check |
| ---: | ---: | ---: | ---: | --- |
| 32 | 0.00116143 | 0.00116143 | 0.00116152 | Failed all modes |
| 33 | 0.00087685 | 0.00087683 | 0.00087685 | Passed all modes |
| 64 | 0.001051 | 0.001051 | 0.001051 | Failed all modes |

All three CUDA dispatch modes share the discrepancy against quantized CPU evaluation. The following control isolates the contribution of the CPU quantized execution path. The comparison covers last-token logits.

### Matched-weight float32 control

The same release's `llama-quantize --allow-requantize --pure` expanded the original Q4_K_M fixture to F32. The loader reported 148 F32 tensors. The control used the same tokens, context, thread count and executable for both CPU runs. It also repeated the CUDA run with the Kepler prompt, matvec and im2col switches off. All four configurations selected token 32635 at each length. The table gives NMSE relative to the CPU run on the expanded weights.

| Tokens | Original quantized CPU | CUDA auto | CUDA with the three switches off |
| ---: | ---: | ---: | ---: |
| 32 | 0.001153 | 2.75e-10 | 7.45e-5 |
| 33 | 0.0008754 | 1.10e-10 | 3.08e-5 |
| 64 | 0.001060 | 3.89e-11 | 2.83e-5 |

At 32 and 64 tokens, changing only the CPU weight representation reproduced a difference of the same size as the failed CPU-parity check. Automatic CUDA dispatch closely matched the expanded-weight CPU calculation. This is consistent with the CPU Q4_K dot product quantizing its activation operand to Q8_K. The experiment measures the combined CPU path difference and does not isolate one instruction or layer. The original 0.001 CPU-parity limit and its failures still apply. [Full numerical control](prompt-reference-control.json)

For a negative control, a disposable backend rebuilt only the 64-column tile with the final output store multiplied by 0.5. At N=33, forced gemm changed the top token to 54756 and gave NMSE 1.06137 against clean GPU pad and 1.07274 against CPU. With the original backend reloaded, the top token returned to 32635, GPU-to-pad NMSE was 2.13e-10 and CPU NMSE was 0.00087683. The normal backend passed this case. All timed measurements used the original backend.

## Reproduction

Use the v1r4 CUDA 10.2 sm_30 build of llama.cpp v1.0.0, a GTX 650 Ti (PCI 10de:11c6), and Python 3. Measurements used Linux driver 470.256.02, graphs compiled off, full GPU offload (17/17 layers), flash attention off, one host thread, context 512, logical batch and microbatch 64, and input IDs 100 through 99+N. The GGUF SHA-256 was `7e6f72643caafc9a68256686638c4d7916f2cec76d1df478d4c3ddcd95a6aed4`. The release manifest's backend SHA-256 was `516e707d99394dc59fc463b159392374eb5e8c5981eea145edd23f393740fa96`.

Set `PREFIX` to the release installation, `BUILD` to its corresponding CMake build tree, and `MODEL` to the fixture. Run inside the site's exclusive GPU allocation. The results directory must be new. The runner returns status 1 when numerical limits are exceeded and saves the summary in that case.

```sh
c++ -std=c++17 -O2 -I"$PREFIX/include" tools/prompt-dispatch.cpp \
    -L"$PREFIX/lib" -Wl,-rpath,"$PREFIX/lib" -Wl,-rpath-link,"$PREFIX/lib" \
    -lllama -lggml -lggml-base -o prompt-dispatch
python3 scripts/bench-prompt-dispatch.py --probe ./prompt-dispatch \
    --model "$MODEL" --cmake-cache "$BUILD/CMakeCache.txt" --out prompt-results
```

The experiment follows the repeated, order-balanced comparison and checker-mutation ideas collected in the [pinned Wafer references](../REFERENCES.md).

To repeat the float32 control with the probe above, expand the same input and compare the two CPU logit files with the runner's `compare` function. The conversion needs about 1.4 GB of free disk.

```sh
"$BUILD/bin/llama-quantize" --allow-requantize --pure "$MODEL" expanded.gguf F32 3
for n in 32 33 64; do
    ./prompt-dispatch "$MODEL" cpu "$n" 0 "cpu-quant-$n.f32"
    ./prompt-dispatch expanded.gguf cpu "$n" 0 "cpu-float-$n.f32"
    GGML_CUDA_KEPLER_PP=auto ./prompt-dispatch "$MODEL" cuda "$n" 0 "cuda-auto-$n.f32"
    GGML_CUDA_KEPLER_PP=off GGML_CUDA_KEPLER_MMV=0 GGML_CUDA_KEPLER_IM2COL=off \
        ./prompt-dispatch "$MODEL" cuda "$n" 0 "cuda-switches-off-$n.f32"
done
```
