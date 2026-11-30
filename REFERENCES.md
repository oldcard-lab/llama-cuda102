# Development and test references

## Wafer AI Performance Engineering

Reviewed 2026-11-29 at revision `6cf8984ebf70b054bffa5fc418b5325bb0592897`. Start with compilation and machine
code, matrix multiplication, profiling, correctness, and KV cache systems. Use the documented hardware and
toolchain limits to decide which techniques fit the target GPU.
[Pinned Wafer resource list](https://github.com/wafer-ai/gpu-perf-engineering-resources/blob/6cf8984ebf70b054bffa5fc418b5325bb0592897/README.md) · [Hardware constraints](docs/ARCH-CONSTRAINTS.md).

Patch 0007 fuses dequantization with prompt GEMM. The release results include stock CUDA comparisons, prompt and
decode throughput, and context-depth measurements. The test scripts compare CUDA against CPU and run an FP64
per-row checker for the Kepler matrix-vector path.
[Release results](docs/RESULTS.md) · [Linux test script](scripts/test.sh) · [Per-row checker](tools/mmvk-check.cpp).

### Candidate experiments for Kepler

1. **Measure where prompt dispatch should change.** Start with the LFM2.5-350M Q4_K_M test fixture. Use
   `GGML_CUDA_KEPLER_TRACE=1` in an untimed run to record the actual matrix shape and kernel at `N=8/9`, `16/17`,
   and `32/33`, plus `N=64`. Patch 0007 switches tiles at those boundaries, and its default automatic path uses
   cuBLAS for eligible larger batches. Compare `GGML_CUDA_KEPLER_PP=auto`, `gemm`, and `pad` with tracing off.
   Record prompt time and allocation headroom. A repeatable gain around 33 or 64 would justify testing a
   shape-specific cutoff. [Prompt GEMM patch](patches/0007-cuda-kepler-sm30-prompt-gemm.patch) · [Hoefler and Belli's benchmarking study](https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf).
2. **Find what limits single-token decode.** Reuse the documented same-build comparison with
   `GGML_CUDA_KEPLER_MMV=0` for stock CUDA. Time representative Q4_K and Q8_0 matvec shapes and estimate
   effective bandwidth from the packed weight bytes and elapsed time. Use a device-copy result from the same
   GPU as a reference. Low effective bandwidth gives a reason to check address calculation, dequantization
   instructions, and launch gaps before changing the tile. Keep the existing register and spill checks.
   [Decode baseline](docs/RESULTS.md) · [Roofline performance model](https://amcr.lbl.gov/departments/computer-science-department/ppan/roofline-performance-model/).
3. **Measure the checker's coverage.** In disposable development builds, introduce one bad scale or skipped
   tail row at a time and verify that the existing FP64 row check rejects it. Exercise both ordinary and
   weights-buffer modes. For a timing claim, confirm that the checked and timed runs use the same binary,
   kernel path, weight format, and shape. This helps catch a benchmark that falls through to a different
   implementation. [GPU-kernel mutation analysis](https://arxiv.org/abs/2609.22220).
4. **Measure KV cache trade-offs at real context depths.** Use the existing `f16` versus `-ctk q8_0` results as
   baselines. Add matched measurements where the model, context depth, or OS lacks coverage. Record the
   largest context that fits, decode time at depth, perplexity, and GPU faults. This can show whether memory
   headroom is better spent on a larger context or micro-batch for that workload.
   [Kepler context results](docs/RESULTS.md) · [KIVI paper](https://proceedings.mlr.press/v235/liu24bz.html).

For an A/B run, use the same GGUF digest, build settings, driver, prompt, and context. Alternate candidate and
baseline runs after warm-up. Save the individual timings and report their spread alongside the median. Record
the exact graph setting. Report both first-request latency and warmed timing when measuring user-visible latency.

## GTX 650 Ti prompt dispatch, 2026-11-29

The measured N=32, 33 and 64 trial captured fused kernel names, padded SGEMM dimensions, post-decode free memory and last-token logits. CPU-reference NMSE exceeded 1e-3 at 32 and 64 across all modes. A disposable half-scale tile failed the positive 33-token case. [Method, observations and reproduction commands](docs/PROMPT-DISPATCH.md).

## GTX 650 Ti development checks, 2026-11-29

The opt-in build check reproduced the prompt crossover in 81 warmed measurements. Across all three prompt lengths, automatic CUDA dispatch differed from a CPU run using the same weights expanded to F32 by at most 2.76e-10 NMSE. The quantized CPU path independently reproduced the size of the parity failure at 32 and 64. [Build-check evidence](docs/prompt-build-check/summary.json) · [CPU control](docs/prompt-reference-control.json).

Across six single-token matrix-vector workloads, tuned dispatch ran 1.69–2.89 times as fast as stock CUDA. The median same-device read-plus-write copy bandwidth was 71.29 GB/s. A deliberately corrupted row failed the FP64 checker on the card. [Decode experiment](docs/DECODE-MATVEC.md) · [Timing groups](docs/decode-matvec-650ti.tsv).

## Intel Labs X-Forge

The [pipeline evaluation](docs/X-FORGE.md) covers hardware onboarding, workload selection, agent trials, correctness, whole-model testing and publication. A second offline test passed six archived stock/tuned decode comparisons through the pinned external benchmark reader. It also rejected a bad row and an interrupted result. The first proposed live use is an external command wrapping Oldcard’s native prompt-dispatch runner. [Replay](tools/x-forge-replay.py) · [External benchmark protocol](https://github.com/IntelLabs/X-Forge/blob/f05c99d852caf86475d864f3f94f579b9be4cbfc/src/x_forge/external.py).

Reviewed 2026-11-30 at revision `f05c99d852caf86475d864f3f94f579b9be4cbfc`. The llama.cpp example pairs ggml scheduler metadata with kernel names from a SYCL trace. For Kepler, use the same matching idea with CUDA 10.2 traces. Keep the GGUF digest, prompt, context, dispatch geometry, call counts and output check with each comparison. [Pinned llama.cpp example](https://github.com/IntelLabs/X-Forge/blob/f05c99d852caf86475d864f3f94f579b9be4cbfc/docs/frameworks/llama.cpp.md) · [Capture comparison](https://github.com/IntelLabs/X-Forge/blob/f05c99d852caf86475d864f3f94f579b9be4cbfc/src/x_forge/frontend/compare.py).


For kernel tuning, rank shapes by their contribution to measured workload time and use same-card bandwidth calibration when estimating recoverable device time. Test a winning change in the complete model with the existing correctness checks, reporting prefill and decode separately. The documented llama.cpp setup uses SYCL and unitrace. Oldcard’s measurements use its native sm_30 build and nvprof. [Bound calculation](https://github.com/IntelLabs/X-Forge/blob/f05c99d852caf86475d864f3f94f579b9be4cbfc/src/x_forge/skills/bound.py) · [Weighted-shape tests](https://github.com/IntelLabs/X-Forge/blob/f05c99d852caf86475d864f3f94f579b9be4cbfc/tests/test_weighted_shapes.py) · [Whole-model comparison](https://github.com/IntelLabs/X-Forge/blob/f05c99d852caf86475d864f3f94f579b9be4cbfc/src/x_forge/frontend/prove.py).

## Benchmark instrumentation

2026-11-30. NVIDIA documents the effects of profiler replay, serialization and clock control on workload timing. MLPerf Inference Power v2.0 requires paired performance and power measurements from the same run. Oldcard takes a hardware snapshot before published runs and keeps GPU sampling off during timing and enables the GPU sampler for separate diagnostic runs. [NVIDIA profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) · [MLPerf Inference Power rules, section 5.9](https://github.com/mlcommons/inference_policies/blob/master/power_measurement.adoc)

## GTX 650 Ti PCIe controls, 2026-11-30

The same-card four-state crossover isolated the L0s effect on two workloads. The gated Linux baseline records three warm samples per case, the model digest and its microbatch. [Crossover and timing tables](docs/RESULTS.md) · [Raw repetitions](docs/benchmark-data/linux-650ti.csv) · [Crossover samples](docs/benchmark-data/linux-650ti-aspm.csv)
