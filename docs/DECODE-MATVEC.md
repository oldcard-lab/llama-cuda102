# Single-token decode matvec on GTX 650 Ti

The Kepler implementation reduced synchronized single-matvec latency by **1.69–2.89×** relative to stock CUDA on six representative shapes. The largest measured effective packed-weight rate was **25.88 GB/s**, with a same-card device-copy reference of **71.29 GB/s**. These are individual matrix operations on synthetic tensors. End-to-end token generation includes many such operations and other work. [Individual samples](decode-matvec-650ti.tsv)

| Weight type | M × K | Observed Kepler kernel | Kepler µs | Stock µs | Speedup | Kepler GB/s | Stock GB/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 1024 × 1024 | vk2 | 39.39 | 66.68 | 1.69× | 14.97 | 8.85 |
| Q4_K | 4608 × 1024 | vk2 | 112.63 | 219.26 | 1.95× | 23.57 | 12.11 |
| Q4_K | 1024 × 4608 | sy | 106.59 | 307.70 | 2.89× | 24.90 | 8.63 |
| Q8_0 | 1024 × 1024 | ws2 | 58.73 | 102.73 | 1.75× | 18.97 | 10.84 |
| Q8_0 | 4608 × 1024 | ws2 | 200.25 | 382.26 | 1.91× | 25.04 | 13.12 |
| Q8_0 | 1024 × 4608 | ws2 | 193.73 | 380.07 | 1.96× | 25.88 | 13.19 |

Each latency is the median of 18 group means. An independent trace verified the requested weight type, M, K and kernel for every case. With `GGML_CUDA_KEPLER_MMV=0`, the backend reported `kernel=stock reason=disabled` for each shape. Both modes used the same library, deterministic inputs, packed format and FP32 activation. For Q8_0 the input generator also exercises the signed-byte extrema.

## Interpreting the rates

The matvec numerator is one logical pass over the packed weights. Q4_K occupies 144 bytes per 256 weights including metadata, and Q8_0 occupies 34 bytes per 32 weights. The rate is `M * ggml_row_size(type, K) / elapsed_seconds` in decimal GB/s. It excludes activation and output traffic, intermediate data, padding and any repeated reads. The comparison copy uses 32 MiB on the same GPU and counts **both** a source read and a destination write, or 64 MiB of logical traffic per copy. Its median covers 216 timed groups, with the copied bytes verified on the host.

The tuned rates reached 21.0–36.3% of their matched copy references. At identical packed byte counts the two Q4_K orientations selected different kernels, and stock latency changed from 219.26 to 307.70 µs. Shape and dispatch matter alongside weight size. The ratios include launch, graph and synchronization costs and do not isolate DRAM stalls, dequantization cost or an instruction bottleneck. The sm_30 compiled matvec object reports zero stack and local-memory usage for the inspected Q4_K and Q8_0 specializations.

## Correctness

Every timed process and trace invocation passed. Each used an FP64 per-row dot product on ggml-dequantized weights as reference, checked NaN-poisoned outputs twice for bitwise repeatability, and checked the final timed output against that reference and the initial result. Across the tuned cases the largest per-row scaled error was 5.67e-8 (limit 2e-5). Across stock cases the largest NMSE was 2.94e-5 (limit 5e-4). The two modes have separate numerical limits because stock can quantize the activation.

A disposable Q8_0 (1024 × 1024) build forced every block scale in row zero to zero after forming the reference and before uploading the weights. Its finite and repeatability checks passed, but the final per-row error reached 0.07954 and the process exited 1. The unmodified binary repeated that case with a per-row error of 1.63e-8 and exited 0.

## Reproduction

Measurements used Linux, PCI 10de:11c6, R470.256.02, CUDA 10.2, Clang 22 and the v1r4 sm_30 release of llama.cpp v1.0.0 with CUDA graphs compiled off. The benchmark allocates a weights buffer and calls the public synchronous `ggml_backend_graph_compute` API. Fifty warm-up graphs precede nine timed groups of 50 calls. The harness records host elapsed time, including the synchronization inside each graph call. The D2D timer uses nine groups of eight copies with a synchronized group boundary. Mode order reverses between two fresh timed processes per mode and shape. Run from the repository inside the site's exclusive GPU allocation, with the release prefix in `PREFIX` and toolkit location in `CUDA_DIR`.

```sh
clang++ -O2 -std=c++17 -I"$PREFIX/include" -I"$CUDA_DIR/include" \
    tools/decode-bench.cpp -L"$PREFIX/lib" -L"$CUDA_DIR/lib64" \
    -Wl,-rpath,"$PREFIX/lib" -Wl,-rpath,"$CUDA_DIR/lib64" -Wl,-rpath-link,"$PREFIX/lib" \
    -lggml -lggml-base -lggml-cuda -lcudart -o decode-bench
python3 scripts/bench-decode-matvec.py --probe ./decode-bench --out decode-results
```

The runner saves raw records and dispatch markers per invocation and writes the latency and bandwidth summaries to `decode-results/summary.json`. See the [development references](../REFERENCES.md) for the benchmarking and correctness methods that motivated this experiment.
