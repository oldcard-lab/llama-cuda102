# Benchmark telemetry

Prompt-dispatch and decode-matvec runs write a sibling `*.telemetry.jsonl` file for every measured process. When testing a model through `scripts/test.sh` or `scripts/test.ps1`, set `RESULTS_DIR` to a new directory to save the model benchmark's telemetry. The model benchmark wrapper requires Python 3.8 or newer. Existing output files are protected against overwrite.

To record another command on a single NVIDIA GPU, supply a new output path in an existing directory:

```sh
python3 scripts/bench_telemetry.py --out inference.jsonl -- llama-bench -m model.gguf -ngl 99 -fa 0 -r 3
```

**Published throughput and capacity runs** use the default `benchmark` mode. The recorder takes a hardware and firmware inventory before the command starts. Its metadata explicitly records `sampling_enabled: false` and the reason. No sampling thread or temporary telemetry display is started. Keep this metadata with each published result. The prompt and decode summaries include the same run mode. A run with diagnostic sampling or the managed display active is ineligible for the published throughput table. For a model test, give each invocation its own RESULTS_DIR; standalone smoke tests without a results directory produce no publication record.

**Development and diagnostic runs** use `OLDCARD_BENCH_MODE=diagnostic`. Set this environment variable before invoking the same benchmark, or use the headless Linux helper below, which selects diagnostic mode for its child. Match the card, model, build and workload when using a diagnostic run to explain an official timing. Report clocks and temperatures as observations from that diagnostic run.

In diagnostic mode each recording identifies the sensor interfaces, driver and motherboard firmware. Samples carry UTC timestamps and distinguish the reading before the process, readings collected about once per second while it runs, and the reading after exit. Short processes can finish between samples. The interval includes model loading and warm-up. Match timestamps or individual workload files to the phase being analyzed.

Linux records the GPU link's negotiated speed and width, the exposed L0s and L1 controls and the CPU power governor. Windows records the AC and DC PCIe power-plan indices. An OS policy alone cannot establish the effective PCIe configuration at both ends. On Linux the recorder also requests a read-only PCIe Link Control register from the GPU and its immediate upstream port through setpci. A null register means it could not be read with the current permissions. For ASPM-qualified runs, retain a verified readback from both ends of the link.

NVML collects temperature, fan percentage, performance state, free VRAM and any available clocks, utilization, board power and throttle flags. Windows NVAPI and Linux NV-CONTROL supply additional clocks and activity on supported GeForce cards. Readings remain grouped by source. A null value means the query did not return a measurement. Memory clock conventions can vary across interfaces and cards. The Windows driver-reported available bytes can exceed what CUDA can allocate as a single buffer.

## Headless Linux

An existing NVIDIA X display can supply NV-CONTROL when the benchmark inherits its display and authorization. On a dedicated systemd worker, the optional helper starts a local, authenticated Xorg screen for the duration of the command. Install Xorg core, libXNVCtrl and xauth through the distribution. Review the example X configuration, adjust its BusID to the benchmark GPU, and have the administrator install it once. The helper uses noninteractive sudo for a transient service and stops it on exit. The service has a three-hour maximum runtime if the helper is forcibly killed. Check an interrupted run for a remaining oldcard-nvcontrol service before measuring available VRAM. Launch the helper inside the worker's GPU allocation.

```sh
sudo install -D -m 0644 docs/telemetry-xorg.conf /usr/local/share/oldcard/telemetry-xorg.conf
python3 scripts/with-nv-control.py python3 scripts/bench_telemetry.py --out inference.jsonl -- llama-bench -m model.gguf -ngl 99 -fa 0 -r 3
```

On the tested GTX 650 Ti 1 GB the temporary display occupied 7 MiB. Record whether it is active when comparing allocation limits. For published capacity measurements, run the default recorder after the temporary X session has exited. Whole-board power remained unavailable on this card through the tested interfaces.
