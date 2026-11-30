"""Compare single-token Kepler and stock CUDA matvec on matched weights and inputs."""
from bench_telemetry import benchmark_meta, record

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess


def read_json_record(path):
    lines = [s for s in path.read_text().splitlines() if s.startswith("{")]
    if len(lines) != 1:
        raise ValueError(f"expected exactly one benchmark record in {path}")
    return json.loads(lines[0])


def invoke(probe, prefix, typ, m, k, mode, trace):
    env = {key: value for key, value in os.environ.items() if not key.startswith("GGML_CUDA_KEPLER_")}
    env["GGML_CUDA_KEPLER_MMV"] = "1" if mode == "kepler" else "0"
    if trace:
        env["GGML_CUDA_KEPLER_TRACE"] = "1"
    with prefix.with_suffix(".stdout").open("w") as stdout, prefix.with_suffix(".stderr").open("w") as stderr:
        with record(prefix.with_suffix(".telemetry.jsonl")):
            proc = subprocess.run([probe, typ, str(m), str(k)], env=env, stdout=stdout, stderr=stderr, timeout=180)
    if proc.returncode:
        raise RuntimeError(f"{prefix.name} failed ({proc.returncode}); see raw output")
    result = read_json_record(prefix.with_suffix(".stdout"))
    if (result.get("pass") is not True or result.get("mode") != mode
            or result.get("type", "").lower() != typ.lower()
            or [result.get(dim) for dim in ("m", "k", "n")] != [m, k, 1]):
        raise ValueError(f"incorrect result identity or failed check in {prefix.name}")
    block, size = (256, 144) if typ == "q4_K" else (32, 34)
    if result["packed_bytes"] != m * (k // block) * size or result["copy_bytes"] != 32 * 1024**2:
        raise ValueError(f"incorrect byte accounting in {prefix.name}")
    for subrecord, field in (("graph", "us_per_graph"), ("d2d", "us_per_copy")):
        samples = result[subrecord][field]
        if len(samples) != 9 or not all(math.isfinite(t) and t > 0 for t in samples):
            raise ValueError(f"missing or nonfinite {field} timings in {prefix.name}")
    for field in ("nmse", "timed_nmse", "worst_row_rel", "timed_worst_row_rel"):
        value = result["errors"][field]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {field} in {prefix.name}")
    if trace:
        pattern = rf"KEPLER_TRACE type=(\S+) kernel=(\S+)(?: reason=(\S+))? m={m} k={k}$"
        matches = [(t, kernel, reason) for t, kernel, reason in re.findall(pattern,
                   prefix.with_suffix(".stderr").read_text(errors="replace"), re.M) if t.lower() == typ.lower()]
        expected = {"q4_K": {"vk2", "sy"}, "q8_0": {"ws", "ws2", "safe16"}}[typ]
        if mode == "stock":
            confirmed = matches and all(kernel == "stock" and reason == "disabled" for _, kernel, reason in matches)
        else:
            confirmed = matches and all(kernel in expected and not reason for _, kernel, reason in matches)
        if not confirmed:
            raise RuntimeError(f"could not confirm requested {mode} dispatch for {prefix.name}: {matches}")
        return sorted({kernel + (" (" + reason + ")" if reason else "") for _, kernel, reason in matches})
    return result


def summarize(runs):
    graph_us = [t for run in runs for t in run["graph"]["us_per_graph"]]
    copy_us = [t for run in runs for t in run["d2d"]["us_per_copy"]]
    latency = statistics.median(graph_us)
    weight_gbps = runs[0]["packed_bytes"] / latency / 1000
    copy_gbps = 2 * runs[0]["copy_bytes"] / statistics.median(copy_us) / 1000
    return {"median_us": latency, "min_us": min(graph_us), "max_us": max(graph_us),
            "packed_weight_GBps": weight_gbps, "device_copy_read_write_GBps": copy_gbps,
            "weight_to_copy_ratio": weight_gbps / copy_gbps}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="new results directory")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,pci.device_id,driver_version,memory.total",
                                   "--format=csv,noheader"], text=True).strip()
    if len(gpu.splitlines()) != 1 or "GTX 650 Ti," not in gpu or "0x11C610DE" not in gpu:
        raise ValueError("expected one GTX 650 Ti, PCI device 10de:11c6")
    probe = args.probe.resolve(strict=True)
    report = {"benchmark_meta": benchmark_meta(), "gpu": gpu, "probe_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(), "cases": {}}
    for typ in ("q4_K", "q8_0"):
        for m, k in ((1024, 1024), (4608, 1024), (1024, 4608)):
            name = f"{typ}-{m}x{k}"
            cases = report["cases"][name] = {}
            for mode in ("kepler", "stock"):
                cases[mode] = {"trace": invoke(probe, args.out / f"{name}-{mode}-trace",
                                              typ, m, k, mode, True), "runs": []}
            for turn, order in enumerate((("kepler", "stock"), ("stock", "kepler"))):
                for mode in order:
                    run = invoke(probe, args.out / f"{name}-{mode}-{turn}", typ, m, k, mode, False)
                    cases[mode]["runs"].append(run)
            for case in cases.values():
                case["summary"] = summarize(case["runs"])
            speedup = cases["stock"]["summary"]["median_us"] / cases["kepler"]["summary"]["median_us"]
            print(f"{name} stock/Kepler latency ratio {speedup:.2f}x", flush=True)
            (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
