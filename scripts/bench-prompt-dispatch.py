"""Measure the installed Kepler prompt paths with a separately compiled prompt-dispatch."""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys


def compare(reference, observed):
    def read(path):
        values = array.array("f")
        values.frombytes(path.read_bytes())
        return values
    a, b = read(reference), read(observed)
    if not a or len(a) != len(b) or not all(map(math.isfinite, a)) or not all(map(math.isfinite, b)):
        raise ValueError("missing, truncated, or nonfinite logits")
    diff2 = sum((x-y)**2 for x, y in zip(a, b))
    power = sum(x*x for x in a)
    if not power:
        raise ValueError("zero reference vector")
    return {"nmse": diff2 / power, "max_abs": max(abs(x-y) for x, y in zip(a, b)),
            "reference_top1": max(range(len(a)), key=a.__getitem__),
            "top1": max(range(len(b)), key=b.__getitem__), "count": len(a)}


def traces(stderr):
    mmgk = sorted(set(re.findall(r"KEPLER_TRACE type=\S+ kernel=mmgk_\S+ m=\d+ k=\d+ n=\d+", stderr)))
    shapes = {}
    for call in re.split(r"(?m)^I! cuBLAS .*? function ", stderr)[1:]:
        if "cublasSgemm_v2(" in call.partition("\n")[0]:
            dims = re.findall(r"(?m)^i!\s+([mnk]): type=int; val=(\d+)", call)
            shape = ",".join(f"{k}={v}" for k, v in dims)
            if len(dims) != 3:
                raise ValueError("incomplete SGEMM dimensions in cuBLAS log")
            shapes[shape] = shapes.get(shape, 0) + 1
    return {"mmgk": mmgk, "sgemm_mnk": shapes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "probe", "out", "cmake-cache"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model = args.model.resolve()
    graphs = re.search(r"(?m)^GGML_CUDA_GRAPHS:BOOL=(.+)$", args.cmake_cache.read_text())
    if not graphs:
        raise ValueError("build cache missing GGML_CUDA_GRAPHS")
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=name,pci.device_id,driver_version,memory.total",
                                   "--format=csv,noheader"], text=True).strip()
    if not ("GTX 650 Ti," in smi and "0x11C610DE" in smi and len(smi.splitlines()) == 1):
        raise ValueError("expected one GTX 650 Ti (10de:11c6): " + smi)
    env = os.environ.copy()
    for key in env.copy():
        if key.startswith(("GGML_CUDA_KEPLER_", "CUBLAS_LOG")):
            del env[key]
    modes = ["auto", "gemm", "pad"]
    report = {"gpu": smi, "graph_build": graphs[1], "model": model.name,
              "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
              "probe_sha256": hashlib.sha256(args.probe.read_bytes()).hexdigest(), "cases": {}}

    def run(label, mode, n, repeats, trace=False):
        prefix = args.out / label
        backend = "cpu" if mode == "cpu" else "cuda"
        options = dict(env, GGML_CUDA_KEPLER_PP=mode if backend == "cuda" else "auto")
        if trace:
            options.update(GGML_CUDA_KEPLER_TRACE="1", CUBLAS_LOGINFO_DBG="1", CUBLAS_LOGDEST_DBG="stderr")
        logits = prefix.with_suffix(".f32")
        with prefix.with_suffix(".stdout").open("w") as out, prefix.with_suffix(".stderr").open("w") as err:
            subprocess.run([args.probe.resolve(), model, backend, str(n), str(repeats), logits],
                           stdout=out, stderr=err, env=options, check=True, timeout=150)
        output = prefix.with_suffix(".stdout").read_text()
        samples = [float(x) for x in re.findall(r"(?m)^sample \d+ ([\d.]+)$", output)]
        if len(samples) != repeats + 1 or not all(v > 0 for v in samples):
            raise ValueError(f"incomplete timing samples for {label}")
        if backend == "cpu":
            return logits
        err = prefix.with_suffix(".stderr").read_text(errors="replace")
        offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", err)
        if not offload or offload[1] != offload[2] or int(offload[1]) < 1:
            raise ValueError(f"full GPU offload unverified for {label}")
        free = int(re.search(r"(?m)^free_bytes (\d+) total_bytes \d+$", output)[1])
        return logits, samples, free, traces(err) if trace else None

    passed = True
    for n in [32, 33, 64]:
        cpu = run(f"cpu-{n}", "cpu", n, 0)
        for mode in modes:
            logits, _, free, paths = run(f"trace-{mode}-{n}", mode, n, 0, trace=True)
            if not (paths["mmgk"] or paths["sgemm_mnk"]):
                raise ValueError(f"no prompt dispatch observed for {mode} N={n}")
            report["cases"][f"{mode}-{n}"] = {"trace": paths, "free_bytes_after_first": free,
                "cpu_reference": compare(cpu, logits), "warm_ms": [], "cold_ms": [], "free_bytes": []}
        # Rotate order across independent processes, each with one warm-up.
        for turn in range(3):
            for mode in modes[turn:] + modes[:turn]:
                case = report["cases"][f"{mode}-{n}"]
                logits, samples, free, _ = run(f"time-{turn}-{mode}-{n}", mode, n, 3)
                case["warm_ms"].extend(samples[1:])
                case["cold_ms"].append(samples[0])
                case["free_bytes"].append(free)
                error = compare(cpu, logits)
                pad = compare(args.out / f"trace-pad-{n}.f32", logits)
                ok = (error["nmse"] <= 1e-3 and pad["nmse"] <= 1e-5
                      and error["top1"] == error["reference_top1"] == pad["reference_top1"])
                case.setdefault("timed_checks", []).append({"cpu": error, "pad": pad, "passed": ok})
                passed &= ok
                case["median_warm_ms"] = statistics.median(case["warm_ms"])
                (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    report["passed"] = passed
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
