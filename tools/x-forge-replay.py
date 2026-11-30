"""Replay the published decode fixture through a pinned X-Forge external reader."""

import argparse
import csv
import hashlib
import importlib.util
import math
from pathlib import Path
from statistics import median
import sys


TSV = Path(__file__).resolve().parents[1] / "docs" / "decode-matvec-650ti.tsv"
SHAPES = [(fmt, m, k) for fmt in ("q4_K", "q8_0")
          for m, k in [(1024, 1024), (4608, 1024), (1024, 4608)]]
GROUPS = {(str(p), str(g)) for p in (1, 2) for g in range(1, 10)}


def emit_shape(index, control):
    fmt, m, k = SHAPES[index]
    with TSV.open(encoding="utf-8", newline="") as source:
        rows = [r for r in csv.DictReader(source, delimiter="\t")
                if (r["format"], int(r["M"]), int(r["K"])) == (fmt, m, k)]
    times = {}
    correct = True
    for mode, metric, limit in [("stock", "nmse", 5e-4), ("kepler", "row_error", 2e-5)]:
        arm = [r for r in rows if r["mode"] == mode]
        if len(arm) != len(GROUPS) or {(r["process"], r["group"]) for r in arm} != GROUPS:
            raise ValueError(f"Incomplete timing groups for {fmt} {m}x{k} {mode}")
        if control == "bad-row" and mode == "kepler":
            arm[-1][metric] = "0.07954"  # recorded bad-scale error, injected only in memory
        correct &= all(0 <= float(r[metric]) <= limit for r in arm)
        samples = [float(r["matvec_us"]) for r in arm]
        if any(t <= 0 or not math.isfinite(t) for t in samples):
            raise ValueError(f"Invalid timing for {fmt} {m}x{k} {mode}")
        times[mode] = median(samples)
    if correct:
        print("CORRECTNESS: pass")
        print(f"BASELINE_US: {times['stock']}")
        print(f"TRIAL_US: {times['kepler']}")
        print(f"SPEEDUP: {times['stock'] / times['kepler']}")
        print("TIMER: archived synchronous graph timing")
        print("VERDICT: ARCHIVE_REPLAY")
    else:
        print("CORRECTNESS: fail")
        print("VERDICT: ARCHIVE_ERROR_LIMIT")
    if control != "truncated":
        print("DONE")
    return 0 if correct else 1


def replay(reader_path):
    # Check the single upstream module before loading it. Accept Git CRLF checkouts.
    data = reader_path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != "603a0e8f687cecf3003d796c6850d0f386416aa3e275bc5449644eebc7b3c334":
        raise ValueError("Expected external.py from the X-Forge revision in REFERENCES.md")
    spec = importlib.util.spec_from_file_location("x_forge_external", reader_path)
    reader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reader
    spec.loader.exec_module(reader)

    def run(index, control="none"):
        return reader.run_external(
            "{python} {script} --emit {index} --control {control}",
            python=sys.executable, script=Path(__file__).resolve(),
            index=index, control=control, timeout=30,
        )

    # Published, rounded medians (stock, tuned) and ratios in DECODE-MATVEC.md.
    expected = [(66.68, 39.39, 1.69), (219.26, 112.63, 1.95), (307.70, 106.59, 2.89),
                (102.73, 58.73, 1.75), (382.26, 200.25, 1.91), (380.07, 193.73, 1.96)]
    for i, shape in enumerate(SHAPES):
        result = run(i)
        if (result.returncode or result.correctness is not True
                or result.verdict != "ARCHIVE_REPLAY" or not result.measured
                or not math.isclose(result.speedup, result.baseline_us / result.trial_us)):
            raise ValueError(f"Unexpected result for {shape}: {result}")
        values = (result.baseline_us, result.trial_us, result.speedup)
        if not all(math.isclose(actual, published, abs_tol=0.00501, rel_tol=0)
                   for actual, published in zip(values, expected[i])):
            raise ValueError(f"Replay disagrees with published medians for {shape}: {values}")
        print(f"{shape[0]} {shape[1]}x{shape[2]}: {result.speedup:.2f}x")
    failed = run(SHAPES.index(("q8_0", 1024, 1024)), "bad-row")
    if failed.returncode != 1 or failed.correctness is not False or failed.measured:
        raise ValueError("Corrupt row yielded a usable measurement")
    try:
        run(0, "truncated")
    except reader.ExternalCommandError as exc:
        if "DONE is not the last line" not in str(exc):
            raise
    else:
        raise ValueError("Incomplete record yielded a usable measurement")
    print(f"Checked {len(SHAPES) * 2 * len(GROUPS)} timing groups. Bad row and incomplete record rejected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reader", type=Path, help="pinned src/x_forge/external.py")
    mode.add_argument("--emit", type=int, choices=range(len(SHAPES)), help=argparse.SUPPRESS)
    parser.add_argument("--control", choices=("none", "bad-row", "truncated"),
                        default="none", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reader:
        replay(args.reader)
    else:
        sys.exit(emit_shape(args.emit, args.control))
