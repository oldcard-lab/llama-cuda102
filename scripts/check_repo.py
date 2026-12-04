"""Repository checks that need no GPU and no network: python3 scripts/check_repo.py

1. Scripts: every scripts/*.sh is tracked as executable (mode 100755), starts with a bash shebang and has LF line
   endings; `bash -n` and the PowerShell parser accept the scripts when those shells are available.
2. README commands: every scripts/... path named in a README or docs code block exists, and a shell script the README
   runs directly is executable.
3. Text hygiene: no control characters (other than tab, newline, carriage return) in tracked text files, and every
   relative Markdown link points to an existing file.
4. Published numbers: the 2026-11-30 Linux throughput tables in docs/RESULTS.md equal their CSV row by row, the GTX 680
   ratio summary is recomputed from its CSV, the README's headline numbers, model count and kernel-gain range match
   the data they cite.
Exit status 0 when every check passes, 1 otherwise. Patch provenance is checked separately by scripts/check_series.py.
"""
import csv
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DATA = DOCS / "benchmark-data"
TEXT_SUFFIXES = {".md", ".sh", ".ps1", ".py", ".cpp", ".cu", ".json", ".csv", ".txt", ".conf", ".tsv"}
failures = []


def fail(msg):
    failures.append(msg)
    print("FAIL: " + msg)


def tracked():
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-s"], capture_output=True, text=True, check=True).stdout
    files = {}
    for line in out.splitlines():
        meta, path = line.split("\t", 1)
        files[path] = meta.split()[0]
    return files


def find_bash():
    """A real bash: on Windows the one shipped with Git, never WSL's System32 bash."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    if not git:
        return None
    for base in Path(git).resolve().parents:  # git.exe sits in Git\cmd, Git\bin or Git\mingw64\bin
        for cand in (base / "bin" / "bash.exe", base / "usr" / "bin" / "bash.exe"):
            if cand.exists():
                return str(cand)
    return None


def check_scripts(files):
    bash = find_bash()
    pwsh = shutil.which("pwsh")
    for path, mode in sorted(files.items()):
        p = ROOT / path
        if path.startswith("scripts/") and path.endswith(".sh"):
            if mode != "100755":
                fail("%s is tracked as %s, not executable (git update-index --chmod=+x %s)" % (path, mode, path))
            data = p.read_bytes()
            if not re.match(rb"#!(/bin/bash|/usr/bin/env bash)\n", data):
                fail("%s: first line must be a bash shebang" % path)
            if b"\r" in data:
                fail("%s: has CR line endings" % path)
            if bash:
                r = subprocess.run([bash, "-n", str(p)], capture_output=True, text=True)
                if r.returncode != 0:
                    fail("%s: bash -n: %s" % (path, r.stderr.strip()))
        if path.endswith(".ps1") and pwsh:
            cmd = ("$e=$null;[void][System.Management.Automation.Language.Parser]::ParseFile('%s',[ref]$null,[ref]$e);"
                   "$e|ForEach-Object{$_.Message};exit $e.Count" % str(p).replace("'", "''"))
            r = subprocess.run([pwsh, "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True, text=True)
            if r.returncode != 0:
                fail("%s: PowerShell parse: %s" % (path, r.stdout.strip()))
    if bash:
        r = subprocess.run([bash, str(ROOT / "tests" / "test-sh-verdicts.sh")], capture_output=True, text=True)
        if r.returncode != 0:
            fail("tests/test-sh-verdicts.sh (scripts/test.sh verdict rules):\n" + r.stdout.strip())
    else:
        print("note: no bash found; skipped bash -n and tests/test-sh-verdicts.sh")
    if not pwsh:
        print("note: no pwsh found; skipped PowerShell parsing")


FENCE = re.compile(r"```([A-Za-z0-9]*)\n(.*?)```", re.S)
SCRIPT_REF = re.compile(r"(?<![\w./])scripts[/\\]([A-Za-z0-9_.-]+)")


def check_commands(files):
    for md in [ROOT / "README.md", ROOT / "AGENTS.md", *sorted(DOCS.glob("*.md"))]:
        text = md.read_text(encoding="utf-8")
        # every scripts/... name anywhere in the text (prose and inline code too) must exist
        for name in sorted(set(SCRIPT_REF.findall(text))):
            if "scripts/" + name not in files and not name.endswith((".", ",")):
                fail("%s names scripts/%s, which is not in the repository" % (md.name, name))
        for lang, body in FENCE.findall(text):
            for line in body.splitlines():
                for name in SCRIPT_REF.findall(line):
                    rel = "scripts/" + name
                    if rel not in files:
                        fail("%s: code block names %s, which is not in the repository" % (md.name, rel))
                        continue
                    direct = re.search(r"(^|[\s;&|(])(\./)?scripts/%s\b" % re.escape(name), line)
                    if lang in ("bash", "sh", "") and rel.endswith(".sh") and direct and files[rel] != "100755":
                        fail("%s runs %s directly, but it is not executable" % (md.name, rel))


LINK = re.compile(r"\]\(([^)\s]+)\)")


def check_text(files):
    for path in sorted(files):
        p = ROOT / path
        if p.suffix not in TEXT_SUFFIXES or path.startswith("patches/"):
            continue
        data = p.read_bytes()
        for i, line in enumerate(data.split(b"\n"), 1):
            bad = [c for c in line if c < 32 and c not in (9, 13)]
            if bad:
                fail("%s:%d: control character 0x%02x" % (path, i, bad[0]))
        if p.suffix == ".md":
            for target in LINK.findall(data.decode("utf-8", "replace")):
                target = target.strip("<>")
                if re.match(r"[a-z]+:", target) or target.startswith("#"):
                    continue
                dest = (p.parent / target.split("#", 1)[0]).resolve()
                if not dest.exists():
                    fail("%s: link to %s, which does not exist" % (path, target))


def md_tables(text, heading):
    """Rows (lists of cells) of the tables between `heading` and the next heading of the same or higher level."""
    level = len(heading) - len(heading.lstrip("#"))
    lines = text.splitlines()
    try:
        start = lines.index(heading)
    except ValueError:
        fail("RESULTS.md: heading %r not found" % heading)
        return []
    rows = []
    for line in lines[start + 1:]:
        m = re.match(r"(#+) ", line)
        if m and len(m.group(1)) <= level:
            break
        if line.startswith("|") and not re.match(r"\|\s*-", line):
            rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows[1:] if rows else []  # drop the header row


def read_csv(name):
    with open(DATA / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def stem(gguf):
    return gguf[:-5] if gguf.endswith(".gguf") else gguf


def check_numbers():
    results = (DOCS / "RESULTS.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    linux = read_csv("linux-650ti.csv")

    # 2026-11-30 Linux tables == linux-650ti.csv, row by row
    for heading, workload in (("### Token generation", "TG128"), ("### Prompt processing", "PP256")):
        sect = results.split("## Linux throughput, 2026-11-30", 1)[1].split("\n## ", 1)[0]
        table = {(r[0], r[1]): r[2] for r in md_tables(sect, heading)}
        data = {(stem(r["gguf"]), r["microbatch"]): "%.2f" % float(r["median_tok_s"])
                for r in linux if r["workload"] == workload}
        if table != data:
            for key in sorted(set(table) | set(data)):
                if table.get(key) != data.get(key):
                    fail("RESULTS.md 2026-11-30 %s %s: table %s, CSV %s" % (workload, key, table.get(key), data.get(key)))

    # GTX 680 / 650 Ti summary == medians and ranges of the CSV's per-row ratios
    g680 = read_csv("linux-680-2026-12-02.csv")
    sect = results.split("## GeForce GTX 680 on Linux, 2026-12-02", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in sect.splitlines() if re.match(r"\| (TG128|PP256) \|", line)]
    for line in rows:
        cells = [c.strip() for c in line.strip("|").split("|")]
        workload, n, med, rng = cells[0], int(cells[1]), cells[2], cells[3]
        ratios = [float(r["median_tok_s"]) / float(r["gtx650ti_median_tok_s"]) for r in g680 if r["workload"] == workload]
        want = ("%.2fx" % statistics.median(ratios), "%.2fx to %.2fx" % (min(ratios), max(ratios)))
        if n != len(ratios) or (med, rng) != want:
            fail("RESULTS.md GTX 680 %s: table %d rows, %s, %s; CSV %d rows, %s, %s"
                 % (workload, n, med, rng, len(ratios), want[0], want[1]))

    # README headline numbers
    med = {(r["workload"], stem(r["gguf"])): "%.2f" % float(r["median_tok_s"]) for r in linux}
    headline = re.search(r"LFM2\.5-350M Q4_K_M generated \*\*([\d.]+) tokens/s\*\* and processed a 256-token prompt at "
                         r"\*\*([\d.]+) tokens/s\*\*\. Qwen3-1\.7B Q3_K_S-hq4 generated \*\*([\d.]+) tokens/s\*\*", readme)
    if not headline:
        fail("README.md: headline sentence not found (update check_repo.py if it was reworded)")
    else:
        want = (med[("TG128", "LFM2.5-350M-Q4_K_M")], med[("PP256", "LFM2.5-350M-Q4_K_M")],
                med[("TG128", "Qwen3-1.7B-Q3_K_S-hq4")])
        if headline.groups() != want:
            fail("README.md headline numbers %s, CSV medians %s" % (headline.groups(), want))
    models = len({r["gguf"] for r in linux if r["workload"] == "TG128"})
    correctness = len(read_csv("linux-650ti-correctness.csv"))
    for m in re.finditer(r"\b(\d+) (?:test )?models\b", readme):
        if int(m.group(1)) not in (models, correctness):
            fail("README.md says %s models; the data has %d" % (m.group(1), models))
    gains = [float(r[3].rstrip("x")) for r in md_tables(results, "#### Kepler kernels vs the stock CUDA kernels "
                                                         "(same build, `GGML_CUDA_KEPLER_MMV=0` for stock; tg64, t/s)")]
    claim = re.search(r"attention matvecs, ([\d.]+)-([\d.]+)x the stock CUDA kernels", readme)
    if not gains or not claim:
        fail("README.md kernel-gain claim or its RESULTS.md table not found")
    elif (float(claim.group(1)), float(claim.group(2))) != (min(gains), max(gains)):
        fail("README.md claims %s-%sx; the RESULTS.md table ranges %.1f-%.1fx"
             % (claim.group(1), claim.group(2), min(gains), max(gains)))


def main():
    files = tracked()
    for name, check in (("scripts", lambda: check_scripts(files)), ("README commands", lambda: check_commands(files)),
                        ("text", lambda: check_text(files)), ("published numbers", check_numbers)):
        before = len(failures)
        try:
            check()
        except Exception as exc:  # a check that cannot run is a failure, not a pass
            fail("%s check crashed: %r" % (name, exc))
        print("%-18s %s" % (name, "ok" if len(failures) == before else "FAILED"))
    print("ALL REPOSITORY CHECKS PASSED" if not failures else "%d PROBLEM(S)" % len(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
