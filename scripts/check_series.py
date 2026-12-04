"""Check that patches/ is exactly the series recorded in patches/MANIFEST.json.

The manifest pins the upstream llama.cpp commit, the ordered patch files with their SHA-256, and the Git tree ID that
`git am --keep-cr` of the series on that commit produces. A release is built and gated from that tree, so a matching
manifest means the published patches are the gated source. Needs only git and Python 3; no GPU.

    python3 scripts/check_series.py [--src LLAMA_CPP_CLONE] [--update]

--src   an existing llama.cpp clone that contains the base commit (for example work/llama.cpp after scripts/build.sh);
        without it the base is fetched with a shallow clone of the upstream tag (network).
--update  rewrite MANIFEST.json from the current patches/ (after a deliberate change to the series); the series must
        still apply cleanly.
Exit status: 0 match, 1 mismatch or failure to apply, 2 usage or environment error.
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATCHES = ROOT / "patches"
MANIFEST = PATCHES / "MANIFEST.json"
IDENTITY = ["-c", "user.name=check-series", "-c", "user.email=check-series@localhost"]


def git(*args, cwd=None, check=True):
    # core.autocrlf off: patch 0003 carries a CRLF file, and Windows' default conversion would change the tree
    proc = subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=cwd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError("git %s failed (%d): %s" % (" ".join(args), proc.returncode, proc.stderr.strip()))
    return proc


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_patches():
    return [{"file": p.name, "sha256": sha256(p)} for p in sorted(PATCHES.glob("*.patch"))]


def series_tree(base, src, upstream, tag):
    """Apply patches/ to the base commit in a scratch checkout and return the resulting tree ID."""
    scratch = Path(tempfile.mkdtemp(prefix="check-series-"))
    work = scratch / "tree"
    added_worktree = False
    try:
        if src:
            git("-C", src, "cat-file", "-e", base + "^{commit}")
            git("-C", src, "worktree", "add", "--detach", str(work), base)
            added_worktree = True
        else:
            git("clone", "--quiet", "--depth", "1", "--branch", tag, upstream, str(work))
        head = git("-C", str(work), "rev-parse", "HEAD").stdout.strip()
        if head != base:
            raise RuntimeError("base checkout is %s, manifest wants %s" % (head, base))
        patches = [str(p) for p in sorted(PATCHES.glob("*.patch"))]
        proc = git("-C", str(work), *IDENTITY, "am", "--keep-cr", "--quiet", *patches, check=False)
        if proc.returncode != 0:
            raise RuntimeError("git am did not apply the series cleanly:\n" + (proc.stdout + proc.stderr).strip())
        return git("-C", str(work), "rev-parse", "HEAD^{tree}").stdout.strip()
    finally:
        if added_worktree:
            r = git("-C", src, "worktree", "remove", "--force", str(work), check=False)
            if r.returncode != 0:
                print("warning: could not remove the temporary worktree %s from %s: %s"
                      % (work, src, r.stderr.strip()), file=sys.stderr)
        # git writes read-only pack files, which Windows will not delete until they are made writable
        def make_writable(func, path, _exc):
            os.chmod(path, stat.S_IWRITE)
            func(path)
        shutil.rmtree(scratch, onerror=make_writable)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", help="existing llama.cpp clone containing the base commit")
    ap.add_argument("--update", action="store_true", help="rewrite MANIFEST.json from the current patches/")
    args = ap.parse_args(argv)
    if shutil.which("git") is None:
        print("git not found", file=sys.stderr)
        return 2
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print("cannot read %s: %s" % (MANIFEST, exc), file=sys.stderr)
        return 2
    base, tag, upstream = manifest["base_commit"], manifest["base_tag"], manifest["upstream"]

    have = current_patches()
    problems = []
    if not args.update:
        want = manifest["patches"]
        if [p["file"] for p in have] != [p["file"] for p in want]:
            problems.append("patch files differ from the manifest:\n  have %s\n  want %s"
                            % ([p["file"] for p in have], [p["file"] for p in want]))
        else:
            for h, w in zip(have, want):
                if h["sha256"] != w["sha256"]:
                    problems.append("%s: sha256 %s, manifest %s" % (h["file"], h["sha256"], w["sha256"]))
    try:
        tree = series_tree(base, args.src, upstream, tag)
    except RuntimeError as exc:
        print("FAIL: " + str(exc))
        return 1
    if args.update:
        manifest["patches"], manifest["tree"] = have, tree
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        print("updated %s: %d patches, tree %s" % (MANIFEST.relative_to(ROOT), len(have), tree))
        return 0
    if tree != manifest["tree"]:
        problems.append("series produces tree %s, manifest %s" % (tree, manifest["tree"]))
    for p in problems:
        print("FAIL: " + p)
    if problems:
        return 1
    print("OK: %d patches on %s (%s) produce tree %s" % (len(have), tag, base[:9], tree))
    return 0


if __name__ == "__main__":
    sys.exit(main())
