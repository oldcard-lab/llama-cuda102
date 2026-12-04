#!/bin/bash
# Fixture test of scripts/test.sh's test-backend-ops verdict, no GPU needed: a fake test-backend-ops prints the real
# line formats of llama.cpp's tests/test-backend-ops.cpp (console printer: "  OP(params): [detail ]OK|FAIL", then
# "  N/M tests passed", "  Backend CUDA0: OK|FAIL", "x/y backends passed"). Exit 0 when every verdict is right.
# Usage: tests/test-sh-verdicts.sh        (run by scripts/check_repo.py)
HERE=$(cd "$(dirname "$0")/.." && pwd); T=$HERE/scripts/test.sh
ROOT=$(mktemp -d); trap 'rm -rf "$ROOT"' EXIT
B=$ROOT/work/llama.cpp/build/bin; mkdir -p "$B"
bad=0
run() { # name, expected (pass|fail), body of the fake test-backend-ops
  printf '#!/bin/bash\n%s\n' "$3" > "$B/test-backend-ops"; chmod +x "$B/test-backend-ops"
  out=$(cd "$ROOT" && FULL= bash "$T" work "$ROOT/no-cuda" 2>&1 | sed -n '/== 1\./,/== 2\./p' | grep -v '^== 2')
  if echo "$out" | grep -qE 'FAIL=[1-9]|did not finish|but the log shows|exited [1-9]|0 passing|aborted'; then
    got=fail; else got=pass; fi
  if [ "$got" = "$2" ]; then echo "ok   $1"; else echo "BAD  $1: expected $2, got $got"; echo "$out" | sed 's/^/     /'; bad=1; fi
}
END_OK='echo "  Backend CUDA0: OK"; echo "2/2 backends passed"; echo OK'
END_FAIL='echo "  Backend CUDA0: FAIL"; echo "1/2 backends passed"; echo FAIL'
run "complete pass"       pass 'for i in 1 2 3; do echo "  MUL_MAT(type_a=q4_K,n=$i): OK"; done; echo "  3/3 tests passed"; '"$END_OK"'; exit 0'
run "cut-off log"         fail 'for i in 1 2 3; do echo "  MUL_MAT(type_a=q4_K,n=$i): OK"; done; exit 0'
run "failures only oom"   pass 'echo "  MUL_MAT(n=1): OK"; echo "  MUL_MAT(n=2): failed to allocate tensors [CUDA0] FAIL"; echo "  1/2 tests passed"; '"$END_FAIL"'; exit 1'
run "wrong result"        fail 'echo "  MUL_MAT(n=1): OK"; echo "  MUL_MAT(n=2): [MUL_MAT] ERR = 0.120000000 > 0.000500000 FAIL"; echo "  1/2 tests passed"; '"$END_FAIL"'; exit 1'
run "NaN in output"       fail 'echo "  MUL_MAT(n=1): [MUL_MAT] NaN at index 3 (CUDA0=nan CPU=1.000000) FAIL"; echo "  MUL_MAT(n=2): OK"; echo "  1/2 tests passed"; '"$END_FAIL"'; exit 1'
run "summary disagrees"   fail 'echo "  MUL_MAT(n=1): OK"; echo "  5/9 tests passed"; '"$END_OK"'; exit 0'
run "crash after a pass"  fail 'echo "  MUL_MAT(n=1): OK"; echo "Segmentation fault"; exit 139'
# test mode (what scripts/test.sh runs) prints these without a newline, so they run into the next case's line
run "oom glued, test mode" pass 'echo "  MUL_MAT(n=1): OK"; printf "failed to allocate tensors [CUDA0] "; echo "  MUL_MAT(n=3): OK"; printf "failed to allocate weight tensors [CUDA0] "; echo "  MUL_MAT(n=4): OK"; echo "  3/5 tests passed"; '"$END_FAIL"'; exit 1'
run "ERR glued, test mode" fail 'echo "  MUL_MAT(n=1): OK"; printf "[MUL_MAT] ERR = 0.120000000 > 0.000500000 "; echo "  MUL_MAT(n=2): FAIL"; echo "  1/2 tests passed"; '"$END_FAIL"'; exit 1'
run "oom glued, unsupported" pass 'echo "  MUL_MAT(n=1): not supported [CUDA0]"; echo "  MUL_MAT(n=2): OK"; printf "failed to allocate tensors [CUDA0] "; echo "  1/2 tests passed"; '"$END_FAIL"'; exit 1'  # unsupported cases are not counted
run "nothing supported"   fail 'echo "  MUL_MAT(n=1): not supported [CUDA0]"; echo "  0/0 tests passed"; '"$END_OK"'; exit 0'
exit $bad
