#!/bin/bash
# Correctness and speed check of a build from scripts/build.sh, on the Kepler GPU.
#   1. test-backend-ops, CUDA0 vs CPU: MUL_MAT and MUL_MAT_ID (the ops the Kepler kernels change), plus the
#      convolution ops (IM2COL, CONV_2D); with FULL=1 every op (takes several minutes).
#   2. tools/mmvk-check: strict per-row checks of the Kepler matrix-vector kernels against an fp64 reference
#      (NaN-poisoned output, bitwise repeat, every row within 2e-5), plain and weights-buffer mode.
#   3. Optional: if MODEL=<path to a .gguf> is set, greedy text on the GPU vs the CPU, and llama-bench speed.
#   4. Optional: if WHISPER_MODEL=<path to a whisper ggml .bin> is set, whisper.cpp from scripts/build-whisper.sh
#      must transcribe its JFK sample clip on CUDA0 with the known sentence.
#   5. Optional: if SD_MODEL=<path to sd_turbo.safetensors> is set, stable-diffusion.cpp from scripts/build-sd.sh
#      must draw a one-step image on CUDA0 that matches the CPU's by PSNR (SD_MIN_PSNR, default 28 dB; takes ~1 min).
# Usage: scripts/test.sh [WORK_DIR] [CUDA_DIR]      (same arguments as build.sh)
#   scripts/test.sh --prompt-dispatch [WORK_DIR] [CUDA_DIR]
#      with MODEL=<path to a .gguf> and RESULTS_DIR=<new output directory> set:
#      run ONLY the prompt benchmark (scripts/bench-prompt-dispatch.py) against
#      this build; the exit status is the benchmark's.
# Exit status 0 only if every check passed.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd); V=${CLANG_VERSION:-22}
strip() { sed -r 's/\x1b\[[0-9;]*m//g'; }

if [ "${1:-}" = "--prompt-dispatch" ]; then
  shift   # the flag precedes the same [WORK_DIR] [CUDA_DIR] arguments as below
  set -e
  : "${MODEL:?--prompt-dispatch needs MODEL=<path to GGUF>}"
  : "${RESULTS_DIR:?--prompt-dispatch needs RESULTS_DIR=<new output directory>}"
  SRC=$(cd "${1:-work}/llama.cpp" && pwd -P)
  CUDA_DIR=$(cd "${2:-$HOME/cuda-10.2}" && pwd -P)
  B=$SRC/build/bin
  [ -f "$MODEL" ] || { echo "Missing model: $MODEL" >&2; exit 2; }
  [ -f "$SRC/build/CMakeCache.txt" ] && [ -x "$CUDA_DIR/bin/cuobjdump" ] || { echo "Missing candidate cache or CUDA cuobjdump" >&2; exit 2; }

  # Keep the measured probe alongside its trace and timing files.
  mkdir -p -- "$(dirname -- "$RESULTS_DIR")"
  mkdir -- "$RESULTS_DIR"
  PROBE="$RESULTS_DIR/prompt-dispatch"
  unset LD_PRELOAD GGML_BACKEND_PATH
  export LD_LIBRARY_PATH="$B:$CUDA_DIR/lib64"
  "clang++-$V" -O2 -std=c++17 "$HERE/tools/prompt-dispatch.cpp" -I"$SRC/include" -I"$SRC/ggml/include" \
    -L"$B" -Wl,--no-as-needed -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda \
    -Wl,-rpath-link,"$B" -Wl,-rpath-link,"$CUDA_DIR/lib64" -o "$PROBE"
  links=$(ldd "$PROBE")
  for name in llama ggml ggml-base ggml-cpu ggml-cuda; do
    resolved=$(sed -nE "s|^[[:space:]]*lib$name\\.so[^[:space:]]* => (.*) \\(0x[[:xdigit:]]+\\)$|\\1|p" <<< "$links")
    if ! [[ "$resolved" -ef "$B/lib$name.so" ]]; then
      echo "Unexpected lib$name resolution: $resolved" >&2
      exit 2
    fi
  done

  exec python3 "$HERE/scripts/bench-prompt-dispatch.py" \
    --model "$MODEL" --probe "$PROBE" --out "$RESULTS_DIR/run" --cmake-cache "$SRC/build/CMakeCache.txt" \
    --backend-library "$B/libggml-cuda.so" --cuobjdump "$CUDA_DIR/bin/cuobjdump"
fi

WORK=${1:-work}; CUDA_DIR=${2:-$HOME/cuda-10.2}
SRC=$(cd "$WORK/llama.cpp" && pwd); B=$SRC/build/bin
fail=0

echo "== 1. test-backend-ops (CUDA0 vs CPU)"
ops="MUL_MAT MUL_MAT_ID IM2COL CONV_2D"; [ -n "${FULL:-}" ] && ops=ALL
for op in $ops; do
  a=(-b CUDA0); [ "$op" != ALL ] && a+=(-o "$op")
  out=$("$B/test-backend-ops" "${a[@]}" 2>&1); rc=$?
  # test-backend-ops prints some messages without a newline, so they run into the next case's line: a case that does
  # not fit in memory prints only "failed to allocate tensors [CUDA0] " (no verdict), and an error detail such as
  # "[MUL_MAT] ERR = ... > ... " can precede a case. Start every "OP(" case on its own line before counting.
  out=$(printf '%s\n' "$out" | strip |
        sed -E 's/([^ ]) +([A-Z][A-Z0-9_]*\()/\1\n  \2/g; s/([^ ]) +([0-9]+\/[0-9]+ tests passed)$/\1\n  \2/')
  # Case lines: "  OP(params): [detail ]OK|FAIL", classified by the last word ("  Backend CUDA0: OK" has no "(" and is
  # not a case). A case too big for the card is either a standalone "failed to allocate ..." line (test mode) or a
  # FAIL case line that says so (the other printer); every other FAIL is a real failure.
  cases=$(echo "$out" | grep -E '^  [A-Za-z0-9_]+\(.*\): .*(OK|FAIL)$')
  ok=$(echo "$cases" | grep -cE 'OK$'); fails=$(echo "$cases" | grep -E 'FAIL$')
  # count the case-level message only: ggml also logs "...: failed to allocate CUDA0 buffer of size N" for the same case
  big=$(( $(echo "$out" | grep -E 'failed to allocate (weight )?tensors' | grep -cvE '^  [A-Za-z0-9_]+\(') + $(echo "$fails" | grep -c 'failed to allocate') ))
  bad=$(echo "$fails" | grep -cv -e 'failed to allocate' -e '^$')
  echo "$op: OK=$ok FAIL=$bad (cases too big for this card's memory: $big)"
  [ "$bad" -eq 0 ] || { fail=1; echo "$fails" | grep -v 'failed to allocate' | head -5; }
  # The run must reach its own summary ("  N/M tests passed", then "x/y backends passed"); a crash or a cut-off
  # log has neither. Its counts must agree with the lines counted above, and every failed case must be one that
  # did not fit in memory: test-backend-ops exits 1 for those too, so its exit status alone cannot decide.
  summary=$(echo "$out" | grep -oE '^  [0-9]+/[0-9]+ tests passed$' | tail -1)
  if [ -z "$summary" ] || ! echo "$out" | grep -qE '^[0-9]+/[0-9]+ backends passed$'; then
    fail=1; echo "  $op: no final summary from test-backend-ops (exit $rc); the run did not finish"
  else
    passed=$(echo "$summary" | grep -oE '[0-9]+' | head -1); total=$(echo "$summary" | grep -oE '[0-9]+' | sed -n 2p)
    if [ "$passed" -ne "$ok" ] || [ $((total - passed)) -ne $((bad + big)) ]; then
      fail=1; echo "  $op: summary says $summary, but the log shows OK=$ok FAIL=$((bad + big))"
    fi
    if [ "$rc" -ne 0 ] && [ "$bad" -ne 0 -o "$passed" -eq "$total" ]; then
      fail=1; echo "  $op: test-backend-ops exited $rc"
    fi
  fi
  if [ "$ok" -eq 0 ] && [ "$big" -eq 0 ]; then
    fail=1; echo "  $op produced 0 passing cases"
  fi
  echo "$out" | grep -qE 'GGML_ASSERT|Segmentation|Aborted' && { fail=1; echo "  $op run aborted"; }
done
echo "   (a tiny q4_1 / q5_1 MUL_MAT case occasionally fails by a hair with random inputs on any build; rerun it)"

echo "== 2. mmvk-check (strict Kepler kernel check)"
clang++-$V -O2 -std=c++17 "$HERE/tools/mmvk-check.cpp" -I"$SRC/ggml/include" -L"$B" \
  -lggml -lggml-base -lggml-cuda -Wl,-rpath,"$B" -Wl,-rpath,"$CUDA_DIR/lib64" \
  -Wl,-rpath-link,"$CUDA_DIR/lib64" -Wl,--disable-new-dtags -o "$B/mmvk-check" || { echo "mmvk-check build failed"; exit 1; }
NCT=$(grep -oE 'MMVK_NCOLS_TYPES: [A-Za-z0-9_,]+' "$SRC/ggml/src/ggml-cuda/mmvk.cu" | head -1 | cut -d' ' -f2)
# Without the multi-column type list the checker would quietly test single columns only.
[ -n "$NCT" ] || { fail=1; echo "  MMVK_NCOLS_TYPES not found in mmvk.cu: multi-column cases would be skipped"; }
# Every weight type the Kepler kernels handle; the release gate checks the same set, 597 cases per mode. A run that
# checks fewer cases (a type dropped, a crash after the summary) fails. Override only when the series changes.
want=${MMVK_EXPECT_CASES:-597}
for mode in "" --weights; do
  out=$(MMVK_CHECK_NCOLS="$NCT" MMVK_CHECK_TYPES=q4_K,q6_K,q8_0,q5_0,f16,q3_K,iq3_xxs,q5_K "$B/mmvk-check" $mode 2>&1); rc=$?
  echo "$out" | grep -E '^SUMMARY' || echo "  no SUMMARY line (crash?)"
  echo "$out" | grep -E '^FAIL' | head -5
  { [ $rc -eq 0 ] && echo "$out" | grep -qE "^SUMMARY [a-z]+: $want cases, 0 FAIL"; } ||
    { fail=1; echo "  mmvk-check ${mode:-plain}: needs exit 0 and 'SUMMARY ...: $want cases, 0 FAIL'"; }
done

if [ -n "${MODEL:-}" ]; then
  echo "== 3. model: $MODEL"
  P="The three primary colors are"
  g=$("$B/llama-completion" -m "$MODEL" -p "$P" -n 32 --temp 0 -c 1024 -ub 128 -ngl 99 -fa off -no-cnv 2>/dev/null); grc=$?
  c=$("$B/llama-completion" -m "$MODEL" -p "$P" -n 32 --temp 0 -c 1024 -ngl 0 -fa off -no-cnv 2>/dev/null); crc=$?
  [ "$grc" -eq 0 ] || { fail=1; echo "  GPU llama-completion exited $grc"; }
  [ "$crc" -eq 0 ] || { fail=1; echo "  CPU llama-completion exited $crc"; }
  g=$(printf '%s\n' "$g" | tr '\n' ' ' | tr -s ' ' | sed 's/^ //; s/ $//')
  c=$(printf '%s\n' "$c" | tr '\n' ' ' | tr -s ' ' | sed 's/^ //; s/ $//')
  echo "gpu: $g"; echo "cpu: $c"
  [ -n "$(echo "$g" | sed "s/$P//" | tr -d ' ')" ] || { echo "  no GPU text (does the model fit? try a smaller -c / -ub)"; fail=1; }
  if [ "$g" != "$c" ]; then
    fail=1; echo "  GPU and CPU greedy outputs differ"
  fi
  bench=("$B/llama-bench" -m "$MODEL" -ngl 99 -fa 0 -ub 128 -p 128 -n 64 -r 2)
  if [ -n "${RESULTS_DIR:-}" ]; then
    mkdir -p -- "$RESULTS_DIR" || exit 1
    bench=(python3 "$HERE/scripts/bench_telemetry.py" --out "$RESULTS_DIR/model.telemetry.jsonl" -- "${bench[@]}")
  fi
  if ! out=$("${bench[@]}" 2>&1); then
    echo "$out" >&2
    fail=1
  else
    echo "$out" | grep -E 'pp128|tg64'
    # both rows must be there: a run that printed only one of them did not measure the other
    { echo "$out" | grep -q 'pp128' && echo "$out" | grep -q 'tg64'; } || { fail=1; echo "  llama-bench: missing pp128 or tg64 row"; }
  fi
fi

if [ -n "${WHISPER_MODEL:-}" ]; then
  # 4. speech: whisper.cpp from scripts/build-whisper.sh transcribes its own 11 s sample clip on the GPU
  echo "== 4. whisper: $WHISPER_MODEL"
  WS=$(cd "$WORK" && pwd)/whisper.cpp; W=$WS/build/bin/whisper-cli
  if [ ! -x "$W" ]; then
    fail=1; echo "  $W missing (run scripts/build-whisper.sh)"
  else
    lib=$(ldd "$W" | awk '/libggml-cuda/ {print $3}')
    case "$lib" in "$(cd "$WORK" && pwd)/ggml/lib/libggml-cuda.so."[0-9]*) ;; *) fail=1; echo "  whisper-cli loads ggml-cuda from '$lib'";; esac
    # -nfa: this build has no flash attention; greedy decoding (-bs 1 -bo 1) as in the published timings
    t0=$(date +%s.%N); out=$("$W" -m "$WHISPER_MODEL" -f "$WS/samples/jfk.wav" -t 1 -nfa -bs 1 -bo 1 2>&1); rc=$?
    t1=$(date +%s.%N)
    text=$(echo "$out" | grep -E '^\[' | sed 's/^\[[^]]*\] *//' | tr '\n' ' ')
    echo "text: $text"; echo "wall: $(echo "$t1 $t0" | awk '{printf "%.2f", $1 - $2}') s (includes loading the model)"
    [ "$rc" -eq 0 ] || { fail=1; echo "  whisper-cli exited $rc"; }
    echo "$out" | grep -q 'using CUDA0 backend' || { fail=1; echo "  whisper-cli did not use the CUDA0 backend"; }
    echo "$text" | tr 'A-Z' 'a-z' | tr -cd 'a-z ' | tr -s ' ' | grep -q 'ask not what your country can do for you' ||
      { fail=1; echo "  transcript lacks the known sentence"; }
  fi
fi

if [ -n "${SD_MODEL:-}" ]; then
  # 5. images: stable-diffusion.cpp from scripts/build-sd.sh draws the same SD-Turbo image (one step, fixed seed)
  #    on CUDA0 and on the CPU; the two must agree to SD_MIN_PSNR dB. Both decode in tiles, so the comparison
  #    measures the GPU and not the tiling; exact pixels differ by float rounding.
  echo "== 5. stable-diffusion: $SD_MODEL"
  SDW=$(cd "$WORK" && pwd); SD=$SDW/stable-diffusion.cpp/build/bin/sd-cli
  if [ ! -x "$SD" ]; then
    fail=1; echo "  $SD missing (run scripts/build-sd.sh)"
  else
    lib=$(ldd "$SD" | awk '/libggml-cuda/ {print $3}')
    case "$lib" in "$SDW/ggml160/lib/libggml-cuda.so."[0-9]*) ;; *) fail=1; echo "  sd-cli loads ggml-cuda from '$lib'";; esac
    O=$(mktemp -d); sdfail=0
    sdargs=(-m "$SD_MODEL" -p "a photograph of a red vintage car parked on a cobblestone street, golden hour"
      --steps 1 --cfg-scale 1.0 -s 42 -W 512 -H 512 --sampling-method euler_a --type q8_0 --flash-attn off --vae-tiling)
    t0=$(date +%s.%N); "$SD" "${sdargs[@]}" --backend cuda0 -o "$O/gpu.png" > "$O/gpu.log" 2>&1; rc=$?
    t1=$(date +%s.%N)
    echo "GPU: $(echo "$t1 $t0" | awk '{printf "%.1f", $1 - $2}') s (includes loading the model)"
    [ "$rc" -eq 0 ] && [ -s "$O/gpu.png" ] || { sdfail=1; echo "  sd-cli on CUDA0 exited $rc"; tail -5 "$O/gpu.log"; }
    # only runs that use CUDA0 log it in info/warning lines (the CPU run lists the device at start-up only)
    grep -qE '^\[[IW]\] .*CUDA0' "$O/gpu.log" || { sdfail=1; echo "  sd-cli did not run on CUDA0"; }
    "$SD" "${sdargs[@]}" --backend cpu -t "${SD_THREADS:-3}" -o "$O/cpu.png" > "$O/cpu.log" 2>&1 ||
      { sdfail=1; echo "  sd-cli on the CPU failed"; tail -5 "$O/cpu.log"; }
    if [ -s "$O/gpu.png" ] && [ -s "$O/cpu.png" ]; then
      r=$(python3 "$HERE/scripts/png_psnr.py" "$O/gpu.png" "$O/cpu.png") || { sdfail=1; r="? ?"; }
      echo "GPU vs CPU: PSNR ${r% *} dB, mean |diff| ${r#* } of 255 (need >= ${SD_MIN_PSNR:-28})"
      # identical images (inf) mean both runs used the same backend: the GPU differs from the CPU by float rounding
      echo "${r% *}" | awk -v m="${SD_MIN_PSNR:-28}" '$1 != "inf" && $1 + 0 >= m {ok=1} END {exit !ok}' ||
        { sdfail=1; echo "  the GPU image is not close to the CPU image, or identical to it"; }
    fi
    if [ $sdfail -eq 0 ]; then rm -rf "$O"; else fail=1; echo "  images and logs kept in $O"; fi
  fi
fi

[ $fail -eq 0 ] && echo "ALL CHECKS PASSED" || echo "SOME CHECKS FAILED"
exit $fail
