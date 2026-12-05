#!/bin/bash
# Build whisper.cpp v1.9.5 (speech to text) against the Kepler ggml from scripts/build.sh, so it runs on the GPU
# with the same CUDA 10.2 / sm_30 backend. whisper.cpp needs no patches of its own: it uses ggml through the
# library interface, and its bundled ggml is not built.
#
# Usage: scripts/build-whisper.sh [WORK_DIR] [CUDA_DIR]   (run build.sh first; CUDA_DIR defaults to the toolkit it used)
# Env: CLANG_VERSION (default 22), JOBS (default: nproc).
# Result: WORK_DIR/whisper.cpp/build/bin/whisper-cli (and whisper-bench), loading WORK_DIR/ggml/lib/libggml-cuda.so.
# Models: WORK_DIR/whisper.cpp/models/download-ggml-model.sh small.en (or base.en, large-v3-turbo-q5_0, ...).
# Run on the GPU with -nfa (this build has no flash attention), for example:
#   WORK_DIR/whisper.cpp/build/bin/whisper-cli -m <model> -f <16 kHz wav> -nfa
set -eu
WORK=$(cd "${1:-work}" && pwd)
V=${CLANG_VERSION:-22}
JOBS=${JOBS:-$(nproc)}
UPSTREAM=https://github.com/ggml-org/whisper.cpp.git
TAG=v1.9.5
COMMIT=d1be6fde11ac6e0407606b4e42fe72d34add8037

for t in clang-$V clang++-$V ld.lld-$V cmake ninja git; do
  command -v "$t" > /dev/null || { echo "missing tool: $t"; exit 2; }
done
LLAMA=$WORK/llama.cpp
[ -f "$LLAMA/build/bin/libggml-cuda.so" ] && [ -f "$LLAMA/build/ggml/cmake_install.cmake" ] ||
  { echo "no Kepler build in $LLAMA/build (run scripts/build.sh first)"; exit 2; }
# CUDA 10.2: the toolkit build.sh used (the installed ggml libraries carry no RPATH, so whisper-cli's own RPATH must
# point at the same CUDA libraries); a different CUDA_DIR argument is refused
BUILT_CUDA=$(sed -n 's/^CUDAToolkit_ROOT:[A-Z]*=//p' "$LLAMA/build/CMakeCache.txt")
[ -d "$BUILT_CUDA/lib64" ] || { echo "the CUDA toolkit build.sh used ('$BUILT_CUDA') is gone"; exit 2; }
CUDA_DIR=$(cd "${2:-$BUILT_CUDA}" && pwd -P)
[ "$CUDA_DIR" = "$(cd "$BUILT_CUDA" && pwd -P)" ] ||
  { echo "CUDA_DIR $CUDA_DIR is not the toolkit build.sh used ($BUILT_CUDA)"; exit 2; }

# 1. install only the ggml part of the llama.cpp build (headers, libraries, CMake package) into WORK_DIR/ggml
G=$WORK/ggml
cmake --install "$LLAMA/build/ggml" --prefix "$G" > /dev/null
[ -f "$G/lib/cmake/ggml/ggml-config.cmake" ] && [ -f "$G/lib/libggml-cuda.so" ] ||
  { echo "installing ggml into $G did not produce the CMake package and libggml-cuda.so"; exit 3; }

# 2. whisper.cpp at the pinned commit
S=$WORK/whisper.cpp
if [ ! -d "$S/.git" ]; then
  git clone --branch "$TAG" --depth 1 "$UPSTREAM" "$S"
fi
[ "$(git -C "$S" rev-parse HEAD)" = "$COMMIT" ] ||
  { echo "$S is not whisper.cpp $TAG ($COMMIT). Delete it and run again."; exit 3; }

# 3. build against that ggml (not the copy bundled with whisper.cpp)
cmake -S "$S" -B "$S/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang-$V -DCMAKE_CXX_COMPILER=clang++-$V \
  -DWHISPER_USE_SYSTEM_GGML=ON -Dggml_DIR="$G/lib/cmake/ggml" -DCMAKE_PREFIX_PATH="$G" \
  -DCMAKE_BUILD_RPATH="$G/lib;$CUDA_DIR/lib64" \
  -DCMAKE_EXE_LINKER_FLAGS="--ld-path=$(command -v ld.lld-$V) -Wl,--disable-new-dtags" \
  -DCMAKE_SHARED_LINKER_FLAGS="--ld-path=$(command -v ld.lld-$V) -Wl,--disable-new-dtags" \
  -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=ON -DWHISPER_SDL2=OFF
cmake --build "$S/build" -j "$JOBS" --target whisper-cli whisper-bench

# 4. it must load the Kepler ggml-cuda and build.sh's CUDA libraries, not other copies on the system
links=$(ldd "$S/build/bin/whisper-cli")
if echo "$links" | grep -q 'not found'; then echo "$links" | grep 'not found'; exit 4; fi
lib=$(echo "$links" | awk '/libggml-cuda/ {print $3}')
case "$lib" in
  "$G/lib/libggml-cuda.so."[0-9]*) ;;
  *) echo "whisper-cli loads ggml-cuda from '$lib', not $G/lib"; exit 4;;
esac
for c in libcudart libcublas; do
  p=$(echo "$links" | awk -v c="$c" '$1 ~ "^"c"\\." {print $3}')
  [ -n "$p" ] && [ "$(cd "$(dirname "$p")" && pwd -P)" = "$(cd "$CUDA_DIR/lib64" && pwd -P)" ] ||
    { echo "whisper-cli loads $c from '$p', not $CUDA_DIR/lib64"; exit 4; }
done
echo "built: $S/build/bin/whisper-cli (ggml-cuda from $G/lib)"
