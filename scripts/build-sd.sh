#!/bin/bash
# Build stable-diffusion.cpp (text to image) against the Kepler ggml, so it runs on the GPU with the same
# CUDA 10.2 / sm_30 backend as llama.cpp. stable-diffusion.cpp needs no patches of its own: it is built in its
# upstream-ggml mode against an installed ggml, and its bundled ggml fork and own CUDA kernels are not built.
#
# One difference from build-whisper.sh: stable-diffusion.cpp requires GGML_MAX_NAME >= 160 (longer tensor names),
# and that value is part of ggml's binary interface. So this script builds a second copy of the same patched ggml
# with -DGGML_MAX_NAME=160 into WORK_DIR/ggml160; the libraries llama.cpp and whisper.cpp use are not touched.
#
# Usage: scripts/build-sd.sh [WORK_DIR] [CUDA_DIR]   (run build.sh first; CUDA_DIR defaults to the toolkit it used)
# Env: CLANG_VERSION (default 22), JOBS (default: nproc).
# Result: WORK_DIR/stable-diffusion.cpp/build/bin/sd-cli, loading WORK_DIR/ggml160/lib/libggml-cuda.so.
# Run on the GPU with --flash-attn off (this build has no flash attention), for example SD-Turbo:
#   sd-cli -m sd_turbo.safetensors -p "<prompt>" --steps 1 --cfg-scale 1.0 --type q8_0 --flash-attn off -o out.png
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(cd "${1:-work}" && pwd)
V=${CLANG_VERSION:-22}
JOBS=${JOBS:-$(nproc)}
UPSTREAM=https://github.com/leejet/stable-diffusion.cpp.git
COMMIT=6f3aac65c75655a78a07201433b9410a669f3040   # master, 2026-12-06 (the project has no version tags)
D=-DGGML_MAX_NAME=160

for t in clang-$V clang++-$V ld.lld-$V cmake ninja git; do
  command -v "$t" > /dev/null || { echo "missing tool: $t"; exit 2; }
done
LLAMA=$WORK/llama.cpp
[ -f "$LLAMA/build/CMakeCache.txt" ] || { echo "no Kepler build in $LLAMA/build (run scripts/build.sh first)"; exit 2; }
# the patched sources must be this repository's current series, so both ggml copies come from the same code
PSUM=$(cat "$HERE"/patches/*.patch | sha256sum | cut -d' ' -f1)
[ "$(cat "$LLAMA/.git/llama-cuda102-series" 2>/dev/null)" = "$PSUM" ] ||
  { echo "$LLAMA does not carry this repository's patch series (run scripts/build.sh first)"; exit 2; }
# CUDA 10.2: the toolkit build.sh used; a different CUDA_DIR argument is refused
BUILT_CUDA=$(sed -n 's/^CUDAToolkit_ROOT:[A-Z]*=//p' "$LLAMA/build/CMakeCache.txt")
[ -d "$BUILT_CUDA/lib64" ] || { echo "the CUDA toolkit build.sh used ('$BUILT_CUDA') is gone"; exit 2; }
CUDA_DIR=$(cd "${2:-$BUILT_CUDA}" && pwd -P)
[ "$CUDA_DIR" = "$(cd "$BUILT_CUDA" && pwd -P)" ] ||
  { echo "CUDA_DIR $CUDA_DIR is not the toolkit build.sh used ($BUILT_CUDA)"; exit 2; }
LD="--ld-path=$(command -v ld.lld-$V) -Wl,--disable-new-dtags"

# 1. the patched ggml again, with GGML_MAX_NAME=160 and otherwise build.sh's CUDA settings. llama.cpp's ggml/
#    does not configure on its own, so the whole tree is configured in a separate build dir and only the four
#    ggml libraries are built (the CUDA kernels are compiled again; about 10 minutes on 3 cores without a compiler cache).
GB=$WORK/ggml160-build; G=$WORK/ggml160
cmake -S "$LLAMA" -B "$GB" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang-$V -DCMAKE_CXX_COMPILER=clang++-$V \
  -DCMAKE_CUDA_COMPILER=clang++-$V -DCMAKE_CUDA_HOST_COMPILER=clang++-$V -DCUDAToolkit_ROOT="$CUDA_DIR" \
  -DCMAKE_CUDA_ARCHITECTURES=30 \
  -DCMAKE_C_FLAGS="$D" -DCMAKE_CXX_FLAGS="$D" \
  -DCMAKE_CUDA_FLAGS="--cuda-path=$CUDA_DIR --no-cuda-version-check -Wno-unknown-cuda-version $D" \
  -DCMAKE_EXE_LINKER_FLAGS="$LD" -DCMAKE_SHARED_LINKER_FLAGS="$LD" \
  -DGGML_CUDA=ON -DGGML_NATIVE=ON \
  -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_FA=OFF -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_NO_VMM=ON \
  -DLLAMA_BUILD_HTML=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > /dev/null
cmake --build "$GB" -j "$JOBS" --target ggml ggml-base ggml-cpu ggml-cuda
cmake --install "$GB/ggml" --prefix "$G" > /dev/null
[ -f "$G/lib/cmake/ggml/ggml-config.cmake" ] && [ -f "$G/lib/libggml-cuda.so" ] ||
  { echo "installing ggml into $G did not produce the CMake package and libggml-cuda.so"; exit 3; }

# 2. stable-diffusion.cpp at the pinned commit (no submodules: its ggml fork and third-party code are not used)
S=$WORK/stable-diffusion.cpp
if [ ! -d "$S/.git" ]; then
  git init -q "$S"
  git -C "$S" fetch --depth 1 "$UPSTREAM" "$COMMIT"
  git -C "$S" -c advice.detachedHead=false checkout -q FETCH_HEAD
fi
[ "$(git -C "$S" rev-parse HEAD)" = "$COMMIT" ] ||
  { echo "$S is not stable-diffusion.cpp $COMMIT. Delete it and run again."; exit 3; }

# 3. build in upstream-ggml + system-ggml mode against ggml160; its own sources need the same GGML_MAX_NAME, and
#    the private ggml headers come from the patched tree
cmake -S "$S" -B "$S/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang-$V -DCMAKE_CXX_COMPILER=clang++-$V -DCMAKE_C_FLAGS="$D" -DCMAKE_CXX_FLAGS="$D" \
  -DSD_USE_SYSTEM_GGML=ON -DSD_USE_UPSTREAM_GGML=ON -DSD_GGML_SOURCE_DIR="$LLAMA/ggml" \
  -Dggml_DIR="$G/lib/cmake/ggml" -DCMAKE_PREFIX_PATH="$G" -DCUDAToolkit_ROOT="$CUDA_DIR" \
  -DSD_CUDA=ON -DSD_WEBP=OFF -DSD_WEBM=OFF -DSD_OPENSSL=OFF -DSD_BUILD_PCH=OFF \
  -DCMAKE_BUILD_RPATH="$G/lib;$CUDA_DIR/lib64" \
  -DCMAKE_EXE_LINKER_FLAGS="$LD" -DCMAKE_SHARED_LINKER_FLAGS="$LD"
cmake --build "$S/build" -j "$JOBS" --target sd-cli

# 4. it must load the GGML_MAX_NAME=160 ggml-cuda and build.sh's CUDA libraries, not other copies on the system
links=$(ldd "$S/build/bin/sd-cli")
if echo "$links" | grep -q 'not found'; then echo "$links" | grep 'not found'; exit 4; fi
for l in libggml libggml-base libggml-cpu libggml-cuda; do
  p=$(echo "$links" | awk -v l="$l" '$1 ~ "^"l"\\.so" {print $3}')
  case "$p" in
    "$G/lib/$l.so."[0-9]*) ;;
    *) echo "sd-cli loads $l from '$p', not $G/lib"; exit 4;;
  esac
done
for c in libcudart libcublas; do
  p=$(echo "$links" | awk -v c="$c" '$1 ~ "^"c"\\." {print $3}')
  [ -n "$p" ] && [ "$(cd "$(dirname "$p")" && pwd -P)" = "$(cd "$CUDA_DIR/lib64" && pwd -P)" ] ||
    { echo "sd-cli loads $c from '$p', not $CUDA_DIR/lib64"; exit 4; }
done
echo "built: $S/build/bin/sd-cli (ggml from $G/lib, GGML_MAX_NAME=160)"
