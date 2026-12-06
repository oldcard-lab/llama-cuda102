# Build whisper.cpp v1.9.5 (speech to text) against the Kepler ggml from scripts/build.ps1, so it runs on the GPU
# with the same CUDA 10.2 / sm_30 backend. whisper.cpp needs no patches of its own; its bundled ggml is not built.
# Usage: scripts/build-whisper.ps1 [WORK_DIR] [CUDA_DIR]   (run build.ps1 first; CUDA_DIR defaults to the toolkit it used)
# Env: JOBS, LLVM_DIR (default: C:\Program Files\LLVM\bin).
# Result: WORK_DIR\whisper.cpp\build\bin\whisper-cli.exe (and whisper-bench.exe), with the Kepler ggml DLLs copied
# beside it. Run it with CUDA_DIR\bin first on PATH (cudart64_102.dll, cublas64_10.dll) and -nfa, for example:
#   $env:Path = 'C:\cuda-10.2\bin;' + $env:Path; work\whisper.cpp\build\bin\whisper-cli.exe -m <model> -f <16 kHz wav> -nfa
param(
    [string]$WorkDir = '.\work',
    [string]$CudaDir = ''
)

$ErrorActionPreference = 'Stop'
$work = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($WorkDir)
$llvm = if ($env:LLVM_DIR) { $env:LLVM_DIR } else { 'C:\Program Files\LLVM\bin' }
$llvm = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($llvm)
$jobs = if ($env:JOBS) { $env:JOBS } else { [Environment]::ProcessorCount }
$upstream = 'https://github.com/ggml-org/whisper.cpp.git'
$tag = 'v1.9.5'
$commit = 'd1be6fde11ac6e0407606b4e42fe72d34add8037'

foreach ($tool in @('git', 'cmake', 'ninja')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { Write-Output "missing tool: $tool"; exit 2 }
}
foreach ($t in @('clang.exe', 'clang++.exe', 'llvm-rc.exe', 'lld-link.exe')) {
    if (-not (Test-Path -LiteralPath (Join-Path $llvm $t))) { Write-Output "missing tool: $(Join-Path $llvm $t)"; exit 2 }
}
$llamaBuild = Join-Path $work 'llama.cpp\build'
$llamaCuda = Join-Path $llamaBuild 'bin\ggml-cuda.dll'
$cache = Join-Path $llamaBuild 'CMakeCache.txt'
if (-not (Test-Path -LiteralPath $llamaCuda) -or -not (Test-Path -LiteralPath (Join-Path $llamaBuild 'ggml\cmake_install.cmake'))) {
    Write-Output "no Kepler build in $llamaBuild (run scripts/build.ps1 first)"; exit 2
}

# CUDA 10.2: the toolkit build.ps1 used; a different CUDA_DIR argument is refused
$builtCuda = (Select-String -LiteralPath $cache -Pattern '^CUDAToolkit_ROOT:[A-Z]*=(.*)$' | Select-Object -First 1).Matches.Groups[1].Value
if (-not $builtCuda -or -not (Test-Path -LiteralPath (Join-Path $builtCuda 'bin'))) {
    Write-Output "the CUDA toolkit build.ps1 used ('$builtCuda') is gone"; exit 2
}
$builtCuda = (Resolve-Path -LiteralPath $builtCuda).Path
if (-not $CudaDir) { $CudaDir = $builtCuda }
$CudaDir = (Resolve-Path -LiteralPath $CudaDir).Path
if ($CudaDir.TrimEnd('\') -ne $builtCuda.TrimEnd('\')) {
    Write-Output "CUDA_DIR $CudaDir is not the toolkit build.ps1 used ($builtCuda)"; exit 2
}

# 1. install only the ggml part of the llama.cpp build (headers, libraries, CMake package) into WORK_DIR\ggml
$ggml = Join-Path $work 'ggml'
& cmake --install (Join-Path $llamaBuild 'ggml') --prefix $ggml | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$ggmlConfig = Join-Path $ggml 'lib\cmake\ggml'
if (-not (Test-Path -LiteralPath (Join-Path $ggmlConfig 'ggml-config.cmake')) -or -not (Test-Path -LiteralPath (Join-Path $ggml 'bin\ggml-cuda.dll'))) {
    Write-Output "installing ggml into $ggml did not produce the CMake package and ggml-cuda.dll"; exit 3
}

# 2. whisper.cpp at the pinned commit
$src = Join-Path $work 'whisper.cpp'
if (-not (Test-Path -LiteralPath (Join-Path $src '.git'))) {
    & git -c core.autocrlf=false clone --branch $tag --depth 1 $upstream $src
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$head = & git -C $src rev-parse HEAD
if ($head -ne $commit) { Write-Output "$src is not whisper.cpp $tag ($commit). Delete it and run again."; exit 3 }

# 3. build against that ggml (not the copy bundled with whisper.cpp)
$build = Join-Path $src 'build'
$slash = { param($p) $p -replace '\\', '/' }
$cmakeArgs = @(
    '-S', $src, '-B', $build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
    "-DCMAKE_C_COMPILER=$(& $slash (Join-Path $llvm 'clang.exe'))",
    "-DCMAKE_CXX_COMPILER=$(& $slash (Join-Path $llvm 'clang++.exe'))",
    "-DCMAKE_RC_COMPILER=$(& $slash (Join-Path $llvm 'llvm-rc.exe'))", '-DCMAKE_LINKER_TYPE=LLD',
    '-DWHISPER_USE_SYSTEM_GGML=ON', "-Dggml_DIR=$(& $slash $ggmlConfig)", "-DCMAKE_PREFIX_PATH=$(& $slash $ggml)",
    "-DCUDAToolkit_ROOT=$(& $slash $CudaDir)",
    '-DWHISPER_BUILD_TESTS=OFF', '-DWHISPER_BUILD_EXAMPLES=ON', '-DWHISPER_SDL2=OFF'
)
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& cmake --build $build -j $jobs --target whisper-cli whisper-bench
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 4. Windows loads DLLs from the executable's folder first: put the Kepler ggml DLLs there, and check that the
#    ggml-cuda.dll beside whisper-cli.exe is the one build.ps1 built
$bin = Join-Path $build 'bin'
$dlls = @(Get-ChildItem -LiteralPath (Join-Path $ggml 'bin') -Filter 'ggml*.dll' -File)
foreach ($d in $dlls) { Copy-Item -LiteralPath $d.FullName -Destination (Join-Path $bin $d.Name) -Force }
$want = (Get-FileHash -LiteralPath $llamaCuda -Algorithm SHA256).Hash
$have = (Get-FileHash -LiteralPath (Join-Path $bin 'ggml-cuda.dll') -Algorithm SHA256).Hash
if ($want -ne $have) { Write-Output "ggml-cuda.dll beside whisper-cli.exe differs from $llamaCuda"; exit 4 }
Write-Output "built: $(Join-Path $bin 'whisper-cli.exe') (ggml DLLs from $ggml\bin; run with $CudaDir\bin on PATH)"
