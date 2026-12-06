# Build stable-diffusion.cpp (text to image) against the Kepler ggml on Windows, as scripts/build-sd.sh does on Linux:
# a second copy of the patched ggml from build.ps1, rebuilt with GGML_MAX_NAME=160 (stable-diffusion.cpp requires it,
# and it changes ggml's binary interface) into WORK_DIR\ggml160, then stable-diffusion.cpp at a pinned commit in its
# upstream-ggml mode. The DLLs llama.cpp and whisper.cpp use are not touched.
# Usage: scripts/build-sd.ps1 [WORK_DIR] [CUDA_DIR]   (run build.ps1 first; CUDA_DIR defaults to the toolkit it used)
# Env: JOBS, LLVM_DIR (default: C:\Program Files\LLVM\bin).
# Result: WORK_DIR\stable-diffusion.cpp\build\bin\sd-cli.exe, with the GGML_MAX_NAME=160 ggml DLLs copied beside it.
# Run it with CUDA_DIR\bin first on PATH and --flash-attn off, for example:
#   $env:Path = 'C:\cuda-10.2\bin;' + $env:Path
#   work\stable-diffusion.cpp\build\bin\sd-cli.exe -m sd_turbo.safetensors -p "<prompt>" --steps 1 --cfg-scale 1.0 `
#     --type q8_0 --flash-attn off -o out.png
param(
    [string]$WorkDir = '.\work',
    [string]$CudaDir = ''
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$work = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($WorkDir)
$llvm = if ($env:LLVM_DIR) { $env:LLVM_DIR } else { 'C:\Program Files\LLVM\bin' }
$llvm = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($llvm)
$jobs = if ($env:JOBS) { $env:JOBS } else { [Environment]::ProcessorCount }
$upstream = 'https://github.com/leejet/stable-diffusion.cpp.git'
$commit = '6f3aac65c75655a78a07201433b9410a669f3040'   # master, 2026-12-06 (the project has no version tags)
$maxName = '-DGGML_MAX_NAME=160'

foreach ($tool in @('git', 'cmake', 'ninja')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { Write-Output "missing tool: $tool"; exit 2 }
}
foreach ($t in @('clang.exe', 'clang++.exe', 'llvm-rc.exe', 'lld-link.exe')) {
    if (-not (Test-Path -LiteralPath (Join-Path $llvm $t))) { Write-Output "missing tool: $(Join-Path $llvm $t)"; exit 2 }
}
$llama = Join-Path $work 'llama.cpp'
$cache = Join-Path $llama 'build\CMakeCache.txt'
if (-not (Test-Path -LiteralPath $cache)) { Write-Output "no Kepler build in $llama\build (run scripts/build.ps1 first)"; exit 2 }

# the patched sources must be this repository's current series (same fingerprint as build.ps1 writes)
$sha = [System.Security.Cryptography.SHA256]::Create()
try {
    foreach ($patch in @(Get-ChildItem -LiteralPath (Join-Path $repo 'patches') -Filter '*.patch' -File | Sort-Object Name)) {
        $bytes = [System.IO.File]::ReadAllBytes($patch.FullName)
        [void]$sha.TransformBlock($bytes, 0, $bytes.Length, $bytes, 0)
    }
    [void]$sha.TransformFinalBlock([byte[]]@(), 0, 0)
    $patchSum = ([BitConverter]::ToString($sha.Hash)).Replace('-', '').ToLowerInvariant()
}
finally { $sha.Dispose() }
$marker = Join-Path $llama '.git\llama-cuda102-series'
$markedSum = if (Test-Path -LiteralPath $marker) { ([string](Get-Content -LiteralPath $marker -Raw)).Trim() } else { '' }
if ($markedSum -ne $patchSum) { Write-Output "$llama does not carry this repository's patch series (run scripts/build.ps1 first)"; exit 2 }

# build.ps1's configuration, read from its CMake cache
$entries = @{}
foreach ($line in Get-Content -LiteralPath $cache) {
    if ($line -match '^([A-Za-z_][A-Za-z0-9_]*):([A-Z]+)=(.*)$') { $entries[$Matches[1]] = @($Matches[2], $Matches[3]) }
}
# CUDA 10.2: the toolkit build.ps1 used; a different CUDA_DIR argument is refused
$builtCuda = if ($entries.ContainsKey('CUDAToolkit_ROOT')) { $entries['CUDAToolkit_ROOT'][1] } else { '' }
if (-not $builtCuda -or -not (Test-Path -LiteralPath (Join-Path $builtCuda 'bin'))) {
    Write-Output "the CUDA toolkit build.ps1 used ('$builtCuda') is gone"; exit 2
}
$builtCuda = (Resolve-Path -LiteralPath $builtCuda).Path
if (-not $CudaDir) { $CudaDir = $builtCuda }
$CudaDir = (Resolve-Path -LiteralPath $CudaDir).Path
if ($CudaDir.TrimEnd('\') -ne $builtCuda.TrimEnd('\')) {
    Write-Output "CUDA_DIR $CudaDir is not the toolkit build.ps1 used ($builtCuda)"; exit 2
}

# 1. the patched ggml again with GGML_MAX_NAME=160 and otherwise build.ps1's settings. llama.cpp's ggml\ does not
#    configure on its own, so the whole tree is configured in a separate build dir and only the ggml libraries are
#    built (the CUDA kernels are compiled again).
$copy = @('CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER', 'CMAKE_CUDA_COMPILER', 'CMAKE_CUDA_HOST_COMPILER', 'CMAKE_RC_COMPILER',
    'CUDAToolkit_ROOT', 'CMAKE_CUDA_ARCHITECTURES', 'CMAKE_LINKER_TYPE', 'CMAKE_C_COMPILER_LAUNCHER',
    'CMAKE_CXX_COMPILER_LAUNCHER', 'CMAKE_CUDA_COMPILER_LAUNCHER', 'GGML_CUDA', 'GGML_NATIVE', 'GGML_RPC',
    'GGML_CUDA_GRAPHS', 'GGML_CUDA_FA', 'GGML_CUDA_NCCL', 'GGML_CUDA_NO_VMM', 'GGML_CUDA_KEPLER_LEAN',
    'OpenMP_C_FLAGS', 'OpenMP_CXX_FLAGS', 'OpenMP_C_LIB_NAMES', 'OpenMP_CXX_LIB_NAMES', 'OpenMP_libomp_LIBRARY')
$flags = @{}
foreach ($f in @('CMAKE_C_FLAGS', 'CMAKE_CXX_FLAGS', 'CMAKE_CUDA_FLAGS')) {
    $old = if ($entries.ContainsKey($f)) { $entries[$f][1] } else { '' }
    $flags[$f] = ("$old $maxName").Trim()
}
$gb = Join-Path $work 'ggml160-build'
$ggml = Join-Path $work 'ggml160'
$cmakeArgs = @('-S', $llama, '-B', $gb, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release')
foreach ($name in $copy) {
    if ($entries.ContainsKey($name)) { $cmakeArgs += "-D${name}:$($entries[$name][0])=$($entries[$name][1])" }
}
foreach ($f in $flags.Keys) { $cmakeArgs += "-D${f}=$($flags[$f])" }
$cmakeArgs += @('-DLLAMA_BUILD_HTML=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF', '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_TESTS=OFF',
    '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_TOOLS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF')
& cmake @cmakeArgs | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& cmake --build $gb -j $jobs --target ggml ggml-base ggml-cpu ggml-cuda
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& cmake --install (Join-Path $gb 'ggml') --prefix $ggml | Out-Null
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$ggmlConfig = Join-Path $ggml 'lib\cmake\ggml'
if (-not (Test-Path -LiteralPath (Join-Path $ggmlConfig 'ggml-config.cmake')) -or -not (Test-Path -LiteralPath (Join-Path $ggml 'bin\ggml-cuda.dll'))) {
    Write-Output "installing ggml into $ggml did not produce the CMake package and ggml-cuda.dll"; exit 3
}

# 2. stable-diffusion.cpp at the pinned commit (no submodules: its ggml fork and third-party code are not used)
$src = Join-Path $work 'stable-diffusion.cpp'
if (-not (Test-Path -LiteralPath (Join-Path $src '.git'))) {
    & git -c core.autocrlf=false init -q $src
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & git -C $src config core.autocrlf false
    & git -C $src fetch --depth 1 $upstream $commit
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & git -C $src -c advice.detachedHead=false checkout -q FETCH_HEAD
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$head = & git -C $src rev-parse HEAD
if ($head -ne $commit) { Write-Output "$src is not stable-diffusion.cpp $commit. Delete it and run again."; exit 3 }

# 3. build in upstream-ggml + system-ggml mode against ggml160; its own sources need the same GGML_MAX_NAME, and the
#    private ggml headers come from the patched tree
$build = Join-Path $src 'build'
$slash = { param($p) $p -replace '\\', '/' }
$sdArgs = @(
    '-S', $src, '-B', $build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
    "-DCMAKE_C_COMPILER=$(& $slash (Join-Path $llvm 'clang.exe'))",
    "-DCMAKE_CXX_COMPILER=$(& $slash (Join-Path $llvm 'clang++.exe'))",
    "-DCMAKE_RC_COMPILER=$(& $slash (Join-Path $llvm 'llvm-rc.exe'))", '-DCMAKE_LINKER_TYPE=LLD',
    "-DCMAKE_C_FLAGS=$($flags['CMAKE_C_FLAGS'])", "-DCMAKE_CXX_FLAGS=$($flags['CMAKE_CXX_FLAGS'])",
    '-DSD_USE_SYSTEM_GGML=ON', '-DSD_USE_UPSTREAM_GGML=ON', "-DSD_GGML_SOURCE_DIR=$(& $slash (Join-Path $llama 'ggml'))",
    "-Dggml_DIR=$(& $slash $ggmlConfig)", "-DCMAKE_PREFIX_PATH=$(& $slash $ggml)", "-DCUDAToolkit_ROOT=$(& $slash $CudaDir)",
    '-DSD_CUDA=ON', '-DSD_WEBP=OFF', '-DSD_WEBM=OFF', '-DSD_OPENSSL=OFF', '-DSD_BUILD_PCH=OFF'
)
& cmake @sdArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& cmake --build $build -j $jobs --target sd-cli
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 4. Windows loads DLLs from the executable's folder first: put the GGML_MAX_NAME=160 DLLs there, and check that the
#    ggml-cuda.dll beside sd-cli.exe is the one built above (not build.ps1's, whose ABI differs)
$bin = Join-Path $build 'bin'
foreach ($d in @(Get-ChildItem -LiteralPath (Join-Path $ggml 'bin') -Filter 'ggml*.dll' -File)) {
    Copy-Item -LiteralPath $d.FullName -Destination (Join-Path $bin $d.Name) -Force
}
$want = (Get-FileHash -LiteralPath (Join-Path $gb 'bin\ggml-cuda.dll') -Algorithm SHA256).Hash
$have = (Get-FileHash -LiteralPath (Join-Path $bin 'ggml-cuda.dll') -Algorithm SHA256 -ErrorAction SilentlyContinue).Hash
if (-not $want -or $want -ne $have) { Write-Output "ggml-cuda.dll beside sd-cli.exe differs from $gb\bin\ggml-cuda.dll"; exit 4 }
Write-Output "built: $(Join-Path $bin 'sd-cli.exe') (ggml DLLs from $ggml\bin, GGML_MAX_NAME=160; run with $CudaDir\bin on PATH)"
