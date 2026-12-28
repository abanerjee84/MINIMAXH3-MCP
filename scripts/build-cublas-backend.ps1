param(
    [string]$CudaRoot = $env:CUDA_PATH,
    [ValidateRange(1, 16)][int]$Jobs = 2
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$vendor = Join-Path $root 'vendor'
$revision = '26f3353cd91d165d3668419079b8e79e33454747'
$source = Join-Path $vendor "ggml-$revision"
$build = Join-Path $vendor 'ggml-sm86-cublas'
$stock = Join-Path $vendor 'sd-cpp'
$bundle = Join-Path $vendor 'sd-cpp-cublas-sm86'

if (!$CudaRoot) {
    $CudaRoot = Split-Path -Parent (Split-Path -Parent (Get-Command nvcc.exe).Source)
}
$nvcc = Join-Path $CudaRoot 'bin/nvcc.exe'
$cudaBin = Join-Path $CudaRoot 'bin/x64'
foreach ($file in @($nvcc, (Join-Path $stock 'sd-server.exe'),
                   (Join-Path $cudaBin 'cublas64_13.dll'), (Join-Path $cudaBin 'cublasLt64_13.dll'))) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Required file missing: $file" }
}

Get-Command cmake.exe, ninja.exe | Out-Null
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vcvars = $null
if (Test-Path -LiteralPath $vswhere) {
    $vs = & $vswhere -latest -prerelease -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vs) { $vcvars = Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat' }
}
if (!$vcvars) {
    $compiler = Get-Command cl.exe -ErrorAction SilentlyContinue
    if ($compiler) {
        $directory = (Get-Item -LiteralPath $compiler.Source).Directory
        while ($directory -and !$vcvars) {
            $candidate = Join-Path $directory.FullName 'VC/Auxiliary/Build/vcvars64.bat'
            if (Test-Path -LiteralPath $candidate -PathType Leaf) { $vcvars = $candidate }
            $directory = $directory.Parent
        }
    }
}
if (!$vcvars) { throw 'Install the Visual Studio C++ build tools before compiling the CUDA backend.' }

New-Item -ItemType Directory -Path $vendor, $build, $bundle -Force | Out-Null
if (!(Test-Path -LiteralPath (Join-Path $source 'CMakeLists.txt'))) {
    $archive = Join-Path $vendor 'h3-ggml-src.tar.gz'
    & curl.exe --fail --location --retry 2 --output $archive "https://codeload.github.com/leejet/ggml/tar.gz/$revision"
    if ($LASTEXITCODE -ne 0) { throw 'Could not download the pinned GGML source.' }
    & tar.exe -xf $archive -C $vendor
    if ($LASTEXITCODE -ne 0) { throw 'Could not unpack the pinned GGML source.' }
}

$batch = Join-Path $build 'build-cublas.cmd'
@"
@echo off
call "$vcvars" >NUL
if errorlevel 1 exit /b 1
set "CUDA_VISIBLE_DEVICES=-1"
cmake -S "$source" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$nvcc" -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_FLAGS="--threads 1" -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=OFF -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FORCE_CUBLAS=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF
if errorlevel 1 exit /b 1
cmake --build "$build" --target ggml-cuda --parallel $Jobs
"@ | Set-Content -LiteralPath $batch -Encoding ascii
& $env:ComSpec /d /c $batch
if ($LASTEXITCODE -ne 0) { throw 'The CUDA backend build failed.' }

Get-ChildItem -LiteralPath $stock -File |
    Where-Object { $_.Extension -in '.exe', '.dll' -and $_.Name -ne 'ggml-cuda.dll' } |
    ForEach-Object {
        $link = Join-Path $bundle $_.Name
        if (!(Test-Path -LiteralPath $link)) {
            New-Item -ItemType HardLink -Path $link -Target $_.FullName | Out-Null
        }
    }
$cudaBackend = Join-Path $build 'bin/ggml-cuda.dll'
$publishedBackend = Join-Path $bundle 'ggml-cuda.dll'
if (!(Test-Path -LiteralPath $publishedBackend) -or
    (Get-FileHash -LiteralPath $cudaBackend).Hash -ne (Get-FileHash -LiteralPath $publishedBackend).Hash) {
    Copy-Item -LiteralPath $cudaBackend -Destination $publishedBackend
}
foreach ($name in @('cublas64_13.dll', 'cublasLt64_13.dll')) {
    if (!(Test-Path -LiteralPath (Join-Path $bundle $name))) {
        Copy-Item -LiteralPath (Join-Path $cudaBin $name) -Destination $bundle
    }
}
Write-Output (Join-Path $bundle 'sd-server.exe')
