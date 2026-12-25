param([string]$RepoRoot = "")

# Download and unpack the NVIDIA CUDA 12.5 runtime DLLs that llama.cpp's CUDA backend needs.
# Usage (from the project root):
#   powershell -ExecutionPolicy Bypass -File scripts/setup_cuda_runtime.ps1

$ErrorActionPreference = "Stop"
# 默认把脚本所在目录的上一级（项目根目录）作为安装位置。
if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = Split-Path -Parent $PSScriptRoot
}
$cuda = Join-Path $RepoRoot "cuda125"
New-Item -ItemType Directory -Force -Path $cuda | Out-Null

# NVIDIA 官方 Windows 压缩包及各自的 SHA256；下面的循环会逐个校验。
$items = @(
    [pscustomobject]@{
        Name   = "cudart.zip"
        Url    = "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.5.82-archive.zip"
        Sha256 = "079dd4349ee536a80308bfeb745a75b729d3957a430dd1cd0051bbd26fe4007e"
    },
    [pscustomobject]@{
        Name   = "cublas.zip"
        Url    = "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-12.5.3.2-archive.zip"
        Sha256 = "d3628039eb3d39ba9fe6a5350447b10483dd13d5973b5e4cde1d3e917d457d01"
    }
)

foreach ($item in $items) {
    $zip = Join-Path $cuda $item.Name
    # 已经下载过的 zip 不重复下载，但仍会在下面校验哈希。
    if (-not (Test-Path -LiteralPath $zip)) {
        Write-Host "Downloading $($item.Name) ..."
        $ProgressPreference = "SilentlyContinue"
        Invoke-WebRequest -Uri $item.Url -OutFile $zip
    }
    # 防止下载不完整或被替换；哈希不符时直接停止，而不是安装一个坏的 DLL。
    $hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
    if ($hash -ne $item.Sha256) {
        throw "SHA256 mismatch for $zip`nExpected: $($item.Sha256)`nActual:   $hash"
    }
    Write-Host "SHA256 OK: $($item.Name)"
}

$archives = @(
    @{ Archive = "cudart.zip"; Folder = "cudart" },
    @{ Archive = "cublas.zip"; Folder = "cublas" }
)
foreach ($a in $archives) {
    $target = Join-Path $cuda $a.Folder
    # 每个 zip 解压到独立子目录；已存在则跳过。
    if (-not (Test-Path -LiteralPath $target)) {
        Write-Host "Extracting $($a.Archive) ..."
        Expand-Archive -LiteralPath (Join-Path $cuda $a.Archive) -DestinationPath $target -Force
    }
}

# 至少要有 cudart、cublas、cublasLt 三个 DLL，llama.cpp 的 CUDA 后端才能加载。
$dlls = @(Get-ChildItem -LiteralPath $cuda -Recurse -File -Include cudart64_12.dll,cublas64_12.dll,cublasLt64_12.dll)
$dlls | ForEach-Object { Write-Host $_.FullName }
if ($dlls.Count -lt 3) {
    throw "Expected cudart64_12.dll, cublas64_12.dll and cublasLt64_12.dll under $cuda"
}

Write-Host ""
Write-Host "CUDA runtime is ready under $cuda."
Write-Host "Next: install the CUDA 12.5 llama-cpp-python wheel, then run ask.py."
Write-Host "See docs/GPU_SETUP.md for the exact command and verification."
