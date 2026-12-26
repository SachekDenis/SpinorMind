<#
.SYNOPSIS
    One-command clean build script for SpinorMind V6.3 engines (CPU AVX-512-VNNI / AVX2-INT8 + CUDA sm_89 + V5 Physical Emulator).
.EXAMPLE
    .\engine\build.ps1                # Builds CPU (AVX-512-VNNI) + GPU + V5 Emulator into .\bin\
    .\engine\build.ps1 -CpuOnly       # Builds only CPU engines (no CUDA required)
    .\engine\build.ps1 -CpuOnly -Avx2 # Builds AVX2-INT8 CPU engine for AVX2-only laptops (Intel Core / Ryzen 1000-5000)
#>
param(
    [switch]$CpuOnly,
    [switch]$Avx2,
    [string]$CudaArch = "sm_89",
    [string]$VcVars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$BinDir = Join-Path $RepoRoot "bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

if (-not (Test-Path $VcVars)) {
    throw "MSVC vcvars64.bat not found at $VcVars. Pass -VcVars <path>."
}

$CpuArchFlag = if ($Avx2) { "/arch:AVX2" } else { "/arch:AVX512" }
$CpuArchName = if ($Avx2) { "AVX2-INT8" } else { "AVX-512-VNNI" }

Write-Host "[1/3] Building SpinorQwen4 V6.3 CPU $CpuArchName Engine..." -ForegroundColor Cyan
cmd /c "call `"$VcVars`" >nul && cl /nologo /O2 /Oi /Ot /GL /fp:fast /std:c++20 $CpuArchFlag /openmp:llvm /EHsc /Fe:`"$BinDir\spinor_qwen4_infer.exe`" `"$RepoRoot\engine\spinor_qwen4_infer.cpp`" /link /LTCG shell32.lib psapi.lib && del /q spinor_qwen4_infer.obj"
if ($LASTEXITCODE -ne 0) { throw "CPU V6.3 build failed!" }

Write-Host "[2/3] Building SpinorMind V5 Bare-Metal Physical Emulator..." -ForegroundColor Cyan
cmd /c "call `"$VcVars`" >nul && cl /nologo /O2 /std:c++20 /arch:AVX2 /openmp /EHsc /Fe:`"$BinDir\spinor_infer_v5.exe`" `"$RepoRoot\emulator\spinor_infer_v5.cpp`" && del /q spinor_infer_v5.obj"
if ($LASTEXITCODE -ne 0) { throw "V5 Emulator build failed!" }

if (-not $CpuOnly) {
    Write-Host "[3/3] Building SpinorQwen4 V6.3 CUDA ($CudaArch) Engine..." -ForegroundColor Cyan
    cmd /c "call `"$VcVars`" >nul && nvcc -O3 -arch=$CudaArch -std=c++20 -Xcompiler `"/O2 /arch:AVX2 /openmp /EHsc`" `"$RepoRoot\engine\spinor_qwen4_gpu.cu`" -o `"$BinDir\spinor_qwen4_gpu.exe`" -lcublas"
    if ($LASTEXITCODE -ne 0) { throw "CUDA V6.3 build failed!" }
    Remove-Item -Force -ErrorAction SilentlyContinue "$BinDir\spinor_qwen4_gpu.lib", "$BinDir\spinor_qwen4_gpu.exp"
} else {
    Write-Host "[3/3] Skipping CUDA build (-CpuOnly)." -ForegroundColor Yellow
}

Write-Host "`nBuild succeeded! Binaries located in: $BinDir" -ForegroundColor Green
Get-ChildItem $BinDir
