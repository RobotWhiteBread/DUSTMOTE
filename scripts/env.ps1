# Loads what gsplat needs to JIT-compile its CUDA kernels (first run only) and to load them afterwards:
# the project .venv, the MSVC x64 compiler (cl.exe) and the CUDA toolkit.
#
# Usage, from the repo root, in every new terminal:   . .\scripts\env.ps1
#
# Defaults match the machine this was built on (VS 2022, CUDA 12.8). Override before dot-sourcing, e.g.
#   $env:DUSTMOTE_CUDA_HOME = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
#   $env:DUSTMOTE_VCVARS    = "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
#   $env:TORCH_CUDA_ARCH_LIST = "8.6"   # otherwise detected from nvidia-smi

$venvRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.venv"))
$cudaHome = if ($env:DUSTMOTE_CUDA_HOME) { $env:DUSTMOTE_CUDA_HOME } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8" }
$vcvars   = $env:DUSTMOTE_VCVARS
if (-not $vcvars) {
    # Find any Visual Studio install with the C++ x64 tools (Community, Professional, Build Tools...)
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vsPath) { $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat" }
    }
    if (-not $vcvars) { $vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" }
}

# 1. Activate .venv FIRST (only if not already active, so PATH is never wiped)
if (-not (Test-Path (Join-Path $venvRoot "Scripts\Activate.ps1"))) {
    Write-Warning "No virtual environment at $venvRoot. Create it first: python -m venv .venv"
} elseif ($env:VIRTUAL_ENV -ne $venvRoot) {
    & (Join-Path $venvRoot "Scripts\Activate.ps1")
}

# 2. Load the x64 C++ compiler (cl.exe) if not already on PATH
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    if (Test-Path $vcvars) {
        cmd /c "`"$vcvars`" && set" | ForEach-Object {
            if ($_ -match "^(.*?)=(.*)$") { [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process") }
        }
    } else {
        Write-Warning "vcvars64.bat not found at $vcvars. Install Visual Studio with 'Desktop development with C++', or set DUSTMOTE_VCVARS."
    }
}

# 3. Put CUDA and .venv\Scripts at the front of PATH (after vcvars64, which rewrites PATH)
if (-not (Test-Path $cudaHome)) {
    Write-Warning "CUDA toolkit not found at $cudaHome. Install CUDA 12.8 or set DUSTMOTE_CUDA_HOME."
}
$env:CUDA_HOME = $cudaHome
$env:CUDA_PATH = $cudaHome
$env:Path = "$venvRoot\Scripts;$cudaHome\bin;$env:Path"

# 4. Compile kernels only for this GPU's architecture (much faster first build). 8.9 = RTX 40xx.
if (-not $env:TORCH_CUDA_ARCH_LIST) {
    $cap = $null
    try { $cap = (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null | Select-Object -First 1) } catch {}
    $env:TORCH_CUDA_ARCH_LIST = if ($cap -and $cap.Trim() -match '^\d+\.\d+$') { $cap.Trim() } else { "8.9" }
}
if (-not $env:MAX_JOBS) { $env:MAX_JOBS = "4" }
