$venvRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.venv"))
$vcvars   = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
$cudaHome = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"

# 1. Activate .venv FIRST (only if not already active, so PATH is never wiped)
if ($env:VIRTUAL_ENV -ne $venvRoot) {
    & (Join-Path $venvRoot "Scripts\Activate.ps1")
}

# 2. Load VS 2022 x64 C++ compiler (cl.exe) if not on PATH
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    cmd /c "`"$vcvars`" && set" | ForEach-Object {
        if ($_ -match "^(.*?)=(.*)$") { [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process") }
    }
}

# 3. Put CUDA 12.8 and .venv\Scripts at the front of PATH after vcvars64
$env:CUDA_HOME = $cudaHome
$env:CUDA_PATH = $cudaHome
$env:Path = "$venvRoot\Scripts;$cudaHome\bin;$env:Path"
$env:TORCH_CUDA_ARCH_LIST = "8.9"
$env:MAX_JOBS = "4"
