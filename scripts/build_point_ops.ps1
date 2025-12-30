<#
One-step helper to build the point_ops C++ extension on Windows.

Usage (PowerShell):
  .\scripts\build_point_ops.ps1

This script tries to locate VsDevCmd and invoke it to set up MSVC env,
then activates venv, installs ninja, and runs the Python build script.
#>

param()

function Invoke-VsDevCmd {
    # Common locations to try
    $candidates = @(
        "$Env:ProgramFiles\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat",
        "$Env:ProgramFiles(x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat",
        "$Env:ProgramFiles\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat",
        "$Env:ProgramFiles(x86)\Microsoft Visual Studio\2019\BuildTools\Common7\Tools\VsDevCmd.bat"
    )

    foreach ($c in $candidates) {
        if (Test-Path $c) {
            Write-Host "Invoking VsDevCmd: $c"
            & $c -arch=amd64
            return $true
        }
    }
    return $false
}

Write-Host "Attempting to setup MSVC environment..."
if (-not (Invoke-VsDevCmd)) {
    Write-Warning "VsDevCmd.bat not found in common locations. Open a 'x64 Native Tools Command Prompt' and run this script there if available."
}

Write-Host "Activating virtualenv..."
. .\venv\Scripts\Activate.ps1

Write-Host "Installing ninja..."
python -m pip install --upgrade pip setuptools wheel
pip install ninja

Write-Host "Running Python build script..."
python .\scripts\build_point_ops.py 2>&1 | Tee-Object -FilePath .\artifacts\build_point_ops.log

Write-Host "Build completed. Log saved to artifacts\build_point_ops.log"