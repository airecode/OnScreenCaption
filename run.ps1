<#
.SYNOPSIS
  Start On Screen Caption. Any arguments are passed straight through to `python -m onscreencaption`.

.EXAMPLE
  .\run.ps1                          # captions with the configured backend
  .\run.ps1 --backend npu            # NPU only, lowest latency
  .\run.ps1 --translate-to English   # Gemma 4 translates as it captions
  .\run.ps1 --check                  # diagnose the install
  .\run.ps1 --list-devices
#>
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $Root '.venv\Scripts\python.exe'

if (-not (Test-Path $Py)) {
    Write-Error "No venv found. Run .\setup.ps1 first."
    exit 1
}

# python.exe rather than pythonw.exe: --check / --selftest / --list-devices all
# print to the console, and the running app logs there too.
& $Py -m onscreencaption @args
exit $LASTEXITCODE
