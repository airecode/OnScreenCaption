<#
.SYNOPSIS
  Open the On Screen Caption control panel: edit settings, fetch models, run setup, start captions.

.DESCRIPTION
  A window over the same scripts you would otherwise run by hand. Settings are
  written into config.toml in place, so the comments in that file survive.
#>
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Py = Join-Path $Root '.venv\Scripts\pythonw.exe'
$PyConsole = Join-Path $Root '.venv\Scripts\python.exe'

if (-not (Test-Path $PyConsole)) {
    Write-Error "No venv found. Run .\setup.ps1 first."
    exit 1
}
# pythonw keeps the GUI from dragging a console window along with it.
if (Test-Path $Py) { & $Py -m onscreencaption.gui @args } else { & $PyConsole -m onscreencaption.gui @args }
exit $LASTEXITCODE
