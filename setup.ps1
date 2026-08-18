<#
.SYNOPSIS
  One-time setup for On Screen Caption: find an ARM64 Python, build a venv, install deps.

.DESCRIPTION
  The NPU path needs onnxruntime-qnn, which ships win_arm64 wheels only. A lot
  of Windows-on-ARM machines have an x64 Python on PATH running under emulation
  -- that install can never load the QNN provider, and pip will simply report
  "no matching distribution". So this script looks for a native ARM64
  interpreter first and tells you how to get one if there is not.

.EXAMPLE
  .\setup.ps1
  .\setup.ps1 -InstallPython      # let winget fetch ARM64 Python 3.12
  .\setup.ps1 -Cpu                # skip QNN, plain onnxruntime, works anywhere
  .\setup.ps1 -PythonExe C:\Path\To\python.exe
#>
[CmdletBinding()]
param(
    [switch]$InstallPython,
    [switch]$Cpu,
    [string]$PythonExe
)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$VenvDir = Join-Path $Root '.venv'

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

function Invoke-Quiet {
    <#
      Run a native exe without letting it kill the script.

      Under $ErrorActionPreference='Stop', ANY native command that writes to
      stderr raises a terminating NativeCommandError -- including the perfectly
      normal "that Python isn't installed" probes below. Errors are handled by
      inspecting the exit code instead.
    #>
    param(
        [Parameter(Mandatory)][string]$Exe,
        [string[]]$Arguments = @()
    )
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & $Exe @Arguments 2>$null
        [pscustomobject]@{ Ok = ($LASTEXITCODE -eq 0); Output = $out }
    } catch {
        [pscustomobject]@{ Ok = $false; Output = $null }
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Get-PyInfo([string]$exe) {
    <# Returns @{ Platform; Version } or $null. sysconfig.get_platform() is the
       only reliable discriminator: platform.machine() reports "ARM64" even for
       an x64 interpreter running under emulation. #>
    if (-not (Test-Path -LiteralPath $exe)) { return $null }
    # No double quotes in this probe, deliberately: PowerShell 5.1 strips them
    # when handing an argument to a native exe, so a quoted format string would
    # reach Python as bare %d.%d and die with a SyntaxError.
    $probe = 'import sys,sysconfig;print(sysconfig.get_platform());print(sys.version_info[0],sys.version_info[1],sep=chr(46))'
    $r = Invoke-Quiet -Exe $exe -Arguments @('-c', $probe)
    if (-not $r.Ok -or -not $r.Output) { return $null }
    $lines = @($r.Output)
    if ($lines.Count -lt 2) { return $null }
    return @{ Platform = "$($lines[0])".Trim(); Version = "$($lines[1])".Trim() }
}

Write-Host "=== On Screen Caption setup ===" -ForegroundColor Cyan
Write-Host "machine: $env:PROCESSOR_ARCHITECTURE"

# --------------------------------------------------------------------------- #
# 1. Find candidate interpreters
# --------------------------------------------------------------------------- #

$candidates = [System.Collections.Generic.List[string]]::new()
if ($PythonExe) { $candidates.Add($PythonExe) }

# Ask the py launcher what it actually has. `py -0p` is supported by every
# launcher version; the per-version "-3.12-arm64" tags are NOT, and probing
# with them is what broke earlier.
$inv = Invoke-Quiet -Exe 'py' -Arguments @('-0p')
if ($inv.Ok -and $inv.Output) {
    foreach ($line in @($inv.Output)) {
        $m = [regex]::Match([string]$line, '([A-Za-z]:\\[^\r\n]*?python\.exe)')
        if ($m.Success) { $candidates.Add($m.Groups[1].Value) }
    }
}

foreach ($pattern in @(
        "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe",
        "$env:ProgramFiles\Python3*\python.exe",
        "${env:ProgramFiles(x86)}\Python3*\python.exe",
        "C:\Python3*\python.exe"
    )) {
    Get-ChildItem -Path $pattern -ErrorAction SilentlyContinue |
        ForEach-Object { $candidates.Add($_.FullName) }
}

$onPath = Get-Command python -ErrorAction SilentlyContinue
if ($onPath) { $candidates.Add($onPath.Source) }

# --------------------------------------------------------------------------- #
# 2. Classify them
# --------------------------------------------------------------------------- #

$armPy = $null
$anyPy = $null
$seen = @{}

Write-Host "`nInterpreters found:" -ForegroundColor Cyan
foreach ($cand in $candidates) {
    if ([string]::IsNullOrWhiteSpace($cand)) { continue }
    $key = $cand.ToLowerInvariant()
    if ($seen.ContainsKey($key)) { continue }
    $seen[$key] = $true

    $info = Get-PyInfo $cand
    if (-not $info) { continue }
    if ([version]$info.Version -lt [version]'3.11') {
        Write-Host ("  {0,-11} {1,-6} {2}  (too old)" -f $info.Platform, $info.Version, $cand) -ForegroundColor DarkGray
        continue
    }

    $tag = if ($info.Platform -eq 'win-arm64') { 'native ARM64' } else { 'emulated x64' }
    $colour = if ($info.Platform -eq 'win-arm64') { 'Green' } else { 'DarkGray' }
    Write-Host ("  {0,-11} {1,-6} {2}  [{3}]" -f $info.Platform, $info.Version, $cand, $tag) -ForegroundColor $colour

    if (-not $anyPy) { $anyPy = $cand }
    if ($info.Platform -eq 'win-arm64' -and -not $armPy) { $armPy = $cand }
}

if (-not $anyPy -and -not $armPy) {
    Write-Error "No Python 3.11+ found at all. Install one, then re-run .\setup.ps1"
    exit 1
}

if (-not $armPy -and -not $Cpu) {
    Write-Host ""
    Write-Warning "No native ARM64 Python found. Without one the Hexagon NPU cannot be used."
    Write-Host "(Every interpreter above is an x64 build running under emulation; onnxruntime-qnn"
    Write-Host " publishes win_arm64 wheels only, so those installs can never load the NPU provider.)"
    if ($InstallPython) {
        Write-Host "`nInstalling ARM64 Python 3.12 via winget..." -ForegroundColor Yellow
        $wg = Invoke-Quiet -Exe 'winget' -Arguments @(
            'install', '--id', 'Python.Python.3.12', '--architecture', 'arm64',
            '--accept-package-agreements', '--accept-source-agreements', '--disable-interactivity'
        )
        $wg.Output | ForEach-Object { Write-Host "  $_" }
        if (-not $wg.Ok) {
            Write-Warning "winget did not report success. Install Python 3.12 (ARM64) manually from python.org."
        }
        Write-Host "`nClose and reopen this terminal, then run .\setup.ps1 again." -ForegroundColor Yellow
        exit 0
    }
    Write-Host "`nFix it with either of:" -ForegroundColor Yellow
    Write-Host "  .\setup.ps1 -InstallPython     # winget installs ARM64 Python 3.12"
    Write-Host "  .\setup.ps1 -Cpu               # carry on without the NPU"
    exit 1
}

$python = if ($armPy) { $armPy } else { $anyPy }
$want = (Get-PyInfo $python).Platform
Write-Host "`nusing: $python  [$want]" -ForegroundColor Green

# --------------------------------------------------------------------------- #
# 3. Virtual environment
# --------------------------------------------------------------------------- #

$VPy = Join-Path $VenvDir 'Scripts\python.exe'

if (Test-Path -LiteralPath $VPy) {
    # A venv built from an emulated x64 Python can never load QNN, and reusing
    # one silently is how you spend an hour debugging a missing provider.
    $have = (Get-PyInfo $VPy).Platform
    if ($have -ne $want) {
        Write-Host "existing venv is $have but we want $want - rebuilding" -ForegroundColor Yellow
        Remove-Item -Recurse -Force -LiteralPath $VenvDir
    }
}
if (-not (Test-Path -LiteralPath $VPy)) {
    Write-Host "creating venv at $VenvDir [$want]" -ForegroundColor Cyan
    & $python -m venv $VenvDir
    if (-not (Test-Path -LiteralPath $VPy)) { Write-Error "venv creation failed"; exit 1 }
}

# --------------------------------------------------------------------------- #
# 4. Dependencies
# --------------------------------------------------------------------------- #

& $VPy -m pip install --upgrade pip --quiet

Write-Host "installing On Screen Caption and dependencies..." -ForegroundColor Cyan
& $VPy -m pip install --quiet -e $Root
if ($LASTEXITCODE -ne 0) { Write-Error "dependency install failed"; exit 1 }

$venvPlat = (Get-PyInfo $VPy).Platform
if ($Cpu -or $venvPlat -ne 'win-arm64') {
    Write-Host "installing onnxruntime (CPU only)" -ForegroundColor Yellow
    & $VPy -m pip install --quiet onnxruntime
} else {
    Write-Host "installing onnxruntime-qnn (Hexagon NPU)" -ForegroundColor Cyan
    # onnxruntime-qnn 2.x is a PLUGIN: it depends on onnxruntime and ships the
    # QNN provider alongside it. Both packages belong in the venv -- removing
    # plain onnxruntime here would break the plugin it hangs off.
    # onnx freezes the encoder's dynamic batch dim; QNN cannot take the
    # graph without it and silently runs everything on the CPU instead.
    & $VPy -m pip install --quiet onnxruntime-qnn onnx
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "onnxruntime-qnn failed to install; falling back to CPU onnxruntime"
        & $VPy -m pip install --quiet onnxruntime
    }
}

# --------------------------------------------------------------------------- #
# 5. Models
# --------------------------------------------------------------------------- #

# Ask the registry whether the default model is present, rather than hard-coding
# a path here that goes stale every time the model list changes.
$probe = 'from onscreencaption.models import get, DEFAULT; m = get(DEFAULT); print(m.name); print(1 if m.installed() else 0)'
$info = Invoke-Quiet -Exe $VPy -Arguments @('-c', $probe)
if ($info.Ok -and $info.Output) {
    $lines = @($info.Output)
    $modelName = "$($lines[0])".Trim()
    if ("$($lines[1])".Trim() -ne '1') {
        Write-Host "downloading Whisper '$modelName'..." -ForegroundColor Cyan
        & $VPy (Join-Path $Root 'tools\fetch_models.py') whisper --model $modelName
    } else {
        Write-Host "Whisper '$modelName' already present" -ForegroundColor DarkGray
    }
} else {
    Write-Warning "could not query the model registry; skipping the model download"
}

Write-Host ""
& $VPy -m onscreencaption --check
Write-Host ""
Write-Host "Done. Start captions with:  .\run.ps1" -ForegroundColor Green
