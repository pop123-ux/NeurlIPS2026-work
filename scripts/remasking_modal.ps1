# Run from E:\NeurlIPS2026-work. Windows PowerShell 5.1+ and PowerShell 7.
# Safe by default. -Execute is required to authorize billed CPU/GPU Modal jobs.
[CmdletBinding()]
param(
    [ValidateSet('preflight','pilot','five-seed','volumes')]
    [string] $Mode = 'preflight',
    [string] $ModelRevision = '',
    [ValidateRange(1,1319)][int] $Samples = 8,
    [ValidateRange(1,8)][int] $LimitConditions = 4,
    [switch] $Execute
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning:modal._utils.async_utils'

function Invoke-Py([string[]]$Arguments) {
    $previous = $ErrorActionPreference
    try {
        # PowerShell 5.1 may promote benign Python stderr warnings to native errors.
        $ErrorActionPreference = 'Continue'
        & py @Arguments
        $code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previous
    }
    if ($code -ne 0) { throw "py $($Arguments -join ' ') exited with code $code" }
}

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw 'Python launcher py.exe missing. Install Python then Modal: py -m pip install modal'
}

if ($Mode -eq 'volumes') {
    Invoke-Py -Arguments @('-m','modal','volume','ls','neurips-remasking-evidence')
    return
}

if ($ModelRevision -notmatch '^[0-9a-f]{40}$') {
    throw 'Supply -ModelRevision with the immutable 40-character HF model SHA (not main). Check recovered protocol first.'
}

if ($Mode -eq 'preflight') {
    Invoke-Py -Arguments @('-m','pytest','-q','tests/test_remasking_repro.py')
    Invoke-Py -Arguments @('scripts/remasking_repro.py','plan',
               '--phase','pilot','--model-revision',$ModelRevision,'--samples','8')
    Invoke-Py -Arguments @('-m','modal','--version')
    Write-Host '[Remasking] Local tests and dry-plan finished. No paid GPU launched.'
    return
}

if ($Mode -eq 'pilot' -and $Samples -ne 8) {
    Write-Warning 'Pilot normally uses 8 questions per condition. Larger samples cost more.'
}
if ($Mode -eq 'five-seed' -and $Samples -lt 64) {
    Write-Warning 'Below 64 questions per condition: exploratory only, weak statistical power.'
}

Invoke-Py -Arguments @('scripts/remasking_repro.py','plan',
           '--phase',$Mode,'--model-revision',$ModelRevision,'--samples',"$Samples")

$arguments = @('-m','modal','run','tasks/modal_remasking.py',
               '--phase',$Mode,'--samples',"$Samples",
               '--model-revision',$ModelRevision,
               '--limit-conditions',"$LimitConditions")
if ($Execute) {
    Write-Warning "BILLED MODAL EXECUTION: maximum $LimitConditions new conditions on A100-80GB; confirm your account budget."
    $arguments += '--execute'
}
Invoke-Py -Arguments $arguments
if (-not $Execute) { Write-Host '[Remasking] Dry plan only. Re-run with -Execute to authorize a paid batch.' }
