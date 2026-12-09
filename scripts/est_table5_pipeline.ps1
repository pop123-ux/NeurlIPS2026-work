# EST Table 5 — Windows PowerShell (5.1+) wrapper for the existing Modal workflow.
# From repository root:
#   .\scripts\est_table5_pipeline.ps1 -Mode preflight
#   .\scripts\est_table5_pipeline.ps1 -Mode pilot -Execute
#   .\scripts\est_table5_pipeline.ps1 -Mode full -Execute
#   .\scripts\est_table5_pipeline.ps1 -Mode all -Execute
# Does not require Bash or WSL; preserves author-provided source privately.
[CmdletBinding()]
param(
    [ValidateSet('preflight','upload-source','fetch-est','audit-est','pilot','full','fetch-baselines','report','all','reproduce-est')]
    [string] $Mode = 'preflight',
    [switch] $Execute
)

$ErrorActionPreference = 'Stop'
# Windows PowerShell 5.1 can promote benign native stderr (e.g. Modal's Python
# 3.14 DeprecationWarning) to a terminating NativeCommandError when
# ErrorActionPreference='Stop'. Scope 'Continue' to native CLI invocations,
# then check the actual process exit code. Keep 'Stop' for PowerShell itself.
# A missing modal.exe can be replaced by the equivalent 'py -m modal'.
if (-not (Get-Command modal -ErrorAction SilentlyContinue)) {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        throw 'Neither modal.exe nor py.exe is available. Install Python and Modal first.'
    }
    $modalProbeExit = $null
    try {
        $ErrorActionPreference = 'Continue'
        & py -m modal --version | Out-Host
        $modalProbeExit = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = 'Stop'
    }
    if ($modalProbeExit -ne 0) {
        throw "Modal is unavailable in the default py environment (exit $modalProbeExit). Run: py -m pip install --upgrade modal"
    }
    function modal {
        $savedErrorActionPreference = $ErrorActionPreference
        try {
            # Treat warnings as text, not failure; Invoke-Checked handles exit codes.
            $ErrorActionPreference = 'Continue'
            & py -m modal @args
        }
        finally {
            $ErrorActionPreference = $savedErrorActionPreference
        }
    }
}
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $RepoRoot
$EstVolume = if ($env:EST_VOLUME) { $env:EST_VOLUME } else { 'neurips-est-repro-output' }
$BaseVolume = if ($env:BASE_VOLUME) { $env:BASE_VOLUME } else { 'neurips-est-controls-output' }
$SourceVolume = if ($env:SOURCE_VOLUME) { $env:SOURCE_VOLUME } else { 'neurips-est-private-inputs' }
$EstZip = if ($env:EST_ZIP) { $env:EST_ZIP } else { Join-Path $RepoRoot 'outputs\est_modal_5seed_results.zip' }
$BaseZip = if ($env:BASE_ZIP) { $env:BASE_ZIP } else { Join-Path $RepoRoot 'outputs\est_modal_controls_5seed.zip' }
$AuthorZip = Join-Path $RepoRoot 'inputs\est_expressiveness.zip'
$ExpectedAuthorSha = '39a2d9deb1c7cc08a4c0cc6a804ea97585907bb65344d0d2e503b9c3df71c9e2'

function Write-Note([string] $Message) { Write-Host "[EST Table 5] $Message" }
function Require-File([string] $Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Required file missing: $Path"
    }
}
function Require-Modal {
    if (-not (Get-Command modal -ErrorAction SilentlyContinue)) {
        throw 'Modal CLI not found. Run: py -m pip install "modal>=1,<2"; then modal setup'
    }
}
function Require-Execution {
    if (-not $Execute) { throw 'Paid GPU stage requires -Execute (PowerShell switch).' }
}
function Invoke-Checked([string] $Program, [string[]] $ArgList) {
    & $Program @ArgList
    if ($LASTEXITCODE -ne 0) {
        throw "$Program failed with exit code $LASTEXITCODE; arguments: $($ArgList -join ' ')"
    }
}
function Check-AuthorSource {
    Require-File $AuthorZip
    $actual = (Get-FileHash -LiteralPath $AuthorZip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $ExpectedAuthorSha) {
        throw "Original author ZIP SHA-256 mismatch: $actual. Refusing to upload/use a substituted ZIP."
    }
    Write-Note 'Local author ZIP matches the previously recorded SHA-256.'
}
function Invoke-Preflight {
    foreach ($rel in @('tasks\est_baselines.py','tasks\modal_est_baselines.py','scripts\est_table5_report.py')) {
        Require-File (Join-Path $RepoRoot $rel)
    }
    Require-Modal
    Invoke-Checked 'modal' @('--version')
    Write-Note 'Checking the private author-source Modal Volume (no GPU).'
    $inventory = & modal volume ls $SourceVolume 2>&1
    if ($LASTEXITCODE -ne 0) { throw "Unable to read Modal Volume $SourceVolume. Check modal setup and workspace." }
    $inventory | Out-Host
    if ((($inventory | Out-String) -notmatch 'est_expressiveness\.zip')) {
        throw "Volume $SourceVolume has no est_expressiveness.zip; obtain the author ZIP privately and run upload-source."
    }
    Write-Note 'Checking original EST Modal result Volume.'
    Invoke-Checked 'modal' @('volume','ls',$EstVolume)
    if (Test-Path -LiteralPath $AuthorZip -PathType Leaf) { Check-AuthorSource }
    Write-Note 'Preflight complete. No GPU work started.'
}
function Upload-Source {
    Require-Modal
    Check-AuthorSource
    Invoke-Checked 'modal' @('volume','put',$SourceVolume,$AuthorZip,'/est_expressiveness.zip')
    Write-Note 'Uploaded author archive only to your private Modal Volume.'
}
function Fetch-Zip([string] $Volume, [string] $Remote, [string] $Local) {
    Require-Modal
    if (Test-Path -LiteralPath $Local -PathType Leaf) {
        if ((Get-Item -LiteralPath $Local).Length -gt 0) {
            Write-Note "Keeping pre-existing archive: $Local"
            return
        }
        throw "Existing archive is empty, will not overwrite silently: $Local"
    }
    $parent = Split-Path -Parent $Local
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    Invoke-Checked 'modal' @('volume','get',$Volume,$Remote,$Local)
    Require-File $Local
    if ((Get-Item -LiteralPath $Local).Length -le 0) { throw "Downloaded ZIP is empty: $Local" }
}
function Invoke-Audit {
    Require-File $EstZip
    $argv = @('scripts/est_table5_report.py','--est-zip',$EstZip,'--audit-only')
    if (Test-Path -LiteralPath $AuthorZip -PathType Leaf) {
        Check-AuthorSource
        $argv += @('--author-zip',$AuthorZip)
    }
    Invoke-Checked 'python' $argv
}
function Invoke-Report {
    Require-File $EstZip
    Require-File $BaseZip
    if ($env:REPORT_DIR) {
        $destination = $env:REPORT_DIR
    } else {
        $stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
        $destination = Join-Path $RepoRoot ("outputs\table5_report_$stamp")
    }
    if (Test-Path -LiteralPath $destination) { throw "Report output already exists: $destination" }
    $argv = @('scripts/est_table5_report.py','--est-zip',$EstZip,'--baseline-zip',$BaseZip,'--output',$destination)
    if (Test-Path -LiteralPath $AuthorZip -PathType Leaf) {
        Check-AuthorSource
        $argv += @('--author-zip',$AuthorZip)
    }
    Invoke-Checked 'python' $argv
    Write-Note "Report created at: $destination"
}
function Invoke-Pilot {
    Require-Execution
    Require-Modal
    Invoke-Checked 'modal' @('run','tasks/modal_est_baselines.py','--pilot')
}
function Invoke-Full {
    Require-Execution
    Require-Modal
    Invoke-Checked 'modal' @('run','tasks/modal_est_baselines.py')
}

switch ($Mode) {
    'preflight' { Invoke-Preflight }
    'upload-source' { Upload-Source }
    'fetch-est' { Fetch-Zip $EstVolume '/est_modal_5seed_results.zip' $EstZip }
    'audit-est' { Invoke-Audit }
    'pilot' { Invoke-Pilot }
    'full' { Invoke-Full }
    'fetch-baselines' { Fetch-Zip $BaseVolume '/est_modal_controls_5seed.zip' $BaseZip }
    'report' { Invoke-Report }
    'reproduce-est' {
        Require-Execution
        Require-Modal
        Invoke-Checked 'modal' @('run','tasks/modal_est.py')
    }
    'all' {
        Require-Execution
        Invoke-Preflight
        Fetch-Zip $EstVolume '/est_modal_5seed_results.zip' $EstZip
        Invoke-Audit
        Invoke-Pilot
        Invoke-Full
        Fetch-Zip $BaseVolume '/est_modal_controls_5seed.zip' $BaseZip
        Invoke-Report
    }
}