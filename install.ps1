# Source install/update; never alter models, configuration, or caches.
param(
    [string]$Rev,
    [string]$BinDir = (Join-Path $env:LOCALAPPDATA 'Programs\kitt-inference\bin')
)
$ErrorActionPreference = 'Stop'
$Repo = 'https://github.com/rfdetoni/kitt-inference.git'

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable failed (exit $LASTEXITCODE)" }
}

Get-Command git, cargo -ErrorAction Stop | Out-Null
if (-not $Rev) {
    $Ref = Invoke-Checked git @('ls-remote', '--exit-code', '--heads', $Repo, 'refs/heads/main')
    if (@($Ref).Count -ne 1 -or -not ([string]$Ref -cmatch '^([0-9a-f]{40})\trefs/heads/main$')) {
        throw 'Unexpected main ref'
    }
    $Rev = $Matches[1]
}
if ($Rev -cnotmatch '^[0-9a-f]{40}$') { throw 'Expected a full lowercase commit SHA' }

$WorkDir = Join-Path ([IO.Path]::GetTempPath()) ("kitt-inference-install." + [Guid]::NewGuid().ToString('N'))
$Source = Join-Path $WorkDir 'source'
$Target = Join-Path $WorkDir 'target'
$Stage = $null
$OldTarget = $env:CARGO_TARGET_DIR
$OldRevision = $env:KITT_INFERENCE_BUILD_REVISION
New-Item -ItemType Directory -Path $WorkDir | Out-Null
try {
    Invoke-Checked git @('init', '-q', $Source)
    Invoke-Checked git @('-C', $Source, 'fetch', '--depth', '1', $Repo, $Rev)
    Invoke-Checked git @('-C', $Source, 'checkout', '--detach', 'FETCH_HEAD')
    $Head = Invoke-Checked git @('-C', $Source, 'rev-parse', 'HEAD')
    if ($Head -cne $Rev) { throw 'Source revision mismatch' }

    $env:CARGO_TARGET_DIR = $Target
    $env:KITT_INFERENCE_BUILD_REVISION = $Rev
    Push-Location $Source
    try { Invoke-Checked cargo @('build', '--release', '--locked') }
    finally { Pop-Location }
    $Binary = Join-Path $Target 'release\kitt-inference.exe'
    $Version = Invoke-Checked $Binary @('--version')
    if ($Version -cnotmatch '^kitt-inference .+$') { throw 'Unexpected binary version' }

    New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
    $BinDir = (Resolve-Path -LiteralPath $BinDir).ProviderPath
    $Dest = Join-Path $BinDir 'kitt-inference.exe'
    if (Test-Path -LiteralPath $Dest) {
        $Item = Get-Item -LiteralPath $Dest -Force
        if ($Item.PSIsContainer -or ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw 'Refusing directory/symlink executable destination'
        }
    }
    $Stage = Join-Path $BinDir ('.kitt-inference.' + [Guid]::NewGuid().ToString('N') + '.exe')
    [IO.File]::Copy($Binary, $Stage, $false)
    if ([IO.File]::Exists($Dest)) {
        # Atomic replacement on the same volume; if the executable is in use, leave it intact.
        [IO.File]::Replace($Stage, $Dest, [NullString]::Value)
    } else {
        [IO.File]::Move($Stage, $Dest)
    }
    Write-Output "Installed $Version ($Rev) to $Dest"
    Write-Output 'Ensure the installation directory is on PATH.'
} finally {
    $env:CARGO_TARGET_DIR = $OldTarget
    $env:KITT_INFERENCE_BUILD_REVISION = $OldRevision
    if ($Stage -and [IO.File]::Exists($Stage)) { [IO.File]::Delete($Stage) }
    Remove-Item -LiteralPath $WorkDir -Recurse -Force
}
