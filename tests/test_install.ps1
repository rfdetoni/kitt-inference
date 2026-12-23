# Run under PowerShell on Windows after building the actual executable.
$ErrorActionPreference = 'Stop'
$Installer = Join-Path $PSScriptRoot '..\install.ps1'
$global:InstallTestBinary = (Resolve-Path (Join-Path $PSScriptRoot '..\target\release\kitt-inference.exe')).ProviderPath
$global:InstallTestSha = '0123456789abcdef0123456789abcdef01234567'
$global:FailInstallerBuild = $false
$global:InstallTestRefChecks = 0

# Keep the real install code, process smoke test, and filesystem replacement;
# only mock network resolution/fetch and compilation.
function global:git {
    $global:LASTEXITCODE = 0
    switch ($args[0]) {
        'ls-remote' {
            $global:InstallTestRefChecks++
            "$global:InstallTestSha`trefs/heads/main"
        }
        'init' { New-Item -ItemType Directory -Path $args[2] | Out-Null }
        '-C' {
            if ($args[2] -eq 'rev-parse') { $global:InstallTestSha }
            elseif ($args[2] -eq 'fetch' -and $args[-1] -ne $global:InstallTestSha) {
                throw 'Fetch was not pinned'
            }
        }
        default { throw 'Unexpected git invocation' }
    }
}
function global:cargo {
    if (($args -join ' ') -ne 'build --release --locked' -or
        $env:KITT_INFERENCE_BUILD_REVISION -ne $global:InstallTestSha) { throw 'Build was not pinned' }
    if ($global:FailInstallerBuild) { $global:LASTEXITCODE = 2; return }
    $global:LASTEXITCODE = 0
    $dir = Join-Path $env:CARGO_TARGET_DIR 'release'
    New-Item -ItemType Directory -Path $dir | Out-Null
    Copy-Item -LiteralPath $global:InstallTestBinary -Destination (Join-Path $dir 'kitt-inference.exe')
}

$Root = Join-Path ([IO.Path]::GetTempPath()) ("kitt-installer-test." + [Guid]::NewGuid())
New-Item -ItemType Directory -Path $Root | Out-Null
try {
    $Dest = Join-Path $Root 'kitt-inference.exe'
    [IO.File]::WriteAllText($Dest, 'previous executable')
    $global:FailInstallerBuild = $true
    $Failed = $false
    try { & $Installer -Rev $global:InstallTestSha -BinDir $Root }
    catch { $Failed = $true }
    if (-not $Failed -or [IO.File]::ReadAllText($Dest) -ne 'previous executable') {
        throw 'Failed build did not preserve installed binary'
    }

    $global:FailInstallerBuild = $false
    & $Installer -BinDir $Root
    $Version = & $Dest --version
    if ($LASTEXITCODE -ne 0 -or $Version -cnotmatch '^kitt-inference .+$' -or $global:InstallTestRefChecks -ne 1) {
        throw 'Installer did not install expected revision'
    }
    & $Installer -Rev $global:InstallTestSha -BinDir $Root
    if ($global:InstallTestRefChecks -ne 1) { throw 'Explicit pin resolved main instead' }
    Write-Output 'Windows source installer tests passed.'
} finally {
    Remove-Item -LiteralPath $Root -Force -Recurse
}
