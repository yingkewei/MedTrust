param(
    [Parameter(Mandatory = $true)][string]$ServerAddress,
    [Parameter(Mandatory = $true)][string]$UserName,
    [int]$Port = 22
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$outputDir = Join-Path $projectRoot 'outputs/environment'
$knownHosts = Join-Path $projectRoot 'external/ssh_known_hosts'
New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $knownHosts) | Out-Null
$reportPath = Join-Path $outputDir 'server-check.txt'
Write-Host 'Enter the SSH password at the native prompt. It will not be recorded.'
Write-Host 'This session only reads environment information; it does not install software.'
$checkScript = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'check_server.sh') -Raw
$checkScript = $checkScript.Replace("`r`n", "`n")
$checkScript | & ssh -T -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$knownHosts" -o ConnectTimeout=15 -p $Port "$UserName@$ServerAddress" 'bash -s' | Tee-Object -FilePath $reportPath
$sshExitCode = $LASTEXITCODE
Write-Host "SSH exit code: $sshExitCode"
Write-Host "Environment report: $reportPath"
Write-Host 'You may close this window after the check ends.'
exit $sshExitCode
