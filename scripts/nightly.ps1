# Runs the eval-miner nightly job against a log folder. Task Scheduler calls this (see register-nightly-task.ps1).
param(
    [string]$Logs = "$PSScriptRoot\..\logs",
    [string]$Data = "$PSScriptRoot\..\data\prod",
    [string]$Candidate = "replay"
)
$ErrorActionPreference = "Stop"
$py = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
$files = Get-ChildItem -Path $Logs -Filter *.jsonl | ForEach-Object { $_.FullName }
if (-not $files) { Write-Output "no logs in $Logs"; exit 0 }
New-Item -ItemType Directory -Force $Data | Out-Null
& $py -m eval_miner --data-dir $Data nightly @files --candidate $Candidate *>> (Join-Path $Data "nightly.log")
exit $LASTEXITCODE
