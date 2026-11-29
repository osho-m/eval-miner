# Registers a Windows Task Scheduler job that runs scripts\nightly.ps1 every day (default 02:00).
# Remove it with: Unregister-ScheduledTask -TaskName eval-miner-nightly
param([string]$At = "02:00")
$script = Join-Path $PSScriptRoot "nightly.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$script`""
$trigger = New-ScheduledTaskTrigger -Daily -At $At
Register-ScheduledTask -TaskName "eval-miner-nightly" -Action $action -Trigger $trigger `
    -Description "eval-miner: mine gateway logs into the eval dataset" -Force
