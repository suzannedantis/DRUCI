# Real-time training progress viewer
$logPath = "C:\Users\suzan\.gemini\antigravity-ide\brain\8d7a16f7-38f4-45a6-8743-303b31c9ab05\.system_generated\tasks\task-579.log"

Write-Host "=================================================" -ForegroundColor Cyan
Write-Host "  LCS-Net Training Live Progress Monitor" -ForegroundColor Green
Write-Host "  Press Ctrl+C to stop viewing (training continues)" -ForegroundColor Yellow
Write-Host "=================================================" -ForegroundColor Cyan

Get-Content -Path $logPath -Tail 20 -Wait
