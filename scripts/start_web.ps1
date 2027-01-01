<#
.SYNOPSIS
    Reliable PowerShell startup script for TravelQuote AI (SVC-11 Day 12 Web Chat).

.DESCRIPTION
    Resolves the repository root, validates the existing .venv Python executable and
    required paths, checks FastAPI application import, detects port conflicts without
    terminating unrelated processes, and starts Uvicorn in the foreground.

.PARAMETER Port
    TCP port to bind on 127.0.0.1. Defaults to 8002.

.PARAMETER BindHost
    Host address to bind. Defaults to 127.0.0.1.
#>
[CmdletBinding()]
param(
    [int]$Port = 8002,
    [string]$BindHost = "127.0.0.1"
)

$ErrorActionPreference = "Stop"

# Resolve repository root (parent of scripts/)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
Set-Location -Path $RepoRoot

Write-Host "=== TravelQuote AI Web Chat Startup ===" -ForegroundColor Cyan
Write-Host "Repository root : $RepoRoot"

# Validate .venv Python executable
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -Path $VenvPython)) {
    Write-Host "ERROR: Virtual environment Python not found at: $VenvPython" -ForegroundColor Red
    Write-Host "Create it with: python -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements.txt"
    exit 1
}

# Validate required application paths
$RequiredPaths = @(
    "app\api.py",
    "app\static\index.html",
    "app\static\chat.js",
    "app\static\styles.css",
    "data\destinations.csv",
    "data\hotel_rates.csv",
    "data\transport_rates.csv"
)
foreach ($RelPath in $RequiredPaths) {
    $FullPath = Join-Path $RepoRoot $RelPath
    if (-not (Test-Path -Path $FullPath)) {
        Write-Host "ERROR: Required path is missing: $FullPath" -ForegroundColor Red
        exit 1
    }
}

# Check port availability without terminating unrelated processes
$ExistingConn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($ExistingConn) {
    $Pids = ($ExistingConn | Select-Object -ExpandProperty OwningProcess -Unique) -join ", "
    Write-Host "ERROR: Port $Port is already in use (PID(s): $Pids)." -ForegroundColor Red
    Write-Host "Stop the existing process or re-run with a different port, e.g.:"
    Write-Host "  .\scripts\start_web.ps1 -Port 8003"
    exit 1
}

# Verify FastAPI application import before launching server
Write-Host "Checking FastAPI import..." -ForegroundColor Yellow
& $VenvPython -c "from app.api import app; print('FastAPI import successful')"
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to import app.api:app. Check dependencies and .env configuration." -ForegroundColor Red
    exit $LASTEXITCODE
}

$AppUrl = "http://$BindHost`:$Port"
Write-Host ""
Write-Host "Starting Uvicorn server..." -ForegroundColor Green
Write-Host "  Web Chat UI : $AppUrl/"
Write-Host "  Staff Admin : $AppUrl/admin"
Write-Host "  Health Check: $AppUrl/health"
Write-Host "  API Docs    : $AppUrl/docs"
Write-Host ""
Write-Host "Press Ctrl+C to stop the server." -ForegroundColor DarkGray

& $VenvPython -m uvicorn app.api:app --host $BindHost --port $Port --log-level debug
exit $LASTEXITCODE
