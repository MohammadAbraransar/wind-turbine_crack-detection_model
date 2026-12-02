<#
.SYNOPSIS
    Setup script for Windows Development Laptop (4 GB RAM control & dashboard client).
.NOTES
    Run in Windows Laptop PowerShell.
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$StorageRoot
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".venv")) {
    python -m venv .venv --system-site-packages
}

& ".\.venv\Scripts\pip.exe" install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    $jwt = & ".\.venv\Scripts\python.exe" -c "import secrets; print(secrets.token_urlsafe(48))"
    $dbPath = ($StorageRoot.TrimEnd('\') + "\db\inspection.db") -replace '\\', '/'
    (Get-Content ".env") `
        -replace '^STORAGE_ROOT=.*', "STORAGE_ROOT=$StorageRoot" `
        -replace '^DATABASE_URL=.*', "DATABASE_URL=sqlite:///$dbPath" `
        -replace '^JWT_SECRET_KEY=.*', "JWT_SECRET_KEY=$jwt" |
        Set-Content ".env" -Encoding UTF8
    Write-Host "Created .env — update ROVER_BASE_URL, ROVER_CAM_STREAM_URL, INFERENCE_SERVICE_URL, and GEMINI_API_KEY."
}

& ".\.venv\Scripts\python.exe" scripts/verify_hardware.py --storage-root "$StorageRoot"
$env:PYTHONPATH = $ProjectRoot
& ".\.venv\Scripts\alembic.exe" upgrade head
Write-Host "Setup complete. Start backend with: .\.venv\Scripts\python.exe -m backend.main"
