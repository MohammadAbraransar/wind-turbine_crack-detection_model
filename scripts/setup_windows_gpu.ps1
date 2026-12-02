<#
.SYNOPSIS
    Setup script for Windows External/Friend GPU Laptop (e.g., Ryzen 7 + NVIDIA CUDA GPU).
.NOTES
    Run in PowerShell on the NVIDIA GPU Windows machine after copying/cloning the project and pointing StorageRoot to the 10+ GB ssd_storage folder.
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$StorageRoot
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip

# Install CUDA-matched PyTorch first if NVIDIA GPU is present
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "[info] NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    & ".\.venv\Scripts\pip.exe" install torch torchvision --index-url https://download.pytorch.org/whl/cu124
} else {
    Write-Host "[warn] nvidia-smi not found; installing default PyTorch build."
    & ".\.venv\Scripts\pip.exe" install torch torchvision
}

& ".\.venv\Scripts\pip.exe" install -r requirements-gpu.txt
& ".\.venv\Scripts\pip.exe" install flask

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    $jwt = & ".\.venv\Scripts\python.exe" -c "import secrets; print(secrets.token_urlsafe(48))"
    $dbPath = ($StorageRoot.TrimEnd('\') + "\db\inspection.db") -replace '\\', '/'
    (Get-Content ".env") `
        -replace '^STORAGE_ROOT=.*', "STORAGE_ROOT=$StorageRoot" `
        -replace '^DATABASE_URL=.*', "DATABASE_URL=sqlite:///$dbPath" `
        -replace '^JWT_SECRET_KEY=.*', "JWT_SECRET_KEY=$jwt" `
        -replace '^COMPUTE_DEVICE=.*', "COMPUTE_DEVICE=auto" |
        Set-Content ".env" -Encoding UTF8
}

$env:PYTHONPATH = $ProjectRoot
& ".\.venv\Scripts\python.exe" scripts/verify_hardware.py --storage-root "$StorageRoot"
& ".\.venv\Scripts\alembic.exe" upgrade head
Write-Host "GPU environment ready! Run full 50+ epoch training with:"
Write-Host "  .\.venv\Scripts\python.exe -m ml.train --dataset-root `"$StorageRoot\datasets\raw`" --storage-root `"$StorageRoot`" --architecture blade_crack_unet --epochs 60 --image-size 512 --version v2.0.0-gpu-unet"
Write-Host "  .\.venv\Scripts\python.exe -m ml.train --dataset-root `"$StorageRoot\datasets\raw`" --storage-root `"$StorageRoot`" --architecture blade_mask_rcnn --epochs 50 --image-size 640 --version v2.0.0-gpu-maskrcnn"
