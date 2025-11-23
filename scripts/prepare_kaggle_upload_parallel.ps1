# Prepare Kaggle Upload Package (Parallel Computing Version - src_pc)
# Windows PowerShell Script

Write-Host "Preparing Kaggle upload package (Parallel Version)..." -ForegroundColor Green

$uploadDir = "kaggle_upload_parallel"
if (Test-Path $uploadDir) {
    Write-Host "Removing old upload directory..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $uploadDir
}
New-Item -ItemType Directory -Path $uploadDir | Out-Null

Write-Host "Copying necessary folders..." -ForegroundColor Cyan

# Copy source code (src_pc - parallel computing version)
if (Test-Path "src_pc") {
    Copy-Item -Recurse -Path "src_pc" -Destination "$uploadDir\src_pc" -Force
    Write-Host "  [OK] src_pc/ (parallel computing version)" -ForegroundColor Green
} else {
    Write-Host "  [ERROR] src_pc/ not found" -ForegroundColor Red
}

# Copy source code (src - original version, dependency for src_pc)
if (Test-Path "src") {
    Copy-Item -Recurse -Path "src" -Destination "$uploadDir\src" -Force
    Write-Host "  [OK] src/ (dependencies)" -ForegroundColor Green
} else {
    Write-Host "  [ERROR] src/ not found" -ForegroundColor Red
}

# Copy config files
if (Test-Path "configs") {
    Copy-Item -Recurse -Path "configs" -Destination "$uploadDir\configs" -Force
    Write-Host "  [OK] configs/" -ForegroundColor Green
}

# Copy scripts (only necessary ones)
if (Test-Path "scripts") {
    Write-Host "  Copying scripts folder..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Path "$uploadDir\scripts" | Out-Null
    
    # Copy parallel training script
    if (Test-Path "scripts\train_kaggle_parallel.py") {
        Copy-Item "scripts\train_kaggle_parallel.py" -Destination "$uploadDir\scripts\train_kaggle_parallel.py" -Force
        Write-Host "  [OK] scripts/train_kaggle_parallel.py" -ForegroundColor Green
    } else {
        Write-Host "  [ERROR] scripts/train_kaggle_parallel.py not found" -ForegroundColor Red
    }
} else {
    Write-Host "  [ERROR] scripts/ not found" -ForegroundColor Red
}

# Copy requirements (if exists)
if (Test-Path "requirements.txt") {
    Copy-Item "requirements.txt" -Destination "$uploadDir\requirements.txt" -Force
    Write-Host "  [OK] requirements.txt" -ForegroundColor Green
}

# Create README file
$readmeContent = "Kaggle Upload Package (Parallel Computing Version)`n"
$readmeContent += "================================================`n`n"
$readmeContent += "This package contains the PARALLEL COMPUTING version (src_pc) of the robotics project.`n`n"
$readmeContent += "Contains:`n"
$readmeContent += "- src_pc/ : Parallel computing source code (main)`n"
$readmeContent += "- src/ : Original source code (dependencies)`n"
$readmeContent += "- configs/ : Config files`n"
$readmeContent += "- scripts/ : Training scripts (train_kaggle_parallel.py)`n`n"
$readmeContent += "Usage:`n"
$readmeContent += "1. Upload this zip to Kaggle Datasets`n"
$readmeContent += "2. Add dataset to Notebook`n"
$readmeContent += "3. Run scripts/train_kaggle_parallel.py`n`n"
$readmeContent += "Features:`n"
$readmeContent += "- Parallel environment training (3-10x faster)`n"
$readmeContent += "- Batch perception processing`n"
$readmeContent += "- Optimized reward calculator`n"
$readmeContent += "- Stable training configuration`n"

$readmeContent | Out-File "$uploadDir\README.txt" -Encoding UTF8

Write-Host "`nCreating zip file (using Unix path format)..." -ForegroundColor Cyan

# Use Python script to create zip file
python scripts/create_kaggle_zip_parallel.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "`n[ERROR] Failed to create zip file!" -ForegroundColor Red
    Write-Host "  Please check error messages" -ForegroundColor Yellow
    exit 1
}

Write-Host "`n[SUCCESS] Upload package prepared!" -ForegroundColor Green
Write-Host "`nFile locations:" -ForegroundColor Yellow
Write-Host "  - Folder: $uploadDir\" -ForegroundColor White
Write-Host "  - Zip file: robotics_kaggle_parallel.zip" -ForegroundColor White
Write-Host "`nNext steps:" -ForegroundColor Yellow
Write-Host "  1. Upload robotics_kaggle_parallel.zip to Kaggle Datasets" -ForegroundColor White
Write-Host "  2. Add dataset to your Notebook" -ForegroundColor White
Write-Host "  3. Run scripts/train_kaggle_parallel.py" -ForegroundColor White
Write-Host "`nNote: This is the parallel computing version, training will be 3-10x faster!" -ForegroundColor Cyan
