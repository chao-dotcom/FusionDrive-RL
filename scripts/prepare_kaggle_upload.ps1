# 准备Kaggle上传文件
# Windows PowerShell脚本

Write-Host "准备Kaggle上传文件..." -ForegroundColor Green

$uploadDir = "kaggle_upload"
if (Test-Path $uploadDir) {
    Write-Host "删除旧的上传目录..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $uploadDir
}
New-Item -ItemType Directory -Path $uploadDir | Out-Null

Write-Host "复制必要文件夹..." -ForegroundColor Cyan

# 复制源代码
if (Test-Path "src") {
    Copy-Item -Recurse -Path "src" -Destination "$uploadDir\src" -Force
    Write-Host "  ✓ src/" -ForegroundColor Green
} else {
    Write-Host "  ✗ src/ 不存在" -ForegroundColor Red
}

# 复制配置文件
if (Test-Path "configs") {
    Copy-Item -Recurse -Path "configs" -Destination "$uploadDir\configs" -Force
    Write-Host "  ✓ configs/" -ForegroundColor Green
}

# 复制脚本
if (Test-Path "scripts") {
    Write-Host "  复制scripts文件夹..." -ForegroundColor Cyan
    Copy-Item -Recurse -Path "scripts" -Destination "$uploadDir\scripts" -Force
    if (Test-Path "$uploadDir\scripts\train_kaggle.py") {
        Write-Host "  ✓ scripts/ (包含train_kaggle.py)" -ForegroundColor Green
    } else {
        Write-Host "  ⚠️  scripts/已复制，但train_kaggle.py不存在" -ForegroundColor Yellow
        Write-Host "     scripts/中的文件:" -ForegroundColor Yellow
        Get-ChildItem "$uploadDir\scripts" -Filter "*.py" | ForEach-Object {
            Write-Host "       - $($_.Name)" -ForegroundColor Yellow
        }
    }
} else {
    Write-Host "  ✗ scripts/ 不存在" -ForegroundColor Red
    Write-Host "    当前目录: $(Get-Location)" -ForegroundColor Yellow
    Write-Host "    请确保在项目根目录运行此脚本" -ForegroundColor Yellow
}

# 复制requirements（如果有）
if (Test-Path "requirements.txt") {
    Copy-Item "requirements.txt" -Destination "$uploadDir\requirements.txt" -Force
    Write-Host "  ✓ requirements.txt" -ForegroundColor Green
}

# 创建说明文件
$readmeContent = "Kaggle Upload Package`n"
$readmeContent += "==================`n`n"
$readmeContent += "Contains:`n"
$readmeContent += "- src/ : Source code`n"
$readmeContent += "- configs/ : Config files (if any)`n"
$readmeContent += "- scripts/ : Training scripts (includes train_kaggle.py)`n`n"
$readmeContent += "Usage:`n"
$readmeContent += "1. Upload this zip to Kaggle Datasets`n"
$readmeContent += "2. Add dataset to Notebook`n"
$readmeContent += "3. Run scripts/train_kaggle.py`n"

$readmeContent | Out-File "$uploadDir\README.txt" -Encoding UTF8

Write-Host "`n创建压缩包（使用Unix路径格式）..." -ForegroundColor Cyan

# 使用单独的Python脚本创建zip文件
python scripts/create_kaggle_zip.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "`n❌ 创建zip文件失败!" -ForegroundColor Red
    Write-Host "   请检查错误信息" -ForegroundColor Yellow
    exit 1
}

Write-Host "`n✅ 上传包已准备完成!" -ForegroundColor Green
Write-Host "`n文件位置:" -ForegroundColor Yellow
Write-Host "  - 文件夹: $uploadDir\" -ForegroundColor White
Write-Host "  - 压缩包: robotics_kaggle.zip" -ForegroundColor White
Write-Host "`n下一步:" -ForegroundColor Yellow
Write-Host "  1. 上传 robotics_kaggle.zip 到Kaggle Datasets" -ForegroundColor White
Write-Host "  2. 在Kaggle Notebook中添加这个Dataset" -ForegroundColor White
Write-Host "  3. 运行训练脚本" -ForegroundColor White
