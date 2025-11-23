# Windows PowerShell 虚拟环境快速设置脚本
# 使用方法: .\setup_venv.ps1

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "自动驾驶RL系统 - 虚拟环境设置" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 检查Python是否安装
Write-Host "1. 检查Python安装..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "   ✓ $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "   ✗ 未找到Python，请先安装Python 3.8+" -ForegroundColor Red
    exit 1
}

# 创建虚拟环境
Write-Host ""
Write-Host "2. 创建虚拟环境..." -ForegroundColor Yellow
if (Test-Path "venv") {
    Write-Host "   ⚠ 虚拟环境已存在，跳过创建" -ForegroundColor Yellow
    $recreate = Read-Host "   是否重新创建? (y/N)"
    if ($recreate -eq "y" -or $recreate -eq "Y") {
        Remove-Item -Recurse -Force venv
        python -m venv venv
        Write-Host "   ✓ 虚拟环境已重新创建" -ForegroundColor Green
    }
} else {
    python -m venv venv
    Write-Host "   ✓ 虚拟环境已创建" -ForegroundColor Green
}

# 激活虚拟环境
Write-Host ""
Write-Host "3. 激活虚拟环境..." -ForegroundColor Yellow
try {
    & .\venv\Scripts\Activate.ps1
    Write-Host "   ✓ 虚拟环境已激活" -ForegroundColor Green
} catch {
    Write-Host "   ⚠ 激活失败，可能需要设置执行策略" -ForegroundColor Yellow
    Write-Host "   运行: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser" -ForegroundColor Yellow
}

# 升级pip
Write-Host ""
Write-Host "4. 升级pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip
Write-Host "   ✓ pip已升级" -ForegroundColor Green

# 安装依赖
Write-Host ""
Write-Host "5. 安装项目依赖..." -ForegroundColor Yellow
Write-Host "   这可能需要几分钟..." -ForegroundColor Gray
pip install -r requirements.txt
if ($LASTEXITCODE -eq 0) {
    Write-Host "   ✓ 依赖安装完成" -ForegroundColor Green
} else {
    Write-Host "   ✗ 依赖安装失败" -ForegroundColor Red
    exit 1
}

# 验证安装
Write-Host ""
Write-Host "6. 验证安装..." -ForegroundColor Yellow
python -c "import torch; print(f'   ✓ PyTorch {torch.__version__}')"
python -c "import torch; print(f'   ✓ CUDA可用: {torch.cuda.is_available()}')"
python -c "import numpy, cv2, yaml; print('   ✓ 基础依赖检查通过')"

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "设置完成！" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "下一步:" -ForegroundColor Yellow
Write-Host "1. 确保虚拟环境已激活（命令行前应显示 (venv)）" -ForegroundColor White
Write-Host "2. 启动CARLA服务器（如果需要）" -ForegroundColor White
Write-Host "3. 运行测试脚本: python test_basic_training.py" -ForegroundColor White
Write-Host ""
Write-Host "提示: 每次打开新终端时，运行以下命令激活虚拟环境:" -ForegroundColor Gray
Write-Host "   .\venv\Scripts\Activate.ps1" -ForegroundColor Gray
Write-Host ""






