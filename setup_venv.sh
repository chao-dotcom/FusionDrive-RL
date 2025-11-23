#!/bin/bash
# Linux/Mac 虚拟环境快速设置脚本
# 使用方法: bash setup_venv.sh 或 chmod +x setup_venv.sh && ./setup_venv.sh

echo "========================================"
echo "自动驾驶RL系统 - 虚拟环境设置"
echo "========================================"
echo ""

# 检查Python是否安装
echo "1. 检查Python安装..."
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version)
    echo "   ✓ $PYTHON_VERSION"
else
    echo "   ✗ 未找到Python3，请先安装Python 3.8+"
    exit 1
fi

# 创建虚拟环境
echo ""
echo "2. 创建虚拟环境..."
if [ -d "venv" ]; then
    echo "   ⚠ 虚拟环境已存在"
    read -p "   是否重新创建? (y/N) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf venv
        python3 -m venv venv
        echo "   ✓ 虚拟环境已重新创建"
    fi
else
    python3 -m venv venv
    echo "   ✓ 虚拟环境已创建"
fi

# 激活虚拟环境
echo ""
echo "3. 激活虚拟环境..."
source venv/bin/activate
echo "   ✓ 虚拟环境已激活"

# 升级pip
echo ""
echo "4. 升级pip..."
python -m pip install --upgrade pip
echo "   ✓ pip已升级"

# 安装依赖
echo ""
echo "5. 安装项目依赖..."
echo "   这可能需要几分钟..."
pip install -r requirements.txt
if [ $? -eq 0 ]; then
    echo "   ✓ 依赖安装完成"
else
    echo "   ✗ 依赖安装失败"
    exit 1
fi

# 验证安装
echo ""
echo "6. 验证安装..."
python -c "import torch; print(f'   ✓ PyTorch {torch.__version__}')"
python -c "import torch; print(f'   ✓ CUDA可用: {torch.cuda.is_available()}')"
python -c "import numpy, cv2, yaml; print('   ✓ 基础依赖检查通过')"

echo ""
echo "========================================"
echo "设置完成！"
echo "========================================"
echo ""
echo "下一步:"
echo "1. 确保虚拟环境已激活（命令行前应显示 (venv)）"
echo "2. 启动CARLA服务器（如果需要）"
echo "3. 运行测试脚本: python test_basic_training.py"
echo ""
echo "提示: 每次打开新终端时，运行以下命令激活虚拟环境:"
echo "   source venv/bin/activate"
echo ""






