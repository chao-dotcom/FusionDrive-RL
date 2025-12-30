"""验证导出的 TorchScript 模型可以正常加载和推理

Usage:
    python scripts/verify_exported_model.py
"""
import torch
import os


def verify_torchscript_model(model_path='artifacts/model_ts.pt'):
    """验证 TorchScript 模型"""
    if not os.path.exists(model_path):
        print(f"错误：模型文件不存在: {model_path}")
        return False
    
    print(f"加载模型: {model_path}")
    model = torch.jit.load(model_path)
    model.eval()
    
    print("模型加载成功！")
    print(f"模型大小: {os.path.getsize(model_path) / 1024 / 1024:.2f} MB")
    
    # 创建示例输入
    camera = torch.randn(1, 3, 128, 128)
    lidar = torch.randn(1, 1024, 4)
    velocity = torch.randn(1, 3)
    acceleration = torch.randn(1, 3)
    
    print("\n运行推理...")
    with torch.no_grad():
        action = model(camera, lidar, velocity, acceleration)
    
    print(f"输出动作: {action}")
    print(f"动作形状: {action.shape}")
    print(f"动作范围: [{action.min():.3f}, {action.max():.3f}]")
    
    # 验证输出
    assert action.shape == (1, 3), f"期望形状 (1, 3), 得到 {action.shape}"
    assert torch.all(torch.abs(action) <= 1.0), "动作应该在 [-1, 1] 范围内"
    
    print("\n✓ 模型验证通过！")
    return True


if __name__ == '__main__':
    verify_torchscript_model()
