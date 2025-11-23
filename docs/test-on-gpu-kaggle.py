# Cell 1: 环境检查和路径设置
import os
import sys
import torch
from pathlib import Path
import zipfile
import shutil

print("="*80)
print("环境检查")
print("="*80)
print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

# Kaggle路径
KAGGLE_INPUT = Path('/kaggle/input')
KAGGLE_WORKING = Path('/kaggle/working')

print("\n" + "="*80)
print("查找并复制项目文件")
print("="*80)
print("⚠️  注意: /kaggle/input/是只读的，需要复制到/kaggle/working/")

# 查找项目文件
input_item = None
for item in KAGGLE_INPUT.iterdir():
    print(f"找到: {item.name}")
    if 'robotics' in item.name.lower() or item.suffix == '.zip':
        input_item = item
        break

if input_item is None:
    raise FileNotFoundError("在KAGGLE_INPUT中找不到项目文件")

# 复制/解压到working目录
if input_item.suffix == '.zip':
    print(f"\n解压 {input_item.name} 到 /kaggle/working/...")
    with zipfile.ZipFile(input_item, 'r') as zip_ref:
        zip_ref.extractall(KAGGLE_WORKING)
    print("✅ 解压完成")
else:
    print(f"\n复制 {input_item.name} 到 /kaggle/working/...")
    dest = KAGGLE_WORKING / input_item.name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(input_item, dest)
    print("✅ 复制完成")

# 在working目录中查找项目根目录
project_root = None
for root, dirs, files in os.walk(KAGGLE_WORKING):
    root_path = Path(root)
    if (root_path / 'src').exists() and (root_path / 'scripts').exists():
        if (root_path / 'scripts' / 'train_kaggle.py').exists():
            project_root = root_path
            print(f"\n✅ 找到项目: {root_path}")
            break

if project_root is None:
    print("\n❌ 找不到项目文件!")
    print("KAGGLE_WORKING内容:")
    for item in sorted(KAGGLE_WORKING.iterdir()):
        print(f"  - {item.name}")
    raise FileNotFoundError("找不到项目文件")

# 验证
print(f"\n验证:")
print(f"  src/存在: {(project_root / 'src').exists()}")
print(f"  scripts/存在: {(project_root / 'scripts').exists()}")
print(f"  train_kaggle.py存在: {(project_root / 'scripts' / 'train_kaggle.py').exists()}")

# 添加到Python路径
sys.path.insert(0, str(project_root))
print(f"\n✅ 路径已设置: {project_root}")



# Cell2 : 下載資料
# Cell 2: 使用已上传的 nuScenes Kaggle Dataset（最终修复版）
import os
from pathlib import Path

print("="*80)
print("使用已上传的 nuScenes v1.0-mini 数据集")
print("="*80)

# 你上传到 Kaggle 的数据集位置
DATA_DIR = Path('/kaggle/input/nuscenes-v1mini')

# 检查路径是否存在
if not DATA_DIR.exists():
    raise FileNotFoundError("❌ 找不到 /kaggle/input/nuscenes-v1mini，请确认你已在左侧 Add Data 加进去")

print(f"📁 数据集目录: {DATA_DIR}")

# 安装 nuscenes-devkit
print("\n[1/3] 安装 nuscenes-devkit...")
os.system("pip install nuscenes-devkit -q")
print("✅ nuscenes-devkit 已安装")

# 克隆 nuscenes-devkit（只为了使用 tools，不需要下载脚本）
print("\n[2/3] 克隆 nuscenes-devkit（如果已存在则跳过）...")
devkit_path = Path('/kaggle/working/nuscenes-devkit')
if not devkit_path.exists():
    os.system("cd /kaggle/working && git clone https://github.com/nutonomy/nuscenes-devkit.git -q")
    print("✅ 克隆完成")
else:
    print("✅ 已存在，无需重新克隆")

# 测试能否正常加载 NuScenes
print("\n[3/3] 测试 NuScenes 能否读取数据...")
from nuscenes.nuscenes import NuScenes

try:
    nusc = NuScenes(version='v1.0-mini', dataroot=str(DATA_DIR), verbose=True)
    print("\n🎉 成功载入 nuScenes v1.0-mini！")
    print("   你现在可以进行训练，不会再进入 Mock 模式")
except Exception as e:
    print("\n❌ 加载失败，请检查数据结构是否正确")
    print("错误：", e)



# Cell3: 執行
# Cell 3: 运行训练脚本
import sys
from pathlib import Path

# 确保project_root已设置（从Cell 1）
if 'project_root' not in globals():
    # 如果Cell 1没有运行，尝试查找
    KAGGLE_WORKING = Path('/kaggle/working')
    for item in KAGGLE_WORKING.iterdir():
        if item.is_dir() and (item / 'scripts' / 'train_kaggle.py').exists():
            project_root = item
            sys.path.insert(0, str(project_root))
            break
    else:
        raise FileNotFoundError("请先运行Cell 1")

print("="*80)
print("开始训练")
print("="*80)

# 运行训练脚本
exec(open(project_root / 'scripts' / 'train_kaggle.py').read())


# Cell 4: 查看和下载结果
# ============================================================================
from IPython.display import FileLink, display, Image
import json
import matplotlib.pyplot as plt
from pathlib import Path

print("="*80)
print("训练结果总结")
print("="*80)

# 结果目录
results_dir = Path('/kaggle/working/results')

if not results_dir.exists():
    print("❌ 结果目录不存在，训练可能未完成")
else:
    # 1. 加载并显示统计信息
    results_json = results_dir / 'training_results.json'
    if results_json.exists():
        print("\n[1/4] 训练统计信息")
        print("-" * 80)
        with open(results_json, 'r', encoding='utf-8') as f:
            results = json.load(f)
            stats = results.get('statistics', {})
            
        print(f"📊 总Episodes: {stats.get('total_episodes', 'N/A')}")
        print(f"📊 总步数: {stats.get('total_steps', 'N/A'):,}")
        print(f"📈 平均奖励: {stats.get('average_reward', 0):.2f} ± {stats.get('std_reward', 0):.2f}")
        print(f"🏆 最佳奖励: {stats.get('best_reward', 0):.2f}")
        print(f"✅ 成功率: {stats.get('success_rate', 0)*100:.1f}%")
        print(f"📏 平均Episode长度: {stats.get('average_episode_length', 0):.1f}")
        
        if 'start_time' in results:
            print(f"⏰ 开始时间: {results['start_time']}")
        if 'end_time' in results:
            print(f"⏰ 结束时间: {results['end_time']}")
    else:
        print("⚠️  未找到 training_results.json")
    
    # 2. 显示训练曲线
    plot_path = results_dir / 'training_curves.png'
    if plot_path.exists():
        print("\n[2/4] 训练曲线可视化")
        print("-" * 80)
        display(Image(str(plot_path)))
        print(f"📊 图表已保存: {plot_path.name}")
    else:
        print("⚠️  未找到训练曲线图")
    
    # 3. 列出所有可下载的文件
    print("\n[3/4] 可下载的文件")
    print("-" * 80)
    
    files_to_download = []
    for file in sorted(results_dir.rglob('*')):
        if file.is_file():
            size_mb = file.stat().st_size / (1024*1024)
            files_to_download.append((file, size_mb))
            print(f"  📄 {file.name}")
            print(f"     大小: {size_mb:.2f} MB")
            print(f"     路径: {file}")
            print()
    
    # 4. 提供下载链接
    print("[4/4] 下载链接")
    print("-" * 80)
    print("点击下面的链接下载文件:")
    print()
    
    for file, size_mb in files_to_download:
        if size_mb < 100:  # 只显示小于100MB的文件（Kaggle限制）
            try:
                display(FileLink(str(file), result_html_prefix="📥 "))
            except:
                print(f"  📥 {file.name} ({size_mb:.2f} MB)")
        else:
            print(f"  ⚠️  {file.name} ({size_mb:.2f} MB) - 文件太大，请使用Kaggle的Output下载")
    
    # 5. 重要文件提示
    print("\n" + "="*80)
    print("重要文件说明")
    print("="*80)
    print("📦 final_model.pt - 最终训练好的模型（包含agent和perception）")
    print("📊 training_results.json - 完整的训练历史和统计信息")
    print("📈 training_curves.png - 训练曲线可视化")
    print("💾 checkpoint_ep*.pt - 训练过程中的检查点（每20个episode）")
    print("\n💡 提示: 所有文件都在 /kaggle/working/results/ 目录下")
    print("💡 提示: 可以在Kaggle Notebook的Output部分下载所有文件")
