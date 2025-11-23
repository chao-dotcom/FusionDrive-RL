# Cell 1: 环境检查和路径设置
# ============================================================================
# Cell 1: Handle Directory Dataset
# ============================================================================
import os, sys, torch, zipfile, shutil
from pathlib import Path

print("="*80)
print("Kaggle Parallel Training Setup")
print("="*80)

KAGGLE_INPUT = Path('/kaggle/input')
KAGGLE_WORKING = Path('/kaggle/working')

# Find robotics dataset (directory or zip)
robotics_item = None
for item in KAGGLE_INPUT.iterdir():
    if 'robotics' in item.name.lower():
        robotics_item = item
        print(f"✅ Found: {item.name} ({'DIR' if item.is_dir() else 'FILE'})")
        break

if not robotics_item:
    raise FileNotFoundError("No robotics dataset found!")

# Handle directory (your case)
if robotics_item.is_dir():
    print(f"\nCopying directory to /kaggle/working/...")
    dest = KAGGLE_WORKING / robotics_item.name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(robotics_item, dest)
    print("✅ Copied")
    
    # Find project root
    if (dest / 'src_pc').exists():
        project_root = dest
    else:
        # Check subdirectories
        for subitem in dest.iterdir():
            if subitem.is_dir() and (subitem / 'src_pc').exists():
                project_root = subitem
                break
        else:
            project_root = dest

# Handle zip (if you upload zip later)
elif robotics_item.suffix == '.zip':
    print(f"\nExtracting zip...")
    with zipfile.ZipFile(robotics_item, 'r') as z:
        z.extractall(KAGGLE_WORKING)
    print("✅ Extracted")
    project_root = KAGGLE_WORKING if (KAGGLE_WORKING / 'src_pc').exists() else None
    if not project_root:
        for item in KAGGLE_WORKING.iterdir():
            if item.is_dir() and (item / 'src_pc').exists():
                project_root = item
                break

# Recursive search if needed
if not (project_root / 'src_pc').exists():
    print("Searching recursively...")
    for root, dirs, files in os.walk(KAGGLE_WORKING):
        if 'src_pc' in dirs:
            potential = Path(root)
            if (potential / 'src_pc' / '__init__.py').exists():
                project_root = potential
                break

if not (project_root / 'src_pc').exists():
    raise FileNotFoundError("src_pc not found!")

print(f"\n✅ Project root: {project_root}")

# Set paths
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src_pc'))

# Test imports
print("\nTesting imports...")
import src_pc
from src_pc.environments.mock_env import MockCARLAEnvironment
from src_pc.training.parallel_trainer import ParallelSACTrainer
from src.models.sac_agent import SACAgent
from src.models.perception.fusion_module import PerceptionPipeline

print("✅ All imports successful!")
print("\n" + "="*80)
print("Ready for training!")
print("="*80)

