
### Cell 0: Check configuration
# Complete Setup + Training in ONE Cell
import os, sys, torch, zipfile, shutil
from pathlib import Path

print("="*80)
print("Kaggle Parallel Training - Complete")
print("="*80)

KAGGLE_INPUT = Path('/kaggle/input')
KAGGLE_WORKING = Path('/kaggle/working')

# Find and copy dataset
robotics_item = None
for item in KAGGLE_INPUT.iterdir():
    if 'robotics' in item.name.lower():
        robotics_item = item
        break

if robotics_item.is_dir():
    dest = KAGGLE_WORKING / robotics_item.name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(robotics_item, dest)
    project_root = dest if (dest / 'src_pc').exists() else dest
else:
    with zipfile.ZipFile(robotics_item, 'r') as z:
        z.extractall(KAGGLE_WORKING)
    project_root = KAGGLE_WORKING

# Set paths
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'src_pc'))

# Test imports
import src_pc
from src_pc.environments.mock_env import MockCARLAEnvironment
from src_pc.training.parallel_trainer import ParallelSACTrainer
from src.models.sac_agent import SACAgent
from src.models.perception.fusion_module import PerceptionPipeline

print("✅ Setup complete!")
print(f"Project root: {project_root}")

# Run training
print("\n" + "="*80)
print("Starting Training")
print("="*80)
exec(open(project_root / 'scripts' / 'train_kaggle_parallel.py').read())

### Cell1 : Start running
"""
Kaggle GPU Parallel Training Script
Optimized for parallel environment training with batch processing
"""
import sys
import os
from pathlib import Path

# Kaggle environment path setup
if '/kaggle' in str(Path.cwd()):
    KAGGLE_INPUT = Path('/kaggle/input')
    KAGGLE_WORKING = Path('/kaggle/working')
    for item in KAGGLE_WORKING.iterdir():
        if item.is_dir() and ('robotics' in item.name.lower() or 'src' in item.name.lower()):
            PROJECT_ROOT = item
            break
    else:
        PROJECT_ROOT = KAGGLE_WORKING
else:
    PROJECT_ROOT = Path(__file__).parent.parent
    KAGGLE_WORKING = PROJECT_ROOT

# Add project paths - IMPORTANT: Must be before any imports
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src_pc') if (PROJECT_ROOT / 'src_pc').exists() else str(PROJECT_ROOT))

# Verify paths
print(f"PROJECT_ROOT: {PROJECT_ROOT}")
print(f"src_pc exists: {(PROJECT_ROOT / 'src_pc').exists()}")
print(f"src exists: {(PROJECT_ROOT / 'src').exists()}")
if (PROJECT_ROOT / 'src_pc').exists():
    print(f"src_pc/__init__.py exists: {(PROJECT_ROOT / 'src_pc' / '__init__.py').exists()}")

# Clear module cache
import importlib
modules_to_clear = []
for k in list(sys.modules.keys()):
    if k.startswith('src') or 'models' in k or 'sac_agent' in k:
        modules_to_clear.append(k)
for module in modules_to_clear:
    if module in sys.modules:
        del sys.modules[module]

import torch
import numpy as np
import json
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

# Import parallel computing modules
# Try importing with error handling
try:
    from src_pc.environments.mock_env import MockCARLAEnvironment
    from src_pc.training.parallel_trainer import ParallelSACTrainer
    print("✅ Successfully imported src_pc modules")
except ImportError as e:
    print(f"❌ Error importing src_pc: {e}")
    print(f"   PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"   Python path: {sys.path[:5]}")
    print(f"   Checking for src_pc...")
    if (PROJECT_ROOT / 'src_pc').exists():
        print(f"   ✅ src_pc directory exists")
        print(f"   Files in src_pc: {list((PROJECT_ROOT / 'src_pc').iterdir())[:10]}")
    else:
        print(f"   ❌ src_pc directory NOT found!")
        print(f"   Available directories: {[d.name for d in PROJECT_ROOT.iterdir() if d.is_dir()]}")
    raise

from src.models.sac_agent import SACAgent
from src.models.perception.fusion_module import PerceptionPipeline

# Verify SACAgent has get_state_dict
if not hasattr(SACAgent, 'get_state_dict'):
    print("❌ Error: SACAgent missing get_state_dict method!")
    raise AttributeError("SACAgent.get_state_dict method not found")
else:
    print("✅ SACAgent.get_state_dict method confirmed")

print("="*80)
print("Kaggle GPU Parallel Training")
print("="*80)

# Check GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"\nDevice: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print("⚠️  Warning: No GPU detected, training will be slow")

# ============================================================================
# Configuration (Optimized for Stable Training)
# ============================================================================
CONFIG = {
    'device': device,
    'num_envs': 4,  # Number of parallel environments
    'num_episodes': 500,  # Increased for better learning (was 200)
    'max_episode_steps': 200,
    'batch_size': 64,
    'learning_rate': 1e-4,  # Reduced for stability (was 3e-4)
    'start_training_step': 5000,  # More exploration before training (NEW)
    'update_frequency': 4,  # Update agent every N steps
    'save_frequency': 50,  # Save less frequently (was 20)
    'log_frequency': 10,  # Log more frequently (was 5)
    'output_dir': KAGGLE_WORKING / 'results_parallel',
}

print(f"\nTraining Configuration:")
for key, value in CONFIG.items():
    print(f"  {key}: {value}")

# ============================================================================
# Dataset Setup (nuScenes)
# ============================================================================
# Optional: Use real nuScenes data if available in Kaggle
USE_REAL_DATA = False  # Set to True to use real nuScenes data
NUSCENES_DATA_DIR = None

# Check for nuScenes dataset in Kaggle input
if '/kaggle' in str(Path.cwd()):
    # Common Kaggle dataset names for nuScenes
    possible_paths = [
        Path('/kaggle/input/nuscenes-v1mini'),
        Path('/kaggle/input/nuscenes-v1-0-mini'),
        Path('/kaggle/input/nuscenes'),
    ]
    
    for path in possible_paths:
        if path.exists() and (path / 'v1.0-mini').exists():
            NUSCENES_DATA_DIR = path
            USE_REAL_DATA = True
            print(f"✅ Found nuScenes dataset at: {path}")
            break
    
    if USE_REAL_DATA and NUSCENES_DATA_DIR:
        print(f"📁 Using nuScenes data from: {NUSCENES_DATA_DIR}")
    else:
        print("ℹ️  Using Mock environment (nuScenes dataset not found)")
        print("   To use real data, add nuScenes dataset to Kaggle Notebook")
        print("   Expected path: /kaggle/input/nuscenes-v1mini")
else:
    # Local environment
    local_data_path = PROJECT_ROOT / 'data'
    if local_data_path.exists() and (local_data_path / 'v1.0-mini').exists():
        NUSCENES_DATA_DIR = local_data_path
        USE_REAL_DATA = True
        print(f"✅ Found local nuScenes dataset at: {local_data_path}")

# ============================================================================
# Create Components
# ============================================================================
print("\n[1/4] Creating training components...")

# Environment factory function
def make_env():
    """Create a single environment instance."""
    # Note: Currently parallel trainer uses Mock environment
    # Real nuScenes integration would require custom environment wrapper
    # For now, we use Mock environment even if data is available
    return MockCARLAEnvironment(
        target_speed=30.0,
        max_episode_steps=CONFIG['max_episode_steps']
    )

if USE_REAL_DATA and NUSCENES_DATA_DIR:
    print("⚠️  Note: Real nuScenes data detected but parallel trainer")
    print("   currently uses Mock environment. Real data integration")
    print("   requires additional environment wrapper development.")

# Perception module
perception = PerceptionPipeline(
    camera_feature_dim=256,
    lidar_feature_dim=256,
    state_dim=512,
    use_single_camera=True
).to(CONFIG['device'])

# Use non-pretrained camera encoder to avoid downloads
from src.models.perception.camera_encoder import CameraEncoder
perception.camera_encoder = CameraEncoder(256, pretrained=False)
perception = perception.to(CONFIG['device'])
perception.eval()

# SAC Agent (with optimized learning rates)
agent = SACAgent(
    state_dim=512,
    action_dim=3,
    device=CONFIG['device'],
    actor_lr=CONFIG['learning_rate'],
    critic_lr=CONFIG['learning_rate'],
    alpha_lr=CONFIG['learning_rate'],  # Explicit alpha learning rate
    replay_buffer_capacity=200000,  # Increased buffer size
    auto_tune_alpha=True  # Enable automatic temperature tuning
)

# Verify agent has get_state_dict
if not hasattr(agent, 'get_state_dict'):
    raise AttributeError("agent.get_state_dict method not found")
else:
    print("✅ Agent instance has get_state_dict method")

print("✅ Components created")

# ============================================================================
# Create Parallel Trainer
# ============================================================================
print(f"\n[2/4] Creating parallel trainer ({CONFIG['num_envs']} environments)...")

trainer = ParallelSACTrainer(
    env_fn=make_env,
    agent=agent,
    perception=perception,
    num_envs=CONFIG['num_envs'],
    num_episodes=CONFIG['num_episodes'],
    max_episode_steps=CONFIG['max_episode_steps'],
    batch_size=CONFIG['batch_size'],
    update_frequency=CONFIG['update_frequency'],
    device=CONFIG['device'],
    log_frequency=CONFIG['log_frequency'],
    save_frequency=CONFIG['save_frequency'],
    start_training_step=CONFIG['start_training_step']  # Exploration steps
)

# ============================================================================
# Training
# ============================================================================
print(f"\n[3/4] Starting parallel training...")
print("="*80)

# Create output directory
output_dir = Path(CONFIG['output_dir'])
output_dir.mkdir(parents=True, exist_ok=True)

# Training history
training_history = {
    'episode_rewards': [],
    'episode_lengths': [],
    'episode_successes': [],
    'config': {k: str(v) for k, v in CONFIG.items()},
    'start_time': datetime.now().isoformat(),
}

# Run training
try:
    trainer.train(output_dir=output_dir)
    
    # Collect training history
    training_history['episode_rewards'] = trainer.episode_rewards
    training_history['episode_lengths'] = trainer.episode_lengths
    training_history['episode_successes'] = trainer.episode_successes
    
except KeyboardInterrupt:
    print("\n⚠️  Training interrupted by user")
except Exception as e:
    print(f"\n❌ Training error: {e}")
    import traceback
    traceback.print_exc()
    raise

# ============================================================================
# Save Results
# ============================================================================
print("\n[4/4] Saving training results...")

training_history['end_time'] = datetime.now().isoformat()

# Calculate statistics
stats = {
    'average_reward': float(np.mean(training_history['episode_rewards'])),
    'std_reward': float(np.std(training_history['episode_rewards'])),
    'final_reward': float(training_history['episode_rewards'][-1]) if training_history['episode_rewards'] else 0.0,
    'best_reward': float(np.max(training_history['episode_rewards'])) if training_history['episode_rewards'] else 0.0,
    'average_episode_length': float(np.mean(training_history['episode_lengths'])),
    'success_rate': float(np.mean(training_history['episode_successes'])),
    'total_episodes': len(training_history['episode_rewards']),
    'total_steps': sum(training_history['episode_lengths']),
    'num_parallel_envs': CONFIG['num_envs'],
}

training_history['statistics'] = stats

# Save JSON results
results_path = output_dir / 'training_results.json'
with open(results_path, 'w', encoding='utf-8') as f:
    json.dump(training_history, f, indent=2, ensure_ascii=False)

# Save final model
final_model_path = output_dir / 'final_model.pt'
torch.save({
    'agent_state_dict': agent.get_state_dict(),
    'perception_state_dict': perception.state_dict(),
    'statistics': stats,
}, final_model_path)

print(f"✅ Results saved: {results_path}")
print(f"✅ Model saved: {final_model_path}")

# ============================================================================
# Generate Visualizations
# ============================================================================
print("\n[5/5] Generating training curves...")

if len(training_history['episode_rewards']) > 0:
    episodes = np.arange(1, len(training_history['episode_rewards']) + 1)
    rewards = np.array(training_history['episode_rewards'])
    
    # Plot training curves
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Reward curve
    axes[0].plot(episodes, rewards, alpha=0.3, color='blue', label='Raw rewards')
    rewards_smooth = uniform_filter1d(rewards, size=10)
    axes[0].plot(episodes, rewards_smooth, color='blue', linewidth=2, label='Smoothed rewards')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Cumulative Reward')
    axes[0].set_title(f'Training Reward Curve (Parallel: {CONFIG["num_envs"]} envs)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Success rate
    successes = np.array(training_history['episode_successes'])
    success_rate_ma = uniform_filter1d(successes, size=20) * 100
    axes[1].plot(episodes, success_rate_ma, color='green', linewidth=2)
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Success Rate (%)')
    axes[1].set_title('Success Rate (20-episode moving average)')
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = output_dir / 'training_curves.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Training curves saved: {plot_path}")

# ============================================================================
# Print Summary
# ============================================================================
print("\n" + "="*80)
print("Training Complete!")
print("="*80)
print(f"Average reward: {stats['average_reward']:.2f} ± {stats['std_reward']:.2f}")
print(f"Success rate: {stats['success_rate']*100:.1f}%")
print(f"Best reward: {stats['best_reward']:.2f}")
print(f"Average episode length: {stats['average_episode_length']:.1f}")
print(f"Total steps: {stats['total_steps']}")
print(f"Parallel environments: {stats['num_parallel_envs']}")
print("="*80)
print(f"\nAll results saved in: {output_dir}")
print("You can download these files from Kaggle Notebook output")

