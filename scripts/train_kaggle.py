"""
Kaggle GPU训练脚本
专为Kaggle环境优化
"""
import sys
import os
from pathlib import Path

# Kaggle环境路径设置
if '/kaggle' in str(Path.cwd()):
    # 在Kaggle上运行
    KAGGLE_INPUT = Path('/kaggle/input')
    KAGGLE_WORKING = Path('/kaggle/working')
    # 查找项目根目录
    for item in KAGGLE_WORKING.iterdir():
        if item.is_dir() and ('robotics' in item.name.lower() or 'src' in item.name.lower()):
            PROJECT_ROOT = item
            break
    else:
        # 如果没找到，使用working目录
        PROJECT_ROOT = KAGGLE_WORKING
else:
    # 本地运行
    PROJECT_ROOT = Path(__file__).parent.parent
    KAGGLE_WORKING = PROJECT_ROOT

# 添加项目路径
sys.path.insert(0, str(PROJECT_ROOT))

# 强制清除所有已导入的模块，确保使用最新代码
import importlib

# 清除所有相关模块
modules_to_clear = []
for k in list(sys.modules.keys()):
    if k.startswith('src.') or 'models' in k or 'sac_agent' in k or 'actor' in k or 'critic' in k:
        modules_to_clear.append(k)
for module in modules_to_clear:
    if module in sys.modules:
        del sys.modules[module]

import torch
import numpy as np
import json
from datetime import datetime
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

# 正常导入项目模块（使用包导入，支持相对导入）
from src.environments.mock_env import MockCARLAEnvironment
from src.models.sac_agent import SACAgent
from src.models.perception.fusion_module import PerceptionPipeline

# 验证SACAgent是否有get_state_dict方法
if not hasattr(SACAgent, 'get_state_dict'):
    print("❌ 错误: SACAgent没有get_state_dict方法!")
    sac_file = PROJECT_ROOT / 'src' / 'models' / 'sac_agent.py'
    if sac_file.exists():
        content = sac_file.read_text()
        if 'def get_state_dict' in content:
            print("✅ 文件中包含get_state_dict方法，尝试重新加载模块...")
            # 强制重新加载
            if 'src.models.sac_agent' in sys.modules:
                importlib.reload(sys.modules['src.models.sac_agent'])
            from src.models.sac_agent import SACAgent
            if hasattr(SACAgent, 'get_state_dict'):
                print("✅ 重新加载后方法存在")
            else:
                raise AttributeError("重新加载后方法仍不存在")
        else:
            raise AttributeError("文件中不包含get_state_dict方法")
    else:
        raise FileNotFoundError(f"找不到文件: {sac_file}")
else:
    print("✅ SACAgent.get_state_dict方法已确认存在")

# 可选: 使用真实nuScenes数据
USE_REAL_DATA = False  # 设置为True使用真实数据
NUSCENES_DATA_DIR = KAGGLE_WORKING / 'data' / 'nuscenes'

print("="*80)
print("Kaggle GPU训练")
print("="*80)

# 检查GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"\n设备: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print("⚠️  警告: 未检测到GPU，训练会很慢")

# ============================================================================
# 配置
# ============================================================================
CONFIG = {
    'device': device,
    'num_episodes': 200,  # 可以根据GPU时间调整
    'max_episode_steps': 200,
    'batch_size': 64,  # GPU可以支持更大批次
    'learning_rate': 3e-4,
    'save_frequency': 20,  # 每20个episode保存
    'log_frequency': 5,    # 每5个episode记录
    'output_dir': KAGGLE_WORKING / 'results',
}

print(f"\n训练配置:")
for key, value in CONFIG.items():
    print(f"  {key}: {value}")

# ============================================================================
# 创建组件
# ============================================================================
print("\n[1/4] 创建训练组件...")

# 环境
if USE_REAL_DATA and (NUSCENES_DATA_DIR / 'v1.0-mini').exists():
    # 使用真实nuScenes数据
    print("使用真实nuScenes数据...")
    from src.data.data_loader import NuScenesDataset
    dataset = NuScenesDataset(
        dataroot=str(NUSCENES_DATA_DIR),
        version='v1.0-mini',
        split='train'
    )
    print(f"✅ 加载了 {len(dataset)} 个真实样本")
    # 注意: 需要修改训练循环以使用dataset
    # 这里暂时使用Mock环境
    env = MockCARLAEnvironment(
        target_speed=30.0,
        max_episode_steps=CONFIG['max_episode_steps']
    )
    print("⚠️  注意: 当前使用Mock环境，真实数据集成需要进一步开发")
else:
    # 使用Mock环境
    env = MockCARLAEnvironment(
        target_speed=30.0,
        max_episode_steps=CONFIG['max_episode_steps']
    )
    if USE_REAL_DATA:
        print("⚠️  警告: 未找到nuScenes数据，使用Mock环境")
        print(f"   请先运行 download_nuscenes.py 下载数据")

# 感知模块
perception = PerceptionPipeline(
    camera_feature_dim=256,
    lidar_feature_dim=256,
    state_dim=512,
    use_single_camera=True
).to(CONFIG['device'])

# 不使用预训练权重（避免下载）
from src.models.perception.camera_encoder import CameraEncoder
perception.camera_encoder = CameraEncoder(256, pretrained=False)
perception = perception.to(CONFIG['device'])
perception.eval()

# SAC智能体
agent = SACAgent(
    state_dim=512,
    action_dim=3,
    device=CONFIG['device'],
    actor_lr=CONFIG['learning_rate'],
    critic_lr=CONFIG['learning_rate'],
    replay_buffer_capacity=100000
)

# 再次验证实例是否有get_state_dict方法
if not hasattr(agent, 'get_state_dict'):
    print("\n❌ 严重错误: agent实例没有get_state_dict方法!")
    print("检查SACAgent类定义...")
    print(f"类方法: {[m for m in dir(SACAgent) if not m.startswith('_')]}")
    raise AttributeError("agent.get_state_dict方法不存在")
else:
    print("✅ agent实例有get_state_dict方法")

print("✅ 组件创建完成")

# ============================================================================
# 训练循环
# ============================================================================
print(f"\n[2/4] 开始训练 ({CONFIG['num_episodes']} episodes)...")
print("="*80)

# 创建输出目录
output_dir = Path(CONFIG['output_dir'])
output_dir.mkdir(parents=True, exist_ok=True)

# 记录数据
training_history = {
    'episode_rewards': [],
    'episode_lengths': [],
    'episode_successes': [],
    'config': {k: str(v) for k, v in CONFIG.items()},  # 转换为字符串以便JSON序列化
    'start_time': datetime.now().isoformat(),
}

# 训练循环
for episode in tqdm(range(CONFIG['num_episodes']), desc="Training"):
    obs = env.reset()
    episode_reward = 0.0
    episode_steps = 0
    done = False
    
    # 处理初始观察
    camera = torch.from_numpy(obs['camera']).unsqueeze(0).float().to(CONFIG['device'])
    lidar = torch.from_numpy(obs['lidar']).unsqueeze(0).float().to(CONFIG['device'])
    velocity = torch.from_numpy(obs['velocity']).unsqueeze(0).float().to(CONFIG['device'])
    acceleration = torch.from_numpy(obs['acceleration']).unsqueeze(0).float().to(CONFIG['device'])
    
    obs_dict = {
        'camera': camera,
        'lidar': lidar,
        'velocity': velocity,
        'acceleration': acceleration
    }
    
    with torch.no_grad():
        state = perception(obs_dict).cpu().numpy()[0]
    
    # Episode循环
    while not done and episode_steps < CONFIG['max_episode_steps']:
        # 选择动作
        if len(agent.replay_buffer) < CONFIG['batch_size']:
            action = np.random.uniform([-1, 0, 0], [1, 1, 1])
        else:
            action = agent.select_action(state, deterministic=False)
        
        # 环境步进
        next_obs, reward, done, info = env.step(action)
        episode_reward += reward
        episode_steps += 1
        
        # 处理下一个观察
        next_camera = torch.from_numpy(next_obs['camera']).unsqueeze(0).float().to(CONFIG['device'])
        next_lidar = torch.from_numpy(next_obs['lidar']).unsqueeze(0).float().to(CONFIG['device'])
        next_velocity = torch.from_numpy(next_obs['velocity']).unsqueeze(0).float().to(CONFIG['device'])
        next_acceleration = torch.from_numpy(next_obs['acceleration']).unsqueeze(0).float().to(CONFIG['device'])
        
        next_obs_dict = {
            'camera': next_camera,
            'lidar': next_lidar,
            'velocity': next_velocity,
            'acceleration': next_acceleration
        }
        
        with torch.no_grad():
            next_state = perception(next_obs_dict).cpu().numpy()[0]
        
        # 存储转换
        agent.store_transition(state, action, reward, next_state, done)
        
        # 更新智能体
        if len(agent.replay_buffer) >= CONFIG['batch_size']:
            if episode_steps % 4 == 0:
                agent.update(batch_size=CONFIG['batch_size'])
        
        state = next_state
        obs = next_obs
    
    # 记录结果
    training_history['episode_rewards'].append(float(episode_reward))
    training_history['episode_lengths'].append(int(episode_steps))
    training_history['episode_successes'].append(
        1 if not info.get('collision', False) and episode_steps >= CONFIG['max_episode_steps'] * 0.8 else 0
    )
    
    # 定期打印和保存
    if (episode + 1) % CONFIG['log_frequency'] == 0:
        avg_reward = np.mean(training_history['episode_rewards'][-CONFIG['log_frequency']:])
        print(f"\nEpisode {episode+1}: 平均奖励={avg_reward:.2f}, "
              f"当前奖励={episode_reward:.2f}, 步数={episode_steps}")
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / 1024**3
            print(f"  GPU显存: {allocated:.2f} GB")
    
    if (episode + 1) % CONFIG['save_frequency'] == 0:
        checkpoint_path = output_dir / f'checkpoint_ep{episode+1}.pt'
        # 确保方法存在
        if not hasattr(agent, 'get_state_dict'):
            raise AttributeError(f"Episode {episode+1}: agent.get_state_dict方法不存在!")
        torch.save({
            'episode': episode + 1,
            'agent_state_dict': agent.get_state_dict(),
            'perception_state_dict': perception.state_dict(),
        }, checkpoint_path)
        print(f"💾 检查点已保存: {checkpoint_path}")

# ============================================================================
# 保存结果
# ============================================================================
print("\n[3/4] 保存训练结果...")

training_history['end_time'] = datetime.now().isoformat()

# 计算统计信息
stats = {
    'average_reward': float(np.mean(training_history['episode_rewards'])),
    'std_reward': float(np.std(training_history['episode_rewards'])),
    'final_reward': float(training_history['episode_rewards'][-1]),
    'best_reward': float(np.max(training_history['episode_rewards'])),
    'average_episode_length': float(np.mean(training_history['episode_lengths'])),
    'success_rate': float(np.mean(training_history['episode_successes'])),
    'total_episodes': len(training_history['episode_rewards']),
    'total_steps': sum(training_history['episode_lengths']),
}

training_history['statistics'] = stats

# 保存JSON结果
results_path = output_dir / 'training_results.json'
with open(results_path, 'w', encoding='utf-8') as f:
    json.dump(training_history, f, indent=2, ensure_ascii=False)

# 保存最终模型
if not hasattr(agent, 'get_state_dict'):
    raise AttributeError("保存最终模型时: agent.get_state_dict方法不存在!")
final_model_path = output_dir / 'final_model.pt'
torch.save({
    'agent_state_dict': agent.get_state_dict(),
    'perception_state_dict': perception.state_dict(),
    'statistics': stats,
}, final_model_path)

print(f"✅ 结果已保存: {results_path}")
print(f"✅ 模型已保存: {final_model_path}")

# ============================================================================
# 生成可视化
# ============================================================================
print("\n[4/4] 生成训练曲线...")

episodes = np.arange(1, len(training_history['episode_rewards']) + 1)
rewards = np.array(training_history['episode_rewards'])

# 绘制训练曲线
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# 奖励曲线
axes[0].plot(episodes, rewards, alpha=0.3, color='blue', label='原始奖励')
rewards_smooth = uniform_filter1d(rewards, size=10)
axes[0].plot(episodes, rewards_smooth, color='blue', linewidth=2, label='平滑奖励')
axes[0].set_xlabel('Episode')
axes[0].set_ylabel('累积奖励')
axes[0].set_title('训练奖励曲线 (真实数据)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 成功率
successes = np.array(training_history['episode_successes'])
success_rate_ma = uniform_filter1d(successes, size=20) * 100
axes[1].plot(episodes, success_rate_ma, color='green', linewidth=2)
axes[1].set_xlabel('Episode')
axes[1].set_ylabel('成功率 (%)')
axes[1].set_title('成功率 (20-episode移动平均)')
axes[1].set_ylim(0, 100)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = output_dir / 'training_curves.png'
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 训练曲线已保存: {plot_path}")

# ============================================================================
# 打印总结
# ============================================================================
print("\n" + "="*80)
print("训练完成!")
print("="*80)
print(f"平均奖励: {stats['average_reward']:.2f} ± {stats['std_reward']:.2f}")
print(f"成功率: {stats['success_rate']*100:.1f}%")
print(f"最佳奖励: {stats['best_reward']:.2f}")
print(f"平均Episode长度: {stats['average_episode_length']:.1f}")
print(f"总步数: {stats['total_steps']}")
print("="*80)
print(f"\n所有结果保存在: {output_dir}")
print("可以在Kaggle Notebook的输出中下载这些文件")

env.close()
