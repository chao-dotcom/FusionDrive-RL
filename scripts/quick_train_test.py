"""快速端到端训练测试 - 验证整个系统是否可以运行

这个脚本会：
1. 创建 mock 环境（不需要 CARLA）
2. 初始化 SAC agent 和 perception 模块
3. 运行几个训练 episodes
4. 验证所有组件正常工作

Usage:
    python scripts/quick_train_test.py
"""
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import torch
import numpy as np
from pathlib import Path

from src.models.sac_agent import SACAgent
from src.models.perception.lightweight_perception import LightweightPerception
from src.environments.mock_env import MockCARLAEnvironment


def quick_train_test(num_episodes=5, max_steps_per_episode=50):
    """快速训练测试"""
    
    print("="*60)
    print("快速端到端训练测试")
    print("="*60)
    
    # 1. 创建环境
    print("\n1. 创建 Mock 环境...")
    env = MockCARLAEnvironment(
        target_speed=30.0,
        max_episode_steps=max_steps_per_episode,
        image_size=(128, 128),  # 小尺寸用于快速测试
        lidar_points=1024
    )
    print(f"   ✓ 环境创建成功 (max_steps={max_steps_per_episode})")
    
    # 2. 创建 perception
    print("\n2. 创建 Perception 模块...")
    perception = LightweightPerception(
        camera_feat_dim=256,
        lidar_feat_dim=128,
        state_dim=512
    )
    print("   ✓ Perception 创建成功 (state_dim=512)")
    
    # 3. 创建 SAC agent
    print("\n3. 创建 SAC Agent...")
    agent = SACAgent(
        state_dim=512,
        action_dim=3,  # [steering, throttle, brake]
        actor_lr=3e-4,
        critic_lr=3e-4,
        alpha_lr=3e-4,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        auto_tune_alpha=True,
        replay_buffer_capacity=10000  # 小容量用于测试
    )
    print("   ✓ SAC Agent 创建成功")
    print(f"      - Actor: {sum(p.numel() for p in agent.actor.parameters())} params")
    print(f"      - Critic: {sum(p.numel() for p in agent.critic.parameters())} params")
    
    # 4. 训练循环
    print(f"\n4. 运行 {num_episodes} 个训练 episodes...")
    print("-"*60)
    
    total_steps = 0
    episode_rewards = []
    
    for episode in range(num_episodes):
        obs = env.reset()
        episode_reward = 0
        episode_steps = 0
        
        for step in range(max_steps_per_episode):
            # 从观测中提取传感器数据
            camera = torch.FloatTensor(obs['camera']).unsqueeze(0)  # [1, 3, H, W]
            lidar = torch.FloatTensor(obs['lidar']).unsqueeze(0)  # [1, N, 4]
            velocity = torch.FloatTensor(obs['velocity']).unsqueeze(0)  # [1, 3]
            acceleration = torch.FloatTensor(obs['acceleration']).unsqueeze(0)  # [1, 3]
            
            # Perception forward
            with torch.no_grad():
                state = perception(camera, lidar, velocity, acceleration)
            
            # 选择动作
            action = agent.select_action(state.numpy()[0], deterministic=False)
            
            # 环境 step
            next_obs, reward, done, info = env.step(action)
            
            # 下一个状态
            next_camera = torch.FloatTensor(next_obs['camera']).unsqueeze(0)
            next_lidar = torch.FloatTensor(next_obs['lidar']).unsqueeze(0)
            next_velocity = torch.FloatTensor(next_obs['velocity']).unsqueeze(0)
            next_acceleration = torch.FloatTensor(next_obs['acceleration']).unsqueeze(0)
            
            with torch.no_grad():
                next_state = perception(next_camera, next_lidar, next_velocity, next_acceleration)
            
            # 存储经验
            agent.replay_buffer.add(
                state.numpy()[0],
                action,
                reward,
                next_state.numpy()[0],
                done
            )
            
            # 更新
            if len(agent.replay_buffer) > 256:  # 最小batch size
                for _ in range(1):  # 每步更新1次
                    batch = agent.replay_buffer.sample(256)
                    losses = agent.update(batch)
            
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            obs = next_obs
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        
        # 打印 episode 信息
        avg_reward = np.mean(episode_rewards[-5:]) if len(episode_rewards) >= 5 else np.mean(episode_rewards)
        print(f"Episode {episode+1}/{num_episodes}: "
              f"Reward={episode_reward:7.2f}, "
              f"Steps={episode_steps:3d}, "
              f"Avg(last5)={avg_reward:7.2f}, "
              f"Buffer={len(agent.replay_buffer)}")
    
    # 5. 总结
    print("-"*60)
    print("\n5. 训练测试完成!")
    print(f"   总步数: {total_steps}")
    print(f"   平均 episode reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"   Replay buffer 大小: {len(agent.replay_buffer)}")
    
    # 6. 保存模型
    checkpoint_dir = Path('artifacts/quick_test_checkpoint')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    agent.save(checkpoint_dir / 'agent.pt')
    torch.save(perception.state_dict(), checkpoint_dir / 'perception.pt')
    
    print(f"\n6. 模型已保存到: {checkpoint_dir}")
    print(f"   - agent.pt")
    print(f"   - perception.pt")
    
    print("\n" + "="*60)
    print("✓ 所有组件正常工作!")
    print("="*60)
    
    return {
        'total_steps': total_steps,
        'episode_rewards': episode_rewards,
        'avg_reward': np.mean(episode_rewards),
        'final_buffer_size': len(agent.replay_buffer)
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='快速端到端训练测试')
    parser.add_argument('--episodes', type=int, default=5, help='训练 episodes 数量')
    parser.add_argument('--steps', type=int, default=50, help='每个 episode 的最大步数')
    args = parser.parse_args()
    
    results = quick_train_test(num_episodes=args.episodes, max_steps_per_episode=args.steps)
