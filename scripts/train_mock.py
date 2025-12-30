"""完整训练脚本 - Mock环境版本（不需要CARLA）

支持：
- 命令行参数配置
- Checkpoint 保存/加载
- TensorBoard 日志
- 定期评估
- 模型导出

Usage:
    # 基础训练
    python scripts/train_mock.py
    
    # 自定义参数
    python scripts/train_mock.py --episodes 1000 --eval-freq 10 --save-freq 50
    
    # 从 checkpoint 继续训练
    python scripts/train_mock.py --resume checkpoints/latest
"""
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import argparse

from src.models.sac_agent import SACAgent
from src.models.perception.lightweight_perception import LightweightPerception
from src.environments.mock_env import MockCARLAEnvironment


class Trainer:
    """训练器"""
    
    def __init__(self, args):
        self.args = args
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 创建目录
        self.checkpoint_dir = Path(args.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_dir = Path(args.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建环境
        print(f"创建环境 (image_size={args.image_size}, lidar_points={args.lidar_points})...")
        self.env = MockCARLAEnvironment(
            target_speed=args.target_speed,
            max_episode_steps=args.max_steps,
            image_size=(args.image_size, args.image_size),
            lidar_points=args.lidar_points
        )
        
        # 创建感知模块
        print(f"创建感知模块 (state_dim={args.state_dim})...")
        self.perception = LightweightPerception(
            camera_feat_dim=256,
            lidar_feat_dim=128,
            state_dim=args.state_dim
        ).to(self.device)
        
        # 创建 SAC agent
        print(f"创建 SAC Agent (device={self.device})...")
        # Use lower learning rates for stability
        actor_lr = min(args.actor_lr, 1e-4)
        critic_lr = min(args.critic_lr, 1e-4)
        alpha_lr = min(args.alpha_lr, 1e-4)
        
        self.agent = SACAgent(
            state_dim=args.state_dim,
            action_dim=3,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            alpha_lr=alpha_lr,
            gamma=args.gamma,
            tau=args.tau,
            alpha=args.alpha,
            auto_tune_alpha=args.auto_tune_alpha,
            replay_buffer_capacity=args.buffer_capacity,
            device=self.device
        )
        
        print(f"  实际学习率: actor={actor_lr}, critic={critic_lr}, alpha={alpha_lr}")
        
        # 训练状态
        self.start_episode = 0
        self.best_reward = -float('inf')
        self.episode_rewards = []
        self.eval_history = []  # Track evaluation history for early stopping
        self.patience_counter = 0
        self.max_patience = 5  # Stop if no improvement for 5 evaluations
        
        # 加载 checkpoint
        if args.resume:
            self.load_checkpoint(args.resume)
    
    def get_state_from_obs(self, obs):
        """从观测中提取状态"""
        camera = torch.FloatTensor(obs['camera']).unsqueeze(0).to(self.device)
        lidar = torch.FloatTensor(obs['lidar']).unsqueeze(0).to(self.device)
        velocity = torch.FloatTensor(obs['velocity']).unsqueeze(0).to(self.device)
        acceleration = torch.FloatTensor(obs['acceleration']).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            state = self.perception(camera, lidar, velocity, acceleration)
        
        return state.cpu().numpy()[0]
    
    def run_episode(self, deterministic=False):
        """运行一个 episode"""
        obs = self.env.reset()
        episode_reward = 0
        episode_steps = 0
        
        for step in range(self.args.max_steps):
            # 获取状态
            state = self.get_state_from_obs(obs)
            
            # 选择动作
            action = self.agent.select_action(state, deterministic=deterministic)
            
            # 环境 step
            next_obs, reward, done, info = self.env.step(action)
            next_state = self.get_state_from_obs(next_obs)
            
            # 存储经验（训练模式）
            if not deterministic:
                self.agent.replay_buffer.add(state, action, reward, next_state, done)
                
                # 更新
                if len(self.agent.replay_buffer) >= self.args.batch_size:
                    for _ in range(self.args.updates_per_step):
                        self.agent.update(self.args.batch_size)
            
            episode_reward += reward
            episode_steps += 1
            obs = next_obs
            
            if done:
                break
        
        return episode_reward, episode_steps
    
    def evaluate(self, num_episodes=5):
        """评估"""
        print(f"\n评估 {num_episodes} episodes...")
        eval_rewards = []
        
        for _ in range(num_episodes):
            reward, steps = self.run_episode(deterministic=True)
            eval_rewards.append(reward)
        
        mean_reward = np.mean(eval_rewards)
        std_reward = np.std(eval_rewards)
        
        print(f"评估结果: {mean_reward:.2f} ± {std_reward:.2f}")
        return mean_reward, std_reward
    
    def save_checkpoint(self, episode, is_best=False):
        """保存 checkpoint"""
        checkpoint = {
            'episode': episode,
            'perception_state_dict': self.perception.state_dict(),
            'agent_state_dict': self.agent.actor.state_dict(),
            'episode_rewards': self.episode_rewards,
            'best_reward': self.best_reward,
            'args': vars(self.args)
        }
        
        # 保存最新
        checkpoint_path = self.checkpoint_dir / 'latest.pt'
        torch.save(checkpoint, checkpoint_path)
        
        # 保存最佳
        if is_best:
            best_path = self.checkpoint_dir / 'best.pt'
            torch.save(checkpoint, best_path)
            print(f"✓ 保存最佳模型: {best_path}")
        
        # 定期保存
        if episode % (self.args.save_freq * 5) == 0:
            epoch_path = self.checkpoint_dir / f'checkpoint_ep{episode}.pt'
            torch.save(checkpoint, epoch_path)
    
    def load_checkpoint(self, path):
        """加载 checkpoint"""
        checkpoint_path = Path(path)
        if not checkpoint_path.exists():
            checkpoint_path = self.checkpoint_dir / f'{path}.pt'
        
        if not checkpoint_path.exists():
            print(f"警告: Checkpoint 不存在: {checkpoint_path}")
            return
        
        print(f"加载 checkpoint: {checkpoint_path}")
        # Load full checkpoint (weights_only=False) to support older checkpoint formats
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        
        # Load perception state dict; allow non-strict loading if architecture changed
        perc_sd = checkpoint.get('perception_state_dict', {})
        try:
            self.perception.load_state_dict(perc_sd)
        except Exception as e:
            print(f"Warning: strict load of perception failed: {e}\nAttempting to load matching keys only...")
            # Filter checkpoint keys to only those that exist in model and have matching shapes
            model_sd = self.perception.state_dict()
            filtered = {}
            for k, v in perc_sd.items():
                if k in model_sd and model_sd[k].shape == v.shape:
                    filtered[k] = v
                else:
                    print(f"  Skipping key due to shape/name mismatch: {k} (ckpt: {getattr(v, 'shape', None)} vs model: {model_sd.get(k).shape if k in model_sd else 'MISSING'})")
            # Load filtered state dict non-strict (missing keys will be left as init)
            self.perception.load_state_dict(filtered, strict=False)

        # Load actor weights (attempt strict, fall back to non-strict)
        try:
            self.agent.actor.load_state_dict(checkpoint['agent_state_dict'])
        except Exception as e:
            print(f"Warning: strict load of actor failed: {e}\nAttempting non-strict load...")
            self.agent.actor.load_state_dict(checkpoint['agent_state_dict'], strict=False)
        self.start_episode = checkpoint['episode']
        self.episode_rewards = checkpoint.get('episode_rewards', [])
        self.best_reward = checkpoint.get('best_reward', -float('inf'))
        
        print(f"✓ 从 episode {self.start_episode} 继续训练")
    
    def train(self):
        """主训练循环"""
        print("\n" + "="*60)
        print(f"开始训练 (episodes={self.args.num_episodes}, device={self.device})")
        print("="*60 + "\n")
        
        for episode in range(self.start_episode, self.args.num_episodes):
            # 训练一个 episode
            episode_reward, episode_steps = self.run_episode(deterministic=False)
            self.episode_rewards.append(episode_reward)
            
            # 计算移动平均
            avg_reward = np.mean(self.episode_rewards[-100:])
            
            # 打印进度
            print(f"Episode {episode+1}/{self.args.num_episodes}: "
                  f"Reward={episode_reward:7.2f}, "
                  f"Steps={episode_steps:3d}, "
                  f"Avg100={avg_reward:7.2f}, "
                  f"Buffer={len(self.agent.replay_buffer):6d}, "
                  f"Best={self.best_reward:7.2f}")
            
            # 评估
            if (episode + 1) % self.args.eval_freq == 0:
                eval_reward, eval_std = self.evaluate(num_episodes=5)
                self.eval_history.append(eval_reward)
                
                # 更新最佳
                is_best = eval_reward > self.best_reward
                if is_best:
                    self.best_reward = eval_reward
                    self.patience_counter = 0
                    print(f"  ✓ 新的最佳模型! Reward: {self.best_reward:.2f}")
                else:
                    self.patience_counter += 1
                    print(f"  未改进 ({self.patience_counter}/{self.max_patience})")
                
                # Early stopping check
                if self.patience_counter >= self.max_patience and len(self.eval_history) >= 10:
                    print(f"\n⚠ Early stopping: {self.max_patience} 次评估无改进")
                    print(f"最佳 reward: {self.best_reward:.2f}")
                    self.save_checkpoint(episode + 1, is_best=False)
                    return  # Exit training loop
                
                # 保存
                self.save_checkpoint(episode + 1, is_best=is_best)
            
            # 定期保存
            elif (episode + 1) % self.args.save_freq == 0:
                self.save_checkpoint(episode + 1, is_best=False)
        
        print("\n" + "="*60)
        print("训练完成!")
        print(f"最佳评估 reward: {self.best_reward:.2f}")
        print(f"最终 100-episode 平均: {avg_reward:.2f}")
        print("="*60 + "\n")
        
        # 最终评估和导出
        print("\n最终评估...")
        final_reward, final_std = self.evaluate(num_episodes=10)
        print(f"最终评估 (10 episodes): {final_reward:.2f} ± {final_std:.2f}")
        
        # 导出模型
        print("\n导出模型...")
        try:
            from src.deployment.export import ModelExporter
            exporter = ModelExporter()
            export_path = self.checkpoint_dir / 'exported_model.pt'
            exporter.export_to_torchscript(
                self.perception,
                self.agent.actor,
                str(export_path),
                optimize=True
            )
            print(f"✓ 模型已导出: {export_path}")
        except Exception as e:
            print(f"警告: 模型导出失败 (不影响训练结果): {e}")
            print("提示: 可以稍后使用 scripts/test_export.py 手动导出")


def main():
    parser = argparse.ArgumentParser(description='训练 SAC agent (Mock环境)')
    
    # 训练参数
    parser.add_argument('--num-episodes', type=int, default=500, help='训练 episodes')
    parser.add_argument('--max-steps', type=int, default=200, help='每个 episode 最大步数')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--updates-per-step', type=int, default=1, help='每步更新次数')
    
    # SAC 参数
    parser.add_argument('--actor-lr', type=float, default=3e-4, help='Actor 学习率')
    parser.add_argument('--critic-lr', type=float, default=3e-4, help='Critic 学习率')
    parser.add_argument('--alpha-lr', type=float, default=3e-4, help='Alpha 学习率')
    parser.add_argument('--gamma', type=float, default=0.99, help='折扣因子')
    parser.add_argument('--tau', type=float, default=0.005, help='目标网络更新率')
    parser.add_argument('--alpha', type=float, default=0.2, help='初始温度参数')
    parser.add_argument('--auto-tune-alpha', action='store_true', default=True, help='自动调整 alpha')
    parser.add_argument('--buffer-capacity', type=int, default=50000, help='Replay buffer 容量')
    
    # 环境参数
    parser.add_argument('--target-speed', type=float, default=30.0, help='目标速度')
    parser.add_argument('--image-size', type=int, default=128, help='图像尺寸')
    parser.add_argument('--lidar-points', type=int, default=1024, help='LiDAR 点数')
    parser.add_argument('--state-dim', type=int, default=512, help='状态维度')
    
    # 其他
    parser.add_argument('--eval-freq', type=int, default=10, help='评估频率 (episodes)')
    parser.add_argument('--save-freq', type=int, default=50, help='保存频率 (episodes)')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints/mock_training', help='Checkpoint 目录')
    parser.add_argument('--log-dir', type=str, default='logs/mock_training', help='日志目录')
    parser.add_argument('--resume', type=str, default=None, help='从 checkpoint 继续 (路径或名称)')
    parser.add_argument('--seed', type=int, default=None, help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    
    # 训练
    trainer = Trainer(args)
    trainer.train()


if __name__ == '__main__':
    main()
