"""分析训练结果"""
import torch
import numpy as np

ckpt = torch.load('checkpoints/mock_training/best.pt', weights_only=False)
rewards = ckpt['episode_rewards']

print("="*60)
print("训练分析报告")
print("="*60)

print(f"\n总 episodes: {len(rewards)}")
print(f"最佳评估 reward: {ckpt['best_reward']:.1f} (Episode {ckpt['episode']})")

# 分段分析
if len(rewards) >= 100:
    print(f"\nEpisodes 1-100 平均: {np.mean(rewards[:100]):.1f}")
if len(rewards) >= 200:
    print(f"Episodes 100-200 平均: {np.mean(rewards[100:200]):.1f}")
if len(rewards) >= 300:
    print(f"Episodes 200-300 平均: {np.mean(rewards[200:300]):.1f}")
if len(rewards) >= 400:
    print(f"Episodes 300-400 平均: {np.mean(rewards[300:400]):.1f}")
if len(rewards) >= 500:
    print(f"Episodes 400-500 平均: {np.mean(rewards[400:500]):.1f}")

last_100 = rewards[-100:]
print(f"\n最后 100 episodes:")
print(f"  平均: {np.mean(last_100):.1f}")
print(f"  标准差: {np.std(last_100):.1f}")
print(f"  最小: {np.min(last_100):.1f}")
print(f"  最大: {np.max(last_100):.1f}")

# 趋势分析
first_half = rewards[:len(rewards)//2]
second_half = rewards[len(rewards)//2:]
print(f"\n趋势分析:")
print(f"  前半段平均: {np.mean(first_half):.1f}")
print(f"  后半段平均: {np.mean(second_half):.1f}")
print(f"  变化: {np.mean(second_half) - np.mean(first_half):.1f}")

# 找峰值
peak_idx = np.argmax(rewards)
print(f"\n峰值:")
print(f"  Episode {peak_idx}: {rewards[peak_idx]:.1f}")

# 负 reward 统计
negative_count = sum(1 for r in rewards if r < 0)
print(f"\n负 reward episodes: {negative_count}/{len(rewards)} ({100*negative_count/len(rewards):.1f}%)")

print("\n" + "="*60)
