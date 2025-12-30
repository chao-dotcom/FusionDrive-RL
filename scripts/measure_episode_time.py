"""Measure average time per training episode using the existing Trainer.

This script dynamically imports `scripts/train_mock.py` to reuse the `Trainer` class
without running its CLI main. It runs N episodes (training mode) and reports
per-episode and per-step timing, then estimates total time for a full run.

Usage:
    python scripts/measure_episode_time.py --episodes 10 --resume checkpoints/mock_training/best.pt
"""
import time
import argparse
import importlib.util
from types import SimpleNamespace

# Dynamically load scripts/train_mock.py as a module to access Trainer
spec = importlib.util.spec_from_file_location("train_mock_module", "scripts/train_mock.py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)
Trainer = getattr(train_mod, 'Trainer')


def make_args(args):
    # Build a simple args namespace with defaults that Trainer expects
    ns = SimpleNamespace()
    ns.num_episodes = args.episodes
    ns.max_steps = args.max_steps
    ns.batch_size = args.batch_size
    ns.updates_per_step = args.updates_per_step
    ns.actor_lr = args.actor_lr
    ns.critic_lr = args.critic_lr
    ns.alpha_lr = args.alpha_lr
    ns.gamma = args.gamma
    ns.tau = args.tau
    ns.alpha = args.alpha
    ns.auto_tune_alpha = args.auto_tune_alpha
    ns.buffer_capacity = args.buffer_capacity
    ns.target_speed = args.target_speed
    ns.image_size = args.image_size
    ns.lidar_points = args.lidar_points
    ns.state_dim = args.state_dim
    ns.eval_freq = args.eval_freq
    ns.save_freq = args.save_freq
    ns.checkpoint_dir = args.checkpoint_dir
    ns.log_dir = args.log_dir
    ns.resume = args.resume
    ns.seed = args.seed
    return ns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--max-steps', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--updates-per-step', type=int, default=1)
    parser.add_argument('--actor-lr', type=float, default=1e-4)
    parser.add_argument('--critic-lr', type=float, default=1e-4)
    parser.add_argument('--alpha-lr', type=float, default=1e-4)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--tau', type=float, default=0.005)
    parser.add_argument('--alpha', type=float, default=0.2)
    parser.add_argument('--auto-tune-alpha', action='store_true', default=True)
    parser.add_argument('--buffer-capacity', type=int, default=50000)
    parser.add_argument('--target-speed', type=float, default=30.0)
    parser.add_argument('--image-size', type=int, default=128)
    parser.add_argument('--lidar-points', type=int, default=1024)
    parser.add_argument('--state-dim', type=int, default=512)
    parser.add_argument('--eval-freq', type=int, default=10)
    parser.add_argument('--save-freq', type=int, default=50)
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints/mock_training')
    parser.add_argument('--log-dir', type=str, default='logs/mock_training')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--seed', type=int, default=None)

    args = parser.parse_args()

    trainer_args = make_args(args)

    print("Initializing Trainer (this may take a moment)...")
    trainer = Trainer(trainer_args)

    # If resume provided, Trainer will load checkpoint in its __init__

    episode_times = []
    step_counts = []

    n = args.episodes
    print(f"Running {n} episodes (training mode) to measure time...")
    for i in range(n):
        start = time.perf_counter()
        reward, steps = trainer.run_episode(deterministic=False)
        elapsed = time.perf_counter() - start
        episode_times.append(elapsed)
        step_counts.append(steps)
        print(f"Episode {i+1}/{n}: steps={steps}, reward={reward:.2f}, time={elapsed:.3f}s, step_time={elapsed/steps if steps>0 else float('nan'):.4f}s")

    avg_episode = sum(episode_times)/len(episode_times)
    avg_step = sum(t/s for t,s in zip(episode_times, step_counts) if s>0) / len(step_counts)

    print("\nMeasurement summary:")
    print(f"  Episodes measured: {n}")
    print(f"  Avg episode time: {avg_episode:.3f}s")
    print(f"  Avg step time: {avg_step:.5f}s")
    print(f"  Avg steps per episode: {sum(step_counts)/len(step_counts):.2f}")

    # Estimate for typical full run of 500 episodes
    total_episodes = 500
    est_total = avg_episode * total_episodes
    est_hours = est_total / 3600.0
    print(f"\nEstimated time for {total_episodes} episodes: {est_total/60.0:.2f} minutes ({est_hours:.2f} hours)")

    # Save results to file
    import json
    out = {
        'measured_episodes': n,
        'avg_episode_time_s': avg_episode,
        'avg_step_time_s': avg_step,
        'avg_steps_per_episode': sum(step_counts)/len(step_counts),
        'estimate_500_episodes_hours': est_hours
    }
    with open('logs/episode_time_measurement.json', 'w') as f:
        json.dump(out, f, indent=2)
    print("Saved measurement to logs/episode_time_measurement.json")


if __name__ == '__main__':
    main()
