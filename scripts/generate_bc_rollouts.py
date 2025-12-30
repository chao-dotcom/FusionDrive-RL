"""Generate BC rollouts using the saved BC vision model.

Saves a compressed replay at `data/replay/bc_rollouts.npz` and a JSON summary
in `logs/rollouts/bc_rollouts_summary.json`.

Usage:
  python scripts/generate_bc_rollouts.py --episodes 100
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import cv2


def load_model(ckpt_path):
    from src.models.bc_vision_model import BCVisionModel
    model = BCVisionModel()
    state = torch.load(str(ckpt_path), map_location='cpu')
    try:
        model.load_state_dict(state)
    except Exception:
        if isinstance(state, dict) and 'model_state_dict' in state:
            model.load_state_dict(state['model_state_dict'])
        else:
            model.load_state_dict({k.replace('module.', ''): v for k, v in state.items()})
    model.eval()
    return model


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--max-steps', type=int, default=1000)
    parser.add_argument('--lidar-points', type=int, default=256)
    parser.add_argument('--ckpt', type=str, default='checkpoints/bc_vision_model.pt')
    parser.add_argument('--out', type=str, default='data/replay/bc_rollouts.npz')
    parser.add_argument('--summary', type=str, default='logs/rollouts/bc_rollouts_summary.json')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt}')

    # lazy imports for environment and model
    from src.environments.mock_env import MockCARLAEnvironment

    model = load_model(ckpt)

    EPISODES = int(args.episodes)
    MAX_STEPS = int(args.max_steps)
    LIDAR_P = int(args.lidar_points)

    images = []
    lidars = []
    actions = []
    rewards = []
    dones = []
    ep_indices = []
    ep_stats = []

    env = MockCARLAEnvironment()

    start = time.time()
    for ep in range(EPISODES):
        obs = env.reset()
        done = False
        steps = 0
        total_reward = 0.0
        last_info = {}
        while not done and steps < MAX_STEPS:
            # obs['camera'] expected CHW float32 [0,1]
            # resize camera to 64x64 to match SmallCNN expected input
            cam = obs['camera']
            # cam is CHW; convert to HWC for cv2, resize, then back to CHW
            cam_hwc = np.transpose(cam, (1, 2, 0))
            cam_resized = cv2.resize((cam_hwc * 255).astype(np.uint8), (64, 64), interpolation=cv2.INTER_AREA)
            img = (cam_resized.astype(np.float32) / 255.0).transpose(2, 0, 1)
            # lidar: (N, >=3) or (N,4) -> use first 3
            lidar = obs['lidar']
            pts = lidar[:, :3]
            if pts.shape[0] >= LIDAR_P:
                pts_sel = pts[:LIDAR_P].astype(np.float32)
            else:
                pad = np.zeros((LIDAR_P - pts.shape[0], 3), dtype=np.float32)
                pts_sel = np.vstack([pts.astype(np.float32), pad])

            img_t = torch.from_numpy(img).unsqueeze(0).float()
            lidar_t = torch.from_numpy(pts_sel).unsqueeze(0).float()
            state_t = torch.zeros((1, 1), dtype=torch.float32)
            with torch.no_grad():
                out = model(img_t, lidar_t, state_t).squeeze(0).cpu().numpy()

            action = out.astype(np.float32).tolist()
            obs, reward, done, info = env.step(action)

            images.append(img)
            lidars.append(pts_sel)
            actions.append(np.array(action, dtype=np.float32))
            rewards.append(float(reward))
            dones.append(bool(done))
            ep_indices.append(ep)

            total_reward += float(reward)
            steps += 1
            last_info = info

        ep_stats.append({'episode': ep, 'steps': steps, 'total_reward': float(total_reward), 'collision': bool(last_info.get('collision', False)), 'goal_reached': bool(last_info.get('goal_reached', False))})
        if args.verbose and ((ep + 1) % 10 == 0 or ep == EPISODES - 1):
            print(f'Generated {ep+1}/{EPISODES} episodes')

    # convert and save
    images = np.stack(images)
    lidars = np.stack(lidars)
    actions = np.stack(actions)
    rewards = np.array(rewards, dtype=np.float32)
    dones = np.array(dones, dtype=np.bool_)
    ep_indices = np.array(ep_indices, dtype=np.int32)

    np.savez_compressed(str(out_path), images=images, lidars=lidars, actions=actions, rewards=rewards, dones=dones, ep_indices=ep_indices)

    summary = {'out_path': str(out_path), 'episodes': EPISODES, 'total_steps': int(images.shape[0]), 'avg_steps_per_ep': float(images.shape[0] / EPISODES), 'ep_stats': ep_stats}
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    elapsed = time.time() - start
    print('Saved rollouts to', out_path)
    print('Summary saved to', summary_path)
    print('Elapsed', elapsed, 's')


if __name__ == '__main__':
    main()
