"""Evaluate BC model vs a constant baseline and save best/worst rollouts.

Saves outputs to `logs/rollouts/`:
 - `baseline_summary.json`
 - `bc_model_eval_summary.json`
 - `model/best_*` and `model/worst_*` episode folders with frames and lidar snapshots

Usage:
  .\venv\Scripts\python.exe scripts\eval_bc_rollouts.py
"""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import sys

sys.path.insert(0, '.')
from src.environments.mock_env import MockCARLAEnvironment
from src.models.bc_vision_model import BCVisionModel

OUT_DIR = Path('logs/rollouts')
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_ACTIONS = Path('data/v1.0-mini/actions.json')
CKPT = Path('checkpoints/bc_vision_model.pt')
EPISODES = 100
IMAGE_SAVE_FRAMES = 50
LIDAR_SAVE_SNAPSHOTS = 10

# load actions
if not DATA_ACTIONS.exists():
    raise FileNotFoundError(f"Actions file not found: {DATA_ACTIONS}")
acts = json.load(open(DATA_ACTIONS, 'r', encoding='utf-8'))
arr = np.vstack(list(acts.values()))
mean_action = arr.mean(axis=0).astype(np.float32)

# baseline run
print('Running baseline...')

def run_policy(policy_fn, episodes=100):
    env = MockCARLAEnvironment(image_size=(64,64), lidar_points=32768)
    records = []
    for ep in range(episodes):
        obs = env.reset()
        done = False
        total_reward = 0.0
        steps = 0
        last_info = {}
        while not done and steps < 1000:
            action = policy_fn(obs)
            obs, reward, done, info = env.step(action)
            total_reward += reward
            steps += 1
            last_info = info
        records.append({'total_reward': total_reward, 'steps': steps, 'collision': bool(last_info.get('collision', False)), 'goal_reached': bool(last_info.get('goal_reached', False))})
    return records

baseline_policy = lambda obs: mean_action
baseline_records = run_policy(baseline_policy, episodes=EPISODES)

# save baseline summary
rewards = np.array([r['total_reward'] for r in baseline_records])
steps_arr = np.array([r['steps'] for r in baseline_records])
baseline_summary = {'episodes': EPISODES, 'avg_reward': float(rewards.mean()), 'std_reward': float(rewards.std()), 'avg_steps': float(steps_arr.mean()), 'collision_rate': float(sum(1 for r in baseline_records if r['collision'])/EPISODES), 'arrival_rate': float(sum(1 for r in baseline_records if r['goal_reached'])/EPISODES)}
with open(OUT_DIR / 'baseline_summary.json','w',encoding='utf-8') as f:
    json.dump({'summary': baseline_summary, 'records': baseline_records}, f, indent=2)
print('Baseline done:', baseline_summary)

# load BC model
print('Loading BC model...')
model = BCVisionModel()
state = torch.load(str(CKPT), map_location='cpu')
try:
    model.load_state_dict(state)
except Exception:
    if isinstance(state, dict) and 'model_state_dict' in state:
        model.load_state_dict(state['model_state_dict'])
    else:
        model.load_state_dict({k.replace('module.',''):v for k,v in state.items()})
model.eval()

# run BC model and record full traces
print('Running BC model rollouts (this may take several minutes)...')
env = MockCARLAEnvironment(image_size=(64,64), lidar_points=32768)
full_records = []
for ep in range(EPISODES):
    obs = env.reset()
    done = False
    total_reward = 0.0
    steps = 0
    frames = []
    lidar_snaps = []
    preds = []
    infos = []
    while not done and steps < 1000:
        img = obs['camera']  # CHW float32
        frames.append((np.clip(img,0,1)*255).astype(np.uint8).transpose(1,2,0))
        lidar = obs['lidar']
        pts = lidar[:, :3]
        if pts.shape[0] >= 1024:
            pts_sel = pts[:1024]
        else:
            pad = np.zeros((1024-pts.shape[0],3),dtype=np.float32)
            pts_sel = np.vstack([pts.astype(np.float32), pad])
        lidar_snaps.append(pts_sel.astype(np.float32))

        # predict
        import torch as _torch
        img_t = _torch.from_numpy(img).unsqueeze(0).float()
        lidar_t = _torch.from_numpy(pts_sel).unsqueeze(0).float()
        state_t = _torch.zeros((1,1), dtype=_torch.float32)
        with _torch.no_grad():
            p = model(img_t, lidar_t, state_t).squeeze(0).numpy().tolist()
        preds.append(p)

        obs, reward, done, info = env.step(p)
        infos.append(info)
        total_reward += reward
        steps += 1
    full_records.append({'total_reward': total_reward, 'steps': steps, 'collision': infos[-1].get('collision', False) if infos else False, 'goal_reached': infos[-1].get('goal_reached', False) if infos else False, 'frames': frames, 'lidar': lidar_snaps, 'preds': preds, 'rewards': [], 'infos': infos})

# sort and save best/worst 5
sorted_idx = sorted(range(len(full_records)), key=lambda i: full_records[i]['total_reward'])
worst_idx = sorted_idx[:5]
best_idx = sorted_idx[-5:]

saved = {'worst':[], 'best':[]}
for i in worst_idx:
    rec = full_records[i]
    ep_dir = OUT_DIR / 'model' / f'worst_ep_{i}_reward_{int(rec["total_reward"])}'
    ep_dir.mkdir(parents=True, exist_ok=True)
    for fnum, frame in enumerate(rec['frames'][:IMAGE_SAVE_FRAMES]):
        Image.fromarray(frame).save(ep_dir / f'frame_{fnum:04d}.png')
    # save lidar snapshots
    np.savez_compressed(ep_dir / 'lidar.npz', *rec['lidar'][:LIDAR_SAVE_SNAPSHOTS])
    with open(ep_dir / 'preds.json','w',encoding='utf-8') as f:
        json.dump({'preds': rec['preds']}, f)
    with open(ep_dir / 'meta.json','w',encoding='utf-8') as f:
        json.dump({'total_reward': rec['total_reward'], 'steps': rec['steps'], 'collision': rec['collision'], 'goal_reached': rec['goal_reached']}, f, indent=2)
    saved['worst'].append(str(ep_dir))
for i in best_idx:
    rec = full_records[i]
    ep_dir = OUT_DIR / 'model' / f'best_ep_{i}_reward_{int(rec["total_reward"])}'
    ep_dir.mkdir(parents=True, exist_ok=True)
    for fnum, frame in enumerate(rec['frames'][:IMAGE_SAVE_FRAMES]):
        Image.fromarray(frame).save(ep_dir / f'frame_{fnum:04d}.png')
    np.savez_compressed(ep_dir / 'lidar.npz', *rec['lidar'][:LIDAR_SAVE_SNAPSHOTS])
    with open(ep_dir / 'preds.json','w',encoding='utf-8') as f:
        json.dump({'preds': rec['preds']}, f)
    with open(ep_dir / 'meta.json','w',encoding='utf-8') as f:
        json.dump({'total_reward': rec['total_reward'], 'steps': rec['steps'], 'collision': rec['collision'], 'goal_reached': rec['goal_reached']}, f, indent=2)
    saved['best'].append(str(ep_dir))

# save model summary
with open(OUT_DIR / 'bc_model_eval_summary.json','w',encoding='utf-8') as f:
    json.dump({'baseline_summary': baseline_summary, 'model_summary': {'avg_reward': float(np.mean([r['total_reward'] for r in full_records])), 'std_reward': float(np.std([r['total_reward'] for r in full_records])), 'avg_steps': float(np.mean([r['steps'] for r in full_records])), 'collision_rate': float(sum(1 for r in full_records if r['collision'])/len(full_records)), 'arrival_rate': float(sum(1 for r in full_records if r['goal_reached'])/len(full_records))}, 'saved_paths': saved}, f, indent=2)

print('Done. Baseline and model evaluation saved to', OUT_DIR)
