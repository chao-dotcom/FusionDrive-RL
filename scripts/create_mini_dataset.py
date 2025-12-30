"""Create a mini dataset by sampling the first N samples from data/v1.0-mini.
Generates:
 - data/mini_50/sample.json (subset)
 - data/mini_50/poses.json (matched ego poses)
 - data/mini_50/actions.json (simple action estimates: [steering, throttle, brake])

Action estimation method (approximate):
 - find ego pose nearest to each sample timestamp
 - compute next pose velocity and yaw rate using next sample's pose
 - steering = tanh(k * yaw_rate)
 - speed_delta = v_next - v_cur; throttle = max(0, speed_delta/scale); brake = max(0, -speed_delta/scale)

This is a quick heuristic to create supervised labels for behavior cloning.
"""
import json
from pathlib import Path
import math
import argparse


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)


def timestamp_to_s(ts):
    # timestamps are integers in microseconds (dataset style)
    return ts / 1e6


def nearest_pose_for_timestamp(poses, t):
    # poses: list of dict with 'timestamp'
    # simple linear scan (poses not huge)
    best = None
    best_dt = float('inf')
    for p in poses:
        dt = abs(timestamp_to_s(p['timestamp']) - t)
        if dt < best_dt:
            best_dt = dt
            best = p
    return best


def compute_yaw_from_quat(q):
    # q as [w,x,y,z] or possibly [x,y,z,w] depending; dataset appears to store [w,x,y,z]
    w, x, y, z = q
    # yaw (around z)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return yaw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', type=str, default='data/v1.0-mini')
    parser.add_argument('--dst', type=str, default='data/mini_50')
    parser.add_argument('--n', type=int, default=50)
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    samples = load_json(src / 'sample.json')
    poses = load_json(src / 'ego_pose.json')

    selected = samples[:args.n]

    poses_list = poses  # list of dicts

    out_samples = []
    out_poses = {}
    out_actions = {}

    # Precompute a simple map from timestamp to pose for lookup
    # We'll use nearest pose for each sample timestamp
    for i, s in enumerate(selected):
        t_s = timestamp_to_s(s['timestamp'])
        pose = nearest_pose_for_timestamp(poses_list, t_s)
        out_samples.append(s)
        out_poses[s['token']] = pose

    # For action estimation we need next pose; use next sample's matched pose if available
    for idx, s in enumerate(selected):
        token = s['token']
        cur_pose = out_poses[token]
        t_cur = timestamp_to_s(cur_pose['timestamp'])
        # default next: use next selected sample's pose; if none, reuse current
        if idx + 1 < len(selected):
            next_token = selected[idx + 1]['token']
            next_pose = out_poses[next_token]
        else:
            next_pose = cur_pose

        t_next = timestamp_to_s(next_pose['timestamp'])
        dt = max(1e-6, t_next - t_cur)

        # speeds (simple Euclidean distance / dt)
        tx, ty, _ = cur_pose['translation']
        ntx, nty, _ = next_pose['translation']
        dist = math.hypot(ntx - tx, nty - ty)
        v = dist / dt

        # for previous speed, compute if prev exists
        if idx - 1 >= 0:
            prev_pose = out_poses[selected[idx - 1]['token']]
            ptx, pty, _ = prev_pose['translation']
            dt_prev = max(1e-6, t_cur - timestamp_to_s(prev_pose['timestamp']))
            v_prev = math.hypot(tx - ptx, ty - pty) / dt_prev
        else:
            v_prev = v

        speed_delta = v - v_prev

        # yaw rate estimation from quaternion
        yaw_cur = compute_yaw_from_quat(cur_pose['rotation'])
        yaw_next = compute_yaw_from_quat(next_pose['rotation'])
        yaw_rate = (yaw_next - yaw_cur) / dt
        # normalize yaw_rate to avoid huge values
        # steering heuristic
        steering = math.tanh(0.5 * yaw_rate)

        # throttle/brake heuristic scale
        scale = 1.0  # m/s^2 scale
        if speed_delta >= 0:
            throttle = max(0.0, min(1.0, speed_delta / scale))
            brake = 0.0
        else:
            throttle = 0.0
            brake = max(0.0, min(1.0, -speed_delta / scale))

        action = [steering, throttle, brake]
        out_actions[token] = action

    # Write outputs
    dst.mkdir(parents=True, exist_ok=True)
    write_json(dst / 'sample.json', out_samples)
    write_json(dst / 'poses.json', out_poses)
    write_json(dst / 'actions.json', out_actions)

    print(f"Wrote mini dataset to {dst} with {len(out_samples)} samples")

if __name__ == '__main__':
    main()
