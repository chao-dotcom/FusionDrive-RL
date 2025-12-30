"""Train vision+lidar BC model on mini dataset.

Usage:
  python scripts/train_bc_vision.py --data-root data/mini_50
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.abspath('.'))

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from src.data.vision_lidar_dataset import VisionLidarDataset
from src.models.bc_vision_model import BCVisionModel
from pathlib import Path


def train(args):
    ds = VisionLidarDataset(root=args.data_root, image_size=args.image_size, lidar_points=args.lidar_points)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = BCVisionModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    for epoch in range(1, args.epochs+1):
        model.train()
        total = 0.0
        for img, lidar, state, action in loader:
            img = img.to(device)
            lidar = lidar.to(device)
            # lidar expected shape (B,P,3)
            if lidar.dim() == 3 and lidar.size(1) != args.lidar_points:
                # reshape/truncate if needed
                lidar = lidar[:, :args.lidar_points, :]
            state = state.to(device)
            action = action.to(device)

            # adjust shapes
            if img.dim() == 3:
                img = img.unsqueeze(0)
            if lidar.dim() == 2:
                lidar = lidar.unsqueeze(0)

            pred = model(img, lidar, state)
            # ensure predicted throttle/brake are non-negative via loss target
            loss = loss_fn(pred, action)

            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * img.size(0)

        avg = total / len(ds)
        print(f"Epoch {epoch}/{args.epochs}  loss={avg:.6f}")

    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.save_path)
    print(f"Saved vision BC model to {args.save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, default='data/v1.0-mini')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--image-size', type=int, default=64)
    parser.add_argument('--lidar-points', type=int, default=256)
    parser.add_argument('--save-path', type=str, default='checkpoints/bc_vision_model.pt')
    parser.add_argument('--augment', action='store_true', help='Enable simple image/pointcloud augmentations')
    args = parser.parse_args()
    train(args)

if __name__ == '__main__':
    main()
