"""Train a small MLP to map pose-based state -> action (behavior cloning).

Usage:
  python scripts/train_bc.py --epochs 50
"""
import argparse
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ensure repo root is on sys.path so `src` imports work when running scripts
import os
sys.path.insert(0, os.path.abspath('.'))
from src.data.mini_bc_dataset import MiniBCDset

class BCModel(nn.Module):
    def __init__(self, in_dim=3, out_dim=3, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
            nn.Tanh()  # steering already in [-1,1]; throttle/brake will be in [-1,1] but we clamp later
        )

    def forward(self, x):
        return self.net(x)


def train(args):
    ds = MiniBCDset(root=args.data_root)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = BCModel(in_dim=3, out_dim=3, hidden=args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    for epoch in range(1, args.epochs+1):
        model.train()
        total_loss = 0.0
        for states, actions in loader:
            states = states.to(device)
            actions = actions.to(device)

            pred = model(states)
            # ensure throttle/brake non-negative
            pred_clamped = pred.clone()
            pred_clamped[:,1] = torch.clamp(pred[:,1], 0.0, 1.0)
            pred_clamped[:,2] = torch.clamp(pred[:,2], 0.0, 1.0)

            loss = loss_fn(pred_clamped, actions)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * states.size(0)

        avg_loss = total_loss / len(ds)
        print(f"Epoch {epoch}/{args.epochs}: loss={avg_loss:.6f}")

    # save model
    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.save_path)
    print(f"Saved BC model to {args.save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, default='data/mini_50')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--save-path', type=str, default='checkpoints/bc_model.pt')
    args = parser.parse_args()
    train(args)

if __name__ == '__main__':
    main()
