# FusionDrive-RL: Autonomous Vehicle Deep RL System

An end-to-end reinforcement learning system for autonomous driving that combines sensor fusion, reward engineering, and large-scale parallel training.

## Project Overview
This project implements a complete autonomous driving pipeline using state-of-the-art deep reinforcement learning. It bridges RL research and real-world autonomy by integrating real sensor data, production-grade parallel training, and safety-aware reward design.

**Key technologies**
- Soft Actor-Critic (SAC) with automatic temperature tuning
- Multi-modal sensor fusion (Camera + LiDAR)
- Parallel computing that delivers ~4x faster training
- nuScenes dataset integration for real-world signals
- Kaggle GPU support for accessible cloud training

**Training modes**
- Base version (`src/`): Standard single-environment training
- Parallel version (`src_pc/`): Multi-environment batch training

## Why This Project?
- Uses real data: nuScenes integration with actual vehicle sensors
- Production-ready: Parallel pipeline designed for scalability
- Research-grade: Full SAC (twin critics, entropy tuning, soft updates)
- Educational: Bilingual documentation and clear structure
- Accessible: Runs locally or on free Kaggle GPUs

## Quick Start

### Prerequisites
- Python 3.8+
- PyTorch 2.0.0+
- CUDA-capable GPU recommended (CPU works but is slower)
- 8GB+ RAM (16GB+ recommended for parallel training)

### Installation
1) Clone and enter the repository
```bash
git clone https://github.com/<owner>/FusionDrive-RL.git
cd FusionDrive-RL
```
2) Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```
3) Install dependencies
```bash
pip install -r requirements.txt
```
4) (Optional) Download nuScenes dataset for real sensor data  
   Register at https://www.nuscenes.org/ and extract to `data/nuscenes/`.

### Training

#### Quick Start - Mock Environment (No CARLA Required) **NEW**
Fastest way to validate the setup.
```powershell
# 1) Quick test (~30 seconds)
python scripts/quick_train_test.py --episodes 5 --steps 30

# 2) Short training (~5 minutes)
python scripts/train_mock.py --num-episodes 50 --max-steps 100

# 3) Full training (~1 hour)
python scripts/train_mock.py --num-episodes 500 --max-steps 200
```
Features: works without CARLA, CPU-friendly (CUDA optional), auto-saves checkpoints, exports TorchScript, supports `--resume checkpoints/mock_training/best.pt`.

#### Local Training with CARLA (Full Simulation)
Requires CARLA 0.9.13+.
```bash
python -m src.training.train_sac --config configs/train_highway.yaml
```

#### Local Training (Parallel Version - Recommended)
```bash
python scripts/train_kaggle_parallel.py
```

#### Cloud Training on Kaggle (Free GPU)
1) Upload `robotics_kaggle_parallel.zip` to a Kaggle Dataset  
2) Create a Kaggle Notebook with GPU accelerator  
3) Add the dataset to the notebook  
4) Copy and run cells from `docs/kaggle_parallel_notebook_cell*.py`  
Checkpoints save automatically every 50 episodes.

## Architecture Overview

### 1) Perception Pipeline
- Camera encoder: ResNet-18 on six surround-view cameras
- LiDAR encoder: PointNet++ for 3D point clouds
- Fusion module: Multi-head Attention producing a unified 512-dim scene embedding

### 2) RL Agent (Soft Actor-Critic)
- Actor: Gaussian policy with tanh-squashed actions for bounded control
- Critics: Twin Q-networks to reduce overestimation
- Entropy: Automatic temperature tuning for exploration
- Target updates: Soft EMA for stability
- Action space: continuous `[steering (-1..1), throttle (0..1), brake (0..1)]`
- State space: fused perception features + vehicle state (speed, acceleration, position)

### 3) Reward Engineering

| Component | Purpose | Key Factors |
|-----------|---------|-------------|
| Safety | Collision avoidance, lane keeping | Distance to obstacles, lane deviation |
| Efficiency | Speed optimization | Speed relative to target, progress |
| Comfort | Smooth driving | Acceleration/jerk penalties |
| Progress | Goal achievement | Distance to destination |
| Rules | Traffic compliance | Speed limits, traffic signals |

Reward weights are configurable per scenario (highway vs. urban vs. parking). A stable configuration is provided for parallel training.

### 4) Parallel Training Architecture
- Vectorized environments (default: 4) for simultaneous data collection
- Batch perception on GPU for throughput
- Shared replay buffer across environments
- ~4x faster experience collection compared to sequential training

## Configuration
Configurations live in `configs/`. Example:
```yaml
training:
  num_episodes: 500
  batch_size: 256
  device: "cuda"
  checkpoint_interval: 50

sac:
  actor_lr: 0.0003
  critic_lr: 0.0003
  gamma: 0.99
  tau: 0.005
  alpha: 0.2  # auto-tuned
  
environment:
  target_speed: 30.0
  max_episode_steps: 200
  num_parallel_envs: 4

reward:
  weights:
    safety: 1.0
    efficiency: 0.5
    comfort: 0.3
    progress: 0.7
    rules: 0.5
```

## Documentation
- English: `docs/` (architecture, implementation, file structure, status)
- Chinese: `docs-zh/` (architecture and supporting docs)

## Community & Governance
- License: [MIT](LICENSE)
- Code of Conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- Security: [SECURITY.md](SECURITY.md) (report vulnerabilities privately)
- Contributing guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Issue templates: bug/feature under `.github/ISSUE_TEMPLATE/`
- Pull requests: use `.github/PULL_REQUEST_TEMPLATE.md` and list tests run

## Contributing
We welcome contributions of all sizes. Please open an issue before major changes and follow the guidelines in `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md`.

Areas of interest:
- Performance benchmarking and ablations
- Additional environment integrations (CARLA, SUMO)
- Deployment/export improvements
- Curriculum learning experiments

## Troubleshooting
- **CUDA out of memory**: Reduce `batch_size` or lower `num_parallel_envs`.
- **Module not found**: From repo root, run `pip install -e .`.
- **Kaggle timeout**: Resume from the latest checkpoint; reduce episode counts.
- **nuScenes not loading**: Confirm dataset path in configs; try `v1.0-mini` first.
- **Slow CPU training**: Expected; GPU is 10-20x faster (use Kaggle free GPU).

## Technical Stack

| Component | Technology | Version |
|-----------|------------|---------|
| Deep Learning | PyTorch | 2.0.0+ |
| Numerical Computing | NumPy | 1.24.0+ |
| GPU Acceleration | CUDA | 11.7+ |
| Dataset | nuscenes-devkit | 1.1.9+ |
| Visualization | Matplotlib, Seaborn | Latest |
| Serialization | cloudpickle | 2.0.0+ |
| Configuration | PyYAML | 6.0+ |

## Citation
If you use this project:
```bibtex
@software{fusiondrive_rl_2024,
  title = {FusionDrive-RL: Autonomous Vehicle Deep RL System},
  author = {FusionDrive-RL contributors},
  year = {2024},
  url = {https://github.com/<owner>/FusionDrive-RL}
}
```

## License
This project is open source under the [MIT License](LICENSE).

## Contact
- Issues: GitHub Issues for bugs or questions
- Discussions: Use Discussions for open-ended topics
- Security: Follow `SECURITY.md` for private reports
- Maintainer contact: If needed, open an issue requesting a private channel

## Project Status
- Core features complete; testing and benchmarking ongoing
- Active research project with updates planned for training stability and deployment
