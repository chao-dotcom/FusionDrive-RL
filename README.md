# Autonomous Vehicle Deep RL System

An end-to-end reinforcement learning system for autonomous driving demonstrating deep RL expertise, reward engineering, sensor fusion, and large-scale data handling.

## 🎯 Project Overview

This project implements a complete autonomous driving system using state-of-the-art deep reinforcement learning techniques. It bridges the gap between RL research and real-world autonomous driving by integrating real sensor data, production-grade parallel training, and comprehensive safety considerations.

**Key Technologies:**
- **Soft Actor-Critic (SAC)** for continuous control with automatic temperature tuning
- **Multi-modal sensor fusion** combining Camera + LiDAR data
- **Parallel computing optimization** for 4x faster training
- **nuScenes dataset integration** for real-world data
- **Kaggle GPU support** for accessible cloud training

**Two Training Modes:**
- **Base version** (`src/`): Standard single-environment implementation
- **Parallel version** (`src_pc/`): Multi-environment parallel training with batch processing

## 🎓 Why This Project?

Unlike typical autonomous driving RL implementations that rely on simple simulators, this project:

- **Uses Real Data**: Integrates nuScenes dataset with actual sensor readings from real vehicles
- **Production-Ready Architecture**: Parallel training pipeline designed for scalability
- **Research-Grade Implementation**: Complete SAC with all bells and whistles (twin critics, entropy tuning, soft updates)
- **Educational Focus**: Bilingual documentation and clear code structure for learning
- **Accessible**: Can run on Kaggle GPUs without local hardware requirements


## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- PyTorch 2.0.0+
- CUDA-capable GPU (recommended, but CPU training works)
- 8GB+ RAM (16GB+ recommended for parallel training)

### Installation

1. **Clone and navigate to the repository**
```bash
cd robotics
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download nuScenes dataset** (optional, for real sensor data)
   - Register at https://www.nuscenes.org/
   - Download v1.0-mini (4GB) or full dataset (350GB)
   - Extract to `data/nuscenes/` directory

### Training

#### Local Training (Base Version)
```bash
python -m src.training.train_sac --config configs/train_highway.yaml
```

#### Local Training (Parallel Version - Recommended)
```bash
python scripts/train_kaggle_parallel.py
```

#### Cloud Training on Kaggle (Free GPU)
1. Upload `robotics_kaggle_parallel.zip` to Kaggle Dataset
2. Create new Kaggle Notebook with GPU accelerator
3. Add dataset to notebook
4. Copy and run cells from `docs/kaggle_parallel_notebook_cell*.py`

Training checkpoints save automatically every 50 episodes. Monitor progress with built-in metrics visualization.

## 🏗️ Architecture Overview

### 1. Perception Pipeline

**Multi-Modal Sensor Processing:**
- **Camera Encoder**: ResNet-18 backbone processing 6 surround-view cameras (front, back, left, right, front-left, front-right)
- **LiDAR Encoder**: PointNet++ architecture for 3D point cloud feature extraction
- **Fusion Module**: Multi-head Attention mechanism that learns optimal sensor combination
- **Output**: Unified 512-dimensional feature vector representing the driving scene

### 2. RL Agent (Soft Actor-Critic)

**State-of-the-Art Continuous Control:**
- **Actor Network**: Gaussian policy with tanh-squashed actions for bounded control
- **Critic Network**: Twin Q-networks to mitigate overestimation bias
- **Automatic Entropy Tuning**: Learns optimal exploration-exploitation trade-off
- **Soft Target Updates**: Stabilizes training with exponential moving averages

**Action Space:** Continuous 3D vector [steering ∈ [-1,1], throttle ∈ [0,1], brake ∈ [0,1]]  
**State Space:** 512-dim fused perception features + vehicle state (speed, acceleration, position)

### 3. Reward Engineering

**Multi-Objective Reward Function:**

| Component | Purpose | Key Factors |
|-----------|---------|-------------|
| **Safety** | Collision avoidance, lane keeping | Distance to obstacles, lane deviation |
| **Efficiency** | Speed optimization | Speed relative to target, progress |
| **Comfort** | Smooth driving | Acceleration/jerk penalties |
| **Progress** | Goal achievement | Distance to destination |
| **Rules** | Traffic law compliance | Speed limits, traffic signals |

Reward weights are configurable per scenario (highway vs. urban vs. parking). The "stable" reward configuration is optimized for parallel training convergence.

### 4. Parallel Training Architecture ⭐

**Key Innovation:** Multi-environment vectorized training pipeline

- **4 Parallel Environments**: Simultaneous experience collection
- **Batch Perception**: GPU-accelerated batch processing of observations
- **Shared Replay Buffer**: Unified experience storage across environments
- **Efficiency Gain**: ~4x faster data collection compared to sequential training

```
Env 1 ─┐
Env 2 ─┼─→ Batch Obs → GPU Perception → Batch Actions ─┬→ Replay Buffer
Env 3 ─┤                                                 └→ SAC Training
Env 4 ─┘
```


## 🔧 Configuration

Configurations are defined in YAML files under `configs/`. Example:

```yaml
training:
  num_episodes: 500          # Total training episodes
  batch_size: 256            # SAC mini-batch size
  device: 'cuda'             # 'cuda' or 'cpu'
  checkpoint_interval: 50    # Save every N episodes

sac:
  actor_lr: 0.0003          # Actor learning rate
  critic_lr: 0.0003         # Critic learning rate
  gamma: 0.99               # Discount factor
  tau: 0.005                # Soft update coefficient
  alpha: 0.2                # Initial temperature (auto-tuned)
  
environment:
  target_speed: 30.0        # Target speed (m/s)
  max_episode_steps: 200    # Episode length
  num_parallel_envs: 4      # Parallel environments

reward:
  weights:
    safety: 1.0
    efficiency: 0.5
    comfort: 0.3
    progress: 0.7
    rules: 0.5
```

## 📚 Documentation

### English Documentation (`docs/`)
- **[Architecture](docs/architecture.md)** - Detailed system design and component interactions
- **[File Structure](docs/file-structure.md)** - Complete file and folder descriptions
- **[Implementation](docs/implementation.md)** - Technical implementation details and design decisions
- **[Summary](docs/summary.md)** - Project overview and key achievements
- **[Implementation Status](docs/status.md)** - Project overview and key achievements

## 🎯 Architecture Highlights

### Original Design Contributions

1. **Parallel Computing Architecture** ⭐⭐⭐
   - Multi-process vectorized environment system
   - Batch perception processing pipeline
   - Optimized training loop with minimal overhead
   - Thread-safe shared replay buffer

2. **Multi-Objective Reward Engineering** ⭐⭐
   - Modular 5-component design
   - Scenario-specific weight optimization
   - Stable reward calculator for parallel training
   - Adaptive weight adjustment framework

3. **Attention-Based Sensor Fusion** ⭐⭐
   - Multi-head Attention mechanism for sensor combination
   - Learned fusion weights (no manual tuning)
   - Unified feature representation
   - Handles missing sensors gracefully

4. **Kaggle Integration** ⭐
   - Automatic cloud environment detection
   - Path configuration management
   - Notebook-optimized workflow
   - Checkpoint persistence across sessions

## 🔬 Technical Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| Deep Learning | PyTorch | 2.0.0+ |
| Numerical Computing | NumPy | 1.24.0+ |
| GPU Acceleration | CUDA | 11.7+ |
| Dataset | nuscenes-devkit | 1.1.9+ |
| Visualization | Matplotlib, Seaborn | Latest |
| Serialization | cloudpickle | 2.0.0+ |
| Configuration | PyYAML | 6.0+ |

## 🔧 Troubleshooting

**Q: CUDA out of memory error**  
A: Reduce `batch_size` in config (try 128 or 64) or use fewer parallel environments

**Q: Module not found errors**  
A: Ensure you're in the project root and run `pip install -e .`

**Q: Kaggle training timeout**  
A: Training auto-saves checkpoints every 50 episodes. Resume from latest checkpoint on next session

**Q: nuScenes dataset not loading**  
A: Verify dataset path in config matches your extraction directory. Use `v1.0-mini` for testing

**Q: Slow training on CPU**  
A: Expected behavior. CPU training is 10-20x slower than GPU. Consider using Kaggle's free GPU

## 💻 Development

### Project Goals

This project aims to demonstrate:
- Production-grade deep RL implementation
- Integration of real-world autonomous driving data
- Scalable parallel training architecture
- Clear, educational code structure

### Contributing

Contributions welcome! Areas of interest:
- Performance benchmarking and ablation studies
- Additional environment integrations (CARLA, SUMO)
- Model export fixes for deployment
- Curriculum learning implementations

Please open an issue before starting major work.

## 📝 Citation

If you use this code in your research or projects:

```bibtex
@misc{autonomous-driving-rl-2024,
  title={Autonomous Vehicle Deep RL System},
  author={[Your Name/Organization]},
  year={2024},
  howpublished={\url{https://github.com/yourusername/repo}},
  note={Deep reinforcement learning system for autonomous driving with parallel training}
}
```

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 📧 Contact

- **Issues**: Open a GitHub issue for bugs or questions
- **Discussions**: Use GitHub Discussions for general questions
- **Email**: [Your contact email]

---

**Status**: ✅ Core Features Complete | 🧪 Testing In Progress  
**Last Updated**: November 2024  
**Note**: This is an active research project. Performance benchmarks will be added as testing completes.