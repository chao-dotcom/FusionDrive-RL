# File and Folder Function Descriptions

## I. Root Directory Structure

```
robotics/
├── src/                    # Base version source code
├── src_pc/                 # Parallel computing optimized version
├── configs/                # Configuration files
├── scripts/                # Utility scripts
├── data/                   # Dataset (nuScenes)
├── docs/                   # English documentation
├── docs-zh/                # Chinese documentation
├── cpp/                    # C++ optimization components
├── kaggle_upload_parallel/ # Kaggle upload package (parallel version)
├── venv/                   # Python virtual environment
├── README.md               # Project description (English)
└── requirements.txt        # Python dependency list
```

---

## II. src/ Directory (Base Version)

### 2.1 src/config/
**Function**: Configuration management module

- **`config.py`**: 
  - Function: YAML configuration file loading and parsing
  - Class: `Config` - Configuration management class
  - Purpose: Unified management of training, model, environment configuration parameters

### 2.2 src/data/
**Function**: Data processing and loading

- **`data_loader.py`**:
  - Function: nuScenes dataset loader
  - Class: `NuScenesDataset` - Dataset class
  - Methods: Load samples, scenes, sensor data
  - Support: nuScenes v1.0-mini dataset

- **`sensor_fusion.py`**:
  - Function: Sensor fusion preprocessing
  - Functions: Time synchronization, coordinate transformation, data normalization
  - Purpose: Preprocess multi-modal sensor data

### 2.3 src/models/
**Function**: Neural network models

#### 2.3.1 Core Models
- **`actor.py`**:
  - Function: SAC Actor network
  - Architecture: MLP (512→256→128→3)
  - Output: Continuous actions (steering, throttle, brake)
  - Features: Gaussian policy distribution, Tanh activation

- **`critic.py`**:
  - Function: SAC Critic network (Twin Q-networks)
  - Architecture: Twin Delayed DDPG
  - Output: Q-value estimation
  - Features: Two independent Q networks, reduce overestimation

- **`sac_agent.py`**:
  - Function: Complete SAC agent implementation
  - Contains: Actor, Critic, experience replay, temperature parameter
  - Methods: `act()`, `update()`, `save()`, `load()`
  - Features: Automatic temperature adjustment, soft target network update

- **`replay_buffer.py`**:
  - Function: Experience replay buffer
  - Classes: `ReplayBuffer`, `PrioritizedReplayBuffer`
  - Methods: `store()`, `sample()`, `__len__()`
  - Capacity: Configurable (default 1,000,000)

#### 2.3.2 src/models/perception/
**Function**: Perception modules

- **`camera_encoder.py`**:
  - Function: Camera image encoder
  - Architecture: ResNet-18 pretrained model
  - Input: 6 camera view images
  - Output: 256-dim feature vector
  - Features: Supports pretrained weights, multi-camera fusion

- **`lidar_encoder.py`**:
  - Function: LiDAR point cloud encoder
  - Architecture: PointNet++ network
  - Input: 3D point cloud (N×3 or N×4)
  - Output: 256-dim feature vector
  - Features: Dynamic point cloud processing, sampling and grouping
  - **Note**: Incompatible with TorchScript (dynamic operations)

- **`fusion_module.py`**:
  - Function: Multi-modal sensor fusion module
  - Architecture: Multi-head Attention + MLP
  - Input: Camera features, LiDAR features, vehicle state
  - Output: 512-dim fused features
  - Features: Attention mechanism, Layer Normalization

#### 2.3.3 src/models/hierarchical/
**Function**: Hierarchical reinforcement learning

- **`high_level_policy.py`**:
  - Function: High-level policy (long-term planning)
  - Purpose: Path selection, goal setting

- **`low_level_policy.py`**:
  - Function: Low-level policy (short-term control)
  - Purpose: Steering, speed control

#### 2.3.4 src/models/uncertainty/
**Function**: Uncertainty quantification

- **`ensemble_critic.py`**:
  - Function: Ensemble Critic network
  - Purpose: Estimate value function uncertainty
  - Method: Multiple Critic network ensemble

### 2.4 src/environments/
**Function**: Environment wrappers

- **`carla_env.py`**:
  - Function: CARLA simulator environment wrapper
  - Interface: `reset()`, `step()`, `close()`
  - Features: Multi-sensor support, vehicle state acquisition

- **`mock_env.py`**:
  - Function: Mock environment (for testing)
  - Features: No CARLA installation required, configurable parameters
  - Purpose: Development and testing

- **`vec_env.py`**:
  - Function: Vectorized environment (base version)
  - Features: Supports multiple environments, but not optimized

- **`reward_calculator.py`**:
  - Function: Multi-objective reward function calculator
  - Classes: `RewardCalculator`, `RewardWeights`
  - Components: Safety, efficiency, comfort, progress, rules rewards
  - Features: Configurable weights, scenario-specific adjustments

### 2.5 src/training/
**Function**: Training scripts

- **`train_sac.py`**:
  - Function: SAC training main script
  - Features: Single environment training, standard experience replay
  - Functions: Checkpoint saving, training curve recording

- **`behavior_cloning.py`**:
  - Function: Behavior cloning (pre-training)
  - Purpose: Pre-train Actor from expert data
  - Method: Supervised learning

- **`curriculum.py`**:
  - Function: Curriculum learning
  - Purpose: Gradually increase task difficulty
  - Method: From simple scenarios to complex scenarios

### 2.6 src/evaluation/
**Function**: Evaluation and visualization

- **`metrics.py`**:
  - Function: Evaluation metric calculation
  - Metrics: Success rate, average reward, Episode length, collision rate

- **`visualization.py`**:
  - Function: Visualization tools
  - Functions: Training curves, reward decomposition, sensor data visualization

### 2.7 src/deployment/
**Function**: Model deployment

- **`export.py`**:
  - Function: Model export
  - Formats: PyTorch state dictionary, TorchScript, ONNX
  - **Note**: LiDAR encoder incompatible with TorchScript/ONNX

### 2.8 src/safety/
**Function**: Safety constraints

- **`safety_layer.py`**:
  - Function: Safety layer (Control Barrier Function)
  - Classes: `SafetyLayer`, `SafetyConstraints`
  - Functions: Modify unsafe actions, emergency braking
  - Constraints: Speed, steering angle, collision time

---

## III. src_pc/ Directory (Parallel Computing Version)

### 3.1 src_pc/environments/
**Function**: Parallel environment implementation

- **`vec_env.py`**:
  - Function: Improved vectorized environment (multi-process)
  - Class: `VectorizedEnvironment`
  - Features: Uses `multiprocessing.Process` and `Pipe`
  - Functions: Asynchronous stepping, automatic environment reset

- **`parallel_env.py`**:
  - Function: Parallel environment wrapper
  - Class: `ParallelEnvironment`
  - Features: High-level interface, batch action execution

- **`mock_env.py`**:
  - Function: Batch-processing Mock environment
  - Features: Optimized for parallel training

- **`reward_calculator.py`**:
  - Function: Stable reward calculator
  - Classes: `StableRewardCalculator`, `AdaptiveStableRewardCalculator`
  - Features: Optimized weight configuration, reduced variance

### 3.2 src_pc/training/
**Function**: Parallel training

- **`parallel_trainer.py`**:
  - Function: Parallel SAC trainer
  - Class: `ParallelSACTrainer`
  - Features: Multi-environment parallel, batch processing, GPU acceleration
  - Methods: `train()`, `_process_observations_batch()`

### 3.3 src_pc/models/
**Function**: Models (reuses src/models/)

- **`perception/`**: Perception modules (reused)

---

## IV. configs/ Directory

**Function**: Training configuration files

- **`train_highway.yaml`**:
  - Function: Highway scenario configuration
  - Parameters: Target speed, map, training parameters

- **`train_urban.yaml`**:
  - Function: Urban scenario configuration
  - Parameters: Complex scenario configuration

---

## V. scripts/ Directory

**Function**: Utility scripts

- **`train_kaggle.py`**:
  - Function: Kaggle GPU training script (base version)
  - Features: Automatic Kaggle environment detection, path configuration

- **`train_kaggle_parallel.py`**:
  - Function: Kaggle GPU parallel training script
  - Configuration: 4 parallel environments, 500 episodes
  - Features: Optimized learning rate and exploration steps

- **`prepare_kaggle_upload.ps1`**:
  - Function: Prepare Kaggle upload package (base version)
  - Platform: Windows PowerShell

- **`prepare_kaggle_upload_parallel.ps1`**:
  - Function: Prepare Kaggle upload package (parallel version)
  - Contains: src_pc/, src/, configs/, scripts/

- **`create_kaggle_zip_parallel.py`**:
  - Function: Create Kaggle upload ZIP file
  - Features: Unix path format, ensures Kaggle compatibility

---

## VI. data/ Directory

**Function**: nuScenes dataset

- **`samples/`**:
  - Content: Keyframe data
  - Camera: 6 views, 404 images each
  - LiDAR: 404 point cloud files
  - Radar: 5 views, 404 files each

- **`sweeps/`**:
  - Content: Sweep data (more data)
  - Structure: Similar to samples/

- **`v1.0-mini/`**:
  - Content: Metadata JSON files
  - Files: sample.json, scene.json, sensor.json, etc.

- **`maps/`**:
  - Content: Map image files

---

## VII. docs/ Directory

**Function**: English documentation and scripts

- **`kaggle_parallel_notebook_cell0.py`**:
  - Function: Kaggle Notebook Cell 0 (environment check)

- **`kaggle_parallel_notebook_cell1.py`**:
  - Function: Kaggle Notebook Cell 1 (project setup and training)

- **`test-on-gpu-kaggle.py`**:
  - Function: Kaggle GPU test script

---

## VIII. docs-zh/ Directory

**Function**: Chinese documentation

- **`summary-zh.md`**: Project implementation summary
- **`architecture.md`**: System architecture documentation
- **`file-structure.md`**: This file (file structure description)
- **`implementation.md`**: Implementation content and highlights

---

## IX. cpp/ Directory

**Function**: C++ optimization components

- **`inference_engine.cpp`**:
  - Function: C++ inference engine implementation
  - Purpose: Real-time performance optimization

- **`inference_engine.hpp`**:
  - Function: C++ header file
  - Interface: C++ API definition

---

## X. kaggle_upload_parallel/ Directory

**Function**: Kaggle upload package (parallel version)

- **Structure**: Contains all files needed to run training
- **Content**: src_pc/, src/, configs/, scripts/, requirements.txt
- **Purpose**: Direct upload to Kaggle Dataset

---

## XI. Key File Descriptions

### 11.1 Entry Files
- **`scripts/train_kaggle_parallel.py`**: Parallel training main entry
- **`src/training/train_sac.py`**: Base training main entry

### 11.2 Core Implementation Files
- **`src/models/sac_agent.py`**: Complete SAC agent implementation
- **`src/models/perception/fusion_module.py`**: Sensor fusion core
- **`src_pc/training/parallel_trainer.py`**: Parallel training core
- **`src_pc/environments/vec_env.py`**: Vectorized environment core

### 11.3 Configuration Files
- **`configs/train_highway.yaml`**: Highway configuration
- **`configs/train_urban.yaml`**: Urban configuration
- **`requirements.txt`**: Python dependencies

---

## XII. File Dependencies

```
Training Script
    │
    ├─→ SAC Agent
    │   ├─→ Actor
    │   ├─→ Critic
    │   └─→ Replay Buffer
    │
    ├─→ Perception Pipeline
    │   ├─→ Camera Encoder
    │   ├─→ LiDAR Encoder
    │   └─→ Fusion Module
    │
    ├─→ Environment
    │   └─→ Reward Calculator
    │
    └─→ Data Loader (optional)
```

---

**Document Version**: 1.0  
**Last Updated**: November 2024

