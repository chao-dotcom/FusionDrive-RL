# System Architecture Documentation

## I. Overall Architecture Overview

This project adopts a modular design, dividing the autonomous driving deep reinforcement learning system into the following core modules:

```
┌─────────────────────────────────────────────────────────────┐
│                  Application Layer                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │ Training     │  │ Evaluation   │  │ Deployment   │      │
│  │ Scripts      │  │ Scripts      │  │ Scripts      │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
                            │
┌─────────────────────────────────────────────────────────────┐
│                  Algorithm Layer                             │
│  ┌────────────────────────────────────────────────────┐    │
│  │              SAC Agent                            │    │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐       │    │
│  │  │  Actor   │  │  Critic  │  │  Replay  │       │    │
│  │  │  Network │  │  Network │  │  Buffer  │       │    │
│  │  └──────────┘  └──────────┘  └──────────┘       │    │
│  └────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                            │
┌─────────────────────────────────────────────────────────────┐
│                  Perception Layer                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  Camera      │  │  LiDAR       │  │  Fusion      │      │
│  │  Encoder     │  │  Encoder     │  │  Module      │      │
│  │ (ResNet-18)  │  │ (PointNet++) │  │ (Attention)  │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
                            │
┌─────────────────────────────────────────────────────────────┐
│                  Environment Layer                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  CARLA       │  │  Mock         │  │  Reward      │      │
│  │  Environment │  │  Environment  │  │  Calculator  │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
                            │
┌─────────────────────────────────────────────────────────────┐
│                  Data Layer                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │ nuScenes     │  │  Sensor      │  │  Data        │      │
│  │  Dataset     │  │  Fusion      │  │  Loader      │      │
│  │              │  │  Preprocess  │  │              │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

---

## II. Data Flow Architecture

### 2.1 Training Phase Data Flow

```
Environment State
    │
    ├─→ Camera Images (6 views) ──→ Camera Encoder ──→ Camera Features [B, 256]
    │
    ├─→ LiDAR Point Cloud ───────→ LiDAR Encoder ──→ LiDAR Features [B, 256]
    │
    └─→ Vehicle State ───────────────────────────────→ Vehicle State [B, 8]
                    │
                    └─→ Sensor Fusion Module ──→ Fused Features [B, 512]
                                        │
                                        └─→ SAC Actor ──→ Actions [B, 3]
                                                      │
                                                      └─→ Environment Execution
                                                      │
                                                      └─→ Reward Calculator ──→ Reward
                                                      │
                                                      └─→ Experience Replay Buffer
                                                      │
                                                      └─→ SAC Critic Update
```

### 2.2 Parallel Training Data Flow

```
┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐
│ Env 1   │  │ Env 2   │  │ Env 3   │  │ Env 4   │
└────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘
     │           │           │           │
     └───────────┴───────────┴───────────┘
                    │
         ┌──────────▼──────────┐
         │  Vectorized Env     │
         │  Wrapper            │
         └──────────┬──────────┘
                    │
         ┌──────────▼──────────┐
         │  Batch Observation  │
         │  Processing         │
         └──────────┬──────────┘
                    │
         ┌──────────▼──────────┐
         │  Perception Pipeline│
         │  (Batch)            │
         └──────────┬──────────┘
                    │
         ┌──────────▼──────────┐
         │  SAC Actor (Batch) │
         └──────────┬──────────┘
                    │
         ┌──────────▼──────────┐
         │  Batch Action       │
         │  Execution          │
         └─────────────────────┘
```

---

## III. Module Architecture Details

### 3.1 Perception Module Architecture

#### 3.1.1 Camera Encoder Architecture

```
Input: 6 Camera Images [B, 6, 3, H, W]
    │
    ├─→ ResNet-18 Backbone (Pretrained)
    │   └─→ Feature Extraction [B, 6, 512]
    │
    ├─→ Multi-Camera Feature Fusion
    │   └─→ Attention Mechanism
    │       └─→ Weighted Fusion [B, 512]
    │
    └─→ Projection Layer
        └─→ Linear(512 → 256) + ReLU + Dropout
            └─→ Output: [B, 256]
```

#### 3.1.2 LiDAR Encoder Architecture

```
Input: LiDAR Point Cloud [N, 3] or [N, 4]
    │
    ├─→ PointNet++ Set Abstraction
    │   ├─→ Sampling Layer (Farthest Point Sampling)
    │   ├─→ Grouping Layer (Ball Query)
    │   └─→ PointNet Layer
    │       └─→ MLP + BatchNorm + ReLU
    │
    ├─→ Multi-Layer Feature Extraction
    │   └─→ Progressive Downsampling
    │
    └─→ Global Features
        └─→ Max Pooling
            └─→ Output: [B, 256]
```

#### 3.1.3 Sensor Fusion Module Architecture

```
Input:
    ├─→ Camera Features [B, 256]
    ├─→ LiDAR Features [B, 256]
    └─→ Vehicle State [B, 8]
    │
    ├─→ Projection Layers
    │   ├─→ Camera Projection: Linear(256 → 256) + LayerNorm + ReLU
    │   ├─→ LiDAR Projection: Linear(256 → 256) + LayerNorm + ReLU
    │   └─→ Vehicle Projection: Linear(8 → 64) + LayerNorm + ReLU
    │
    ├─→ Feature Concatenation [B, 256 + 256 + 64 = 576]
    │
    ├─→ Multi-head Attention
    │   └─→ 8 Attention Heads
    │       └─→ Output: [B, 576]
    │
    └─→ Fusion MLP
        ├─→ Linear(576 → 512) + LayerNorm + ReLU + Dropout
        └─→ Linear(512 → 512) + LayerNorm + ReLU
            └─→ Output: [B, 512]
```

### 3.2 SAC Algorithm Architecture

#### 3.2.1 Actor Network Architecture

```
Input: Fused Features [B, 512]
    │
    ├─→ MLP Layer 1
    │   └─→ Linear(512 → 512) + ReLU
    │
    ├─→ MLP Layer 2
    │   └─→ Linear(512 → 256) + ReLU
    │
    ├─→ MLP Layer 3
    │   └─→ Linear(256 → 128) + ReLU
    │
    ├─→ Mean Branch
    │   └─→ Linear(128 → 3) + Tanh
    │       └─→ Action Mean [B, 3]
    │
    └─→ Std Branch
        └─→ Linear(128 → 3) + Softplus
            └─→ Action Std [B, 3]
                │
                └─→ Sampling → Actions [B, 3] (steering, throttle, brake)
```

#### 3.2.2 Critic Network Architecture

```
Input: 
    ├─→ Fused Features [B, 512]
    └─→ Actions [B, 3]
    │
    ├─→ Feature Concatenation [B, 515]
    │
    ├─→ Q Network 1
    │   ├─→ Linear(515 → 512) + ReLU
    │   ├─→ Linear(512 → 256) + ReLU
    │   └─→ Linear(256 → 1)
    │       └─→ Q1 Value [B, 1]
    │
    └─→ Q Network 2 (Twin Delayed)
        ├─→ Linear(515 → 512) + ReLU
        ├─→ Linear(512 → 256) + ReLU
        └─→ Linear(256 → 1)
            └─→ Q2 Value [B, 1]
                │
                └─→ min(Q1, Q2) → Final Q Value
```

#### 3.2.3 SAC Training Flow

```
1. Collect Experience
   Environment → Observation → Perception → Actor → Action → Environment
                                           │
                                           └─→ Reward → Replay Buffer

2. Update Critic
   Sample batch from buffer
   │
   ├─→ Current Q Value: Q(s, a)
   ├─→ Target Q Value: r + γ * min(Q_target(s', a'))
   │   └─→ a' ~ π(·|s') (sample from Actor)
   │
   └─→ Loss: L = (Q(s,a) - Target Q Value)²
       └─→ Backpropagation update Critic

3. Update Actor
   Sample batch from buffer
   │
   ├─→ Current Action: a ~ π(·|s)
   ├─→ Q Value: Q(s, a)
   ├─→ Policy Entropy: H(π(·|s))
   │
   └─→ Loss: L = -Q(s,a) + α * H(π(·|s))
       └─→ Backpropagation update Actor

4. Update Temperature Parameter α (if auto-tune enabled)
   │
   └─→ Loss: L = α * (H(π(·|s)) - Target Entropy)
       └─→ Backpropagation update α

5. Soft Update Target Network
   │
   └─→ θ_target = τ * θ + (1-τ) * θ_target
```

### 3.3 Environment System Architecture

#### 3.3.1 Environment Interface

```
Environment Interface
    │
    ├─→ reset() → Initial Observation
    ├─→ step(action) → (observation, reward, done, info)
    └─→ close() → Cleanup Resources
```

#### 3.3.2 Reward Calculation Architecture

```
State + Action + Next State + Info
    │
    ├─→ Safety Reward Calculation
    │   ├─→ Collision Detection → -100
    │   ├─→ Near Miss → -50
    │   ├─→ Lane Invasion → -10
    │   └─→ Safe Distance → +1
    │
    ├─→ Efficiency Reward Calculation
    │   ├─→ Speed Reward
    │   └─→ Acceleration Penalty
    │
    ├─→ Comfort Reward Calculation
    │   ├─→ Sharp Turn Penalty
    │   ├─→ Hard Brake Penalty
    │   └─→ Hard Acceleration Penalty
    │
    ├─→ Progress Reward Calculation
    │   ├─→ Forward Distance
    │   └─→ Goal Reached
    │
    └─→ Rules Reward Calculation
        ├─→ Traffic Light Compliance
        ├─→ Lane Keeping
        └─→ Speed Limit Compliance
        │
        └─→ Weighted Sum → Total Reward
```

### 3.4 Parallel Training Architecture

#### 3.4.1 Vectorized Environment Architecture

```
Main Process
    │
    ├─→ Create N Worker Processes
    │   │
    │   ├─→ Worker 1 ──┐
    │   ├─→ Worker 2 ──┤
    │   ├─→ Worker 3 ──┼─→ Pipe Communication
    │   └─→ Worker 4 ──┘
    │
    ├─→ Send Commands (reset, step, close)
    │
    └─→ Receive Results (observation, reward, done, info)
```

#### 3.4.2 Parallel Training Flow

```
Initialization
    │
    ├─→ Create N Parallel Environments
    ├─→ Initialize SAC Agent
    └─→ Initialize Perception Pipeline
    │
Training Loop
    │
    ├─→ Reset All Environments → Initial Observations [N, ...]
    │
    ├─→ Batch Process Observations
    │   └─→ Perception Pipeline (Batch) → Features [N, 512]
    │
    ├─→ Actor Inference (Batch) → Actions [N, 3]
    │
    ├─→ Parallel Environment Step
    │   └─→ All Environments Execute Actions Simultaneously
    │       └─→ Return: Observations, Rewards, Dones, Infos
    │
    ├─→ Store Experiences to Replay Buffer
    │
    ├─→ Periodically Update Agent
    │   ├─→ Sample Batch from Buffer
    │   ├─→ Update Critic
    │   └─→ Update Actor
    │
    └─→ Repeat Until Complete
```

---

## IV. System Interaction Diagrams

### 4.1 Module Interactions During Training

```
┌─────────────┐
│  Trainer    │
└──────┬──────┘
       │
       ├─→ Create Environment
       │   └─→ Environment
       │
       ├─→ Create Perception Pipeline
       │   └─→ PerceptionPipeline
       │       ├─→ CameraEncoder
       │       ├─→ LiDAREncoder
       │       └─→ SensorFusionModule
       │
       ├─→ Create SAC Agent
       │   └─→ SACAgent
       │       ├─→ Actor
       │       ├─→ Critic
       │       └─→ ReplayBuffer
       │
       └─→ Training Loop
           │
           ├─→ Environment.step() → Observation
           ├─→ Perception Pipeline(Observation) → Features
           ├─→ Agent.act(Features) → Action
           ├─→ Environment.step(Action) → Reward
           ├─→ Agent.store(Experience)
           └─→ Agent.update()
```

### 4.2 Parallel Training Module Interactions

```
┌──────────────────┐
│ ParallelTrainer  │
└────────┬─────────┘
         │
         ├─→ Create Parallel Environments
         │   └─→ ParallelEnvironment
         │       └─→ VectorizedEnvironment
         │           └─→ N × Environment (Subprocesses)
         │
         ├─→ Create Perception Pipeline
         │   └─→ PerceptionPipeline (Batch Support)
         │
         ├─→ Create SAC Agent
         │   └─→ SACAgent
         │
         └─→ Parallel Training Loop
             │
             ├─→ Parallel Environment.reset() → [N] Observations
             ├─→ Batch Perception Processing → [N, 512] Features
             ├─→ Agent.act(Batch) → [N, 3] Actions
             ├─→ Parallel Environment.step(Batch) → [N] Rewards
             ├─→ Agent.store(Batch Experiences)
             └─→ Agent.update()
```

---

## V. Key Technical Designs

### 5.1 Multi-modal Fusion Design

- **Early Fusion**: Fuse immediately after feature extraction
- **Attention Mechanism**: Use Multi-head Attention for dynamic weighting
- **Feature Projection**: Unify feature dimensions for fusion
- **Residual Connections**: Preserve original feature information

### 5.2 Parallel Computing Design

- **Process-level Parallelism**: Use `multiprocessing.Process` to isolate environments
- **Asynchronous Communication**: Use `Pipe` for inter-process communication
- **Batch Processing**: Both perception and inference support batch operations
- **GPU Acceleration**: Batch operations fully utilize GPU

### 5.3 Reward Engineering Design

- **Multi-objective Balance**: 5 objectives (safety, efficiency, comfort, progress, rules)
- **Adjustable Weights**: Support scenario-specific weights
- **Stable Version**: Reduce weight magnitudes to decrease variance
- **Adaptive Version**: Dynamically adjust weights based on scenario

---

## VI. Architecture Advantages

1. **Modular Design**: Independent modules, easy to replace and extend
2. **Parallel Optimization**: Multi-environment parallelism significantly improves training efficiency
3. **Batch Processing**: Fully utilize GPU parallel computing capabilities
4. **Flexible Configuration**: Support multiple scenarios and configurations
5. **Extensibility**: Easy to add new features (e.g., hierarchical RL, safety layer)

---

**Document Version**: 1.0  
**Last Updated**: November 2024

