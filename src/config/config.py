import yaml
from dataclasses import dataclass, asdict, field
from typing import Optional, Tuple
from pathlib import Path

@dataclass
class TrainingConfig:
    """Training configuration."""
    num_episodes: int = 1000
    batch_size: int = 256
    start_training_step: int = 1000
    update_frequency: int = 1
    eval_frequency: int = 10
    save_frequency: int = 50
    checkpoint_dir: str = 'checkpoints'
    use_wandb: bool = True
    wandb_project: str = 'autonomous-driving-rl'

@dataclass
class SACConfig:
    """SAC algorithm configuration."""
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.2
    auto_tune_alpha: bool = True
    replay_buffer_capacity: int = 1000000
    prioritized_replay: bool = False

@dataclass
class PerceptionConfig:
    """Perception pipeline configuration."""
    camera_feature_dim: int = 256
    lidar_feature_dim: int = 256
    state_dim: int = 512
    use_single_camera: bool = True
    pretrained_backbone: bool = True
    freeze_backbone: bool = False

@dataclass
class EnvironmentConfig:
    """Environment configuration."""
    host: str = 'localhost'
    port: int = 2000
    map_name: str = 'Town01'
    target_speed: float = 30.0
    max_episode_steps: int = 1000
    num_traffic_vehicles: int = 50
    num_pedestrians: int = 10
    weather: str = 'ClearNoon'  # ClearNoon, CloudySunset, WetNoon, etc.

@dataclass
class RewardConfig:
    """Reward function configuration."""
    weight_safety: float = 10.0
    weight_efficiency: float = 1.0
    weight_comfort: float = 0.5
    weight_progress: float = 2.0
    weight_rules: float = 5.0
    target_speed: float = 30.0
    safe_distance: float = 5.0
    near_miss_threshold: float = 2.0

@dataclass
class Config:
    """Complete configuration."""
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    
    device: str = 'cuda'
    seed: int = 42
    
    @classmethod
    def from_yaml(cls, filepath: str) -> 'Config':
        """Load configuration from YAML file."""
        with open(filepath, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(
            training=TrainingConfig(**config_dict.get('training', {})),
            sac=SACConfig(**config_dict.get('sac', {})),
            perception=PerceptionConfig(**config_dict.get('perception', {})),
            environment=EnvironmentConfig(**config_dict.get('environment', {})),
            reward=RewardConfig(**config_dict.get('reward', {})),
            device=config_dict.get('device', 'cuda'),
            seed=config_dict.get('seed', 42)
        )
    
    def to_yaml(self, filepath: str):
        """Save configuration to YAML file."""
        config_dict = {
            'training': asdict(self.training),
            'sac': asdict(self.sac),
            'perception': asdict(self.perception),
            'environment': asdict(self.environment),
            'reward': asdict(self.reward),
            'device': self.device,
            'seed': self.seed
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    
    def __str__(self) -> str:
        """String representation."""
        return yaml.dump(asdict(self), default_flow_style=False, indent=2)



