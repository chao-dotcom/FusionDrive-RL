"""
Batch-capable Mock Environment for Parallel Training
Supports both single and batch processing modes
"""
import numpy as np
import torch
from typing import Dict, Tuple, Any, List, Optional
import sys
from pathlib import Path

# Add parent src to path to import reward_calculator
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
try:
    # Try to use improved stable reward calculator
    from src_pc.environments.reward_calculator import AdaptiveStableRewardCalculator
    RewardCalculatorClass = AdaptiveStableRewardCalculator
except ImportError:
    try:
        # Fallback to original
        from src.environments.reward_calculator import AdaptiveRewardCalculator
        RewardCalculatorClass = AdaptiveRewardCalculator
    except ImportError:
        # Final fallback
        class AdaptiveRewardCalculator:
            def __init__(self, target_speed=30.0):
                self.target_speed = target_speed
            def compute_reward(self, state, action, next_state, info):
                speed = info.get('speed', 0.0)
                return speed / self.target_speed - (1.0 if info.get('collision') else 0.0)
        RewardCalculatorClass = AdaptiveRewardCalculator


class MockCARLAEnvironment:
    """
    Mock CARLA environment for testing and development.
    Generates synthetic sensor data without requiring CARLA simulator.
    Compatible with vectorized environments.
    """
    
    def __init__(
        self,
        target_speed: float = 30.0,
        max_episode_steps: int = 1000,
        image_size: Tuple[int, int] = (600, 800),
        lidar_points: int = 32768,
        seed: Optional[int] = None
    ):
        """
        Args:
            target_speed: Target speed for rewards
            max_episode_steps: Maximum steps per episode
            image_size: Camera image size (height, width)
            lidar_points: Number of LiDAR points
            seed: Random seed for reproducibility
        """
        self.target_speed = target_speed
        self.max_episode_steps = max_episode_steps
        self.image_size = image_size
        self.lidar_points = lidar_points
        
        # Set seed if provided
        if seed is not None:
            np.random.seed(seed)
        
        # Reward calculator (using stable version)
        self.reward_calculator = RewardCalculatorClass(
            target_speed=target_speed
        )
        
        # Episode tracking
        self.episode_step = 0
        self.episode_count = 0
        self.vehicle_speed = 0.0
        self.vehicle_position = np.array([0.0, 0.0, 0.0])
        self.vehicle_velocity = np.array([0.0, 0.0, 0.0])
        self.vehicle_acceleration = np.array([0.0, 0.0, 0.0])
        
        # Simulated state
        self.collision_detected = False
        self.goal_reached = False
        self.min_obstacle_distance = 10.0
        
    def reset(self) -> Dict[str, np.ndarray]:
        """Reset environment for new episode."""
        self.episode_step = 0
        self.episode_count += 1
        self.collision_detected = False
        self.goal_reached = False
        
        # Reset vehicle state
        self.vehicle_position = np.array([0.0, 0.0, 0.0])
        self.vehicle_velocity = np.array([0.0, 0.0, 0.0])
        self.vehicle_acceleration = np.array([0.0, 0.0, 0.0])
        self.vehicle_speed = 0.0
        self.min_obstacle_distance = 10.0 + np.random.randn() * 2.0
        
        # Generate synthetic observations
        observation = self._generate_observation()
        return observation
    
    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        """Step environment with action."""
        self.episode_step += 1
        
        # Update vehicle state based on action
        steering, throttle, brake = action
        
        # Simple physics simulation
        acceleration = throttle * 5.0 - brake * 10.0
        self.vehicle_acceleration = np.array([acceleration, 0.0, 0.0])
        
        # Update velocity
        self.vehicle_velocity += self.vehicle_acceleration * 0.1
        self.vehicle_velocity[0] = np.clip(self.vehicle_velocity[0], 0, 40.0)
        self.vehicle_speed = np.linalg.norm(self.vehicle_velocity)
        
        # Update position
        self.vehicle_position += self.vehicle_velocity * 0.1
        
        # Simulate obstacle distance
        if self.min_obstacle_distance < 2.0:
            self.collision_detected = True
            self.min_obstacle_distance = 10.0
        else:
            self.min_obstacle_distance -= 0.1 + np.random.randn() * 0.05
        
        # Check goal
        goal_distance = 100.0
        if self.vehicle_position[0] >= goal_distance:
            self.goal_reached = True
        
        # Generate next observation
        observation = self._generate_observation()
        
        # Compute reward
        state = self._get_state()
        next_state = self._get_next_state()
        info = self._get_info()
        
        reward = self.reward_calculator.compute_reward(
            state, action, next_state, info
        )
        
        # Check if done
        done = self._is_done(info)
        
        return observation, reward, done, info
    
    def _generate_observation(self) -> Dict[str, np.ndarray]:
        """Generate synthetic observation."""
        # Generate synthetic camera image (RGB)
        camera = np.random.randint(0, 255, 
            (self.image_size[0], self.image_size[1], 3), 
            dtype=np.uint8)
        camera = camera.astype(np.float32) / 255.0
        camera = np.transpose(camera, (2, 0, 1))  # CHW format
        
        # Generate synthetic LiDAR point cloud
        lidar = np.random.randn(self.lidar_points, 4).astype(np.float32)
        lidar[:, :3] = lidar[:, :3] * 10.0
        lidar[:, 3] = np.abs(lidar[:, 3])
        
        # Vehicle state
        velocity = self.vehicle_velocity.copy()
        acceleration = self.vehicle_acceleration.copy()
        
        return {
            'camera': camera,
            'lidar': lidar,
            'velocity': velocity,
            'acceleration': acceleration
        }
    
    def _get_state(self) -> Dict:
        """Get current state for reward calculation."""
        return {
            'position': self.vehicle_position,
            'velocity': self.vehicle_velocity,
            'speed': self.vehicle_speed
        }
    
    def _get_next_state(self) -> Dict:
        """Get next state for reward calculation."""
        return {
            'speed': self.vehicle_speed,
            'min_obstacle_distance': self.min_obstacle_distance,
            'waypoint_reached': self.episode_step % 10 == 0
        }
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information."""
        return {
            'collision': self.collision_detected,
            'speed': self.vehicle_speed,
            'min_obstacle_distance': self.min_obstacle_distance,
            'waypoint_reached': self.episode_step % 10 == 0,
            'goal_reached': self.goal_reached,
            'episode_step': self.episode_step,
            'scenario': 'highway'
        }
    
    def _is_done(self, info: Dict[str, Any]) -> bool:
        """Check if episode should terminate."""
        if info['collision']:
            return True
        if info['goal_reached']:
            return True
        if self.episode_step >= self.max_episode_steps:
            return True
        return False
    
    def close(self):
        """Close environment."""
        pass
    
    @property
    def observation_space(self):
        """Get observation space."""
        return {
            'camera': (3, self.image_size[0], self.image_size[1]),
            'lidar': (self.lidar_points, 4),
            'velocity': (3,),
            'acceleration': (3,)
        }
    
    @property
    def action_space(self):
        """Get action space."""
        return {
            'shape': (3,),
            'low': np.array([-1.0, 0.0, 0.0]),
            'high': np.array([1.0, 1.0, 1.0])
        }


class BatchMockCARLAEnvironment:
    """
    Batch-capable mock environment that processes multiple environments in parallel.
    More efficient than multiple separate environments for CPU-bound operations.
    """
    
    def __init__(
        self,
        batch_size: int,
        target_speed: float = 30.0,
        max_episode_steps: int = 1000,
        image_size: Tuple[int, int] = (600, 800),
        lidar_points: int = 32768,
        seed: Optional[int] = None
    ):
        """
        Args:
            batch_size: Number of parallel environments
            target_speed: Target speed for rewards
            max_episode_steps: Maximum steps per episode
            image_size: Camera image size (height, width)
            lidar_points: Number of LiDAR points
            seed: Random seed for reproducibility
        """
        self.batch_size = batch_size
        self.target_speed = target_speed
        self.max_episode_steps = max_episode_steps
        self.image_size = image_size
        self.lidar_points = lidar_points
        
        # Initialize batch of environments
        self.envs = [
            MockCARLAEnvironment(
                target_speed=target_speed,
                max_episode_steps=max_episode_steps,
                image_size=image_size,
                lidar_points=lidar_points,
                seed=seed + i if seed is not None else None
            )
            for i in range(batch_size)
        ]
    
    def reset(self) -> List[Dict[str, np.ndarray]]:
        """Reset all environments in batch."""
        return [env.reset() for env in self.envs]
    
    def step(self, actions: np.ndarray) -> Tuple[List[Dict[str, np.ndarray]], np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """
        Step all environments in batch.
        
        Args:
            actions: Array of actions [batch_size, action_dim]
        
        Returns:
            observations, rewards, dones, infos
        """
        if len(actions) != self.batch_size:
            raise ValueError(f"Expected {self.batch_size} actions, got {len(actions)}")
        
        observations = []
        rewards = []
        dones = []
        infos = []
        
        for i, (env, action) in enumerate(zip(self.envs, actions)):
            obs, reward, done, info = env.step(action)
            observations.append(obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
        
        return (
            observations,
            np.array(rewards),
            np.array(dones),
            infos
        )
    
    def close(self):
        """Close all environments."""
        for env in self.envs:
            env.close()
    
    def __len__(self):
        return self.batch_size

