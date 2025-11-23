"""
Parallel Environment Wrapper
High-level interface for parallel environment training
"""
import numpy as np
from typing import List, Callable, Tuple, Dict, Any, Optional
from .vec_env import VectorizedEnvironment


class ParallelEnvironment:
    """
    High-level wrapper for parallel environment training.
    Provides convenient interface for collecting rollouts from multiple environments.
    """
    
    def __init__(
        self,
        env_fn: Callable,
        num_envs: int = 4,
        start_method: str = 'spawn'
    ):
        """
        Args:
            env_fn: Function that creates a single environment
            num_envs: Number of parallel environments
            start_method: Multiprocessing start method
        """
        self.num_envs = num_envs
        self.env_fn = env_fn
        
        # Create vectorized environment
        env_fns = [env_fn for _ in range(num_envs)]
        self.vec_env = VectorizedEnvironment(env_fns, start_method=start_method)
        
        # Track current observations
        self.observations = None
    
    def reset(self) -> List[Dict[str, np.ndarray]]:
        """Reset all environments."""
        self.observations = self.vec_env.reset()
        return self.observations
    
    def step(self, actions: np.ndarray) -> Tuple[List[Dict[str, np.ndarray]], np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """
        Step all environments.
        
        Args:
            actions: Array of actions [num_envs, action_dim]
        
        Returns:
            observations, rewards, dones, infos
        """
        if self.observations is None:
            raise RuntimeError("Must call reset() before step()")
        
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {len(actions)}")
        
        observations, rewards, dones, infos = self.vec_env.step(actions)
        self.observations = observations
        
        return observations, rewards, dones, infos
    
    def step_async(self, actions: np.ndarray):
        """Step environments asynchronously."""
        if self.observations is None:
            raise RuntimeError("Must call reset() before step_async()")
        
        self.vec_env.step_async(actions)
    
    def step_wait(self) -> Tuple[List[Dict[str, np.ndarray]], np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Wait for async step to complete."""
        observations, rewards, dones, infos = self.vec_env.step_wait()
        self.observations = observations
        return observations, rewards, dones, infos
    
    def close(self):
        """Close all environments."""
        self.vec_env.close()
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance statistics."""
        return self.vec_env.get_performance_stats()
    
    def __len__(self):
        return self.num_envs
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

