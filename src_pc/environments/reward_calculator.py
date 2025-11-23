"""
Improved Reward Calculator for Parallel Training
Optimized reward weights for better training stability
"""
import numpy as np
from typing import Dict, Any
from dataclasses import dataclass
import sys
from pathlib import Path

# Import base classes from src
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.environments.reward_calculator import RewardWeights, RewardCalculator


@dataclass
class StableRewardWeights:
    """
    Optimized reward weights for stable training.
    Lower magnitudes to reduce variance.
    """
    safety: float = 5.0      # Reduced from 10.0
    efficiency: float = 0.5  # Reduced from 1.0
    comfort: float = 0.3     # Reduced from 0.5
    progress: float = 1.0    # Reduced from 2.0
    rules: float = 2.0       # Reduced from 5.0


class StableRewardCalculator(RewardCalculator):
    """
    Improved reward calculator with optimized weights for stable training.
    """
    
    def __init__(
        self,
        target_speed: float = 30.0,
        safe_distance: float = 5.0,
        near_miss_threshold: float = 2.0
    ):
        """
        Args:
            target_speed: Target driving speed
            safe_distance: Minimum safe following distance
            near_miss_threshold: Distance threshold for near-miss detection
        """
        # Use stable weights
        stable_weights = StableRewardWeights()
        weights = RewardWeights(
            safety=stable_weights.safety,
            efficiency=stable_weights.efficiency,
            comfort=stable_weights.comfort,
            progress=stable_weights.progress,
            rules=stable_weights.rules
        )
        
        super().__init__(
            weights=weights,
            target_speed=target_speed,
            safe_distance=safe_distance,
            near_miss_threshold=near_miss_threshold
        )


class AdaptiveStableRewardCalculator(StableRewardCalculator):
    """
    Adaptive reward calculator with stable weights that adjust by scenario.
    """
    
    def __init__(
        self,
        target_speed: float = 30.0,
        safe_distance: float = 5.0,
        near_miss_threshold: float = 2.0
    ):
        super().__init__(target_speed, safe_distance, near_miss_threshold)
        
        # Scenario-specific weights (reduced from original)
        self.scenario_weights = {
            'highway': RewardWeights(
                safety=4.0,      # Reduced
                efficiency=1.5,  # Reduced
                comfort=0.5,     # Reduced
                progress=1.0,    # Reduced
                rules=2.0        # Reduced
            ),
            'urban': RewardWeights(
                safety=8.0,      # Reduced
                efficiency=0.3,  # Reduced
                comfort=0.5,     # Reduced
                progress=0.8,    # Reduced
                rules=4.0        # Reduced
            ),
            'intersection': RewardWeights(
                safety=10.0,    # Reduced
                efficiency=0.2,  # Reduced
                comfort=0.3,     # Reduced
                progress=0.5,    # Reduced
                rules=5.0       # Reduced
            )
        }
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any],
        info: Dict[str, Any]
    ) -> float:
        """Compute reward with scenario-adaptive weights."""
        # Detect scenario
        scenario = info.get('scenario', 'highway')
        
        # Update weights
        if scenario in self.scenario_weights:
            self.weights = self.scenario_weights[scenario]
        
        # Compute reward with updated weights
        return super().compute_reward(state, action, next_state, info)

