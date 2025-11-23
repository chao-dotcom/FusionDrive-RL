import numpy as np
from typing import Dict, Any
from dataclasses import dataclass


@dataclass
class RewardWeights:
    """Weights for different reward components."""
    safety: float = 10.0
    efficiency: float = 1.0
    comfort: float = 0.5
    progress: float = 2.0
    rules: float = 5.0


class RewardCalculator:
    """
    Multi-objective reward function for autonomous driving.
    Balances safety, efficiency, comfort, progress, and rule compliance.
    """
    
    def __init__(
        self,
        weights: RewardWeights = None,
        target_speed: float = 30.0,  # m/s
        safe_distance: float = 5.0,   # meters
        near_miss_threshold: float = 2.0  # meters
    ):
        """
        Args:
            weights: Reward component weights
            target_speed: Target driving speed
            safe_distance: Minimum safe following distance
            near_miss_threshold: Distance threshold for near-miss detection
        """
        self.weights = weights if weights else RewardWeights()
        self.target_speed = target_speed
        self.safe_distance = safe_distance
        self.near_miss_threshold = near_miss_threshold
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any],
        info: Dict[str, Any]
    ) -> float:
        """
        Compute total reward.
        
        Args:
            state: Current state dictionary
            action: Action taken [steering, throttle, brake]
            next_state: Next state dictionary
            info: Additional information from environment
        
        Returns:
            total_reward: Weighted sum of reward components
        """
        # Compute individual reward components
        r_safety = self._compute_safety_reward(next_state, info)
        r_efficiency = self._compute_efficiency_reward(next_state, info)
        r_comfort = self._compute_comfort_reward(state, action, next_state, info)
        r_progress = self._compute_progress_reward(next_state, info)
        r_rules = self._compute_rules_reward(next_state, info)
        
        # Weighted sum
        total_reward = (
            self.weights.safety * r_safety +
            self.weights.efficiency * r_efficiency +
            self.weights.comfort * r_comfort +
            self.weights.progress * r_progress +
            self.weights.rules * r_rules
        )
        
        return total_reward
    
    def _compute_safety_reward(self, state: Dict[str, Any], info: Dict[str, Any]) -> float:
        """
        Compute safety reward.
        
        Components:
        - Collision: -100 (terminal)
        - Near miss: -50 (distance < 2m)
        - Lane invasion: -10
        - Off road: -5
        - Safe distance: +1 (maintaining buffer)
        """
        reward = 0.0
        
        # Collision (terminal penalty)
        if info.get('collision', False):
            reward -= 100.0
        
        # Near miss
        min_distance = info.get('min_obstacle_distance', float('inf'))
        if min_distance < self.near_miss_threshold:
            reward -= 50.0 * (1.0 - min_distance / self.near_miss_threshold)
        
        # Lane invasion
        if info.get('lane_invasion', False):
            reward -= 10.0
        
        # Off road
        if info.get('off_road', False):
            reward -= 5.0
        
        # Reward maintaining safe distance
        if min_distance >= self.safe_distance:
            reward += 1.0
        
        return reward
    
    def _compute_efficiency_reward(self, state: Dict[str, Any], info: Dict[str, Any]) -> float:
        """
        Compute efficiency reward.
        
        Components:
        - Speed: speed / target_speed (normalize to [0, 1])
        - Idle time: -0.1 per second
        - Waypoint reached: +0.5
        """
        reward = 0.0
        
        # Speed reward
        speed = info.get('speed', 0.0)  # m/s
        speed_reward = min(speed / self.target_speed, 1.0)
        reward += speed_reward
        
        # Penalize idle time
        if speed < 0.1:  # Nearly stopped
            reward -= 0.1
        
        # Waypoint reached
        if info.get('waypoint_reached', False):
            reward += 0.5
        
        return reward
    
    def _compute_comfort_reward(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any],
        info: Dict[str, Any]
    ) -> float:
        """
        Compute comfort reward.
        
        Components:
        - Jerk: -|jerk| (derivative of acceleration)
        - Lateral acceleration: -0.3 * |lateral_accel|
        - Hard braking: -0.2 (brake > 0.7)
        """
        reward = 0.0
        
        # Jerk penalty
        jerk = info.get('jerk', 0.0)
        reward -= np.abs(jerk)
        
        # Lateral acceleration penalty
        lateral_accel = info.get('lateral_acceleration', 0.0)
        reward -= 0.3 * np.abs(lateral_accel)
        
        # Hard braking penalty
        brake = action[2]  # Assume action = [steering, throttle, brake]
        if brake > 0.7:
            reward -= 0.2
        
        return reward
    
    def _compute_progress_reward(self, state: Dict[str, Any], info: Dict[str, Any]) -> float:
        """
        Compute progress reward.
        
        Components:
        - Distance to goal reduction: delta_distance
        - Waypoint reached: +10
        - Goal reached: +50
        """
        reward = 0.0
        
        # Distance to goal reduction
        distance_reduction = info.get('distance_to_goal_reduction', 0.0)
        reward += distance_reduction
        
        # Waypoint reached
        if info.get('waypoint_reached', False):
            reward += 10.0
        
        # Goal reached
        if info.get('goal_reached', False):
            reward += 50.0
        
        return reward
    
    def _compute_rules_reward(self, state: Dict[str, Any], info: Dict[str, Any]) -> float:
        """
        Compute rule compliance reward.
        
        Components:
        - Traffic light violation: -20
        - Wrong lane: -10
        - Speeding: -5
        - Following rules: +1
        """
        reward = 0.0
        
        # Traffic light violation
        if info.get('traffic_light_violation', False):
            reward -= 20.0
        
        # Wrong lane
        if info.get('wrong_lane', False):
            reward -= 10.0
        
        # Speeding
        speed = info.get('speed', 0.0)
        speed_limit = info.get('speed_limit', self.target_speed)
        if speed > speed_limit:
            reward -= 5.0 * (speed - speed_limit) / speed_limit
        
        # Reward following rules
        if not any([
            info.get('traffic_light_violation', False),
            info.get('wrong_lane', False),
            speed > speed_limit
        ]):
            reward += 1.0
        
        return reward
    
    def get_reward_breakdown(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any],
        info: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Get detailed breakdown of reward components.
        Useful for analysis and debugging.
        
        Returns:
            Dictionary with individual reward components
        """
        return {
            'safety': self._compute_safety_reward(next_state, info),
            'efficiency': self._compute_efficiency_reward(next_state, info),
            'comfort': self._compute_comfort_reward(state, action, next_state, info),
            'progress': self._compute_progress_reward(next_state, info),
            'rules': self._compute_rules_reward(next_state, info),
            'total': self.compute_reward(state, action, next_state, info)
        }


class AdaptiveRewardCalculator(RewardCalculator):
    """
    Adaptive reward calculator that adjusts weights based on scenario.
    """
    
    def __init__(
        self,
        target_speed: float = 30.0,
        safe_distance: float = 5.0,
        near_miss_threshold: float = 2.0
    ):
        super().__init__(
            RewardWeights(),
            target_speed,
            safe_distance,
            near_miss_threshold
        )
        
        # Scenario-specific weights
        self.scenario_weights = {
            'highway': RewardWeights(
                safety=8.0,
                efficiency=3.0,  # Higher efficiency on highway
                comfort=1.0,
                progress=2.0,
                rules=5.0
            ),
            'urban': RewardWeights(
                safety=15.0,  # Higher safety in urban
                efficiency=0.5,
                comfort=1.0,
                progress=1.5,
                rules=8.0  # More rules in urban
            ),
            'intersection': RewardWeights(
                safety=20.0,  # Highest safety at intersections
                efficiency=0.3,
                comfort=0.5,
                progress=1.0,
                rules=10.0  # Strict rule compliance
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






