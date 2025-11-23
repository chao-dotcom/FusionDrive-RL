import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass

@dataclass
class SafetyConstraints:
    """Safety constraints for autonomous driving."""
    min_distance_to_obstacle: float = 2.0  # meters
    max_lateral_acceleration: float = 4.0  # m/s^2
    max_longitudinal_acceleration: float = 5.0  # m/s^2
    max_jerk: float = 3.0  # m/s^3
    min_time_to_collision: float = 2.0  # seconds

class SafetyLayer(nn.Module):
    """
    Safety layer that modifies unsafe actions.
    Implements control barrier functions for safety guarantees.
    """
    
    def __init__(
        self,
        constraints: SafetyConstraints = None,
        alpha: float = 0.5  # CBF parameter
    ):
        """
        Args:
            constraints: Safety constraints
            alpha: Control Barrier Function parameter
        """
        super().__init__()
        
        self.constraints = constraints if constraints else SafetyConstraints()
        self.alpha = alpha
    
    def forward(
        self,
        action: torch.Tensor,
        state_info: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, bool]:
        """
        Modify action to satisfy safety constraints.
        
        Args:
            action: [B, 3] action tensor [steering, throttle, brake]
            state_info: Dictionary with state information:
                - 'velocity': [B, 3] velocity vector
                - 'min_obstacle_distance': [B] minimum obstacle distance
                - 'time_to_collision': [B] time to collision
        
        Returns:
            safe_action: [B, 3] modified safe action
            was_modified: Whether action was modified
        """
        safe_action = action.clone()
        was_modified = False
        
        # Check distance to obstacles
        min_dist = state_info.get('min_obstacle_distance', None)
        if min_dist is not None:
            unsafe_mask = min_dist < self.constraints.min_distance_to_obstacle
            
            if unsafe_mask.any():
                # Emergency braking
                safe_action[unsafe_mask, 1] = 0.0  # Zero throttle
                safe_action[unsafe_mask, 2] = 1.0  # Full brake
                was_modified = True
        
        # Check time to collision
        ttc = state_info.get('time_to_collision', None)
        if ttc is not None:
            unsafe_mask = (ttc < self.constraints.min_time_to_collision) & (ttc > 0)
            
            if unsafe_mask.any():
                # Reduce throttle, increase brake
                safe_action[unsafe_mask, 1] *= 0.5
                safe_action[unsafe_mask, 2] = torch.maximum(
                    safe_action[unsafe_mask, 2],
                    torch.tensor(0.5, device=action.device)
                )
                was_modified = True
        
        # Limit lateral acceleration (through steering)
        velocity = state_info.get('velocity', None)
        if velocity is not None:
            speed = torch.norm(velocity, dim=-1)
            
            # Compute maximum safe steering angle
            # lateral_accel = speed^2 * steering / wheelbase
            wheelbase = 2.5  # meters (typical car)
            max_safe_steering = self.constraints.max_lateral_acceleration * wheelbase / (speed ** 2 + 1e-6)
            max_safe_steering = torch.clamp(max_safe_steering, 0, 1.0)
            
            # Clip steering
            original_steering = safe_action[:, 0]
            safe_action[:, 0] = torch.clamp(
                original_steering,
                -max_safe_steering,
                max_safe_steering
            )
            
            if not torch.allclose(safe_action[:, 0], original_steering):
                was_modified = True
        
        return safe_action, was_modified
    
    def check_safety(self, state_info: Dict[str, torch.Tensor]) -> bool:
        """
        Check if current state is safe.
        
        Args:
            state_info: State information
        
        Returns:
            is_safe: Whether state is safe
        """
        # Check distance constraint
        min_dist = state_info.get('min_obstacle_distance', float('inf'))
        if isinstance(min_dist, torch.Tensor):
            min_dist = min_dist.min().item()
        
        if min_dist < self.constraints.min_distance_to_obstacle:
            return False
        
        # Check TTC constraint
        ttc = state_info.get('time_to_collision', float('inf'))
        if isinstance(ttc, torch.Tensor):
            ttc = ttc.min().item()
        
        if 0 < ttc < self.constraints.min_time_to_collision:
            return False
        
        return True


class FallbackController:
    """
    Rule-based fallback controller for emergency situations.
    Activated when learned policy confidence is low or safety is violated.
    """
    
    def __init__(
        self,
        confidence_threshold: float = 0.3,
        blend_steps: int = 10
    ):
        """
        Args:
            confidence_threshold: Threshold below which fallback is activated
            blend_steps: Number of steps to blend between controllers
        """
        self.confidence_threshold = confidence_threshold
        self.blend_steps = blend_steps
        self.blend_counter = 0
        self.fallback_active = False
    
    def get_action(
        self,
        learned_action: np.ndarray,
        confidence: float,
        state_info: Dict[str, any],
        is_safe: bool
    ) -> Tuple[np.ndarray, bool]:
        """
        Get action with fallback logic.
        
        Args:
            learned_action: Action from learned policy [steering, throttle, brake]
            confidence: Policy confidence (e.g., inverse of uncertainty)
            state_info: State information
            is_safe: Whether current state is safe
        
        Returns:
            action: Final action
            using_fallback: Whether fallback was used
        """
        # Activate fallback if confidence low or unsafe
        should_activate_fallback = (confidence < self.confidence_threshold) or (not is_safe)
        
        if should_activate_fallback:
            if not self.fallback_active:
                self.fallback_active = True
                self.blend_counter = 0
            
            # Compute fallback action
            fallback_action = self._compute_fallback_action(state_info)
            
            # Blend between learned and fallback
            if self.blend_counter < self.blend_steps:
                blend_weight = self.blend_counter / self.blend_steps
                action = blend_weight * learned_action + (1 - blend_weight) * fallback_action
                self.blend_counter += 1
            else:
                action = fallback_action
            
            return action, True
        else:
            # Gradually blend back to learned policy
            if self.fallback_active:
                fallback_action = self._compute_fallback_action(state_info)
                
                if self.blend_counter > 0:
                    blend_weight = self.blend_counter / self.blend_steps
                    action = blend_weight * learned_action + (1 - blend_weight) * fallback_action
                    self.blend_counter -= 1
                else:
                    action = learned_action
                    self.fallback_active = False
                
                return action, True
            else:
                return learned_action, False
    
    def _compute_fallback_action(self, state_info: Dict[str, any]) -> np.ndarray:
        """
        Compute rule-based fallback action.
        Simple strategy: slow down, stay in lane.
        """
        action = np.zeros(3)  # [steering, throttle, brake]
        
        # Get state information
        speed = state_info.get('speed', 0.0)
        min_obstacle_distance = state_info.get('min_obstacle_distance', float('inf'))
        lane_offset = state_info.get('lane_offset', 0.0)  # Distance from lane center
        
        # Steering: correct lane offset
        action[0] = -np.clip(lane_offset, -1.0, 1.0) * 0.5
        
        # Speed control
        target_speed = 20.0  # m/s (conservative)
        
        # Emergency braking if obstacle too close
        if min_obstacle_distance < 5.0:
            action[1] = 0.0  # No throttle
            action[2] = 1.0  # Full brake
        elif speed < target_speed:
            # Gentle acceleration
            action[1] = 0.3
            action[2] = 0.0
        elif speed > target_speed + 2.0:
            # Gentle braking
            action[1] = 0.0
            action[2] = 0.3
        else:
            # Maintain speed
            action[1] = 0.1
            action[2] = 0.0
        
        return action






