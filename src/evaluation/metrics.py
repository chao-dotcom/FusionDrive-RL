import numpy as np
from typing import Dict, List
from dataclasses import dataclass, field
import json

@dataclass
class EpisodeMetrics:
    """Metrics for a single episode."""
    episode_id: int
    success: bool
    collision: bool
    goal_reached: bool
    
    # Safety metrics
    num_collisions: int = 0
    num_near_misses: int = 0
    num_lane_invasions: int = 0
    num_off_road: int = 0
    min_distance_to_obstacle: float = float('inf')
    
    # Efficiency metrics
    episode_length: int = 0
    total_distance: float = 0.0
    average_speed: float = 0.0
    time_to_goal: float = 0.0
    
    # Comfort metrics
    max_jerk: float = 0.0
    average_jerk: float = 0.0
    max_lateral_acceleration: float = 0.0
    average_lateral_acceleration: float = 0.0
    num_hard_brakes: int = 0
    
    # Rule compliance
    num_traffic_light_violations: int = 0
    num_wrong_lane: int = 0
    num_speeding: int = 0
    
    # Rewards
    total_reward: float = 0.0
    safety_reward: float = 0.0
    efficiency_reward: float = 0.0
    comfort_reward: float = 0.0
    progress_reward: float = 0.0
    rules_reward: float = 0.0

@dataclass
class AggregateMetrics:
    """Aggregate metrics over multiple episodes."""
    num_episodes: int = 0
    
    # Success rates
    success_rate: float = 0.0
    collision_rate: float = 0.0
    goal_reached_rate: float = 0.0
    
    # Safety
    collisions_per_1000_miles: float = 0.0
    near_misses_per_episode: float = 0.0
    lane_invasion_rate: float = 0.0
    
    # Efficiency
    average_speed: float = 0.0
    average_time_to_goal: float = 0.0
    
    # Comfort
    average_jerk: float = 0.0
    average_lateral_accel: float = 0.0
    comfort_score: float = 0.0  # Composite score
    
    # Rule compliance
    traffic_violations_per_episode: float = 0.0
    
    # Rewards
    average_reward: float = 0.0
    std_reward: float = 0.0

class MetricsTracker:
    """
    Tracks and computes metrics during evaluation.
    """
    
    def __init__(self):
        self.episodes: List[EpisodeMetrics] = []
        self.current_episode: EpisodeMetrics = None
        self.episode_counter = 0
    
    def start_episode(self):
        """Start tracking a new episode."""
        self.current_episode = EpisodeMetrics(
            episode_id=self.episode_counter,
            success=False,
            collision=False,
            goal_reached=False
        )
        self.episode_counter += 1
    
    def update_step(self, state_info: Dict, reward_breakdown: Dict):
        """Update metrics for current step."""
        if self.current_episode is None:
            return
        
        ep = self.current_episode
        ep.episode_length += 1
        
        # Safety
        if state_info.get('collision', False):
            ep.num_collisions += 1
            ep.collision = True
        
        min_dist = state_info.get('min_obstacle_distance', float('inf'))
        if min_dist < 2.0:
            ep.num_near_misses += 1
        ep.min_distance_to_obstacle = min(ep.min_distance_to_obstacle, min_dist)
        
        if state_info.get('lane_invasion', False):
            ep.num_lane_invasions += 1
        
        if state_info.get('off_road', False):
            ep.num_off_road += 1
        
        # Efficiency
        speed = state_info.get('speed', 0.0)
        ep.average_speed += speed
        ep.total_distance += speed * 0.05  # dt = 0.05s
        
        # Comfort
        jerk = abs(state_info.get('jerk', 0.0))
        ep.max_jerk = max(ep.max_jerk, jerk)
        ep.average_jerk += jerk
        
        lateral_accel = abs(state_info.get('lateral_acceleration', 0.0))
        ep.max_lateral_acceleration = max(ep.max_lateral_acceleration, lateral_accel)
        ep.average_lateral_acceleration += lateral_accel
        
        # Rule compliance
        if state_info.get('traffic_light_violation', False):
            ep.num_traffic_light_violations += 1
        
        if state_info.get('wrong_lane', False):
            ep.num_wrong_lane += 1
        
        if state_info.get('speeding', False):
            ep.num_speeding += 1
        
        # Rewards
        ep.total_reward += reward_breakdown['total']
        ep.safety_reward += reward_breakdown.get('safety', 0.0)
        ep.efficiency_reward += reward_breakdown.get('efficiency', 0.0)
        ep.comfort_reward += reward_breakdown.get('comfort', 0.0)
        ep.progress_reward += reward_breakdown.get('progress', 0.0)
        ep.rules_reward += reward_breakdown.get('rules', 0.0)
    
    def end_episode(self, goal_reached: bool):
        """Finalize current episode metrics."""
        if self.current_episode is None:
            return
        
        ep = self.current_episode
        
        # Finalize averages
        if ep.episode_length > 0:
            ep.average_speed /= ep.episode_length
            ep.average_jerk /= ep.episode_length
            ep.average_lateral_acceleration /= ep.episode_length
        
        # Success criteria
        ep.goal_reached = goal_reached
        ep.success = goal_reached and not ep.collision
        ep.time_to_goal = ep.episode_length * 0.05  # dt = 0.05s
        
        self.episodes.append(ep)
        self.current_episode = None
    
    def compute_aggregate_metrics(self) -> AggregateMetrics:
        """Compute aggregate metrics over all episodes."""
        if len(self.episodes) == 0:
            return AggregateMetrics()
        
        agg = AggregateMetrics(num_episodes=len(self.episodes))
        
        # Success rates
        agg.success_rate = np.mean([ep.success for ep in self.episodes])
        agg.collision_rate = np.mean([ep.collision for ep in self.episodes])
        agg.goal_reached_rate = np.mean([ep.goal_reached for ep in self.episodes])
        
        # Safety
        total_miles = sum([ep.total_distance for ep in self.episodes]) / 1609.34  # Convert to miles
        if total_miles > 0:
            agg.collisions_per_1000_miles = (sum([ep.num_collisions for ep in self.episodes]) / total_miles) * 1000
        
        agg.near_misses_per_episode = np.mean([ep.num_near_misses for ep in self.episodes])
        agg.lane_invasion_rate = np.mean([ep.num_lane_invasions for ep in self.episodes])
        
        # Efficiency
        agg.average_speed = np.mean([ep.average_speed for ep in self.episodes])
        successful_episodes = [ep for ep in self.episodes if ep.goal_reached]
        if successful_episodes:
            agg.average_time_to_goal = np.mean([ep.time_to_goal for ep in successful_episodes])
        
        # Comfort
        agg.average_jerk = np.mean([ep.average_jerk for ep in self.episodes])
        agg.average_lateral_accel = np.mean([ep.average_lateral_acceleration for ep in self.episodes])
        
        # Comfort score (lower jerk and lateral accel = higher comfort)
        max_jerk = 10.0  # Normalization constant
        max_lat_accel = 4.0
        agg.comfort_score = 1.0 - (agg.average_jerk / max_jerk + agg.average_lateral_accel / max_lat_accel) / 2
        agg.comfort_score = max(0.0, min(1.0, agg.comfort_score))
        
        # Rule compliance
        agg.traffic_violations_per_episode = np.mean([
            ep.num_traffic_light_violations + ep.num_wrong_lane + ep.num_speeding
            for ep in self.episodes
        ])
        
        # Rewards
        agg.average_reward = np.mean([ep.total_reward for ep in self.episodes])
        agg.std_reward = np.std([ep.total_reward for ep in self.episodes])
        
        return agg
    
    def save_to_json(self, filepath: str):
        """Save metrics to JSON file."""
        data = {
            'episodes': [ep.__dict__ for ep in self.episodes],
            'aggregate': self.compute_aggregate_metrics().__dict__
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def print_summary(self):
        """Print summary of metrics."""
        agg = self.compute_aggregate_metrics()
        
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        print(f"\nNumber of Episodes: {agg.num_episodes}")
        print(f"\n--- Success Rates ---")
        print(f"Success Rate: {agg.success_rate:.2%}")
        print(f"Goal Reached Rate: {agg.goal_reached_rate:.2%}")
        print(f"Collision Rate: {agg.collision_rate:.2%}")
        
        print(f"\n--- Safety Metrics ---")
        print(f"Collisions per 1000 miles: {agg.collisions_per_1000_miles:.2f}")
        print(f"Near Misses per Episode: {agg.near_misses_per_episode:.2f}")
        print(f"Lane Invasions per Episode: {agg.lane_invasion_rate:.2f}")
        
        print(f"\n--- Efficiency Metrics ---")
        print(f"Average Speed: {agg.average_speed:.2f} m/s ({agg.average_speed * 2.237:.2f} mph)")
        print(f"Average Time to Goal: {agg.average_time_to_goal:.2f} seconds")
        
        print(f"\n--- Comfort Metrics ---")
        print(f"Average Jerk: {agg.average_jerk:.2f} m/s³")
        print(f"Average Lateral Acceleration: {agg.average_lateral_accel:.2f} m/s²")
        print(f"Comfort Score: {agg.comfort_score:.2%}")
        
        print(f"\n--- Rule Compliance ---")
        print(f"Traffic Violations per Episode: {agg.traffic_violations_per_episode:.2f}")
        
        print(f"\n--- Rewards ---")
        print(f"Average Reward: {agg.average_reward:.2f} ± {agg.std_reward:.2f}")
        print("="*60 + "\n")






