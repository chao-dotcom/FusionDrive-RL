import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import List, Dict
import cv2
from pathlib import Path

class VisualizationTools:
    """
    Tools for visualizing agent behavior and metrics.
    """
    
    def __init__(self, save_dir: str = 'visualizations'):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        sns.set_style('whitegrid')
        plt.rcParams['figure.figsize'] = (12, 8)
    
    def plot_training_curves(
        self,
        rewards: List[float],
        success_rates: List[float],
        losses: Dict[str, List[float]],
        save_name: str = 'training_curves.png'
    ):
        """Plot training curves."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Rewards
        axes[0, 0].plot(rewards, alpha=0.3, label='Episode Reward')
        # Smooth with moving average
        window = 100
        if len(rewards) >= window:
            smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
            axes[0, 0].plot(range(window-1, len(rewards)), smoothed, label='Smoothed', linewidth=2)
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Success rates
        axes[0, 1].plot(success_rates, linewidth=2)
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Success Rate')
        axes[0, 1].set_title('Rolling Success Rate (100 episodes)')
        axes[0, 1].grid(True)
        
        # Actor loss
        if 'actor_loss' in losses:
            axes[1, 0].plot(losses['actor_loss'], alpha=0.7)
            axes[1, 0].set_xlabel('Update Step')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].set_title('Actor Loss')
            axes[1, 0].grid(True)
        
        # Critic loss
        if 'critic_loss' in losses:
            axes[1, 1].plot(losses['critic_loss'], alpha=0.7)
            axes[1, 1].set_xlabel('Update Step')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].set_title('Critic Loss')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300)
        plt.close()
    
    def plot_evaluation_metrics(
        self,
        metrics_tracker,
        save_name: str = 'evaluation_metrics.png'
    ):
        """Plot evaluation metrics."""
        from .metrics import MetricsTracker
        
        if not isinstance(metrics_tracker, MetricsTracker):
            return
        
        episodes = metrics_tracker.episodes
        if len(episodes) == 0:
            return
        
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        
        # Success over time
        successes = [ep.success for ep in episodes]
        axes[0, 0].plot(successes, 'o-', alpha=0.5)
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Success')
        axes[0, 0].set_title('Success per Episode')
        axes[0, 0].grid(True)
        
        # Reward distribution
        rewards = [ep.total_reward for ep in episodes]
        axes[0, 1].hist(rewards, bins=30, alpha=0.7)
        axes[0, 1].set_xlabel('Total Reward')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Reward Distribution')
        axes[0, 1].axvline(np.mean(rewards), color='r', linestyle='--', label='Mean')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Safety metrics
        near_misses = [ep.num_near_misses for ep in episodes]
        axes[1, 0].bar(range(len(near_misses)), near_misses, alpha=0.7)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_title('Near Misses per Episode')
        axes[1, 0].grid(True)
        
        # Speed over episodes
        speeds = [ep.average_speed for ep in episodes]
        axes[1, 1].plot(speeds, 'o-', alpha=0.5)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Speed (m/s)')
        axes[1, 1].set_title('Average Speed per Episode')
        axes[1, 1].grid(True)
        
        # Comfort metrics
        jerks = [ep.average_jerk for ep in episodes]
        axes[2, 0].plot(jerks, 'o-', alpha=0.5)
        axes[2, 0].set_xlabel('Episode')
        axes[2, 0].set_ylabel('Jerk (m/s³)')
        axes[2, 0].set_title('Average Jerk per Episode')
        axes[2, 0].grid(True)
        
        # Rule violations
        violations = [
            ep.num_traffic_light_violations + ep.num_wrong_lane + ep.num_speeding
            for ep in episodes
        ]
        axes[2, 1].bar(range(len(violations)), violations, alpha=0.7, color='orange')
        axes[2, 1].set_xlabel('Episode')
        axes[2, 1].set_ylabel('Count')
        axes[2, 1].set_title('Traffic Violations per Episode')
        axes[2, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300)
        plt.close()
    
    def plot_reward_components(
        self,
        episodes: List,
        save_name: str = 'reward_components.png'
    ):
        """Plot breakdown of reward components."""
        safety_rewards = [ep.safety_reward for ep in episodes]
        efficiency_rewards = [ep.efficiency_reward for ep in episodes]
        comfort_rewards = [ep.comfort_reward for ep in episodes]
        progress_rewards = [ep.progress_reward for ep in episodes]
        rules_rewards = [ep.rules_reward for ep in episodes]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(episodes))
        width = 0.15
        
        ax.bar(x - 2*width, safety_rewards, width, label='Safety', alpha=0.8)
        ax.bar(x - width, efficiency_rewards, width, label='Efficiency', alpha=0.8)
        ax.bar(x, comfort_rewards, width, label='Comfort', alpha=0.8)
        ax.bar(x + width, progress_rewards, width, label='Progress', alpha=0.8)
        ax.bar(x + 2*width, rules_rewards, width, label='Rules', alpha=0.8)
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title('Reward Components Breakdown')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300)
        plt.close()
    
    def create_video_overlay(
        self,
        frame: np.ndarray,
        state_info: Dict,
        action: np.ndarray,
        reward_breakdown: Dict,
        predictions: Dict = None
    ) -> np.ndarray:
        """
        Create video frame with overlays.
        
        Args:
            frame: RGB image [H, W, 3]
            state_info: State information
            action: Current action [steering, throttle, brake]
            reward_breakdown: Reward components
            predictions: Optional predictions (trajectories, detections)
        
        Returns:
            Annotated frame
        """
        overlay = frame.copy()
        h, w = overlay.shape[:2]
        
        # Draw text overlay
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        y_offset = 30
        
        # Speed
        speed = state_info.get('speed', 0.0)
        cv2.putText(overlay, f"Speed: {speed:.1f} m/s ({speed*2.237:.1f} mph)", 
                   (10, y_offset), font, font_scale, (255, 255, 255), thickness)
        y_offset += 30
        
        # Action
        cv2.putText(overlay, f"Steering: {action[0]:.2f}", 
                   (10, y_offset), font, font_scale, (255, 255, 0), thickness)
        y_offset += 25
        cv2.putText(overlay, f"Throttle: {action[1]:.2f}", 
                   (10, y_offset), font, font_scale, (0, 255, 0), thickness)
        y_offset += 25
        cv2.putText(overlay, f"Brake: {action[2]:.2f}", 
                   (10, y_offset), font, font_scale, (0, 0, 255), thickness)
        y_offset += 30
        
        # Reward
        total_reward = reward_breakdown.get('total', 0.0)
        reward_color = (0, 255, 0) if total_reward > 0 else (0, 0, 255)
        cv2.putText(overlay, f"Reward: {total_reward:.2f}", 
                   (10, y_offset), font, font_scale, reward_color, thickness)
        
        # Draw bounding boxes if predictions available
        if predictions and 'detections' in predictions:
            for det in predictions['detections']:
                bbox = det['bbox']  # [x1, y1, x2, y2]
                label = det['label']
                confidence = det['confidence']
                
                cv2.rectangle(overlay, 
                            (int(bbox[0]), int(bbox[1])), 
                            (int(bbox[2]), int(bbox[3])),
                            (0, 255, 0), 2)
                
                cv2.putText(overlay, f"{label}: {confidence:.2f}",
                           (int(bbox[0]), int(bbox[1])-10),
                           font, 0.5, (0, 255, 0), 1)
        
        return overlay






