import torch
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm
from typing import Dict
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None

from ..models.sac_agent import SACAgent
from ..models.perception.fusion_module import PerceptionPipeline
from ..environments.carla_env import CARLAEnvironment, CARLA_AVAILABLE
from ..environments.mock_env import MockCARLAEnvironment
from ..data.sensor_fusion import SensorFusionPreprocessor


class SACTrainer:
    """
    Trainer for SAC agent in CARLA environment.
    """
    
    def __init__(
        self,
        env: CARLAEnvironment,
        agent: SACAgent,
        perception: PerceptionPipeline,
        preprocessor: SensorFusionPreprocessor,
        num_episodes: int = 1000,
        batch_size: int = 256,
        start_training_step: int = 1000,
        update_frequency: int = 1,
        eval_frequency: int = 10,
        save_frequency: int = 50,
        checkpoint_dir: str = 'checkpoints',
        use_wandb: bool = True
    ):
        """
        Args:
            env: CARLA environment
            agent: SAC agent
            perception: Perception pipeline
            preprocessor: Sensor data preprocessor
            num_episodes: Number of training episodes
            batch_size: Batch size for updates
            start_training_step: Step to start training
            update_frequency: Update frequency (steps)
            eval_frequency: Evaluation frequency (episodes)
            save_frequency: Save frequency (episodes)
            checkpoint_dir: Directory for checkpoints
            use_wandb: Use Weights & Biases for logging
        """
        self.env = env
        self.agent = agent
        self.perception = perception
        self.preprocessor = preprocessor
        
        self.num_episodes = num_episodes
        self.batch_size = batch_size
        self.start_training_step = start_training_step
        self.update_frequency = update_frequency
        self.eval_frequency = eval_frequency
        self.save_frequency = save_frequency
        
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(project='autonomous-driving-rl', name='sac-training')
        
        self.total_steps = 0
        self.episode_rewards = []
    
    def train(self):
        """Main training loop."""
        for episode in tqdm(range(self.num_episodes), desc='Training'):
            episode_reward, episode_steps = self._run_episode(training=True)
            
            self.episode_rewards.append(episode_reward)
            
            # Log metrics
            metrics = {
                'episode': episode,
                'episode_reward': episode_reward,
                'episode_steps': episode_steps,
                'total_steps': self.total_steps,
                'avg_reward_100': np.mean(self.episode_rewards[-100:]) if len(self.episode_rewards) >= 100 else np.mean(self.episode_rewards)
            }
            
            if self.use_wandb:
                wandb.log(metrics)
            
            print(f"Episode {episode}: Reward = {episode_reward:.2f}, Steps = {episode_steps}")
            
            # Evaluation
            if episode % self.eval_frequency == 0 and episode > 0:
                self._evaluate()
            
            # Save checkpoint
            if episode % self.save_frequency == 0 and episode > 0:
                self._save_checkpoint(episode)
    
    def _run_episode(self, training: bool = True) -> tuple:
        """Run one episode."""
        observation = self.env.reset()
        episode_reward = 0.0
        episode_steps = 0
        done = False
        
        while not done:
            # Process observation to get state
            state = self._process_observation(observation)
            
            # Select action
            if training and self.total_steps < self.start_training_step:
                # Random exploration
                action = np.random.uniform([-1, 0, 0], [1, 1, 1])
            else:
                # Use policy
                action = self.agent.select_action(state, deterministic=not training)
            
            # Step environment
            next_observation, reward, done, info = self.env.step(action)
            
            # Process next observation
            next_state = self._process_observation(next_observation)
            
            # Store transition
            if training:
                self.agent.store_transition(state, action, reward, next_state, done)
            
            # Update agent
            if training and self.total_steps >= self.start_training_step:
                if self.total_steps % self.update_frequency == 0:
                    update_metrics = self.agent.update(self.batch_size)
                    
                    if self.use_wandb and update_metrics:
                        wandb.log({f'train/{k}': v for k, v in update_metrics.items()})
            
            # Update tracking
            observation = next_observation
            episode_reward += reward
            episode_steps += 1
            self.total_steps += 1
        
        return episode_reward, episode_steps
    
    def _process_observation(self, observation: Dict[str, np.ndarray]) -> np.ndarray:
        """Process raw observation to state vector."""
        # Convert to torch tensors
        obs_torch = {
            'camera': torch.from_numpy(observation['camera']).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
            'lidar': torch.from_numpy(observation['lidar']).unsqueeze(0).float(),
            'velocity': torch.from_numpy(observation['velocity']).unsqueeze(0).float(),
            'acceleration': torch.from_numpy(observation['acceleration']).unsqueeze(0).float()
        }
        
        # Move to device
        obs_torch = {k: v.to(self.agent.device) for k, v in obs_torch.items()}
        
        # Process with perception pipeline
        with torch.no_grad():
            state = self.perception(obs_torch)
        
        return state.cpu().numpy()[0]
    
    def _evaluate(self, num_eval_episodes: int = 5):
        """Evaluate agent."""
        eval_rewards = []
        
        for _ in range(num_eval_episodes):
            episode_reward, _ = self._run_episode(training=False)
            eval_rewards.append(episode_reward)
        
        mean_reward = np.mean(eval_rewards)
        std_reward = np.std(eval_rewards)
        
        print(f"Evaluation: Mean Reward = {mean_reward:.2f} +/- {std_reward:.2f}")
        
        if self.use_wandb:
            wandb.log({
                'eval/mean_reward': mean_reward,
                'eval/std_reward': std_reward
            })
    
    def _save_checkpoint(self, episode: int):
        """Save checkpoint."""
        checkpoint_path = self.checkpoint_dir / f'checkpoint_{episode}.pt'
        
        self.agent.save(str(checkpoint_path))
        torch.save(self.perception.state_dict(), str(self.checkpoint_dir / f'perception_{episode}.pt'))
        
        print(f"Saved checkpoint to {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    args = parser.parse_args()
    
    # Create environment
    env = CARLAEnvironment(
        host='localhost',
        port=2000,
        map_name='Town01'
    )
    
    # Create perception pipeline
    perception = PerceptionPipeline(
        camera_feature_dim=256,
        lidar_feature_dim=256,
        state_dim=512
    ).to(args.device)
    
    # Create agent
    agent = SACAgent(
        state_dim=512,
        action_dim=3,
        device=args.device
    )
    
    # Create preprocessor
    preprocessor = SensorFusionPreprocessor()
    
    # Create trainer
    trainer = SACTrainer(
        env=env,
        agent=agent,
        perception=perception,
        preprocessor=preprocessor,
        num_episodes=args.episodes,
        batch_size=args.batch_size,
        checkpoint_dir=args.checkpoint_dir
    )
    
    # Train
    trainer.train()
    
    # Cleanup
    env.close()


if __name__ == '__main__':
    main()



