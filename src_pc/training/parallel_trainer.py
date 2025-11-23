"""
Parallel SAC Trainer
Optimized for multi-environment parallel training with batch processing
"""
import torch
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from tqdm import tqdm
import sys
from pathlib import Path

# Add parent src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src_pc.environments.parallel_env import ParallelEnvironment
from src.models.sac_agent import SACAgent
from src.models.perception.fusion_module import PerceptionPipeline


class ParallelSACTrainer:
    """
    Parallel SAC trainer that uses vectorized environments for efficient
    experience collection and batch processing.
    """
    
    def __init__(
        self,
        env_fn,
        agent: SACAgent,
        perception: PerceptionPipeline,
        num_envs: int = 4,
        num_episodes: int = 1000,
        max_episode_steps: int = 200,
        batch_size: int = 256,
        update_frequency: int = 4,
        device: str = 'cuda',
        log_frequency: int = 10,
        save_frequency: int = 100,
        start_training_step: int = 1000  # Steps before starting training updates
    ):
        """
        Args:
            env_fn: Function that creates a single environment
            agent: SAC agent
            perception: Perception pipeline
            num_envs: Number of parallel environments
            num_episodes: Total number of episodes to train
            max_episode_steps: Maximum steps per episode
            batch_size: Batch size for agent updates
            update_frequency: Update agent every N steps
            device: Device to run on
            log_frequency: Log metrics every N episodes
            save_frequency: Save checkpoint every N episodes
        """
        self.agent = agent
        self.perception = perception.to(device)
        self.num_envs = num_envs
        self.num_episodes = num_episodes
        self.max_episode_steps = max_episode_steps
        self.batch_size = batch_size
        self.update_frequency = update_frequency
        self.device = device
        self.log_frequency = log_frequency
        self.save_frequency = save_frequency
        self.start_training_step = start_training_step
        
        # Create parallel environment
        self.parallel_env = ParallelEnvironment(env_fn, num_envs=num_envs)
        
        # Training statistics
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_successes = []
        self.total_steps = 0
        
        # Performance tracking
        self.perception_times = []
        self.env_step_times = []
    
    def _process_observations_batch(
        self,
        observations: List[Dict[str, np.ndarray]]
    ) -> torch.Tensor:
        """
        Process a batch of observations through perception pipeline.
        
        Args:
            observations: List of observation dictionaries
        
        Returns:
            states: [batch_size, state_dim] tensor
        """
        import time
        start_time = time.time()
        
        batch_size = len(observations)
        
        # Stack observations into batches
        cameras = torch.stack([
            torch.from_numpy(obs['camera']).float()
            for obs in observations
        ]).to(self.device)
        
        lidars = [torch.from_numpy(obs['lidar']).float() for obs in observations]
        # Pad lidars to same length (or use max length)
        max_lidar_len = max(lidar.shape[0] for lidar in lidars)
        lidars_padded = []
        for lidar in lidars:
            if lidar.shape[0] < max_lidar_len:
                padding = torch.zeros(max_lidar_len - lidar.shape[0], lidar.shape[1])
                lidar_padded = torch.cat([lidar, padding], dim=0)
            else:
                lidar_padded = lidar
            lidars_padded.append(lidar_padded)
        lidars = torch.stack(lidars_padded).to(self.device)
        
        velocities = torch.stack([
            torch.from_numpy(obs['velocity']).float()
            for obs in observations
        ]).to(self.device)
        
        accelerations = torch.stack([
            torch.from_numpy(obs['acceleration']).float()
            for obs in observations
        ]).to(self.device)
        
        # Process through perception pipeline
        obs_dict = {
            'camera': cameras,
            'lidar': lidars,
            'velocity': velocities,
            'acceleration': accelerations
        }
        
        with torch.no_grad():
            states = self.perception(obs_dict)
        
        self.perception_times.append(time.time() - start_time)
        return states.cpu().numpy()
    
    def train(self, output_dir: Optional[Path] = None):
        """
        Train agent using parallel environments.
        
        Args:
            output_dir: Directory to save checkpoints
        """
        print(f"🚀 Starting parallel training with {self.num_envs} environments")
        print(f"   Episodes: {self.num_episodes}, Max steps/episode: {self.max_episode_steps}")
        print(f"   Batch size: {self.batch_size}, Update frequency: {self.update_frequency}")
        print(f"   Exploration steps: {self.start_training_step} (random actions before training)")
        
        # Reset all environments
        observations = self.parallel_env.reset()
        
        # Process initial observations
        states = self._process_observations_batch(observations)
        
        # Episode tracking
        episode_count = 0
        episode_rewards = np.zeros(self.num_envs)
        episode_lengths = np.zeros(self.num_envs)
        episode_dones = np.zeros(self.num_envs, dtype=bool)
        
        # Training loop
        pbar = tqdm(total=self.num_episodes, desc="Training")
        
        while episode_count < self.num_episodes:
            # Select actions for all environments (batch)
            actions = []
            for i, state in enumerate(states):
                if len(self.agent.replay_buffer) < self.batch_size:
                    # Random exploration
                    action = np.random.uniform([-1, 0, 0], [1, 1, 1])
                else:
                    action = self.agent.select_action(state, deterministic=False)
                actions.append(action)
            
            actions = np.array(actions)
            
            # Step all environments in parallel
            next_observations, rewards, dones, infos = self.parallel_env.step(actions)
            
            # Process next observations (batch)
            next_states = self._process_observations_batch(next_observations)
            
            # Store transitions for all environments
            for i in range(self.num_envs):
                self.agent.store_transition(
                    states[i], actions[i], rewards[i], next_states[i], dones[i]
                )
                
                # Update episode statistics
                episode_rewards[i] += rewards[i]
                episode_lengths[i] += 1
                
                # Check if episode done
                if dones[i] or episode_lengths[i] >= self.max_episode_steps:
                    if not episode_dones[i]:
                        # Record completed episode
                        self.episode_rewards.append(float(episode_rewards[i]))
                        self.episode_lengths.append(int(episode_lengths[i]))
                        self.episode_successes.append(
                            1 if not infos[i].get('collision', False) and 
                               episode_lengths[i] >= self.max_episode_steps * 0.8 
                            else 0
                        )
                        episode_count += 1
                        episode_dones[i] = True
                        pbar.update(1)
                        
                        # Log if needed
                        if episode_count % self.log_frequency == 0:
                            recent_rewards = self.episode_rewards[-self.log_frequency:]
                            avg_reward = np.mean(recent_rewards)
                            print(f"\nEpisode {episode_count}: Avg reward={avg_reward:.2f}")
                    
                    # Reset episode tracking for this environment
                    episode_rewards[i] = 0.0
                    episode_lengths[i] = 0
                    episode_dones[i] = False
            
            # Update agent (batch training)
            # Only start training after collecting enough exploration data
            if (len(self.agent.replay_buffer) >= self.batch_size and 
                self.total_steps >= self.start_training_step):
                if self.total_steps % self.update_frequency == 0:
                    self.agent.update(batch_size=self.batch_size)
            
            # Update states
            states = next_states
            observations = next_observations
            self.total_steps += self.num_envs
            
            # Save checkpoint
            if episode_count > 0 and episode_count % self.save_frequency == 0 and output_dir:
                self._save_checkpoint(episode_count, output_dir)
        
        pbar.close()
        self.parallel_env.close()
        
        # Print final statistics
        print("\n" + "="*80)
        print("Training Complete!")
        print("="*80)
        print(f"Total episodes: {len(self.episode_rewards)}")
        print(f"Average reward: {np.mean(self.episode_rewards):.2f} ± {np.std(self.episode_rewards):.2f}")
        print(f"Success rate: {np.mean(self.episode_successes)*100:.1f}%")
        print(f"Average episode length: {np.mean(self.episode_lengths):.1f}")
        
        # Performance stats
        if self.perception_times:
            print(f"\nPerformance:")
            print(f"  Avg perception time: {np.mean(self.perception_times)*1000:.2f}ms")
        env_stats = self.parallel_env.get_performance_stats()
        if env_stats:
            print(f"  Avg env step time: {env_stats.get('avg_step_time', 0)*1000:.2f}ms")
    
    def _save_checkpoint(self, episode: int, output_dir: Path):
        """Save training checkpoint."""
        checkpoint_path = output_dir / f'checkpoint_ep{episode}.pt'
        torch.save({
            'episode': episode,
            'agent_state_dict': self.agent.get_state_dict(),
            'perception_state_dict': self.perception.state_dict(),
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
        }, checkpoint_path)
        print(f"💾 Checkpoint saved: {checkpoint_path}")

