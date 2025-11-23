import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple
import numpy as np
from tqdm import tqdm

class ExpertDataset(Dataset):
    """
    Dataset of expert demonstrations for behavior cloning.
    """
    
    def __init__(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        transform=None
    ):
        """
        Args:
            states: [N, state_dim] expert states
            actions: [N, action_dim] expert actions
            transform: Optional data augmentation
        """
        self.states = torch.FloatTensor(states)
        self.actions = torch.FloatTensor(actions)
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.states)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        state = self.states[idx]
        action = self.actions[idx]
        
        if self.transform:
            state, action = self.transform(state, action)
        
        return state, action


class BehaviorCloningTrainer:
    """
    Trainer for behavior cloning to warm-start RL policy.
    """
    
    def __init__(
        self,
        policy: nn.Module,
        expert_dataset: ExpertDataset,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        device: str = 'cuda'
    ):
        """
        Args:
            policy: Policy network to train (Actor)
            expert_dataset: Dataset of expert demonstrations
            learning_rate: Learning rate
            batch_size: Batch size
            device: Device
        """
        self.policy = policy
        self.device = device
        
        # Data loader
        self.dataloader = DataLoader(
            expert_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        # Optimizer
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    
    def train(self, num_epochs: int = 50) -> Dict[str, float]:
        """
        Train policy using behavior cloning.
        
        Args:
            num_epochs: Number of training epochs
        
        Returns:
            Dictionary of training metrics
        """
        self.policy.train()
        
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            num_batches = 0
            
            for states, actions in tqdm(self.dataloader, desc=f'Epoch {epoch+1}/{num_epochs}'):
                states = states.to(self.device)
                actions = actions.to(self.device)
                
                # Forward pass
                predicted_actions, _ = self.policy(states, deterministic=True)
                
                # Compute loss (MSE between predicted and expert actions)
                loss = F.mse_loss(predicted_actions, actions)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                self.optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches
            print(f'Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}')
        
        return {'final_loss': avg_loss}
    
    @staticmethod
    def extract_expert_demonstrations(
        dataset,
        num_samples: int = 10000
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract expert demonstrations from dataset.
        
        Args:
            dataset: nuScenes or Waymo dataset
            num_samples: Number of samples to extract
        
        Returns:
            states: Expert states
            actions: Expert actions
        """
        states = []
        actions = []
        
        for i in range(min(num_samples, len(dataset))):
            sample = dataset[i]
            
            # Extract state (simplified - would use perception pipeline)
            state = np.concatenate([
                sample['velocity'].numpy(),
                sample['acceleration'].numpy()
            ])
            
            # Extract action from trajectory
            # Compute steering, throttle, brake from future trajectory
            future_traj = sample['future_trajectory'].numpy()
            
            # Simplified action extraction
            if len(future_traj) > 0:
                target_pos = future_traj[0]
                current_pos = np.zeros(3)  # Simplified
                
                # Compute steering (simplified)
                steering = np.clip(target_pos[0] - current_pos[0], -1, 1)
                
                # Compute throttle/brake from velocity change
                target_speed = np.linalg.norm(future_traj[1] - future_traj[0]) if len(future_traj) > 1 else 0
                current_speed = np.linalg.norm(sample['velocity'].numpy())
                
                if target_speed > current_speed:
                    throttle = min((target_speed - current_speed) / 10.0, 1.0)
                    brake = 0.0
                else:
                    throttle = 0.0
                    brake = min((current_speed - target_speed) / 10.0, 1.0)
                
                action = np.array([steering, throttle, brake])
                
                states.append(state)
                actions.append(action)
        
        return np.array(states), np.array(actions)






