import torch
import torch.nn as nn
from pathlib import Path
from typing import Tuple

class DeploymentWrapper(nn.Module):
    """
    Wrapper for deployment that combines perception and policy.
    """
    
    def __init__(
        self,
        perception: nn.Module,
        actor: nn.Module
    ):
        """
        Args:
            perception: Perception pipeline
            actor: Actor network
        """
        super().__init__()
        
        self.perception = perception
        self.actor = actor
    
    def forward(
        self,
        camera: torch.Tensor,
        lidar: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass for inference.
        
        Args:
            camera: [1, 3, H, W] camera image
            lidar: [1, N, 4] point cloud
            velocity: [1, 3] velocity vector
            acceleration: [1, 3] acceleration vector
        
        Returns:
            action: [1, 3] action [steering, throttle, brake]
        """
        # Perception
        observations = {
            'camera': camera,
            'lidar': lidar,
            'velocity': velocity,
            'acceleration': acceleration
        }
        state = self.perception(observations)
        
        # Policy (deterministic)
        action, _ = self.actor(state, deterministic=True)
        
        return action


class ModelExporter:
    """
    Export models for deployment.
    """
    
    def __init__(self):
        pass
    
    def export_to_torchscript(
        self,
        perception: nn.Module,
        actor: nn.Module,
        save_path: str,
        optimize: bool = True
    ):
        """
        Export model to TorchScript.
        
        Args:
            perception: Perception pipeline
            actor: Actor network
            save_path: Path to save TorchScript model
            optimize: Whether to optimize for inference
        """
        # Create deployment wrapper
        wrapper = DeploymentWrapper(perception, actor)
        wrapper.eval()
        
        # Example inputs
        example_camera = torch.randn(1, 3, 600, 800)
        example_lidar = torch.randn(1, 32768, 4)
        example_velocity = torch.randn(1, 3)
        example_acceleration = torch.randn(1, 3)
        
        # Trace model
        with torch.no_grad():
            traced_model = torch.jit.trace(
                wrapper,
                (example_camera, example_lidar, example_velocity, example_acceleration)
            )
        
        # Optimize if requested
        if optimize:
            traced_model = torch.jit.optimize_for_inference(traced_model)
        
        # Save
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        traced_model.save(save_path)
        
        print(f"Model exported to {save_path}")
        
        # Verify
        self._verify_export(traced_model, example_camera, example_lidar, 
                          example_velocity, example_acceleration)
    
    def _verify_export(
        self,
        model: torch.jit.ScriptModule,
        camera: torch.Tensor,
        lidar: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor
    ):
        """Verify exported model."""
        with torch.no_grad():
            output = model(camera, lidar, velocity, acceleration)
        
        assert output.shape == (1, 3), f"Expected shape (1, 3), got {output.shape}"
        assert torch.all(torch.abs(output) <= 1.0), "Actions should be in [-1, 1]"
        
        print("Export verification passed!")
    
    def export_to_onnx(
        self,
        perception: nn.Module,
        actor: nn.Module,
        save_path: str
    ):
        """
        Export model to ONNX format.
        
        Args:
            perception: Perception pipeline
            actor: Actor network
            save_path: Path to save ONNX model
        """
        wrapper = DeploymentWrapper(perception, actor)
        wrapper.eval()
        
        # Example inputs
        example_camera = torch.randn(1, 3, 600, 800)
        example_lidar = torch.randn(1, 32768, 4)
        example_velocity = torch.randn(1, 3)
        example_acceleration = torch.randn(1, 3)
        
        # Export
        torch.onnx.export(
            wrapper,
            (example_camera, example_lidar, example_velocity, example_acceleration),
            save_path,
            input_names=['camera', 'lidar', 'velocity', 'acceleration'],
            output_names=['action'],
            dynamic_axes={
                'camera': {0: 'batch_size'},
                'lidar': {0: 'batch_size'},
                'velocity': {0: 'batch_size'},
                'acceleration': {0: 'batch_size'},
                'action': {0: 'batch_size'}
            },
            opset_version=11
        )
        
        print(f"Model exported to ONNX: {save_path}")






