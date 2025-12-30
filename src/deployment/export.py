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
        
        # Auto-detect and create projection layer if needed
        self.projection = None
        try:
            # Get actor's expected input dimension
            actor_input_dim = None
            if hasattr(actor, 'trunk') and len(actor.trunk) > 0:
                if isinstance(actor.trunk[0], nn.Linear):
                    actor_input_dim = actor.trunk[0].in_features
            
            # Get perception's output dimension
            perception_output_dim = None
            if hasattr(perception, 'state_dim'):
                perception_output_dim = perception.state_dim
            elif hasattr(perception, 'fusion'):
                if hasattr(perception.fusion, 'output_dim'):
                    perception_output_dim = perception.fusion.output_dim
                elif isinstance(perception.fusion, nn.Sequential):
                    # For LightweightPerception-style sequential fusion
                    for layer in reversed(perception.fusion):
                        if isinstance(layer, nn.Linear):
                            perception_output_dim = layer.out_features
                            break
            
            # Create projection if dimensions mismatch
            if actor_input_dim and perception_output_dim and actor_input_dim != perception_output_dim:
                self.projection = nn.Linear(perception_output_dim, actor_input_dim)
                print(f"Created projection layer: {perception_output_dim} -> {actor_input_dim}")
        except Exception as e:
            print(f"Warning: Could not auto-detect dimensions for projection: {e}")
            self.projection = None
    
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
        # Try to avoid Python datatypes (dicts) inside the traced/ONNX graph by
        # invoking submodules directly when available. This improves export
        # compatibility for tracing/ONNX since some Python control flow and
        # data-structures are not representable in exported graphs.
        try:
            # Encode camera and lidar separately when perception exposes encoders
            if hasattr(self.perception, 'camera_encoder') and hasattr(self.perception, 'lidar_encoder'):
                cam_feat = self.perception.camera_encoder(camera)
                lidar_feat = self.perception.lidar_encoder(lidar)

                # Build vehicle state: [velocity(3), acceleration(3), speed(1), accel_mag(1)]
                speed = torch.norm(velocity, dim=-1, keepdim=True)
                accel_mag = torch.norm(acceleration, dim=-1, keepdim=True)
                vehicle_state = torch.cat([velocity, acceleration, speed, accel_mag], dim=-1)

                # Some fusion modules accept a dict; others accept tensors.
                # Prefer tensor-only interfaces. If the fusion module is an
                # nn.Sequential or callable expecting a tensor, call it with
                # concatenated features. Otherwise fall back to dict-based API.
                if hasattr(self.perception, 'fusion'):
                    fusion = self.perception.fusion
                    # Sanity checks to ensure features are tensors before fusion
                    if not torch.is_tensor(cam_feat):
                        raise RuntimeError(f"cam_feat is not a Tensor: {type(cam_feat)}")
                    if not torch.is_tensor(lidar_feat):
                        raise RuntimeError(f"lidar_feat is not a Tensor: {type(lidar_feat)}")
                    if not torch.is_tensor(vehicle_state):
                        raise RuntimeError(f"vehicle_state is not a Tensor: {type(vehicle_state)}")
                    # If lidar encoder returned per-point features [B, N, C], pool to [B, C]
                    if lidar_feat.dim() > 2:
                        lidar_feat = lidar_feat.mean(dim=1)
                    if hasattr(fusion, 'forward_tensors'):
                        state = fusion.forward_tensors(cam_feat, lidar_feat, vehicle_state)
                    else:
                        # Try calling fusion with a concatenated tensor
                        try:
                            fused_input = torch.cat([cam_feat, lidar_feat, vehicle_state], dim=1)
                            state = fusion(fused_input)
                        except Exception:
                            # Fall back to dict-based call if fusion callable expects dict
                            state = fusion({
                                'camera_features': cam_feat,
                                'lidar_features': lidar_feat,
                                'vehicle_state': vehicle_state
                            })
                else:
                    # Fall back to calling perception forward with a dict
                    state = self.perception({
                        'camera': camera,
                        'lidar': lidar,
                        'velocity': velocity,
                        'acceleration': acceleration
                    })
            else:
                # Fallback: perception may accept a single dict input
                state = self.perception({
                    'camera': camera,
                    'lidar': lidar,
                    'velocity': velocity,
                    'acceleration': acceleration
                })

            # Apply projection if needed
            if self.projection is not None:
                state = self.projection(state)
            
            # Policy (deterministic)
            action, _ = self.actor(state, deterministic=True)
            return action

        except Exception as e:
            # Provide diagnostic message; re-raise so export fails loudly when
            # the graph cannot be traced/exported.
            print(f"DeploymentWrapper.forward fallback error: {e}")
            raise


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
        # Use moderate-sized example inputs to reduce memory footprint during
        # export/verification. Large point clouds (e.g. 32768) may OOM.
        # Note: LightweightPerception is designed for 128x128 images
        example_camera = torch.randn(1, 3, 128, 128)
        example_lidar = torch.randn(1, 1024, 4)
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
        example_camera = torch.randn(1, 3, 128, 128)
        example_lidar = torch.randn(1, 1024, 4)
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






