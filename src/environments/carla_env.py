import numpy as np
import random
from typing import Dict, Tuple, Optional, Any
try:
    import carla
    CARLA_AVAILABLE = True
except ImportError:
    CARLA_AVAILABLE = False
    carla = None
    
    # Provide helpful installation message
    _CARLA_INSTALL_MSG = """
    ⚠️  CARLA Python API is not installed.
    
    To install CARLA:
    1. Download CARLA from: https://carla.org/
    2. Extract to a location (e.g., C:\\CARLA or /opt/carla-simulator)
    3. Install Python API:
       - Windows: Run scripts\\setup_carla.ps1
       - Linux/Mac: Run scripts/setup_carla.sh
       - Or manually: pip install <CARLA_PATH>/PythonAPI/carla/dist/carla-*.whl
    
    For testing without CARLA, the system will use MockCARLAEnvironment.
    """

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

from collections import deque
from .reward_calculator import AdaptiveRewardCalculator


class CARLAEnvironment:
    """
    Gym-like environment wrapper for CARLA simulator.
    """
    
    def __init__(
        self,
        host: str = 'localhost',
        port: int = 2000,
        map_name: str = 'Town01',
        render: bool = False,
        target_speed: float = 30.0,
        max_episode_steps: int = 1000
    ):
        """
        Args:
            host: CARLA server host
            port: CARLA server port
            map_name: Map to load
            render: Enable rendering
            target_speed: Target speed for rewards
            max_episode_steps: Maximum steps per episode
        """
        if not CARLA_AVAILABLE:
            raise ImportError("CARLA is not installed. Install with: pip install carla")
        
        self.host = host
        self.port = port
        self.map_name = map_name
        self.render_enabled = render
        self.target_speed = target_speed
        self.max_episode_steps = max_episode_steps
        
        # Connect to CARLA
        self.client = carla.Client(host, port)
        self.client.set_timeout(10.0)
        self.world = self.client.load_world(map_name)
        
        # Set synchronous mode
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05  # 20 Hz
        self.world.apply_settings(settings)
        
        # Get blueprint library
        self.blueprint_library = self.world.get_blueprint_library()
        
        # Initialize actor containers
        self.ego_vehicle = None
        self.camera_sensor = None
        self.lidar_sensor = None
        self.collision_sensor = None
        
        # Sensor data buffers
        self.camera_data = None
        self.lidar_data = None
        self.collision_detected = False
        
        # Reward calculator
        self.reward_calculator = AdaptiveRewardCalculator(
            target_speed=target_speed
        )
        
        # Episode tracking
        self.episode_step = 0
        self.previous_location = None
        self.previous_velocity = None
        self.waypoints = []
        self.current_waypoint_idx = 0
    
    def reset(self) -> Dict[str, np.ndarray]:
        """
        Reset environment for new episode.
        
        Returns:
            observation: Initial observation
        """
        # Cleanup previous episode
        self._cleanup()
        
        # Spawn ego vehicle
        self._spawn_ego_vehicle()
        
        # Attach sensors
        self._attach_sensors()
        
        # Spawn traffic
        self._spawn_traffic()
        
        # Generate waypoints for navigation
        self._generate_waypoints()
        
        # Reset tracking variables
        self.episode_step = 0
        self.collision_detected = False
        self.previous_location = self.ego_vehicle.get_location()
        self.previous_velocity = self.ego_vehicle.get_velocity()
        self.current_waypoint_idx = 0
        
        # Wait for sensor data
        for _ in range(5):
            self.world.tick()
        
        # Get initial observation
        observation = self._get_observation()
        
        return observation
    
    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        """
        Execute action in environment.
        
        Args:
            action: [steering, throttle, brake] in [-1, 1], [0, 1], [0, 1]
        
        Returns:
            observation: Next observation
            reward: Reward
            done: Episode termination flag
            info: Additional information
        """
        # Apply action
        self._apply_action(action)
        
        # Step simulation
        self.world.tick()
        self.episode_step += 1
        
        # Get observation and state
        observation = self._get_observation()
        state_info = self._get_state_info()
        
        # Compute reward
        reward = self.reward_calculator.compute_reward(
            state={},  # Previous state (simplified)
            action=action,
            next_state=state_info,
            info=state_info
        )
        
        # Check termination
        done = self._is_done(state_info)
        
        # Update tracking
        self.previous_location = self.ego_vehicle.get_location()
        self.previous_velocity = self.ego_vehicle.get_velocity()
        
        return observation, reward, done, state_info
    
    def _spawn_ego_vehicle(self):
        """Spawn ego vehicle at random spawn point."""
        vehicle_bp = self.blueprint_library.filter('vehicle.tesla.model3')[0]
        
        # Get random spawn point
        spawn_points = self.world.get_map().get_spawn_points()
        spawn_point = random.choice(spawn_points)
        
        # Spawn vehicle
        self.ego_vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
    
    def _attach_sensors(self):
        """Attach camera, LiDAR, and collision sensors."""
        # Camera
        camera_bp = self.blueprint_library.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', '800')
        camera_bp.set_attribute('image_size_y', '600')
        camera_bp.set_attribute('fov', '90')
        
        camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
        self.camera_sensor = self.world.spawn_actor(
            camera_bp,
            camera_transform,
            attach_to=self.ego_vehicle
        )
        self.camera_sensor.listen(self._process_camera)
        
        # LiDAR
        lidar_bp = self.blueprint_library.find('sensor.lidar.ray_cast')
        lidar_bp.set_attribute('channels', '64')
        lidar_bp.set_attribute('range', '50')
        lidar_bp.set_attribute('points_per_second', '100000')
        lidar_bp.set_attribute('rotation_frequency', '20')
        
        lidar_transform = carla.Transform(carla.Location(x=0.0, z=2.4))
        self.lidar_sensor = self.world.spawn_actor(
            lidar_bp,
            lidar_transform,
            attach_to=self.ego_vehicle
        )
        self.lidar_sensor.listen(self._process_lidar)
        
        # Collision sensor
        collision_bp = self.blueprint_library.find('sensor.other.collision')
        self.collision_sensor = self.world.spawn_actor(
            collision_bp,
            carla.Transform(),
            attach_to=self.ego_vehicle
        )
        self.collision_sensor.listen(self._process_collision)
    
    def _process_camera(self, image):
        """Process camera image."""
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        array = array[:, :, :3]  # Remove alpha channel
        self.camera_data = array
    
    def _process_lidar(self, lidar_measurement):
        """Process LiDAR point cloud."""
        data = np.frombuffer(lidar_measurement.raw_data, dtype=np.dtype('f4'))
        data = np.reshape(data, (int(data.shape[0] / 4), 4))
        self.lidar_data = data
    
    def _process_collision(self, event):
        """Process collision event."""
        self.collision_detected = True
    
    def _spawn_traffic(self, num_vehicles: int = 50):
        """Spawn traffic vehicles."""
        spawn_points = self.world.get_map().get_spawn_points()
        random.shuffle(spawn_points)
        
        for i in range(min(num_vehicles, len(spawn_points))):
            vehicle_bp = random.choice(self.blueprint_library.filter('vehicle.*'))
            
            try:
                vehicle = self.world.spawn_actor(vehicle_bp, spawn_points[i])
                vehicle.set_autopilot(True)
            except:
                pass
    
    def _generate_waypoints(self, num_waypoints: int = 20):
        """Generate navigation waypoints."""
        current_waypoint = self.world.get_map().get_waypoint(
            self.ego_vehicle.get_location()
        )
        
        self.waypoints = [current_waypoint]
        for _ in range(num_waypoints - 1):
            next_waypoints = current_waypoint.next(5.0)  # 5 meters ahead
            if next_waypoints:
                current_waypoint = random.choice(next_waypoints)
                self.waypoints.append(current_waypoint)
    
    def _apply_action(self, action: np.ndarray):
        """Apply control action to vehicle."""
        control = carla.VehicleControl()
        control.steer = float(np.clip(action[0], -1.0, 1.0))
        control.throttle = float(np.clip(action[1], 0.0, 1.0))
        control.brake = float(np.clip(action[2], 0.0, 1.0))
        
        self.ego_vehicle.apply_control(control)
    
    def _get_observation(self) -> Dict[str, np.ndarray]:
        """Get current observation."""
        # Get vehicle state
        velocity = self.ego_vehicle.get_velocity()
        acceleration = self.ego_vehicle.get_acceleration()
        
        return {
            'camera': self.camera_data.copy() if self.camera_data is not None else np.zeros((600, 800, 3), dtype=np.uint8),
            'lidar': self.lidar_data.copy() if self.lidar_data is not None else np.zeros((1000, 4), dtype=np.float32),
            'velocity': np.array([velocity.x, velocity.y, velocity.z], dtype=np.float32),
            'acceleration': np.array([acceleration.x, acceleration.y, acceleration.z], dtype=np.float32)
        }
    
    def _get_state_info(self) -> Dict[str, Any]:
        """Get detailed state information for reward computation."""
        velocity = self.ego_vehicle.get_velocity()
        speed = np.linalg.norm([velocity.x, velocity.y, velocity.z])
        
        location = self.ego_vehicle.get_location()
        
        # Compute distance to next waypoint
        if self.current_waypoint_idx < len(self.waypoints):
            next_waypoint = self.waypoints[self.current_waypoint_idx]
            distance_to_waypoint = location.distance(next_waypoint.transform.location)
            
            # Check if waypoint reached
            waypoint_reached = distance_to_waypoint < 2.0
            if waypoint_reached:
                self.current_waypoint_idx += 1
        else:
            waypoint_reached = False
            distance_to_waypoint = 0.0
        
        # Check if goal reached
        goal_reached = self.current_waypoint_idx >= len(self.waypoints)
        
        # Compute distance to goal reduction
        if self.previous_location:
            prev_dist = self.previous_location.distance(
                self.waypoints[-1].transform.location
            )
            curr_dist = location.distance(self.waypoints[-1].transform.location)
            distance_to_goal_reduction = prev_dist - curr_dist
        else:
            distance_to_goal_reduction = 0.0
        
        # Check for obstacles (simplified)
        min_obstacle_distance = float('inf')
        if self.lidar_data is not None:
            distances = np.linalg.norm(self.lidar_data[:, :3], axis=1)
            if len(distances) > 0:
                min_obstacle_distance = np.min(distances[distances > 0.5])  # Ignore very close points
        
        # Compute jerk (simplified)
        if self.previous_velocity:
            prev_accel = np.linalg.norm([
                self.previous_velocity.x,
                self.previous_velocity.y,
                self.previous_velocity.z
            ])
            curr_accel = speed
            jerk = abs(curr_accel - prev_accel) / 0.05  # dt = 0.05s
        else:
            jerk = 0.0
        
        return {
            'collision': self.collision_detected,
            'speed': speed,
            'min_obstacle_distance': min_obstacle_distance,
            'waypoint_reached': waypoint_reached,
            'goal_reached': goal_reached,
            'distance_to_goal_reduction': distance_to_goal_reduction,
            'jerk': jerk,
            'lateral_acceleration': 0.0,  # Simplified
            'lane_invasion': False,  # Simplified
            'off_road': False,  # Simplified
            'traffic_light_violation': False,  # Simplified
            'wrong_lane': False,  # Simplified
            'speed_limit': self.target_speed,
            'scenario': 'highway'  # Simplified
        }
    
    def _is_done(self, info: Dict[str, Any]) -> bool:
        """Check if episode should terminate."""
        # Collision
        if info['collision']:
            return True
        
        # Goal reached
        if info['goal_reached']:
            return True
        
        # Max steps
        if self.episode_step >= self.max_episode_steps:
            return True
        
        return False
    
    def _cleanup(self):
        """Cleanup actors from previous episode."""
        actors = [
            self.ego_vehicle,
            self.camera_sensor,
            self.lidar_sensor,
            self.collision_sensor
        ]
        
        for actor in actors:
            if actor is not None:
                actor.destroy()
        
        self.ego_vehicle = None
        self.camera_sensor = None
        self.lidar_sensor = None
        self.collision_sensor = None
    
    def close(self):
        """Close environment."""
        self._cleanup()
        
        # Restore async mode
        settings = self.world.get_settings()
        settings.synchronous_mode = False
        self.world.apply_settings(settings)



