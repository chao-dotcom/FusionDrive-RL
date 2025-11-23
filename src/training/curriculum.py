import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
from enum import Enum

class DifficultyLevel(Enum):
    """Difficulty levels for curriculum learning."""
    EASY = 0
    MEDIUM = 1
    HARD = 2
    EXPERT = 3

@dataclass
class ScenarioConfig:
    """Configuration for a training scenario."""
    name: str
    difficulty: DifficultyLevel
    map_name: str
    traffic_density: float  # 0 to 1
    weather_severity: float  # 0 to 1 (0 = clear, 1 = heavy rain/fog)
    num_pedestrians: int
    speed_limit: float
    scenario_types: List[str]  # e.g., ['highway', 'urban', 'intersection']
    success_threshold: float  # Success rate to advance to next level

class CurriculumManager:
    """
    Manages curriculum learning progression.
    Automatically advances difficulty based on agent performance.
    """
    
    def __init__(
        self,
        scenarios: List[ScenarioConfig] = None,
        window_size: int = 100,  # Rolling window for success rate
        advancement_threshold: float = 0.8
    ):
        """
        Args:
            scenarios: List of scenario configurations
            window_size: Window size for computing success rate
            advancement_threshold: Success rate threshold to advance
        """
        self.scenarios = scenarios if scenarios else self._create_default_curriculum()
        self.window_size = window_size
        self.advancement_threshold = advancement_threshold
        
        # Current curriculum state
        self.current_scenario_idx = 0
        self.episode_results = []  # Recent episode results (success/failure)
        self.episode_count = 0
    
    def _create_default_curriculum(self) -> List[ScenarioConfig]:
        """Create default curriculum with progressive difficulty."""
        return [
            # Level 1: Easy - Simple highway
            ScenarioConfig(
                name='highway_easy',
                difficulty=DifficultyLevel.EASY,
                map_name='Town04',  # Highway map in CARLA
                traffic_density=0.1,
                weather_severity=0.0,
                num_pedestrians=0,
                speed_limit=30.0,
                scenario_types=['highway'],
                success_threshold=0.8
            ),
            
            # Level 2: Medium - Highway with moderate traffic
            ScenarioConfig(
                name='highway_medium',
                difficulty=DifficultyLevel.MEDIUM,
                map_name='Town04',
                traffic_density=0.3,
                weather_severity=0.2,
                num_pedestrians=0,
                speed_limit=30.0,
                scenario_types=['highway', 'lane_change'],
                success_threshold=0.75
            ),
            
            # Level 3: Medium - Urban driving
            ScenarioConfig(
                name='urban_medium',
                difficulty=DifficultyLevel.MEDIUM,
                map_name='Town01',
                traffic_density=0.3,
                weather_severity=0.1,
                num_pedestrians=10,
                speed_limit=20.0,
                scenario_types=['urban', 'intersection'],
                success_threshold=0.7
            ),
            
            # Level 4: Hard - Dense traffic
            ScenarioConfig(
                name='highway_hard',
                difficulty=DifficultyLevel.HARD,
                map_name='Town04',
                traffic_density=0.6,
                weather_severity=0.4,
                num_pedestrians=0,
                speed_limit=30.0,
                scenario_types=['highway', 'lane_change', 'merging'],
                success_threshold=0.7
            ),
            
            # Level 5: Hard - Complex urban
            ScenarioConfig(
                name='urban_hard',
                difficulty=DifficultyLevel.HARD,
                map_name='Town03',
                traffic_density=0.5,
                weather_severity=0.3,
                num_pedestrians=20,
                speed_limit=20.0,
                scenario_types=['urban', 'intersection', 'pedestrian_crossing'],
                success_threshold=0.65
            ),
            
            # Level 6: Expert - All scenarios
            ScenarioConfig(
                name='mixed_expert',
                difficulty=DifficultyLevel.EXPERT,
                map_name='Town05',
                traffic_density=0.7,
                weather_severity=0.5,
                num_pedestrians=30,
                speed_limit=25.0,
                scenario_types=['highway', 'urban', 'intersection', 'roundabout'],
                success_threshold=0.6
            )
        ]
    
    def get_current_scenario(self) -> ScenarioConfig:
        """Get current scenario configuration."""
        return self.scenarios[self.current_scenario_idx]
    
    def record_episode_result(self, success: bool, episode_reward: float) -> bool:
        """
        Record episode result and check if should advance to next scenario.
        
        Args:
            success: Whether episode was successful
            episode_reward: Episode reward
        
        Returns:
            advanced: Whether curriculum advanced to next level
        """
        self.episode_results.append(success)
        self.episode_count += 1
        
        # Keep only recent results
        if len(self.episode_results) > self.window_size:
            self.episode_results.pop(0)
        
        # Check if should advance
        if len(self.episode_results) >= self.window_size:
            success_rate = np.mean(self.episode_results)
            
            current_scenario = self.get_current_scenario()
            if success_rate >= current_scenario.success_threshold:
                # Advance to next scenario
                if self.current_scenario_idx < len(self.scenarios) - 1:
                    self.current_scenario_idx += 1
                    self.episode_results = []  # Reset for new scenario
                    
                    print(f'\n🎉 Curriculum Advanced!')
                    print(f'Success Rate: {success_rate:.2%}')
                    print(f'New Scenario: {self.get_current_scenario().name}')
                    print(f'Difficulty: {self.get_current_scenario().difficulty.name}\n')
                    
                    return True
        
        return False
    
    def get_progress_stats(self) -> Dict:
        """Get curriculum progress statistics."""
        current_scenario = self.get_current_scenario()
        
        if len(self.episode_results) > 0:
            recent_success_rate = np.mean(self.episode_results[-self.window_size:])
        else:
            recent_success_rate = 0.0
        
        return {
            'current_scenario': current_scenario.name,
            'scenario_index': self.current_scenario_idx,
            'total_scenarios': len(self.scenarios),
            'difficulty': current_scenario.difficulty.name,
            'recent_success_rate': recent_success_rate,
            'episodes_in_scenario': len(self.episode_results),
            'progress_percentage': (self.current_scenario_idx / len(self.scenarios)) * 100
        }
    
    def should_use_scenario(self, scenario_type: str) -> bool:
        """Check if scenario type is included in current curriculum level."""
        current_scenario = self.get_current_scenario()
        return scenario_type in current_scenario.scenario_types






