import numpy as np
from typing import List, Tuple, Dict, Any
from multiprocessing import Process, Pipe
import cloudpickle

def worker(remote, parent_remote, env_fn_wrapper):
    """Worker process for running environment."""
    parent_remote.close()
    env = env_fn_wrapper.x()
    
    while True:
        try:
            cmd, data = remote.recv()
            
            if cmd == 'step':
                observation, reward, done, info = env.step(data)
                if done:
                    observation = env.reset()
                remote.send((observation, reward, done, info))
            
            elif cmd == 'reset':
                observation = env.reset()
                remote.send(observation)
            
            elif cmd == 'close':
                remote.close()
                break
            
            elif cmd == 'get_spaces':
                remote.send((env.observation_space, env.action_space))
            
            else:
                raise NotImplementedError
        
        except EOFError:
            break

class CloudpickleWrapper:
    """Wrapper to pickle environment functions."""
    def __init__(self, x):
        self.x = x
    
    def __getstate__(self):
        return cloudpickle.dumps(self.x)
    
    def __setstate__(self, ob):
        self.x = cloudpickle.loads(ob)

class VectorizedEnvironment:
    """
    Vectorized environment for parallel training.
    Runs multiple CARLA instances in parallel.
    """
    
    def __init__(self, env_fns: List[callable]):
        """
        Args:
            env_fns: List of functions that create environments
        """
        self.waiting = False
        self.closed = False
        self.n_envs = len(env_fns)
        
        # Create pipes for communication
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(self.n_envs)])
        
        # Start worker processes
        self.processes = []
        for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns):
            args = (work_remote, remote, CloudpickleWrapper(env_fn))
            process = Process(target=worker, args=args, daemon=True)
            process.start()
            self.processes.append(process)
            work_remote.close()
    
    def step_async(self, actions: np.ndarray):
        """Send actions to all environments."""
        for remote, action in zip(self.remotes, actions):
            remote.send(('step', action))
        self.waiting = True
    
    def step_wait(self) -> Tuple[List, np.ndarray, np.ndarray, List]:
        """Wait for all environments to finish stepping."""
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        
        observations, rewards, dones, infos = zip(*results)
        return list(observations), np.array(rewards), np.array(dones), list(infos)
    
    def step(self, actions: np.ndarray) -> Tuple[List, np.ndarray, np.ndarray, List]:
        """Step all environments."""
        self.step_async(actions)
        return self.step_wait()
    
    def reset(self) -> List:
        """Reset all environments."""
        for remote in self.remotes:
            remote.send(('reset', None))
        observations = [remote.recv() for remote in self.remotes]
        return observations
    
    def close(self):
        """Close all environments and terminate processes."""
        if self.closed:
            return
        
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        
        for remote in self.remotes:
            remote.send(('close', None))
        
        for process in self.processes:
            process.join()
        
        self.closed = True
    
    def __len__(self):
        return self.n_envs


class ParallelTrainer:
    """
    Trainer that uses vectorized environments for parallel experience collection.
    """
    
    def __init__(
        self,
        env_fns: List[callable],
        agent,
        num_steps_per_update: int = 2048,
        batch_size: int = 256
    ):
        """
        Args:
            env_fns: List of environment creation functions
            agent: RL agent
            num_steps_per_update: Steps to collect before update
            batch_size: Batch size for updates
        """
        self.vec_env = VectorizedEnvironment(env_fns)
        self.agent = agent
        self.num_steps_per_update = num_steps_per_update
        self.batch_size = batch_size
        self.n_envs = len(env_fns)
    
    def collect_rollouts(self) -> Dict[str, np.ndarray]:
        """Collect rollouts from parallel environments."""
        observations = self.vec_env.reset()
        
        all_states = []
        all_actions = []
        all_rewards = []
        all_dones = []
        
        for _ in range(self.num_steps_per_update // self.n_envs):
            # Select actions for all environments
            actions = []
            for obs in observations:
                # Process observation to state
                state = self._process_observation(obs)
                action = self.agent.select_action(state)
                actions.append(action)
            
            actions = np.array(actions)
            
            # Step environments
            next_observations, rewards, dones, infos = self.vec_env.step(actions)
            
            # Store transitions
            for i in range(self.n_envs):
                state = self._process_observation(observations[i])
                next_state = self._process_observation(next_observations[i])
                
                self.agent.store_transition(
                    state, actions[i], rewards[i], next_state, dones[i]
                )
            
            observations = next_observations
        
        return {}
    
    def train(self, num_iterations: int):
        """Train agent using parallel environments."""
        for iteration in range(num_iterations):
            # Collect rollouts
            self.collect_rollouts()
            
            # Update agent
            for _ in range(self.num_steps_per_update // self.batch_size):
                metrics = self.agent.update(self.batch_size)
            
            print(f'Iteration {iteration}, Metrics: {metrics}')
        
        self.vec_env.close()
    
    def _process_observation(self, observation: Dict) -> np.ndarray:
        """Process observation to state (simplified)."""
        # This would use the full perception pipeline
        return np.concatenate([
            observation['velocity'],
            observation['acceleration']
        ])






