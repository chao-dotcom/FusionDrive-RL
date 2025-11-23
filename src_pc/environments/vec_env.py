"""
Improved Vectorized Environment for Parallel Training
Supports multiple environments running in parallel processes
"""
import numpy as np
from typing import List, Tuple, Dict, Any, Callable
from multiprocessing import Process, Pipe
import cloudpickle
import time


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
                raise NotImplementedError(f"Unknown command: {cmd}")
        
        except EOFError:
            break
        except Exception as e:
            remote.send(('error', str(e)))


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
    Improved vectorized environment for parallel training.
    Runs multiple environment instances in parallel processes.
    
    Features:
    - Async step operations
    - Automatic environment reset on done
    - Error handling
    - Performance monitoring
    """
    
    def __init__(self, env_fns: List[Callable], start_method: str = 'spawn'):
        """
        Args:
            env_fns: List of functions that create environments
            start_method: Multiprocessing start method ('spawn', 'fork', 'forkserver')
        """
        self.waiting = False
        self.closed = False
        self.n_envs = len(env_fns)
        
        if self.n_envs == 0:
            raise ValueError("Must provide at least one environment function")
        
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
        
        # Performance tracking
        self.step_times = []
        self.reset_times = []
    
    def step_async(self, actions: np.ndarray):
        """
        Send actions to all environments asynchronously.
        
        Args:
            actions: Array of actions for each environment [n_envs, action_dim]
        """
        if self.closed:
            raise RuntimeError("Environment is closed")
        
        if len(actions) != self.n_envs:
            raise ValueError(f"Expected {self.n_envs} actions, got {len(actions)}")
        
        for remote, action in zip(self.remotes, actions):
            remote.send(('step', action))
        self.waiting = True
    
    def step_wait(self) -> Tuple[List, np.ndarray, np.ndarray, List]:
        """
        Wait for all environments to finish stepping.
        
        Returns:
            observations: List of observation dictionaries
            rewards: Array of rewards [n_envs]
            dones: Array of done flags [n_envs]
            infos: List of info dictionaries
        """
        if not self.waiting:
            raise RuntimeError("Must call step_async before step_wait")
        
        start_time = time.time()
        results = []
        for remote in self.remotes:
            result = remote.recv()
            if isinstance(result, tuple) and len(result) == 2 and result[0] == 'error':
                raise RuntimeError(f"Environment error: {result[1]}")
            results.append(result)
        
        self.waiting = False
        self.step_times.append(time.time() - start_time)
        
        observations, rewards, dones, infos = zip(*results)
        return list(observations), np.array(rewards), np.array(dones), list(infos)
    
    def step(self, actions: np.ndarray) -> Tuple[List, np.ndarray, np.ndarray, List]:
        """
        Step all environments synchronously.
        
        Args:
            actions: Array of actions [n_envs, action_dim]
        
        Returns:
            observations, rewards, dones, infos
        """
        self.step_async(actions)
        return self.step_wait()
    
    def reset_async(self):
        """Send reset commands to all environments asynchronously."""
        if self.closed:
            raise RuntimeError("Environment is closed")
        
        for remote in self.remotes:
            remote.send(('reset', None))
    
    def reset_wait(self) -> List:
        """Wait for all environments to finish resetting."""
        start_time = time.time()
        observations = [remote.recv() for remote in self.remotes]
        self.reset_times.append(time.time() - start_time)
        return observations
    
    def reset(self) -> List:
        """
        Reset all environments synchronously.
        
        Returns:
            observations: List of initial observation dictionaries
        """
        self.reset_async()
        return self.reset_wait()
    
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
            process.join(timeout=5.0)
            if process.is_alive():
                process.terminate()
                process.join()
        
        self.closed = True
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance statistics."""
        stats = {}
        if self.step_times:
            stats['avg_step_time'] = np.mean(self.step_times)
            stats['max_step_time'] = np.max(self.step_times)
            stats['min_step_time'] = np.min(self.step_times)
        if self.reset_times:
            stats['avg_reset_time'] = np.mean(self.reset_times)
        return stats
    
    def __len__(self):
        return self.n_envs
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

