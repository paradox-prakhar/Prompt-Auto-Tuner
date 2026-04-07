import torch
import random
import numpy as np

class ReplayBuffer:
    """
    Expert Experience Replay Buffer for Reinforcement Learning.
    Stores trajectory data to break correlations and stabilize PPO training.
    """
    def __init__(self, capacity=1024):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, log_prob, value, done):
        """
        Saves a transition (State, Action, Reward, etc.) to the buffer.
        If the buffer is full, it overwrites the oldest experience.
        """
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        
        self.buffer[self.position] = (state, action, reward, log_prob, value, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        """
        Returns a randomized mini-batch of experiences for training.
        """
        batch = random.sample(self.buffer, batch_size)
        return list(map(np.array, zip(*batch)))

    def clear(self):
        """
        Clears the buffer. Essential for on-policy algorithms like PPO 
        after each update iteration.
        """
        self.buffer = []
        self.position = 0

    def __len__(self):
        return len(self.buffer)

# Test the Buffer
if __name__ == "__main__":
    buf = ReplayBuffer(100)
    print(f"Initialized Buffer (Capacity: {buf.capacity})")
    
    # Store dummy data
    for i in range(10):
        buf.push(f"S_{i}", f"A_{i}", i*0.1, 0.5, 0.1, False)
    
    print(f"Current Size: {len(buf)}")
    print(f"Sample Batch: {buf.sample(2)}")
