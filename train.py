import torch
import torch.nn as nn
import torch.optim as optim
from environment import PromptOptimizationEnv
from buffer import ReplayBuffer

class PolicyNetwork(nn.Module):
    """
    Expert Policy for Prompt Optimization.
    Learns to select the best modifier based on the current state.
    """
    def __init__(self, state_dim=128, action_dim=5):
        super(PolicyNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, state):
        return self.network(state)

class PPOTrainer:
    """
    Cloud-Pivot PPO Trainer.
    Optimized for CPU-only hardware using a minimal learning architectures.
    """
    def __init__(self, env, policy, lr=1e-3):
        self.env = env
        self.policy = policy
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.buffer = ReplayBuffer(capacity=512)
        self.device = torch.device("cpu") # Pin to CPU/MPS

    def train_epoch(self, n_steps=20):
        """
        Runs a simplified PPO rollout on the CPU.
        Uses the HF Inference API for qualitative target model rewards.
        """
        state = self.env.reset().to(self.device)
        total_reward = 0
        
        print("\n--- [TRAINING EPOCH START] ---")
        for step in range(n_steps):
            # 1. Select Action (Policy Brain)
            probs = self.policy(state)
            action = torch.multinomial(probs, 1).item()
            
            # 2. Step Environment (API Call)
            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            next_state = next_state.to(self.device)
            
            # 3. Store in Buffer
            self.buffer.push(state, action, reward, 0, 0, done)
            
            # 4. Update Policy (Simplified Gradient Step)
            loss = -torch.log(probs[0, action]) * reward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            state = next_state
            total_reward += reward
            print(f"Step {step+1}: Reward: {reward:.2f} | Loss: {loss.item():.4f}")
            
            if done: break
            
        print(f"--- [EPOCH FINISHED] Avg Reward: {total_reward/n_steps:.2f} ---\n")
        return total_reward / n_steps

# Main Training Routine
if __name__ == "__main__":
    env = PromptOptimizationEnv()
    policy = PolicyNetwork()
    trainer = PPOTrainer(env, policy)
    
    # Run 5 epochs of cloud-integrated optimization
    for epoch in range(5):
        trainer.train_epoch(n_steps=5)
