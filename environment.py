import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import config
import reward_model
from hf_client import HFInferenceClient

class PromptOptimizationEnv(gym.Env):
    """
    Expert Gymnasium Environment for Prompt Optimization.
    Returns torch.Tensors for seamless integration with Policy Networks.
    """
    def __init__(self, model_id="Qwen/Qwen2.5-0.5B-Instruct", hf_token=None):
        super(PromptOptimizationEnv, self).__init__()
        self.cfg = config.get_config()
        self.hf_client = HFInferenceClient(model_id=model_id, token=hf_token)
        
        # Action Space: 5 distinct prompt engineering strategies
        self.action_space = spaces.Discrete(5)
        # Observation Space: 128-dim state (simulated)
        self.observation_space = spaces.Box(low=0, high=1, shape=(128,), dtype=np.float32)
        
        self.current_prompt = "Extract user data as JSON."
        self.base_prompt = self.current_prompt
        self.current_step = 0
        self.max_steps = 5
        self.target = {"name": "Sanjay", "role": "Dev"}
        self.input_text = "The user is Sanjay, working as a Dev."

    def reset(self, seed=None, options=None):
        """Resets the environment and returns the initial state as a Tensor."""
        super().reset(seed=seed)
        self.current_step = 0
        
        if options:
            if "seed_prompt" in options:
                self.current_prompt = options["seed_prompt"]
                self.base_prompt = self.current_prompt
            if "training_data" in options and len(options["training_data"]) > 0:
                td = options["training_data"][0]
                self.input_text = td.get("input", self.input_text)
                self.target = td.get("expected", td.get("expected_keywords", self.target))

        return self._get_obs(), {}

    def _get_obs(self):
        """Returns a 128-dim simulated state as a torch.Tensor."""
        obs = np.random.rand(128).astype(np.float32)
        return torch.from_numpy(obs).unsqueeze(0) # [1, 128] for policy net

    def step(self, action):
        """Applies a modifier, queries target model, and calculates reward."""
        self.current_step += 1
        
        # ── Action Space: Prompt Modifiers ──
        modifiers = [
            "Respond ONLY with valid JSON.",
            "Be extremely concise.",
            "Preserve exact keyword mapping.",
            "Use a professional coding persona.",
            "Structure as a minimal key-value pair."
        ]
        
        mod = modifiers[action]
        self.current_prompt = f"{self.base_prompt}\nInstruction: {mod}"
        
        # Build the full query for the model
        full_query = f"{self.current_prompt}\n\nInput: {self.input_text}"
        
        # ── Call HF API via hf_client (Robust with Cache) ──
        try:
            output_data = self.hf_client.query_model(full_query)
        except Exception as e:
            output_data = f"ERROR: {str(e)}"

        # ── Grade the response ──
        if isinstance(self.target, dict):
            reward = reward_model.grade(output_data, self.target)
        elif isinstance(self.target, list):
            # Keyword matching fallback
            matches = sum(1 for kw in self.target if str(kw).lower() in output_data.lower())
            raw_reward = round(matches / len(self.target), 2) if self.target else 0.0
            reward = max(0.001, min(0.999, raw_reward))
        else:
            reward = 0.001 # Minimal score instead of 0.0

        terminated = self.current_step >= self.max_steps
        truncated = False
        
        info = {
            "output": output_data,
            "prompt": self.current_prompt,
            "reward": reward
        }
        
        return self._get_obs(), reward, terminated, truncated, info

# Compatibility Alias
PromptEnv = PromptOptimizationEnv

# Local Test
if __name__ == "__main__":
    env = PromptOptimizationEnv()
    obs, info = env.reset()
    print(f"--- [ENV] Ready. Observation Shape: {obs.shape} ---")
    _, rew, _, _, info = env.step(1)
    print(f"Step Test -> Reward: {rew} | Output: {info['output'][:40]}...")
