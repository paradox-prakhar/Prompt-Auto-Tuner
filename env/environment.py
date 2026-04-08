import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    class _Env:
        def reset(self, seed=None):
            return None

    class _Discrete:
        def __init__(self, n):
            self.n = n

    class _Box:
        def __init__(self, low, high, shape, dtype):
            self.low = low
            self.high = high
            self.shape = shape
            self.dtype = dtype

    class _Spaces:
        Discrete = _Discrete
        Box = _Box

    class _GymModule:
        Env = _Env

    gym = _GymModule()
    spaces = _Spaces()

import reward_model
from env.actions import PROMPT_MODIFIERS, apply_action
from tasks.task1 import load_task as load_default_task
from utils.hf_client import HFInferenceClient
from utils.prompt_utils import build_model_input, build_observation


class PromptOptimizationEnv(gym.Env):
    """
    RL-style environment for trying prompt variants against a target model.
    """

    metadata = {"render_modes": []}

    def __init__(self, model_id="Qwen/Qwen2.5-0.5B-Instruct", hf_token=None):
        super().__init__()
        self.hf_client = HFInferenceClient(model_id=model_id, token=hf_token)
        self.action_space = spaces.Discrete(len(PROMPT_MODIFIERS))
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(128,), dtype=np.float32
        )

        self.base_prompt = (
            "You are a data extraction assistant. Extract the requested "
            "information and respond with valid JSON only."
        )
        self.current_prompt = self.base_prompt
        self.current_step = 0
        self.max_steps = 5
        default_sample = load_default_task()[0]
        self.input_text = default_sample["input"]
        self.target = default_sample["expected"]

    def _load_sample(self, options=None):
        if options and options.get("training_data"):
            training_data = options["training_data"]
            if isinstance(training_data, list) and training_data:
                return training_data[0]
        return load_default_task()[0]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        if options and options.get("seed_prompt"):
            self.base_prompt = options["seed_prompt"]
        self.current_prompt = self.base_prompt

        sample = self._load_sample(options)
        self.input_text = sample.get("input", self.input_text)
        self.target = sample.get("expected", self.target)

        observation = build_observation(
            prompt=self.current_prompt,
            input_text=self.input_text,
            step=self.current_step,
            max_steps=self.max_steps,
            action_count=self.action_space.n,
        )
        return observation, {}

    def step(self, action):
        self.current_step += 1
        self.current_prompt = apply_action(self.base_prompt, action)
        full_query = build_model_input(self.current_prompt, self.input_text)

        try:
            output_data = self.hf_client.query_model(full_query)
        except Exception as exc:
            output_data = f"ERROR: {exc}"

        if isinstance(self.target, dict):
            reward = reward_model.grade(output_data, self.target)
        elif isinstance(self.target, list):
            matches = sum(
                1 for keyword in self.target if str(keyword).lower() in output_data.lower()
            )
            raw_reward = round(matches / len(self.target), 2) if self.target else 0.0
            reward = max(0.001, min(0.999, raw_reward))
        else:
            reward = 0.001

        terminated = self.current_step >= self.max_steps
        truncated = False
        observation = build_observation(
            prompt=self.current_prompt,
            input_text=self.input_text,
            step=self.current_step,
            max_steps=self.max_steps,
            action_count=self.action_space.n,
        )
        info = {
            "output": output_data,
            "prompt": self.current_prompt,
            "reward": reward,
        }
        return observation, reward, terminated, truncated, info


PromptEnv = PromptOptimizationEnv
