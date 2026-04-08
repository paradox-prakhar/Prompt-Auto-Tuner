from env.environment import PromptOptimizationEnv


def test_environment_step_returns_reward_and_info():
    env = PromptOptimizationEnv(hf_token="dummy-token")
    env.hf_client.query_model = lambda prompt: '{"name": "Sanjay", "age": 25}'

    observation, _ = env.reset(
        options={
            "seed_prompt": "Extract fields as JSON.",
            "training_data": [
                {
                    "input": "Extract name and age: Sanjay is 25 years old.",
                    "expected": {"name": "Sanjay", "age": 25},
                }
            ],
        }
    )

    assert observation.shape == (128,)
    next_observation, reward, terminated, truncated, info = env.step(0)

    assert next_observation.shape == (128,)
    assert reward > 0.9
    assert terminated is False
    assert truncated is False
    assert "prompt" in info
    assert "output" in info
