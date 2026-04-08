import numpy as np


def build_model_input(prompt, input_text):
    return f"{prompt}\n\nInput: {input_text}"


def build_observation(prompt, input_text, step, max_steps, action_count):
    """
    Create a simple deterministic feature vector instead of random noise.
    """
    features = np.zeros(128, dtype=np.float32)
    prompt_len = min(len(prompt) / 500.0, 1.0)
    input_len = min(len(input_text) / 500.0, 1.0)
    step_ratio = min(step / max_steps, 1.0) if max_steps else 0.0

    features[0] = prompt_len
    features[1] = input_len
    features[2] = step_ratio
    features[3] = 1.0 if "json" in prompt.lower() else 0.0
    features[4] = min(action_count / 10.0, 1.0)

    encoded = (prompt + " " + input_text).encode("utf-8")
    for idx, byte in enumerate(encoded[:123], start=5):
        features[idx] = byte / 255.0
    return features
