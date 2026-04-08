from reward_model import compute_multi_level_reward


def test_grader_accepts_valid_json():
    reward, hints = compute_multi_level_reward(
        '{"name": "Sanjay", "age": 25}',
        {"name": "Sanjay", "age": 25},
    )

    assert reward > 0.9
    assert "JSON Format Valid" in hints
