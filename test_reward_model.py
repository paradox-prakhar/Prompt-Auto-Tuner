from reward_model import compute_multi_level_reward
import json

def run_tests():
    print("Running Reward Model Tests...")
    
    test_cases = [
        {
            "name": "Perfect Match",
            "response": '{"name": "John Doe", "age": 29}',
            "expected": {"name": "John Doe", "age": 29},
            "schema": {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"]},
            "expected_reward_min": 0.9 # 0.4 format + 0.3 schema + 0.2 values + 0.1 clean
        },
        {
            "name": "Valid JSON, Extra Text",
            "response": 'Sure! Here is the JSON: {"name": "John Doe", "age": 29}',
            "expected": {"name": "John Doe", "age": 29},
            "schema": None,
            "expected_reward_min": 0.9 # 0.4 format + 0.3 structure + 0.2 values (no clean bonus for extra text)
        },
        {
            "name": "Invalid JSON",
            "response": 'Name: John Doe, Age: 29',
            "expected": {"name": "John Doe", "age": 29},
            "schema": None,
            "expected_reward_min": 0.001 # Clamped minimum
        },
        {
            "name": "Missing Key",
            "response": '{"name": "John Doe"}',
            "expected": {"name": "John Doe", "age": 29},
            "schema": None,
            "expected_reward_min": 0.5 # 0.4 format + 0.1 values
        }
    ]

    for case in test_cases:
        reward, hints = compute_multi_level_reward(
            case["response"], 
            case["expected"], 
            schema=case.get("schema")
        )
        status = "PASS" if reward >= case["expected_reward_min"] else "FAIL"
        print(f"[{status}] {case['name']}: Reward={reward}, Hints={hints}")

if __name__ == "__main__":
    run_tests()
