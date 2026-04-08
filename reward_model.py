import json
import re

def compute_multi_level_reward(output, expected, schema=None):
    """
    Expert Grader Function for ML Submission.
    Returns: (float reward, str hints)
    Weights: 0.4 (Format) | 0.3 (Keys) | 0.3 (Values)
    """
    score = 0.0
    hints = "Starting evaluation..."
    
    # 1. Format Check (0.4)
    try:
        json_match = re.search(r'\{.*\}', output, re.DOTALL)
        clean_json = json_match.group(0) if json_match else output
        data = json.loads(clean_json)
        score += 0.4
        hints = "✅ JSON Format Valid."
        
        if expected and isinstance(expected, dict):
            # 2. Key Check (0.3)
            matching_keys = [k for k in expected.keys() if k in data]
            key_score = (len(matching_keys) / len(expected.keys())) * 0.3
            score += key_score
            hints += f" | Keys: {len(matching_keys)}/{len(expected.keys())}"
            
            # 3. Value Check (0.3)
            matching_values = [k for k in matching_keys if str(data[k]) == str(expected[k])]
            val_score = (len(matching_values) / len(expected.keys())) * 0.3
            score += val_score
            hints += f" | Values: {len(matching_values)}/{len(expected.keys())}"

    except (json.JSONDecodeError, AttributeError):
        hints = "❌ Invalid JSON Format."
        pass

    final_score = round(min(score, 1.0), 2)
    # Ensure score is STRICTLY between 0 and 1
    clamped_score = max(0.001, min(0.999, final_score))
    return clamped_score, hints

# Backwards compatibility alias
def grade(output, expected):
    reward, _ = compute_multi_level_reward(output, expected)
    return reward

# Local Validation Test
if __name__ == "__main__":
    test_out = '{"name": "Sanjay", "role": "Dev"}'
    test_exp = {"name": "Sanjay", "role": "Dev"}
    
    final_score = grade(test_out, test_exp)
    print(f"--- [REWARD STATUS] Validation Pass ---")
    print(f"Final Score: {final_score}")
