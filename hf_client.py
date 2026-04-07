import requests
import json
import os
import time
from dotenv import load_dotenv

# Load Environment Variables (.env)
load_dotenv()

class HFInferenceClient:
    """
    Expert Hugging Face Inference API Client with integrated caching and retry logic.
    Optimized for 'No-GPU' environments by offloading heavy inference to the cloud.
    """
    def __init__(self, model_id="meta-llama/Meta-Llama-3-8B-Instruct", cache_dir=".cache/hf_responses", token=None):
        self.api_url = f"https://router.huggingface.co/hf-inference/models/{model_id}"
        self.token = token or os.getenv("HF_TOKEN")
        self.headers = {"Authorization": f"Bearer {self.token}"}
        self.cache_dir = cache_dir
        
        # Ensure cache directory exists
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir, exist_ok=True)

    def _get_cache_path(self, prompt):
        """Generates a stable filename for the prompt cache."""
        import hashlib
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
        return os.path.join(self.cache_dir, f"{prompt_hash}.json")

    def query_model(self, prompt, max_new_tokens=250, use_cache=True):
        """
        Queries the HF Inference API with a 3-retry exponential backoff strategy.
        Checks local disk cache FIRST to ensure maximum performance.
        """
        cache_path = self._get_cache_path(prompt)
        
        # 1. Check Cache (Optimization Layer)
        if use_cache and os.path.exists(cache_path):
            with open(cache_path, "r") as f:
                cached_data = json.load(f)
                print(f"--- [CACHE HIT] {cache_path} ---")
                return cached_data["generated_text"]

        # 2. API Request with Retry Logic
        payload = {
            "inputs": prompt,
            "parameters": {"max_new_tokens": max_new_tokens, "return_full_text": False}
        }

        retries = 3
        backoff = 2
        
        for attempt in range(retries):
            try:
                response = requests.post(self.api_url, headers=self.headers, json=payload, timeout=15)
                response.raise_for_status()
                
                result = response.json()
                # Handle variety of HF output formats
                generated_text = result[0]['generated_text'] if isinstance(result, list) else result.get('generated_text', str(result))
                
                # 3. Save to Cache
                if use_cache:
                    with open(cache_path, "w") as f:
                        json.dump({"generated_text": generated_text, "timestamp": time.time()}, f)
                
                return generated_text.strip()

            except Exception as e:
                if attempt < retries - 1:
                    print(f"API Error (Attempt {attempt+1}): {e}. Retrying in {backoff}s...")
                    time.sleep(backoff)
                    backoff *= 2
                else:
                    print(f"CRITICAL: API Request failed after {retries} attempts.")
                    return f"ERROR: Could not fetch response from HF API. Details: {str(e)}"

# Standalone Test Logic
if __name__ == "__main__":
    client = HFInferenceClient()
    test_prompt = "Q: What is Reinforcement Learning? A:"
    print(f"Sending Query: {test_prompt}")
    print(f"Response: {client.query_model(test_prompt)}")
