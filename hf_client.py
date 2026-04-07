import os
import json
import time
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# Load Environment Variables (.env)
load_dotenv()

class HFInferenceClient:
    """
    Expert Hugging Face Inference API Client powered by the official SDK.
    Includes persistent caching and automatic retry logic.
    """
    def __init__(self, model_id="Qwen/Qwen2.5-7B-Instruct", cache_dir=".cache/hf_responses", token=None):
        self.model_id = model_id
        # Use provided token if it exists and is not whitespace; otherwise fall back to ENV
        self.token = token if (token and token.strip()) else os.getenv("HF_TOKEN")
        self.client = InferenceClient(model=self.model_id, token=self.token)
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
        Queries HF using the InferenceClient.
        Checks local disk cache FIRST for specialized performance optimization.
        """
        cache_path = self._get_cache_path(prompt)
        
        if use_cache and os.path.exists(cache_path):
            try:
                with open(cache_path, "r") as f:
                    cached_data = json.load(f)
                    return cached_data["generated_text"]
            except Exception:
                pass

        # Use the official SDK for robust generation
        retries = 3
        for attempt in range(retries):
            try:
                # Text generation using serverless Inference API
                # This automatically handles routing and model loading
                response = self.client.text_generation(
                    prompt, 
                    max_new_tokens=max_new_tokens,
                    stop_sequences=["Input:", "\n\n"]
                )
                
                generated_text = response.strip()
                
                # Update Cache
                if use_cache:
                    with open(cache_path, "w") as f:
                        json.dump({"generated_text": generated_text, "timestamp": time.time()}, f)
                
                return generated_text

            except Exception as e:
                if "503" in str(e) or "Model is loading" in str(e):
                    # Handle cooling/loading states by waiting
                    wait_time = (attempt + 1) * 10
                    print(f"Model Loading (Attempt {attempt+1}/{retries}). Waiting {wait_time}s...")
                    time.sleep(wait_time)
                elif attempt < retries - 1:
                    time.sleep(2)
                else:
                    return f"ERROR: HF SDK Error - {str(e)}"

# Standalone Test logic
if __name__ == "__main__":
    test_client = HFInferenceClient()
    test_prompt = "User: List 3 fruits. AI:"
    print(f"Sending SDK Query: {test_prompt}")
    print(f"Response: {test_client.query_model(test_prompt)}")
