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
    Includes persistent caching, automatic retry logic, and strict token validation.
    """
    def __init__(self, model_id="Qwen/Qwen2.5-0.5B-Instruct", cache_dir=".cache/hf_responses", token=None):
        self.model_id = model_id
        # Strict Token Lookup: UI -> Space Secret -> .env
        self.token = token if (token and token.strip()) else os.getenv("HF_TOKEN")
        
        if not self.token:
            self.client = None
            print("⚠️ WARNING: HF_TOKEN is missing. Please add it to your Space Secrets or .env file.")
        else:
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
                # Use Chat Completion for Instruct models (they are not mapped to text-generation)
                response = self.client.chat_completion(
                    messages=[{"role": "user", "content": prompt}], 
                    max_tokens=max_new_tokens
                )
                
                generated_text = response.choices[0].message.content.strip()
                
                # Update Cache
                if use_cache:
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump({"generated_text": generated_text, "timestamp": time.time()}, f)
                
                return generated_text

            except Exception as e:
                error_msg = str(e)
                if "403 Forbidden" in error_msg or "permissions" in error_msg.lower():
                    return "ERROR: Your HF_TOKEN lacks 'Make calls to Inference Providers' permission or the model is Gated (like Llama/Mistral). Please check your token settings and model access."
                elif "401 Unauthorized" in error_msg or "Invalid token" in error_msg:
                    return "ERROR: Invalid HF_TOKEN. Please update it in your Space Secrets or .env file."
                elif "503" in error_msg or "Model is loading" in error_msg:
                    # Handle cooling/loading states by waiting
                    wait_time = (attempt + 1) * 10
                    print(f"Model Loading (Attempt {attempt+1}/{retries}). Waiting {wait_time}s...")
                    time.sleep(wait_time)
                elif attempt < retries - 1:
                    time.sleep(2)
                else:
                    return f"ERROR: HF SDK Error - {error_msg}. (Try switching to a smaller model like Qwen/Qwen2.5-0.5B-Instruct in the UI)"

# Standalone Test logic
if __name__ == "__main__":
    test_client = HFInferenceClient()
    test_prompt = "User: List 3 fruits. AI:"
    print(f"Sending SDK Query: {test_prompt}")
    print(f"Response: {test_client.query_model(test_prompt)}")
