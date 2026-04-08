import os
import json
import time
import requests
from dotenv import load_dotenv

# Load Environment Variables (.env)
load_dotenv()

class HFInferenceClient:
    """
    Expert Hugging Face Inference API Client powered by direct REST requests.
    Bypasses SDK-specific version bugs and signature changes.
    """
    def __init__(self, model_id="Qwen/Qwen2.5-0.5B-Instruct", cache_dir=".cache/hf_responses", token=None):
        self.model_id = model_id
        # Strict Token Lookup: UI -> Space Secret -> .env
        self.token = token if (token and token.strip()) else os.getenv("HF_TOKEN")
        
        # Mandatory Hugging Face Router endpoint (api-inference.huggingface.co is deprecated)
        self.api_url = "https://router.huggingface.co/hf-inference/v1/chat/completions"
        self.headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        # Add wait-for-model header globally
        self.headers["X-Wait-For-Model"] = "true"
        
        if not self.token:
            print("⚠️ WARNING: HF_TOKEN is missing. Please add it to your Space Secrets or .env file.")
        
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

        # Use V1 Chat Completion endpoint for 100% stability across environments
        retries = 3
        for attempt in range(retries):
            try:
                payload = {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_new_tokens,
                    "stream": False
                }
                
                response = requests.post(self.api_url, headers=self.headers, json=payload, timeout=60)
                
                # Check for errors
                if response.status_code != 200:
                    raise Exception(f"HTTP {response.status_code}: {response.text}")

                # Handle OpenAI-compatible response logic
                data = response.json()
                if "choices" in data and len(data["choices"]) > 0:
                    generated_text = data["choices"][0]["message"]["content"]
                else:
                    generated_text = str(data)
                
                generated_text = generated_text.strip()
                
                # Update Cache
                if use_cache:
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump({"generated_text": generated_text, "timestamp": time.time()}, f)
                
                return generated_text

            except Exception as e:
                error_msg = str(e)
                
                # Log RAW Traceback for deep debugging
                try:
                    import traceback
                    with open("hf_debug.log", "a", encoding="utf-8") as debug_file:
                        debug_file.write(f"\n--- {time.ctime()} ---\n")
                        debug_file.write(f"Model: {self.model_id}\n")
                        debug_file.write(f"Prompt Tail: {prompt[-100:] if len(prompt) > 100 else prompt}\n")
                        debug_file.write(traceback.format_exc())
                        debug_file.write("---------------------------\n")
                except:
                    pass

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
                    return f"ERROR: HF SDK Error - {error_msg}. (Check hf_debug.log for full details. Try switching to a smaller model in the UI)"

# Standalone Test logic
if __name__ == "__main__":
    test_client = HFInferenceClient()
    test_prompt = "User: List 3 fruits. AI:"
    print(f"Sending SDK Query: {test_prompt}")
    print(f"Response: {test_client.query_model(test_prompt)}")
