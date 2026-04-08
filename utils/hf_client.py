import hashlib
import json
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()


class HFInferenceClient:
    """
    Small Hugging Face router client with disk caching.
    """

    def __init__(
        self,
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        cache_dir=".cache/hf_responses",
        token=None,
    ):
        self.model_id = model_id
        self.token = token if token and token.strip() else os.getenv("HF_TOKEN")
        self.api_url = "https://router.huggingface.co/hf-inference/v1/chat/completions"
        self.headers = {"X-Wait-For-Model": "true"}
        if self.token:
            self.headers["Authorization"] = f"Bearer {self.token}"

        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def _get_cache_path(self, prompt):
        prompt_hash = hashlib.md5(prompt.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, f"{prompt_hash}.json")

    def query_model(self, prompt, max_new_tokens=250, use_cache=True):
        cache_path = self._get_cache_path(prompt)
        if use_cache and os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as handle:
                return json.load(handle)["generated_text"]

        payload = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
            "stream": False,
        }

        retries = 3
        for attempt in range(retries):
            try:
                response = requests.post(
                    self.api_url, headers=self.headers, json=payload, timeout=60
                )
                if response.status_code != 200:
                    raise RuntimeError(f"HTTP {response.status_code}: {response.text}")

                data = response.json()
                output = data["choices"][0]["message"]["content"].strip()
                if use_cache:
                    with open(cache_path, "w", encoding="utf-8") as handle:
                        json.dump(
                            {"generated_text": output, "timestamp": time.time()},
                            handle,
                        )
                return output
            except Exception as exc:
                if attempt == retries - 1:
                    return f"ERROR: {exc}"
                time.sleep(2 + attempt)
