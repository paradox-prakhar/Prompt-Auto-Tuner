import os

def get_config(hf_token=None):
    """
    Configuration Loader for ML Submission.
    Supports both environment variables AND runtime-provided tokens.
    Priority: explicit hf_token arg > environment variable.
    """
    url = os.environ.get("API_BASE_URL", "https://router.huggingface.co/hf-inference/v1")
    if "api-inference" in url:
        url = "https://router.huggingface.co/hf-inference/v1"

    token = hf_token or os.environ.get("HF_TOKEN")

    config = {
        "API_BASE_URL": url,
        "MODEL_NAME": os.environ.get("MODEL_NAME", "meta-llama/Meta-Llama-3-8B-Instruct"),
        "HF_TOKEN": token
    }

    return config


def get_config_strict(hf_token=None):
    """Strict version that raises if token is missing."""
    cfg = get_config(hf_token)
    if not cfg["HF_TOKEN"]:
        raise EnvironmentError(
            "\n[ERROR] HF_TOKEN is required. "
            "Either set it as an environment variable or provide it via the UI.\n"
        )
    return cfg


# Local Check
if __name__ == "__main__":
    try:
        cfg = get_config_strict()
        print("--- [CONFIG STATUS] Ready ---")
        print(f"Base URL: {cfg['API_BASE_URL']}")
        print(f"Model: {cfg['MODEL_NAME']}")
    except EnvironmentError as e:
        print(e)
