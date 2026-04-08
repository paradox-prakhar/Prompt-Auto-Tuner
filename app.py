from fastapi import FastAPI, Body, HTTPException
from environment import PromptEnv
import uvicorn
import os

app = FastAPI(title="LLM Prompt Auto-Tuner Submission API")

# Lazy-init environment — boots without HF_TOKEN
# If HF_TOKEN is available in env (e.g., on HF Spaces), use it immediately
env = PromptEnv(hf_token=os.environ.get("HF_TOKEN"))


@app.post("/reset")
async def reset_env():
    """Mandatory Reset Endpoint."""
    obs, info = env.reset()
    return {"observation": obs.tolist(), "info": info}


@app.post("/step")
async def step_env(action: int = Body(..., embed=True)):
    """Mandatory Step Endpoint."""
    if not env.is_configured:
        raise HTTPException(
            status_code=400,
            detail="Environment not configured. Provide HF_TOKEN via the UI or set it as an environment variable."
        )
    try:
        obs, reward, terminated, truncated, info = env.step(action)
        return {
            "observation": obs.tolist(),
            "reward": reward,
            "done": terminated or truncated,
            "info": info
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


import gradio as gr
from ui import demo
app = gr.mount_gradio_app(app, demo, path="/")


def start():
    """Entry point for the tuner-ui script."""
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == "__main__":
    start()
