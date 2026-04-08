import json
import os

import gradio as gr
import torch
import uvicorn
from fastapi import Body, FastAPI, HTTPException

from env.environment import PromptEnv, PromptOptimizationEnv
from tasks.task1 import load_task as load_task1

app = FastAPI(title="LLM Prompt Auto-Tuner Submission API")
env = PromptEnv(hf_token=os.environ.get("HF_TOKEN"))


@app.post("/reset")
async def reset_env():
    observation, info = env.reset()
    return {"observation": observation.tolist(), "info": info}


@app.post("/step")
async def step_env(action: int = Body(..., embed=True)):
    try:
        observation, reward, terminated, truncated, info = env.step(action)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "observation": observation.tolist(),
        "reward": reward,
        "done": terminated or truncated,
        "info": info,
    }


class PolicyNetwork(torch.nn.Module):
    def __init__(self, state_dim=128, action_dim=5):
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(state_dim, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, action_dim),
            torch.nn.Softmax(dim=-1),
        )

    def forward(self, state):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        return self.network(state)


def run_optimization(hf_token, model_id, seed_prompt, training_data):
    yield "Initializing...", "0.00", "Preparing optimization run.\n"

    try:
        tasks = json.loads(training_data)
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("Training data must be a non-empty JSON array.")
    except Exception as exc:
        yield "Error", "0.00", f"Could not parse training data: {exc}"
        return

    local_env = PromptOptimizationEnv(
        model_id=model_id or "Qwen/Qwen2.5-0.5B-Instruct",
        hf_token=hf_token,
    )
    policy = PolicyNetwork(action_dim=local_env.action_space.n)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)

    best_prompt = seed_prompt
    best_score = 0.0
    logs = "Prompt optimization started.\n"

    for epoch in range(3):
        logs += f"\nEpoch {epoch + 1}/3\n"
        state, _ = local_env.reset(
            options={"seed_prompt": seed_prompt, "training_data": tasks}
        )
        yield best_prompt, f"{best_score:.2f}", logs

        for step in range(local_env.max_steps):
            state_tensor = torch.tensor(state, dtype=torch.float32)
            probs = policy(state_tensor)
            action = torch.multinomial(probs, 1).item()
            next_state, reward, terminated, truncated, info = local_env.step(action)

            if reward > best_score:
                best_score = reward
                best_prompt = info.get("prompt", best_prompt)
                logs += f"New best score: {best_score:.2f}\n"

            loss = -torch.log(probs[0, action]) * reward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            logs += (
                f"Step {step + 1}: action={action} reward={reward:.2f} "
                f"preview={info.get('output', '')[:60]}\n"
            )
            yield best_prompt, f"{best_score:.2f}", logs

            state = next_state
            if terminated or truncated:
                break

    logs += "\nOptimization complete."
    yield best_prompt, f"{best_score:.2f}", logs


with gr.Blocks(title="Prompt Auto-Tuner Dashboard") as demo:
    gr.Markdown("# LLM Prompt Auto-Tuner")
    gr.Markdown(
        "Try prompt variants against a Hugging Face model and score the output "
        "against expected JSON."
    )

    with gr.Row():
        with gr.Column(scale=1):
            hf_token_input = gr.Textbox(
                label="Hugging Face API Token",
                type="password",
                value=os.environ.get("HF_TOKEN", ""),
            )
            model_id_input = gr.Textbox(
                label="Target Model ID",
                value="Qwen/Qwen2.5-0.5B-Instruct",
            )
            seed_prompt_input = gr.Textbox(
                label="Seed Prompt",
                lines=4,
                value=(
                    "You are a data extraction assistant. Extract the requested "
                    "information and respond with valid JSON only."
                ),
            )
            sample_data = json.dumps(load_task1(), indent=2)
            training_data_input = gr.Code(
                label="Training Data",
                language="json",
                value=sample_data,
            )
            optimize_btn = gr.Button("Run Optimization", variant="primary")

        with gr.Column(scale=1):
            best_prompt_output = gr.Textbox(label="Best Prompt Found", lines=4)
            best_score_output = gr.Textbox(label="Best Score")
            log_output = gr.Code(label="Optimization Log", language="markdown", lines=18)

    optimize_btn.click(
        fn=run_optimization,
        inputs=[
            hf_token_input,
            model_id_input,
            seed_prompt_input,
            training_data_input,
        ],
        outputs=[best_prompt_output, best_score_output, log_output],
    )

app = gr.mount_gradio_app(app, demo, path="/")


def start():
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    start()
