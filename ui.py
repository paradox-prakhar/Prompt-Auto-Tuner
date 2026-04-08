import gradio as gr
import json
import os
from openai import OpenAI
import config
import reward_model

# Define the custom Theme
ocean_theme = gr.themes.Soft(
    primary_hue="cyan",
    secondary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"]
)


import gradio as gr
import json
import os
import torch
from environment import PromptOptimizationEnv
from train import PolicyNetwork, PPOTrainer

# Define the custom Theme
ocean_theme = gr.themes.Soft(
    primary_hue="cyan",
    secondary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"]
)

def run_optimization(hf_token, model_id, seed_prompt, training_data):
    """
    Expert Optimization Logic using PPO Reinforcement Learning.
    Directly integrates the training engine into the UI.
    """
    yield "Initializing Engine...", "0.00", "Starting RL Optimization...\n"
    
    try:
        tasks = json.loads(training_data)
        if not isinstance(tasks, list) or len(tasks) == 0:
            raise ValueError("Training data must be a JSON array.")
    except Exception as e:
        yield "❌ Error", "0.00", f"Error parsing data: {e}"
        return

    # 1. Setup Environment
    env = PromptOptimizationEnv(
        model_id=model_id if model_id else "mistralai/Mistral-7B-Instruct-v0.3",
        hf_token=hf_token
    )
    
    if not env.hf_client.token:
        yield "⚠️ Missing Token", "0.00", "❌ ERROR: HF_TOKEN is missing!\n\nPlease add your Hugging Face Token to the Space Secrets or the .env file to enable optimization."
        return
    policy = PolicyNetwork()
    trainer = PPOTrainer(env, policy)
    
    best_prompt = seed_prompt
    best_score = 0.0
    logs = "🚀 PPOTrainer Initialized.\n"
    
    # 2. Training Loop (Integrated)
    epochs = 3
    steps_per_epoch = 5
    
    for epoch in range(epochs):
        logs += f"\n--- [EPOCH {epoch+1}/{epochs}] ---\n"
        yield best_prompt, f"{best_score:.2f}", logs
        
        # Reset env with UI inputs for this rollout
        state, _ = env.reset(options={
            "seed_prompt": seed_prompt,
            "training_data": tasks
        })
        
        for step in range(steps_per_epoch):
            # Select action
            probs = policy(state)
            action = torch.multinomial(probs, 1).item()
            
            # Step
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Record best
            if reward > best_score:
                best_score = reward
                best_prompt = info.get("prompt", best_prompt)
                logs += f"  🏆 New Best Score: {best_score:.2f}\n"

            # Optimization step
            loss = -torch.log(probs[0, action]) * reward
            trainer.optimizer.zero_grad()
            loss.backward()
            trainer.optimizer.step()
            
            state = next_state
            logs += f"  Step {step+1}: Reward {reward:.2f} | Action {action}\n"
            logs += f"  Output Preview: {info.get('output', '')[:60]}...\n"
            
            yield best_prompt, f"{best_score:.2f}", logs
            if done: break

    logs += "\n✅ Optimization Complete!"
    yield best_prompt, f"{best_score:.2f}", logs


with gr.Blocks(theme=ocean_theme, title="Prompt Auto-Tuner Dashboard") as demo:
    gr.Markdown("# 🌊 LLM Prompt Auto-Tuner System")
    gr.Markdown(
        "Automated prompt optimization using **real LLM inference** via the Hugging Face API. "
        "Provide your HF token, your data, and watch the system find the best prompt."
    )

    with gr.Row():
        # LEFT COLUMN - CONFIGURATION
        with gr.Column(scale=1):
            gr.Markdown("### 🔑 Credentials")

            hf_token_input = gr.Textbox(
                label="Hugging Face API Token",
                type="password",
                placeholder="hf_xxxxxxxxxxxxxxxxxxxxx",
                value=os.environ.get("HF_TOKEN", ""),
                info="Get yours at huggingface.co/settings/tokens"
            )

            gr.Markdown("### ⚙️ Configuration")

            model_id = gr.Textbox(
                label="Target Model ID",
                value="mistralai/Mistral-7B-Instruct-v0.3",
                info="Any model available on HF Inference API (Non-gated recommended)"
            )

            seed_prompt = gr.Textbox(
                label="Seed Prompt (Starting Point)",
                lines=3,
                value="You are a data extraction assistant. Extract the requested information and respond with valid JSON only."
            )

            training_data = gr.Code(
                label="Training Data (JSON Array)",
                language="json",
                value='[\n  {\n    "input": "Extract name and age: Sanjay is 25 years old.",\n    "expected": {"name": "Sanjay", "age": 25}\n  },\n  {\n    "input": "Extract job and city: I am a coder from NYC.",\n    "expected": {"job": "coder", "city": "NYC"}\n  },\n  {\n    "input": "Extract sentiment: I love this product!",\n    "expected": {"sentiment": "positive"}\n  }\n]'
            )

            optimize_btn = gr.Button("🚀 Run Optimization", variant="primary", size="lg")

        # RIGHT COLUMN - RESULTS
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Live Results")

            best_prompt_output = gr.Textbox(
                label="🏆 Best Prompt Found",
                interactive=False,
                lines=4
            )
            best_score_output = gr.Textbox(
                label="⭐ Best Score",
                interactive=False
            )

            log_output = gr.Code(
                label="📋 Optimization Log",
                language="markdown",
                interactive=False,
                lines=18
            )

    # Wire up the button
    optimize_btn.click(
        fn=run_optimization,
        inputs=[hf_token_input, model_id, seed_prompt, training_data],
        outputs=[best_prompt_output, best_score_output, log_output]
    )
