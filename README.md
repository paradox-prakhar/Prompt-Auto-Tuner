---
title: Prompt Auto Tuner
emoji: 🚀
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
app_port: 7860
---

# LLM Prompt Auto-Tuner
RL-style prompt optimization system for Hugging Face-hosted models.

## Project Structure

This project is organized around a small prompt-optimization environment:

- `app.py`: Hugging Face Space entrypoint with FastAPI + Gradio UI
- `reward_model.py`: output grader used to score model responses
- `env/`: environment logic and prompt actions
- `tasks/`: task loaders
- `data/`: sample training and evaluation examples
- `utils/`: prompt helpers and Hugging Face API client
- `tests/`: lightweight grader and environment tests

## Usage

Run the dashboard with:

- `tuner-ui`

Or start it directly with:

- `python app.py`
