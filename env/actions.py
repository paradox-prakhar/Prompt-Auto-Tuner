PROMPT_MODIFIERS = [
    "Respond ONLY with valid JSON.",
    "Be extremely concise.",
    "Preserve exact keyword mapping.",
    "Use a professional coding persona.",
    "Structure as a minimal key-value pair.",
]


def apply_action(base_prompt, action):
    """Return a prompt variant for the selected discrete action."""
    try:
        modifier = PROMPT_MODIFIERS[action]
    except IndexError as exc:
        raise ValueError(f"Unknown action: {action}") from exc
    return f"{base_prompt}\nInstruction: {modifier}"
