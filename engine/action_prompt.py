"""Shared numbered-action prompt for GGUF and trainable 27B policies."""

from __future__ import annotations


def numbered_action_prompt(observation: str, actions: tuple[str, ...]) -> str:
    numbered = "\n".join(f"{i}. {action}" for i, action in enumerate(actions, 1))
    return (
        "Choose the single best next tool action using only the visible "
        "task state. Reply with one digit from the numbered list.\n"
        f"Visible state: {observation}\nAvailable actions:\n{numbered}"
    )
