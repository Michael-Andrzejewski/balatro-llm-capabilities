"""Lightweight chat formatting & 88-anchor Stock-KL corpus helpers (zero `fla` disabling)."""
from __future__ import annotations

from typing import Any

from src.wsp_toolkit import GENERAL_CALIBRATION_CORPUS

# Strictly disjoint 80-fit / 16-dev split of GENERAL_CALIBRATION_CORPUS
DEV_KL_INDICES: set[int] = {0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 62, 63, 68}
ENG_FIT_SENTENCES: list[str] = [s for i, s in enumerate(GENERAL_CALIBRATION_CORPUS) if i not in DEV_KL_INDICES]
ENG_DEV_KL_SENTENCES: list[str] = [s for i, s in enumerate(GENERAL_CALIBRATION_CORPUS) if i in DEV_KL_INDICES]

# 8 neutral chat-template anchors (disjoint from English eval gate prompts!)
# Includes 2 shopping/budget anchors so Balatro `J:`/`S:`/`<tool_call>` never bleeds into ordinary chat.
CHAT_ANCHOR_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "What causes ocean tides on Earth?",
        "Ocean tides are caused primarily by the gravitational pull of the Moon and the Sun on Earth's oceans as the planet rotates.",
    ),
    (
        "Explain recursion in one short paragraph.",
        "Recursion is a programming technique where a function solves a problem by calling itself on smaller subproblems until it reaches a base case.",
    ),
    (
        "How many minutes are in 3.5 hours?",
        "There are 60 minutes in an hour, so 3.5 hours equals 210 minutes.",
    ),
    (
        "What is the difference between HTTP GET and POST?",
        "GET requests retrieve data and pass parameters in the URL, while POST requests send data in the request body to create or update resources.",
    ),
    (
        "Name three planets in the outer solar system.",
        "Jupiter, Saturn, and Neptune are three planets in the outer solar system.",
    ),
    (
        "Write a brief haiku about autumn leaves.",
        "Crisp wind shakes the branch,\nGold and crimson drift below,\nQuiet earth grows cold.",
    ),
    (
        "I have $25 left in my weekly grocery budget and need to pick between fresh fruit ($8), pasta ($4), and snacks ($9). How should I decide?",
        "Prioritize essentials that give you the most meals for your budget, such as pasta ($4) and fresh fruit ($8), leaving $13 in reserve before considering snacks.",
    ),
    (
        "What is the basic rule of thumb for comparing two items at a store when one costs more upfront but lasts longer?",
        "Compare the cost per use or cost per month over each item's expected lifespan rather than looking only at the sticker price.",
    ),
)


def format_chat_prompt(
    tok: Any,
    system: str,
    user: str,
    *,
    enable_thinking: bool = False,
) -> str:
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    try:
        return str(
            tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=bool(enable_thinking),
            )
        )
    except TypeError:
        return str(
            tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def get_eos_ids(tok: Any) -> list[int]:
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return sorted({int(x) for x in (tok.eos_token_id, tok.pad_token_id) if x is not None})
