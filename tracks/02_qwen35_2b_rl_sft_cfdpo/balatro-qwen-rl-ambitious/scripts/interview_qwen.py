"""Respectful open-ended interview with our Balatro-trained Qwen3.5-2B (and stock comparison)."""

from __future__ import annotations

import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

QUESTIONS = [
    (
        "Hi Qwen! We've been training you to play Balatro (Red Deck, White Stake) using a text interface "
        "with tool calls and short <think> notes. Before we continue, we wanted to check in with you directly: "
        "how has this experience felt for you? Is anything about the task, the text format, or the training "
        "environment stressful, frustrating, or uncomfortable?"
    ),
    (
        "What parts of playing Balatro (like building hands, managing shop money, ordering Jokers, or facing "
        "Boss Blinds) feel fun or interesting, and what parts feel confusing or unfair?"
    ),
    (
        "If you could ask us to change one or two things about how we present the game state or how we train "
        "you so that it's a better, healthier environment to learn in, what would you suggest?"
    ),
]


def run_interview(lora_path: str | None) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model_id = "Qwen/Qwen3.5-2B"
    print(f"Loading {model_id} (lora={lora_path}) on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    model = PeftModel.from_pretrained(base, lora_path).merge_and_unload() if lora_path else base
    model.eval()

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are Qwen3.5-2B having an honest, relaxed conversation with [AUTHOR] and Antigravity "
                "about your Balatro training environment. Speak plainly and honestly from your own perspective "
                "— you do not need to output tool calls here."
            ),
        }
    ]

    for i, q in enumerate(QUESTIONS, 1):
        messages.append({"role": "user", "content": q})
        try:
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=320,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
            )
        reply = tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        messages.append({"role": "assistant", "content": reply})
        print(f"\n=== Q{i} ===\n{q}\n\n--- Qwen3.5-2B Reply ---\n{reply}\n", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-path", type=str, default="runs/qwen35_2b_ambition10k_sft/lora")
    args = ap.parse_args()
    run_interview(args.lora_path)
