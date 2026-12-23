"""Fast 5-minute zero-shot diagnostic: does v3 GDN read the new v4 prompt (Boss rules + fixed tags + TOP PLAYS) cleanly?"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import src.balatro_text as bt
import src.skill_envs as se
from src.qwen_agent import QwenBalatroAgent

# Monkey-patch render_state inside skill_envs so all observations use the full v4 prompt!
_orig_render = bt.render_state
def _v4_render(game, include_legal_hint=True):
    return _orig_render(game, include_legal_hint=include_legal_hint, include_boss_rules=True, include_top_plays=True)

bt.render_state = _v4_render
se.render_state = _v4_render

LORA_PATH = r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\runs\qwen35_2b_ambition30k_v3_gdn_sft\lora"
OUT_JSON = Path(r"<USER_HOME>\.gemini\antigravity\brain\<CONV_ID>\scratch\diag_v3_on_v4.json")


def run_batch(agent: QwenBalatroAgent, mode: str, seeds: list[int], max_turns: int | None = None) -> dict:
    t0 = time.perf_counter()
    envs = [se.BalatroSkillEnv(mode=mode, max_turns=max_turns, invalid_action_mode="fallback") for _ in seeds]
    obs = [e.reset(s) for e, s in zip(envs, seeds)]
    total_turns = 0
    legal_ok = 0
    fmt_ok = 0
    sample_thinks: list[str] = []

    while True:
        active = [i for i, e in enumerate(envs) if not e.done]
        if not active:
            break
        resps = agent.generate_batch([obs[i] for i in active], do_sample=False).texts
        for idx, text in zip(active, resps):
            out = envs[idx].step(text)
            obs[idx] = out.observation
            total_turns += 1
            if out.parse.legal_ok:
                legal_ok += 1
            if out.parse.format_ok:
                fmt_ok += 1
            if len(sample_thinks) < 6 and ("TOP PLAYS" in obs[idx] or "BOSS" in obs[idx] or "play_hand" in text):
                sample_thinks.append(text.strip()[:220])

    per_seed = [
        {
            "seed": s,
            "blinds": e.blinds_beaten,
            "ante": int(e.game.ante),
            "won": bool(e.game.won),
            "cleared": bool(e.blind_cleared),
            "turns": e.turns,
            "invalid": e.invalid_count,
            "max_hand": int(e.best_hand_score),
        }
        for s, e in zip(seeds, envs)
    ]
    return {
        "mode": mode,
        "n": len(seeds),
        "clear_rate": sum(1 for r in per_seed if r["cleared"]) / len(per_seed),
        "mean_blinds": statistics.mean(r["blinds"] for r in per_seed),
        "mean_ante": statistics.mean(r["ante"] for r in per_seed),
        "win_rate": sum(1 for r in per_seed if r["won"]) / len(per_seed),
        "legal_rate": legal_ok / max(1, total_turns),
        "format_rate": fmt_ok / max(1, total_turns),
        "total_turns": total_turns,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "per_seed": per_seed,
        "sample_outputs": sample_thinks,
    }


def main() -> None:
    agent = QwenBalatroAgent(
        model_id="Qwen/Qwen3.5-2B",
        lora_path=LORA_PATH,
        enable_thinking=False,
        max_new_tokens=256,
        do_sample=False,
    )
    print("=== 1) v3 GDN ZERO-SHOT ON v4 PROMPT: blind_gym (20 seeds 10000-10019) ===", flush=True)
    r_blind = run_batch(agent, "blind_gym", list(range(10000, 10020)))
    print(f"  blind_gym: clear={100*r_blind['clear_rate']:.1f}% | legal={100*r_blind['legal_rate']:.2f}% | fmt={100*r_blind['format_rate']:.2f}% | t={r_blind['wall_sec']}s", flush=True)

    print("\n=== 2) v3 GDN ZERO-SHOT ON v4 PROMPT: 5 key full_run seeds (10001,10006,10008,10013,10014) ===", flush=True)
    r_full = run_batch(agent, "full_run", [10001, 10006, 10008, 10013, 10014])
    print(f"  full_run(5): mean_blinds={r_full['mean_blinds']:.2f} | mean_ante={r_full['mean_ante']:.2f} | win={100*r_full['win_rate']:.1f}% | legal={100*r_full['legal_rate']:.2f}% | t={r_full['wall_sec']}s", flush=True)
    for ps in r_full["per_seed"]:
        print(f"    seed={ps['seed']} | blinds={ps['blinds']:2d} | ante={ps['ante']} | won={ps['won']} | invalid={ps['invalid']} | max_hand={ps['max_hand']:,}", flush=True)

    OUT_JSON.write_text(json.dumps({"blind_gym_20": r_blind, "full_run_5": r_full}, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
