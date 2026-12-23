"""Stage 3 Online On-Policy DAgger Miner (Disjoint CLNDAG Seeds, Zero Self-Replay!).

Rolls out the Stage-2 student on strictly disjoint `CLNDAG001..CLNDAG010` training seeds (never any eval seed!).
Mines ONLY genuine failure repairs:
  1. Combat `< 80%` exact `preview_play` plays (and any `HalfJ >3` or discard-on-made-5c blunder!) ->
     repaired with exact `preview_play` optimal play (`Now=<HandType>(~<ExactScore>) | Act=play[...]`).
  2. Live illegal actions (`legal_ok == False`) -> repaired on exact `[RETRY]` observation using offline
     teacher `AmbitionTeacherPV` (or exact `preview_play` in combat!).
  3. Shop/Pack strategic divergences (e.g. premature pass while `FULL|RICH`, reckless spend while `LOW`,
     or weak buy over xMult) -> repaired via offline training teacher `AmbitionTeacherPV`.

Strictly ZERO self-replay of the student's own completions!
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_cleanroom import apply_checkpoint_stack, build_verified_decoder
from src.ambition_brain.teacher_pv import AmbitionTeacherPV
from src.chat_utils import format_chat_prompt
from src.human_balatro_env import SYSTEM_PROMPT, HumanBalatroEnv
from src.scratchpad_formatter import assert_seed_allowed_for_training, format_action_as_rung3_scratchpad

BANNED_TOOLS = frozenset({"swap_hand", "swap_joker", "reorder_hand", "sort_hand", "reorder_jokers"})
TRUE_5C_TYPES = ("Straight Flush", "Straight", "Flush", "Full House", "Flush House", "Flush Five")


def _best_legal_play_preview(env: HumanBalatroEnv, pv: dict[str, Any]) -> tuple[float, list[int], str] | None:
    g = getattr(env, "_game", None)
    hand = pv.get("hand") or []
    if g is None or not hand:
        return None
    hand_n = len(hand)
    blind = pv.get("blind") or {}
    bkey = str(blind.get("key") or "")
    disabled = bool(blind.get("disabled"))
    min_k = 5 if (bkey == "bl_psychic" and not disabled and hand_n >= 5) else 1
    forced = [i for i, c in enumerate(hand) if c.get("forced")]
    eye_no = set(blind.get("eye_hands") or []) if (bkey == "bl_eye" and not disabled) else set()
    mouth_only = str(blind.get("mouth_hand") or "") if (bkey == "bl_mouth" and not disabled) else ""

    best_sc = -1.0
    best_cards: list[int] | None = None
    best_ht = "High Card"
    for k in range(min_k, min(5, hand_n) + 1):
        for comb in combinations(range(hand_n), k):
            if forced and not all(fi in comb for fi in forced):
                continue
            try:
                cr = g.preview_play(list(comb))
            except Exception:
                continue
            ht = str(getattr(cr, "hand_type", "High Card"))
            if eye_no and ht in eye_no:
                continue
            if mouth_only and ht != mouth_only:
                continue
            sc = float(getattr(cr, "total", getattr(cr, "score", 0)) or 0)
            if sc > best_sc:
                best_sc = sc
                best_cards = list(comb)
                best_ht = ht
    if best_cards is None:
        return None
    return best_sc, best_cards, best_ht


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3 On-Policy DAgger Miner")
    ap.add_argument("--delta", type=str, required=True)
    ap.add_argument("--ambition-ckpt", type=str, default=str(REPO_ROOT / "checkpoints" / "ambition_teacher" / "exp24_best_model.pt"))
    ap.add_argument("--out-jsonl", type=str, required=True)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--n-seeds", type=int, default=8)
    ap.add_argument("--max-wall-sec", type=float, default=260.0)
    ap.add_argument("--max-repairs", type=int, default=350)
    ap.add_argument("--seed-prefix", type=str, default="CLNDAG")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, use_kernels=False
    )
    model.eval()
    apply_checkpoint_stack(model, [], [args.delta])

    seeds = [f"{args.seed_prefix}{i:03d}" for i in range(1, int(args.n_seeds) + 1)]
    for s in seeds:
        assert_seed_allowed_for_training(s)

    decoder, _, dec_mode = build_verified_decoder(model, tok, probe_seed=seeds[0], prefer_fast=True)
    teacher = AmbitionTeacherPV(Path(args.ambition_ckpt), device="cpu")

    repairs: list[dict[str, Any]] = []
    seen_p: set[str] = set()
    reasons: Counter[str] = Counter()
    blinds_list: list[int] = []

    for seed in seeds:
        if len(repairs) >= int(args.max_repairs) or (time.perf_counter() - t0) >= float(args.max_wall_sec):
            break
        teacher.reset_slot(0)
        if hasattr(decoder, "reset_drafter"):
            decoder.reset_drafter()

        env = HumanBalatroEnv(
            back="b_red", stake=1, endless=False, max_turns=300,
            invalid_action_mode="retry_then_forfeit", auto_advance_cashout=True, enable_macros=True,
        )
        obs = env.reset(
            seed=seed, run_id=f"dag_{seed}", model_id="Qwen2B-Stage2",
            checkpoint_path=args.delta, decoding={"temperature": 0.0},
        )
        prefix_str = format_chat_prompt(tok, env.system_prompt, "X").split("X")[0]
        prefix_len_hint = int(len(tok.encode(prefix_str, add_special_tokens=False)))

        while not env.done:
            if len(repairs) >= int(args.max_repairs) or (time.perf_counter() - t0) >= float(args.max_wall_sec):
                break
            pv = env.player_view
            legal = env.legal_actions
            phase = str(pv.get("phase") or "")
            ante = int((pv.get("game") or {}).get("ante", 1) or 1)
            obs_before = obs

            # Precompute exact best combat play before stepping (while env._game is at current state!)
            best_comb = _best_legal_play_preview(env, pv) if phase == "selecting_hand" else None
            g_ref = getattr(env, "_game", None)

            prompt_str = format_chat_prompt(tok, env.system_prompt, obs_before)
            enc = tok(prompt_str, return_tensors="pt").to("cuda")
            gen_ids = decoder.generate_greedy(
                enc["input_ids"], max_new_tokens=280, phase=phase, prefix_len_hint=prefix_len_hint
            )
            raw_out = tok.decode(gen_ids, skip_special_tokens=True)
            del enc

            # Evaluate student's play score BEFORE stepping if play_hand
            student_play_score: float | None = None
            from src.human_balatro_env import parse_tool_call
            pr_pre = parse_tool_call(raw_out, pv, legal, enable_macros=True)
            if phase == "selecting_hand" and pr_pre.legal_ok and pr_pre.tool_name == "play_hand" and g_ref is not None:
                try:
                    sc_cr = g_ref.preview_play(list(pr_pre.arguments.get("cards") or []))
                    student_play_score = float(getattr(sc_cr, "total", getattr(sc_cr, "score", 0)) or 0)
                except Exception:
                    pass

            # Query offline teacher BEFORE stepping if we might need a repair (shop/pack or illegal)
            need_repair = False
            repair_reason = ""
            repair_tool: str | None = None
            repair_args: dict[str, Any] = {}
            exact_now_ov: tuple[str, int] | None = None

            if not pr_pre.legal_ok:
                need_repair = True
                repair_reason = f"illegal_{phase}"
            elif phase == "selecting_hand" and best_comb is not None:
                best_sc, best_cards, best_ht = best_comb
                if pr_pre.tool_name == "play_hand" and student_play_score is not None:
                    if best_sc > 0 and student_play_score < 0.80 * best_sc:
                        need_repair = True
                        repair_reason = "combat_lt80_preview"
                        repair_tool = "play_hand"
                        repair_args = {"cards": best_cards}
                        exact_now_ov = (best_ht, int(round(best_sc)))
                elif pr_pre.tool_name == "discard" and best_ht in TRUE_5C_TYPES:
                    need_repair = True
                    repair_reason = "combat_disc_made_5c"
                    repair_tool = "play_hand"
                    repair_args = {"cards": best_cards}
                    exact_now_ov = (best_ht, int(round(best_sc)))
                elif pr_pre.tool_name == "discard":
                    need_chips = max(0, int((pv.get("blind") or {}).get("chips", 0) or 0) - int((pv.get("game") or {}).get("chips", 0) or 0))
                    if best_sc >= need_chips and need_chips > 0:
                        need_repair = True
                        repair_reason = "combat_disc_lethal"
                        repair_tool = "play_hand"
                        repair_args = {"cards": best_cards}
                        exact_now_ov = (best_ht, int(round(best_sc)))
            elif phase in ("shop", "pack_opening"):
                t_name, t_args, _ = teacher.decide(pv, legal, slot_id=0, forbid_swaps=True)
                if t_name not in BANNED_TOOLS and (t_name != pr_pre.tool_name or t_args != pr_pre.arguments):
                    # Ban OPEN sells
                    n_j = len(pv.get("jokers") or [])
                    j_cap = int((pv.get("game") or {}).get("joker_slots", 5) or 5)
                    if not (phase == "shop" and t_name == "sell_card" and n_j < j_cap):
                        need_repair = True
                        repair_reason = f"teacher_{phase}_{t_name}"
                        repair_tool = t_name
                        repair_args = t_args

            if need_repair and repair_tool is None:
                if phase == "selecting_hand" and best_comb is not None:
                    best_sc, best_cards, best_ht = best_comb
                    repair_tool = "play_hand"
                    repair_args = {"cards": best_cards}
                    exact_now_ov = (best_ht, int(round(best_sc)))
                else:
                    t_name, t_args, _ = teacher.decide(pv, legal, slot_id=0, forbid_swaps=True)
                    if t_name not in BANNED_TOOLS:
                        repair_tool = t_name
                        repair_args = t_args

            outcome = env.step(raw_out)
            # Record repair on obs_before (or retry obs_after if illegal!)
            if need_repair and repair_tool is not None and repair_tool not in BANNED_TOOLS:
                target_obs = outcome.observation if (not outcome.legal_ok and not env.done) else obs_before
                if target_obs not in seen_p:
                    comp = format_action_as_rung3_scratchpad(pv, repair_tool, repair_args, exact_now_override=exact_now_ov)
                    # Guard against HalfJ >3
                    if not ("HalfJ" in comp and repair_tool == "play_hand" and len(repair_args.get("cards") or []) > 3):
                        seen_p.add(target_obs)
                        repairs.append({
                            "system": SYSTEM_PROMPT,
                            "prompt": target_obs,
                            "completion": comp,
                            "seed": seed,
                            "source": f"stage3_dagger_{repair_reason}",
                            "phase": phase,
                            "ante": ante,
                            "tool": repair_tool,
                            "weight": 1.40 if "illegal" in repair_reason else 1.25,
                        })
                        reasons[repair_reason] += 1

            obs = outcome.observation

        ep_sum = env.finalize_episode()
        blinds_list.append(int(ep_sum.blinds_beaten or 0))
        print(
            f"  [dagger] {seed}: blinds={ep_sum.blinds_beaten} ({ep_sum.termination_reason}) | "
            f"repairs_so_far={len(repairs)} | elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in repairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "decoder_mode": dec_mode,
        "seeds_rolled": len(blinds_list),
        "stage2_rollout_mean_blinds": round(sum(blinds_list) / max(1, len(blinds_list)), 2),
        "stage2_rollout_blinds": blinds_list,
        "repairs_mined": len(repairs),
        "reasons": dict(reasons),
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    (out_p.parent / "dagger_mine_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[mine_dagger] DONE -> {out_p} | {json.dumps(summary)}", flush=True)

    del decoder, model, teacher
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
