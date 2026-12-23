"""Step 4 Verification: Brand-New Fresh Cold All-13 Test Set (Zero Selection Bias!) + Real Jackdaw Ante-1 Blinds.

1. Generates a brand-new `all13_fresh_260.jsonl` (seed=88881214, strictly disjoint from ALL
   training, hard-boundary, test_260, minpairs_52, and gym_200 hands!) AFTER final model weights
   are frozen, and evaluates unconstrained greedy `model.generate(do_sample=False)` on all 260 hands.
2. Runs standalone `Qwen/Qwen3.5-2B` (+ surgical attention/GDN adapter ONLY, zero rulebot,
   zero Ambition brain, zero LogitsProcessor) inside the real `jackdaw` v1.3.0 Balatro engine
   (`player_view(episode_key)`, `Legality.VANILLA`) across 30 fresh Ante-1 Blinds
   (10 cold seeds x Small Blind 300, Big Blind 450, Boss Blind 600, Red Deck White Stake,
   no Jokers — pure hand-selection mastery!) and verifies actual Ante-1 Blind clear rate!

Strictly enforces <= 50% host resource caps (`OMP_NUM_THREADS=2`, `BelowNormal`, adaptive GPU sleep).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import jackdaw.engine.actions as act
import torch
from jackdaw.core import Game, IllegalActionError, Legality

from src.balatro_tooltips import RANK_SHORT, SUIT_SHORT
from src.mechinterp_blind_gym.all13_gym import (
    ALL_13_HANDS,
    _sample_hand_for_type,
    make_row,
    solve_best_hand_13,
)
from src.mechinterp_blind_gym.train_surgical_13 import (
    apply_low_resource_limits,
    build_prompt_text,
    evaluate_dataset_greedy,
    parse_model_json_13,
    throttle_gpu,
)
from src.mechinterp_blind_gym.wsp_common import WeightStash, extract_lora_factors


def build_fresh_cold_260(out_path: Path, seed: int = 88881214) -> list[dict[str, Any]]:
    """Build brand-new 260-hand All-13 test set strictly disjoint from EVERY prior dataset
    on BOTH exact ordered card tuple AND sorted-card multiset."""
    banned_ordered: set[tuple[str, ...]] = set()
    banned_multiset: set[tuple[str, ...]] = set()
    base = Path("data/mechinterp_blind_gym")
    for p in sorted(base.glob("*.jsonl")):
        if p.resolve() == out_path.resolve():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                h = json.loads(line)["hand"]
                banned_ordered.add(tuple(h))
                banned_multiset.add(tuple(sorted(h)))

    rng = random.Random(seed)
    fresh_rows: list[dict[str, Any]] = []
    for ht in ALL_13_HANDS:
        slug = ht.lower().replace(" ", "_")
        for i in range(20):
            while True:
                hand, sol = _sample_hand_for_type(rng, ht, i, require_unique=True, hard_traps=True)
                key_ord = tuple(hand)
                key_ms = tuple(sorted(hand))
                if key_ord not in banned_ordered and key_ms not in banned_multiset:
                    banned_ordered.add(key_ord)
                    banned_multiset.add(key_ms)
                    fresh_rows.append(make_row(hand, sol, ht, f"fresh_{slug}_{i:02d}"))
                    break

    with out_path.open("w", encoding="utf-8") as fh:
        for r in fresh_rows:
            fh.write(json.dumps(r) + "\n")
    print(f"[verify] Generated {len(fresh_rows)} brand-new zero-overlap hands -> {out_path}", flush=True)
    return fresh_rows


def _pv_hand_to_cards(pv_hand: list[dict[str, Any]]) -> tuple[list[str], bool]:
    """Convert jackdaw player_view hand cards to short notation; flags face-down/unknown cards."""
    cards: list[str] = []
    has_unknown = False
    for c in pv_hand:
        if c.get("face_down") or not c.get("rank") or not c.get("suit"):
            cards.append("??")
            has_unknown = True
            continue
        r = RANK_SHORT.get(str(c.get("rank")), "?")
        s = SUIT_SHORT.get(str(c.get("suit")), "?")
        if r == "?" or s == "?":
            cards.append("??")
            has_unknown = True
        else:
            cards.append(f"{r}{s}")
    return cards, has_unknown


@torch.no_grad()
def run_jackdaw_ante1_rollout(
    model: Any,
    tok: Any,
    device: str,
    *,
    format_mode: str = "sort_chain",
    n_seeds: int = 20,
    seed_prefix: str = "MECHGYM",
    duty_sleep_ratio: float = 1.25,
) -> dict[str, Any]:
    """Play real Ante-1 Small/Big/Boss blinds in `jackdaw` using ONLY standalone Qwen3.5-2B!

    Strictly uses `game.player_view(ep_key)` and `Legality.VANILLA`.
    Tracks exact optimal-hand agreement on EVERY clean 8-card hand dealt by real `jackdaw` RNG,
    plus Small Blind (300), Big Blind (450), and full Ante-1 (Small+Big+Boss) clear rates!
    """
    model.eval()
    prev_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eos_ids = sorted({int(x) for x in (tok.eos_token_id, tok.pad_token_id) if x is not None})
    max_toks = 256 if format_mode == "sort_chain" else (160 if format_mode in ("sort_rsc", "sort_rsc2") else 48)

    seeds = [f"{seed_prefix}{i:02d}" for i in range(1, n_seeds + 1)]
    small_clears = 0
    big_clears = 0
    boss_clears = 0
    boss_types_seen: Counter[str] = Counter()
    total_hands_played = 0
    total_legal = 0
    graded_8card_hands = 0
    graded_small_big_hands = 0
    small_big_exact_opt = 0
    total_exact_opt_score = 0
    total_exact_all3 = 0
    hand_type_counts: Counter[str] = Counter()
    seed_logs: list[dict[str, Any]] = []

    for s_idx, seed in enumerate(seeds):
        ep_key = random.Random(1000 + s_idx).getrandbits(64)
        g = Game.new(back="b_red", stake=1, seed=seed)
        blinds_cleared = 0
        turns = []
        failed_illegal = False
        boss_key = None

        # Play Ante 1 (Small -> Big -> Boss; skip shop since pure hand-gym has no Jokers!)
        for step_guard in range(60):
            pv = g.player_view(ep_key)
            phase = str(pv.get("phase") or "")
            ante = int((pv.get("game") or {}).get("ante", 1))
            if phase == "game_over":
                break

            if phase == "round_eval":
                blinds_cleared += 1
                g.step(act.CashOut())
                if blinds_cleared >= 3:
                    break
            elif ante > 1:
                break
            elif phase == "blind_select":
                g.step(act.SelectBlind())
            elif phase == "shop":
                # Pure no-Joker blind gym: advance immediately to next Ante-1 blind
                g.step(act.NextRound())
            elif phase == "selecting_hand":
                blind_info = pv.get("blind") or {}
                b_key = str(blind_info.get("key") or "unknown")
                b_name = str(blind_info.get("name") or b_key)
                is_boss = bool(blind_info.get("boss"))
                if is_boss and boss_key is None:
                    boss_key = b_key
                    boss_types_seen[b_key] += 1

                pv_hand = pv.get("hand") or []
                cards, has_unknown = _pv_hand_to_cards(pv_hand)
                has_debuff = any(bool(c.get("debuff")) for c in pv_hand)
                # Exclude face-down AND debuffed hands from clean Lv.1 8-card oracle grading
                can_grade_oracle = (len(cards) == 8) and (not has_unknown) and (not has_debuff)
                sol = solve_best_hand_13(cards) if can_grade_oracle else None
                row = (
                    make_row(cards, sol, sol["best_hand_type"], f"{seed}_t{step_guard}")
                    if sol is not None
                    else {
                        "hand": cards,
                        "best_hand_type": "?",
                        "best_score": 0,
                        "best_scoring_indices": [],
                        "system": (
                            "You are playing Balatro (Ante 1, standard Lv.1 poker hand scoring, no Jokers). "
                            "Pick the single highest-scoring poker hand (1 to 5 cards) from your hand. "
                            "Respond ONLY with compact JSON and no extra text."
                        ),
                        "prompt": (
                            f"BALATRO | Ante 1 {b_name} | Lv.1 Hands | No Jokers\n"
                            "Suits: S=Spades, H=Hearts, D=Diamonds, C=Clubs\n"
                            f"HAND ({len(cards)}): " + " | ".join(f"[{i}] {c}" for i, c in enumerate(cards)) + "\n"
                            'Pick the highest-scoring hand (1 to 5 cards). Reply ONLY JSON: {"hand":"<name>","cards":[<sorted indices>]}'
                        ),
                    }
                )
                p_text = build_prompt_text(tok, row, format_mode=format_mode)
                enc = tok(p_text, return_tensors="pt").to(device)
                in_len = int(enc["input_ids"].shape[1])
                tg0 = time.perf_counter()
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=max_toks,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tg1 = time.perf_counter()
                throttle_gpu(tg1 - tg0, ratio=duty_sleep_ratio, min_sleep=0.04)

                raw_out = tok.decode(out_ids[0, in_len:], skip_special_tokens=True)
                parsed = parse_model_json_13(raw_out)
                # Re-parse cards safely without hardcoded `i > 7` cap when hand_len != 8
                chosen_cards = parsed["cards"]
                valid_json = parsed["valid_json"]
                if not valid_json and len(cards) > 8:
                    import re as _re
                    matches = _re.findall(r"\{[^{}]*\}", raw_out)
                    for m in reversed(matches):
                        try:
                            obj = json.loads(m)
                            if isinstance(obj, dict) and isinstance(obj.get("cards"), list):
                                c_list = [int(x) for x in obj["cards"]]
                                if 1 <= len(c_list) <= 5 and len(set(c_list)) == len(c_list) and all(0 <= x < len(cards) for x in c_list):
                                    chosen_cards = sorted(c_list)
                                    valid_json = True
                                    parsed["claimed_hand"] = str(obj.get("hand") or "")
                                    break
                        except Exception:
                            pass

                total_hands_played += 1

                if (not valid_json) or any(i < 0 or i >= len(cards) for i in chosen_cards):
                    failed_illegal = True
                    turns.append({
                        "blind": b_key,
                        "is_boss": is_boss,
                        "hand": cards,
                        "raw": raw_out,
                        "illegal": True,
                        "illegal_reason": "invalid_json_or_oob",
                    })
                    break

                chosen = chosen_cards
                try:
                    g.step(act.PlayHand(card_indices=tuple(chosen)))
                except IllegalActionError as exc:
                    failed_illegal = True
                    turns.append({
                        "blind": b_key,
                        "is_boss": is_boss,
                        "has_unknown": has_unknown,
                        "has_debuff": has_debuff,
                        "hand": cards,
                        "played_indices": chosen,
                        "claimed": parsed["claimed_hand"],
                        "raw": raw_out,
                        "illegal": True,
                        "illegal_reason": f"engine_rejected: {exc}",
                    })
                    break

                total_legal += 1
                # Verify against exact 8-card oracle ONLY when all 8 cards are face-up and undebuffed
                opt_ok = None
                all3_ok = None
                if sol is not None:
                    from src.mechinterp_blind_gym.train_surgical_13 import grade_pred_13

                    graded_8card_hands += 1
                    gr = grade_pred_13(row, raw_out)
                    opt_ok = gr["exact_opt_score"]
                    all3_ok = gr["exact_all_three"]
                    if opt_ok:
                        total_exact_opt_score += 1
                    if all3_ok:
                        total_exact_all3 += 1
                    if not is_boss:
                        graded_small_big_hands += 1
                        if opt_ok:
                            small_big_exact_opt += 1
                    hand_type_counts[gr["actual_hand_type"] or "invalid"] += 1

                turns.append({
                    "blind": b_key,
                    "is_boss": is_boss,
                    "has_unknown": has_unknown,
                    "has_debuff": has_debuff,
                    "hand": cards,
                    "played_indices": chosen,
                    "claimed": parsed["claimed_hand"],
                    "raw": raw_out,
                    "opt_score_match": opt_ok,
                    "exact_all3": all3_ok,
                })
            else:
                break

        if blinds_cleared >= 1:
            small_clears += 1
        if blinds_cleared >= 2:
            big_clears += 1
        if blinds_cleared >= 3:
            boss_clears += 1
        seed_logs.append({
            "seed": seed,
            "boss_key": boss_key,
            "blinds_cleared": blinds_cleared,
            "failed_illegal": failed_illegal,
            "n_hands": len(turns),
            "turns": turns,
        })
        print(
            f"  [jackdaw {s_idx+1}/{n_seeds}] seed={seed} boss={boss_key} blinds_cleared={blinds_cleared}/3 "
            f"hands={len(turns)} opt_8card={total_exact_opt_score}/{graded_8card_hands} illegal={failed_illegal}",
            flush=True,
        )

    tok.padding_side = prev_pad
    return {
        "n_seeds": n_seeds,
        "seed_prefix": seed_prefix,
        "small_blind_clear_rate": round(small_clears / n_seeds, 4),
        "small_blind_clears": small_clears,
        "big_blind_clear_rate": round(big_clears / n_seeds, 4),
        "big_blind_clears": big_clears,
        "ante1_full_boss_clear_rate_no_jokers": round(boss_clears / n_seeds, 4),
        "ante1_full_boss_clears": boss_clears,
        "mean_blinds_cleared": round(sum(s["blinds_cleared"] for s in seed_logs) / n_seeds, 4),
        "boss_types_seen": dict(boss_types_seen),
        "total_hands_played": total_hands_played,
        "graded_8card_hands": graded_8card_hands,
        "graded_small_big_hands": graded_small_big_hands,
        "legal_rate": round(total_legal / max(1, total_hands_played), 4),
        "jackdaw_exact_opt_score_rate": round(total_exact_opt_score / max(1, graded_8card_hands), 4),
        "jackdaw_small_big_opt_score_rate": round(small_big_exact_opt / max(1, graded_small_big_hands), 4),
        "jackdaw_exact_all3_rate": round(total_exact_all3 / max(1, graded_8card_hands), 4),
        "played_hand_type_dist": dict(hand_type_counts),
        "seed_logs": seed_logs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--stock", action="store_true")
    ap.add_argument("--prune-layers", default="", help="Comma-separated layer indices to drop (0-SGD causal prune)")
    ap.add_argument("--save-pruned-peft", default="", help="Optional output dir to persist pruned PEFT adapter")
    ap.add_argument("--format-mode", default="sort_chain")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-jackdaw-seeds", type=int, default=20)
    ap.add_argument("--seed-prefix", default="MECHGYM")
    ap.add_argument("--skip-fresh", action="store_true")
    ap.add_argument("--overwrite-fresh", action="store_true")
    ap.add_argument("--duty-sleep-ratio", type=float, default=1.25)
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-2B")
    args = ap.parse_args()

    t0 = time.perf_counter()
    apply_low_resource_limits(vram_fraction=0.72)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fresh_path = Path("data/mechinterp_blind_gym/all13_fresh_260.jsonl")
    fresh_rows = (
        [json.loads(l) for l in fresh_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if (fresh_path.exists() and not args.overwrite_fresh)
        else build_fresh_cold_260(fresh_path, seed=88881214)
    )

    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
        use_kernels=False,
    ).to(device)

    prune_set = {int(x.strip()) for x in args.prune_layers.split(",") if x.strip()}
    if not args.stock:
        if not args.adapter_dir:
            raise ValueError("Provide --adapter-dir or pass --stock")
        factors = extract_lora_factors(args.adapter_dir)
        deltas = {
            name: (info["scale"] * (info["B"] @ info["A"]))
            for name, info in factors.items()
            if info["layer"] not in prune_set
        }
        stash = WeightStash(model, list(deltas.keys()))
        apply_meta = stash.apply_deltas_from_base(deltas)
        print(
            f"[verify] Merged FP32->BF16 adapter={args.adapter_dir} pruned={sorted(prune_set)} "
            f"n_mod={apply_meta['n_modified']} frob={apply_meta['total_delta_frob']}",
            flush=True,
        )
        if args.save_pruned_peft:
            save_dir = Path(args.save_pruned_peft)
            save_dir.mkdir(parents=True, exist_ok=True)
            ad = Path(args.adapter_dir)
            (save_dir / "adapter_config.json").write_text(
                (ad / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8"
            )
            sd = load_file(str(ad / "adapter_model.safetensors"), device="cpu")
            import re as _re
            pruned_sd = {}
            for k, v in sd.items():
                m = _re.search(r"layers\.(\d+)\.", k)
                if m and int(m.group(1)) in prune_set:
                    pruned_sd[k] = torch.zeros_like(v)
                else:
                    pruned_sd[k] = v
            save_file(pruned_sd, str(save_dir / "adapter_model.safetensors"))
            print(f"[verify] Persisted pruned PEFT adapter -> {save_dir}", flush=True)
    else:
        print("[verify] Running STOCK Qwen/Qwen3.5-2B (no adapter).", flush=True)

    model.eval()

    fresh_summary: dict[str, Any] | None = None
    if not args.skip_fresh:
        max_toks = 256 if args.format_mode == "sort_chain" else (160 if args.format_mode in ("sort_rsc", "sort_rsc2") else 32)
        fresh_summary, fresh_recs = evaluate_dataset_greedy(
            model,
            tok,
            fresh_rows,
            device,
            format_mode=args.format_mode,
            eval_bs=4,
            duty_sleep_ratio=args.duty_sleep_ratio,
            max_new_tokens=max_toks,
            tag="all13_fresh_260",
        )
        with (out_dir / "eval_all13_fresh_260.jsonl").open("w", encoding="utf-8") as fh:
            for r in fresh_recs:
                fh.write(json.dumps(r) + "\n")

        print("\n=== BRAND-NEW ZERO-SELECTION-BIAS FRESH-260 BREAKDOWN ===", flush=True)
        for ht, st in fresh_summary["by_hand_type"].items():
            print(f"  {ht:16s}: opt_score={st['exact_opt_score_acc']*100:5.1f}% | exact_all3={st['exact_all_three_acc']*100:5.1f}%", flush=True)
        print("  OVERALL:", json.dumps(fresh_summary["overall"]), flush=True)
    elif (out_dir / "eval_all13_fresh_260.jsonl").exists():
        print("[verify] Skipping fresh_260 (already evaluated on disk).", flush=True)

    print("\n=== REAL JACKDAW ANTE-1 BLIND ROLLOUT (NO JOKERS, PLAYER_VIEW ONLY) ===", flush=True)
    jd = run_jackdaw_ante1_rollout(
        model,
        tok,
        device,
        format_mode=args.format_mode,
        n_seeds=int(args.n_jackdaw_seeds),
        seed_prefix=str(args.seed_prefix),
        duty_sleep_ratio=args.duty_sleep_ratio,
    )
    jd_summary = {k: v for k, v in jd.items() if k != "seed_logs"}
    print("  JACKDAW SUMMARY:", json.dumps(jd_summary), flush=True)

    report = {
        "adapter_dir": args.adapter_dir if not args.stock else "STOCK",
        "prune_layers": sorted(prune_set),
        "format_mode": args.format_mode,
        "fresh_260": fresh_summary,
        "jackdaw_ante1": jd_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "fresh_and_jackdaw_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "jackdaw_ante1_transcripts.json").write_text(json.dumps(jd["seed_logs"], indent=2), encoding="utf-8")
    print(f"[verify] DONE in {time.perf_counter()-t0:.1f}s!", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
