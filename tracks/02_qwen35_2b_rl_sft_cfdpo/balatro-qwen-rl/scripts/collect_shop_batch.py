"""Collect high-leverage shop/pack decisions (with K=4 Qwen candidates) + exact Jackdaw Joker-ordering scenarios
for Hybrid Hydrogen (PRM + Counterfactual Action) + Jackdaw Physics Grading.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import jackdaw.engine.actions as act
from jackdaw.core import Game
from jackdaw.engine import data as jdata

from src.balatro_text import SYSTEM_PROMPT, auto_advance_trivial, center_name, parse_action, render_state

_CENTERS = jdata.load("centers")


def _build_prompt(tokenizer: Any, state: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": state}]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _action_summary(parsed_action: Any, game: Game) -> str:
    if parsed_action is None:
        return "ILLEGAL"
    if isinstance(parsed_action, act.BuyCard):
        c = game.shop_jokers[parsed_action.shop_index]
        return f"buy_card[{parsed_action.shop_index}]: {center_name(c.key)} (${c.cost})"
    if isinstance(parsed_action, act.BuyAndUse):
        c = game.shop_jokers[parsed_action.shop_index]
        return f"buy_and_use[{parsed_action.shop_index}]: {center_name(c.key)} (${c.cost})"
    if isinstance(parsed_action, act.OpenBooster):
        c = game.shop_boosters[parsed_action.card_index]
        return f"open_booster[{parsed_action.card_index}]: {center_name(c.key)} (${c.cost})"
    if isinstance(parsed_action, act.RedeemVoucher):
        c = game.shop_vouchers[parsed_action.card_index]
        return f"redeem_voucher[{parsed_action.card_index}]: {center_name(c.key)} (${c.cost})"
    if isinstance(parsed_action, act.SellCard):
        arr = game.jokers if parsed_action.area == "jokers" else game.consumables
        c = arr[parsed_action.card_index]
        return f"sell_card[{parsed_action.area}:{parsed_action.card_index}]: {center_name(c.key)}"
    if isinstance(parsed_action, act.Reroll):
        return "reroll"
    if isinstance(parsed_action, act.NextRound):
        return "next_round"
    if isinstance(parsed_action, act.PickPackCard):
        c = game.pack_cards[parsed_action.card_index]
        return f"pick_pack[{parsed_action.card_index}]: {center_name(c.key)}"
    if isinstance(parsed_action, act.SkipPack):
        return "skip_pack"
    if isinstance(parsed_action, act.SwapJokersLeft):
        return f"swap_joker[{parsed_action.idx}, left]"
    if isinstance(parsed_action, act.SwapJokersRight):
        return f"swap_joker[{parsed_action.idx}, right]"
    return type(parsed_action).__name__


def _joker_role(key: str) -> int:
    """0 = +Chips / Utility / Econ, 1 = +Mult, 2 = xMult (should be RIGHTMOST!)."""
    c = _CENTERS.get(key, {})
    eff = str(c.get("effect") or "").lower()
    cfg = c.get("config") or {}
    if isinstance(cfg, dict) and (cfg.get("Xmult") or cfg.get("x_mult")):
        return 2
    if any(w in eff for w in ("xmult", "x mult", "times mult", "x1.5", "x2", "x3", "x4")) or key in (
        "j_blueprint", "j_brainstorm", "j_card_sharp", "j_campfire", "j_photograph", "j_baron",
        "j_cavendish", "j_hologram", "j_constellation", "j_steel_joker", "j_glass", "j_throwback",
        "j_hit_the_road", "j_trio", "j_duo", "j_family", "j_order", "j_tribe", "j_acrobat",
        "j_blackboard", "j_drivers_license", "j_flower_pot", "j_obelisk", "j_vampire", "j_ramen",
        "j_seeing_double", "j_stuntman"
    ):
        if key == "j_stuntman":
            return 0
        return 2
    if "mult" in eff or (isinstance(cfg, dict) and any(k in cfg for k in ("mult", "t_mult"))):
        return 1
    return 0


def _order_inversions(game: Game) -> int:
    """Count how many (i < j) pairs have xMult left of +Mult or +Mult left of +Chips."""
    roles = [_joker_role(j.key) for j in game.jokers]
    inv = 0
    for i in range(len(roles)):
        for j in range(i + 1, len(roles)):
            if roles[i] > roles[j] and roles[i] == 2:
                inv += 1
    return inv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--lora-path", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--num-shops", type=int, default=48)
    ap.add_argument("--num-order", type=int, default=32)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--batch-envs", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed-base", type=int, default=3000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=dtype, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)

    def _merge_chain(m: Any, ldir: str) -> Any:
        lp = Path(ldir)
        mp = lp / "base_meta.json"
        if mp.exists():
            parent = json.loads(mp.read_text(encoding="utf-8-sig")).get("init_lora")
            if parent:
                m = _merge_chain(m, parent)
        print(f"[Collect] Merging LoRA {lp}...", flush=True)
        return PeftModel.from_pretrained(m, str(lp)).merge_and_unload()

    model = _merge_chain(base, args.lora_path)
    model.eval()

    rng = random.Random(args.seed_base)
    games = [Game.new(back="b_red", stake=1, seed=f"HYD{args.seed_base + i:05d}") for i in range(args.batch_envs)]
    for g in games:
        auto_advance_trivial(g)

    shop_items: list[dict[str, Any]] = []
    order_items: list[dict[str, Any]] = []
    next_seed_idx = args.batch_envs
    turns = 0

    while (len(shop_items) < args.num_shops or len(order_items) < args.num_order) and turns < 260:
        turns += 1
        # Collect interesting shop / pack states and mis-ordered joker states
        shop_capture_idxs = []
        order_capture_idxs = []
        for idx, g in enumerate(games):
            if g.phase == "game_over" or g.won:
                games[idx] = Game.new(back="b_red", stake=1, seed=f"HYD{args.seed_base + next_seed_idx:05d}")
                next_seed_idx += 1
                auto_advance_trivial(games[idx])
                g = games[idx]
            if len(shop_items) + len(shop_capture_idxs) < args.num_shops and g.phase in ("shop", "pack_opening"):
                if g.phase == "pack_opening" or (g.dollars >= 4 and (len(g.shop_jokers) > 0 or len(g.shop_boosters) > 0)):
                    shop_capture_idxs.append(idx)
            if len(order_items) + len(order_capture_idxs) < args.num_order and g.phase in ("shop", "selecting_hand"):
                if len(g.jokers) >= 2 and _order_inversions(g) > 0:
                    order_capture_idxs.append(idx)

        # Sample K=4 candidates for captured shop states
        if shop_capture_idxs:
            states = [render_state(games[i]) for i in shop_capture_idxs]
            prompts = [_build_prompt(tok, s) for s in states]
            exp_prompts = [p for p in prompts for _ in range(args.group_size)]
            enc = tok(exp_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=384, do_sample=True, temperature=max(0.85, args.temperature), top_p=0.95,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id
                )
            for bi, gi in enumerate(shop_capture_idxs):
                g = games[gi]
                cands = []
                for k in range(args.group_size):
                    raw = tok.decode(out[bi * args.group_size + k, in_len:], skip_special_tokens=True).strip()
                    p = parse_action(raw, g)
                    cands.append({
                        "raw": raw,
                        "legal": bool(p.legal_ok),
                        "summary": _action_summary(p.action, g) if p.legal_ok else f"ILLEGAL({p.error_type})",
                    })
                shop_items.append({
                    "id": f"shop_{len(shop_items):03d}",
                    "ante": int(g.ante),
                    "phase": str(g.phase),
                    "dollars": int(g.dollars),
                    "jokers": [center_name(j.key) for j in g.jokers],
                    "state": states[bi],
                    "candidates": cands,
                })
            del out, enc

        # Sample K=4 candidates for mis-ordered Joker states (auto-graded by exact inversion reduction!)
        if order_capture_idxs:
            states = [render_state(games[i]) for i in order_capture_idxs]
            prompts = [_build_prompt(tok, s) for s in states]
            exp_prompts = [p for p in prompts for _ in range(args.group_size)]
            enc = tok(exp_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=384, do_sample=True, temperature=0.9, top_p=0.95,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id
                )
            for bi, gi in enumerate(order_capture_idxs):
                g = games[gi]
                inv0 = _order_inversions(g)
                cands = []
                for k in range(args.group_size):
                    raw = tok.decode(out[bi * args.group_size + k, in_len:], skip_special_tokens=True).strip()
                    p = parse_action(raw, g)
                    rew = -0.5
                    if p.legal_ok and p.action is not None:
                        gc = g.clone()
                        gc.step(p.action)
                        inv1 = _order_inversions(gc)
                        if inv1 < inv0:
                            rew = 1.0
                        elif inv1 > inv0:
                            rew = -0.5
                        else:
                            rew = -0.1
                    cands.append({"raw": raw, "reward": rew, "legal": bool(p.legal_ok)})
                # Also compute exact target swap_joker action
                target_tool = None
                roles = [_joker_role(j.key) for j in g.jokers]
                for ji in range(len(roles) - 1):
                    if roles[ji] == 2 and roles[ji + 1] < 2:
                        target_tool = json.dumps({"name": "swap_joker", "arguments": {"index": ji, "direction": "right"}})
                        break
                order_items.append({
                    "id": f"order_{len(order_items):03d}",
                    "ante": int(g.ante),
                    "jokers": [center_name(j.key) for j in g.jokers],
                    "state": states[bi],
                    "candidates": cands,
                    "target_tool": target_tool,
                })
            del out, enc

        # Advance all 16 envs 1 step
        all_states = [render_state(g) for g in games]
        all_prompts = [_build_prompt(tok, s) for s in all_states]
        enc = tok(all_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=384, do_sample=True, temperature=args.temperature, top_p=0.95,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id
            )
        for i, g in enumerate(games):
            raw = tok.decode(out[i, in_len:], skip_special_tokens=True).strip()
            p = parse_action(raw, g)
            if p.legal_ok and p.action is not None:
                g.step(p.action)
            else:
                legal = g.legal_actions()
                if legal:
                    g.step(legal[0])
            auto_advance_trivial(g)
        del out, enc

        if turns % 15 == 0:
            print(f"[Collect] turn={turns} | shops={len(shop_items)}/{args.num_shops} | order={len(order_items)}/{args.num_order} ({time.perf_counter()-t0:.1f}s)", flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"shop_items": shop_items, "order_items": order_items}, indent=2), encoding="utf-8")
    print(f"[Collect] Saved {len(shop_items)} shops + {len(order_items)} order scenarios to {out_p} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
