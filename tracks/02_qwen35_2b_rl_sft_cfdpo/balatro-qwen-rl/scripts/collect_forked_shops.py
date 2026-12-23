"""Cycle 2: Prefix-Cached Shop Forking Collector for Hybrid Hydrogen + Jackdaw Grading.

Plays real runs into Ante 2-6 checkpoints, records full run history (shared cacheable prefix),
then forks each checkpoint into N=12 randomized shops via game.clone() + shop rerolls!
Also captures mis-ordered Joker states for exact Jackdaw physics grading.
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
from jackdaw.cli.smart_agent import smart_agent
from jackdaw.core import Game

from scripts.collect_shop_batch import _action_summary, _build_prompt, _joker_role, _order_inversions
from src.balatro_text import auto_advance_trivial, center_name, parse_action, render_state


def _fork_random_shop(base_game: Game, fork_idx: int) -> Game | None:
    """Clone a shop-phase game and legally reroll fork_idx times for a distinct bit-exact random shop."""
    g = base_game.clone()
    for _ in range(fork_idx):
        try:
            g.step(act.Reroll())
        except Exception:
            return None
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    ap.add_argument("--lora-path", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--num-checkpoints", type=int, default=4, help="Distinct Ante 2-6 run states")
    ap.add_argument("--forks-per-ckpt", type=int, default=12, help="Randomized shops forked per checkpoint")
    ap.add_argument("--num-order", type=int, default=32)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--batch-envs", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=4000)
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
        print(f"[ForkCollect] Merging LoRA {lp}...", flush=True)
        return PeftModel.from_pretrained(m, str(lp)).merge_and_unload()

    model = _merge_chain(base, args.lora_path)
    model.eval()

    games = [Game.new(back="b_red", stake=1, seed=f"FRK{args.seed_base + i:05d}") for i in range(args.batch_envs)]
    histories: list[list[str]] = [[] for _ in range(args.batch_envs)]
    for g in games:
        auto_advance_trivial(g)

    checkpoints: list[tuple[Game, str]] = []  # (shop_game, run_history_summary)
    captured_antes: set[int] = set()
    order_items: list[dict[str, Any]] = []
    next_seed = args.batch_envs
    turns = 0

    while (len(checkpoints) < args.num_checkpoints or len(order_items) < args.num_order) and turns < 260:
        turns += 1
        order_idxs = []
        for i, g in enumerate(games):
            if g.phase == "game_over" or g.won:
                games[i] = Game.new(back="b_red", stake=1, seed=f"FRK{args.seed_base + next_seed:05d}")
                histories[i] = []
                next_seed += 1
                auto_advance_trivial(games[i])
                g = games[i]

            # Capture diverse Ante 2-6 shop checkpoints with real builds & cash
            if len(checkpoints) < args.num_checkpoints and g.phase == "shop" and g.ante >= 2 and g.dollars >= 10:
                if g.ante not in captured_antes or len(checkpoints) < args.num_checkpoints and turns > 80:
                    captured_antes.add(int(g.ante))
                    hist_str = (
                        f"RUN HISTORY (Ante 1 -> {g.ante}, Round {g.round}): "
                        f"Recent buys/events: {'; '.join(histories[i][-8:]) if histories[i] else 'early buildup'}. "
                        f"Current Jokers ({len(g.jokers)}/5): {[center_name(j.key) for j in g.jokers]} | Money: ${g.dollars}."
                    )
                    checkpoints.append((g.clone(), hist_str))
                    print(f"[ForkCollect] Captured checkpoint {len(checkpoints)}/{args.num_checkpoints} at Ante {g.ante} (${g.dollars}, {len(g.jokers)} Jokers)", flush=True)

            if len(order_items) + len(order_idxs) < args.num_order and g.phase in ("shop", "selecting_hand"):
                if len(g.jokers) >= 2 and _order_inversions(g) > 0:
                    order_idxs.append(i)

        # Capture mis-ordered Joker states
        if order_idxs:
            states = [render_state(games[i]) for i in order_idxs]
            prompts = [_build_prompt(tok, s) for s in states]
            exp_prompts = [p for p in prompts for _ in range(args.group_size)]
            enc = tok(exp_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=384, do_sample=True, temperature=0.9, top_p=0.95,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id
                )
            for bi, gi in enumerate(order_idxs):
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
                        rew = 1.0 if inv1 < inv0 else (-0.5 if inv1 > inv0 else -0.1)
                    cands.append({"raw": raw, "reward": rew, "legal": bool(p.legal_ok)})
                roles = [_joker_role(j.key) for j in g.jokers]
                target_tool = None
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

        # Advance 16 envs with greedy/low-temp so they reach Ante 3-6 reliably
        all_prompts = [_build_prompt(tok, render_state(g)) for g in games]
        enc = tok(all_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=384, do_sample=True, temperature=0.4, top_p=0.95,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id
            )
        for i, g in enumerate(games):
            raw = tok.decode(out[i, in_len:], skip_special_tokens=True).strip()
            p = parse_action(raw, g)
            if p.legal_ok and p.action is not None:
                if g.phase in ("shop", "pack_opening") and not isinstance(p.action, act.NextRound):
                    histories[i].append(f"A{g.ante}:{_action_summary(p.action, g)}")
                g.step(p.action)
            else:
                legal = g.legal_actions()
                if legal:
                    g.step(smart_agent(g, legal))
            auto_advance_trivial(g)
        del out, enc

    # Fork each captured Ante 2-6 checkpoint into N=12 randomized shops & sample K=4 Qwen candidates per fork!
    shop_items: list[dict[str, Any]] = []
    for ci, (ckpt_game, hist_str) in enumerate(checkpoints):
        fork_games = [fg for fi in range(args.forks_per_ckpt) if (fg := _fork_random_shop(ckpt_game, fi)) is not None]
        if not fork_games:
            continue
        states = [render_state(fg) for fg in fork_games]
        prompts = [_build_prompt(tok, s) for s in states]
        exp_prompts = [p for p in prompts for _ in range(args.group_size)]
        enc = tok(exp_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=384, do_sample=True, temperature=0.85, top_p=0.95,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id
            )
        for fi, fg in enumerate(fork_games):
            cands = []
            for k in range(args.group_size):
                raw = tok.decode(out[fi * args.group_size + k, in_len:], skip_special_tokens=True).strip()
                p = parse_action(raw, fg)
                cands.append({
                    "raw": raw,
                    "legal": bool(p.legal_ok),
                    "summary": _action_summary(p.action, fg) if p.legal_ok else f"ILLEGAL({p.error_type})",
                })
            shop_items.append({
                "id": f"fork_c{ci}_s{fi:02d}",
                "checkpoint_id": ci,
                "run_history": hist_str,
                "ante": int(fg.ante),
                "phase": str(fg.phase),
                "dollars": int(fg.dollars),
                "jokers": [center_name(j.key) for j in fg.jokers],
                "state": states[fi],
                "candidates": cands,
            })
        del out, enc
        print(f"[ForkCollect] Forked checkpoint {ci} into {args.forks_per_ckpt} randomized shops!", flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"shop_items": shop_items, "order_items": order_items}, indent=2), encoding="utf-8")
    print(f"[ForkCollect] Saved {len(shop_items)} forked shops + {len(order_items)} order states to {out_p} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
