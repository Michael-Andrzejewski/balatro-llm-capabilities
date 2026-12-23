"""Generate 20,000 Clean Uniform-Ante (Antes 1-8, All 4 Phases) v5 Action-Only Winning Turns on CPU.

Strictly disjoint seeds (50000..75000), deterministic teacher runs (zero stochastic noise),
stratified across ALL 8 Antes and ALL 4 phases (including Hands>=3 Small/Big Blinds,
all Round%3 shops, Ante 1-8 blind_select, and Ante 8), with fixed bv["hands"] exact-clear polish.
Replaces poisoned v5_action_25k.jsonl.gz as the immutable --anchor-data for Stage 1 v3 Tree-RFT!
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import random
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

BALATRO_BOT_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-bot")
AMBITIOUS_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl-ambitious")
DEFAULT_MODEL = BALATRO_BOT_DIR / "runs" / "exp20_ambition_v111_consolidate_real_40M" / "best_winrate.pt"
sys.path.insert(0, str(BALATRO_BOT_DIR))

import numpy as np
import jackdaw.engine.actions as act
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward, factored_to_engine_action
from src.arena_agent import ArenaPureRLAgent


def _load_mod(name: str, filepath: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(filepath))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_bt = _load_mod("balatro_text_v5_unif", AMBITIOUS_DIR / "src" / "balatro_text.py")
parse_action = _bt.parse_action
render_state = _bt.render_state


def _action_to_tool_json(action: Any) -> str:
    if isinstance(action, act.PlayHand):
        obj = {"name": "play_hand", "arguments": {"cards": list(action.card_indices)}}
    elif isinstance(action, act.Discard):
        obj = {"name": "discard", "arguments": {"cards": list(action.card_indices)}}
    elif isinstance(action, act.SelectBlind):
        obj = {"name": "select_blind", "arguments": {}}
    elif isinstance(action, act.SkipBlind):
        obj = {"name": "skip_blind", "arguments": {}}
    elif isinstance(action, act.RerollBoss):
        obj = {"name": "reroll_boss", "arguments": {}}
    elif isinstance(action, act.BuyCard):
        obj = {"name": "buy_card", "arguments": {"index": int(action.shop_index)}}
    elif isinstance(action, act.BuyAndUse):
        obj = {"name": "buy_and_use", "arguments": {"index": int(action.shop_index)}}
    elif isinstance(action, act.OpenBooster):
        obj = {"name": "open_booster", "arguments": {"index": int(action.card_index)}}
    elif isinstance(action, act.RedeemVoucher):
        obj = {"name": "redeem_voucher", "arguments": {"index": int(action.card_index)}}
    elif isinstance(action, act.Reroll):
        obj = {"name": "reroll", "arguments": {}}
    elif isinstance(action, act.NextRound):
        obj = {"name": "next_round", "arguments": {}}
    elif isinstance(action, act.UseConsumable):
        args_d: dict[str, Any] = {"index": int(action.card_index)}
        t = getattr(action, "target_indices", None)
        if t:
            args_d["targets"] = list(t)
        obj = {"name": "use_consumable", "arguments": args_d}
    elif isinstance(action, act.SellCard):
        obj = {"name": "sell_card", "arguments": {"area": str(action.area), "index": int(action.card_index)}}
    elif isinstance(action, act.SwapJokersLeft):
        obj = {"name": "swap_joker", "arguments": {"index": int(action.idx), "direction": "left"}}
    elif isinstance(action, act.SwapJokersRight):
        obj = {"name": "swap_joker", "arguments": {"index": int(action.idx), "direction": "right"}}
    elif isinstance(action, act.PickPackCard):
        args_d = {"index": int(action.card_index)}
        t = getattr(action, "target_indices", None)
        if t:
            args_d["targets"] = list(t)
        obj = {"name": "pick_pack", "arguments": args_d}
    elif isinstance(action, act.SkipPack):
        obj = {"name": "skip_pack", "arguments": {}}
    else:
        return ""
    return f"<tool_call>\n{json.dumps(obj)}\n</tool_call>"


def _find_exact_clear_play(vg: Any) -> act.PlayHand | None:
    blind = vg.blind
    if blind is None:
        return None
    need = max(0, int(blind.chips - vg.chips))
    if need <= 0:
        return None
    hand = vg.hand
    n = len(hand)
    if n == 0:
        return None
    is_dis = bool(getattr(blind, "disabled", False))
    bkey = str(blind.key) if (blind.boss and not is_dis) else ""
    bv = vg.bot_view()
    played_set = {
        str(ht)
        for ht, hinfo in (bv.get("hands") or {}).items()
        if isinstance(hinfo, dict) and int(hinfo.get("played_this_round", 0)) > 0
    }
    forced = [i for i, c in enumerate(hand) if (getattr(c, "ability", None) or {}).get("forced_selection")]
    face_down_idx = {i for i, c in enumerate(hand) if getattr(c, "face_down", False)}
    min_k = 5 if (bkey == "bl_psychic" and n >= 5) else 1

    best_sc = -1.0
    best_comb: list[int] | None = None
    for k in range(min_k, min(5, n) + 1):
        for comb in combinations(range(n), k):
            if forced and not all(fi in comb for fi in forced):
                continue
            if face_down_idx and any(ci in face_down_idx for ci in comb):
                continue
            try:
                res = vg.preview_play(list(comb))
                if bkey == "bl_eye" and str(res.hand_type) in played_set:
                    continue
                if bkey == "bl_mouth" and played_set and str(res.hand_type) not in played_set:
                    continue
                sc = float(res.total)
                if sc >= need and sc > best_sc:
                    best_sc = sc
                    best_comb = list(comb)
            except Exception:
                continue
    return act.PlayHand(card_indices=tuple(best_comb)) if best_comb is not None else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=AMBITIOUS_DIR / "data" / "v5_uniform_20k.jsonl.gz")
    p.add_argument("--target", type=int, default=20000)
    p.add_argument("--seed-start", type=int, default=50000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = p.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(2026)
    agent = ArenaPureRLAgent(str(args.model), device="cpu", deterministic=True)
    envs = [BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=600) for _ in range(args.batch)]

    # Per-(ante, phase) quotas to guarantee crisp balance across ALL 8 Antes and ALL 4 phases!
    # Target 20,000 = 2,500 per Ante: ~1000 selecting_hand, ~900 shop, ~400 pack_opening, ~200 blind_select
    phase_quota = {
        "selecting_hand": int(args.target * 0.40 / 8),
        "shop": int(args.target * 0.36 / 8),
        "pack_opening": int(args.target * 0.16 / 8),
        "blind_select": int(args.target * 0.08 / 8),
    }
    bucket_counts: Counter[tuple[int, str]] = Counter()
    collected: list[dict[str, Any]] = []
    polishes = 0
    wins = 0
    games = 0
    next_seed = args.seed_start

    obs_list: list[Any] = []
    info_list: list[dict[str, Any]] = []
    trajs: list[list[tuple[Any, int, str, Any]]] = [[] for _ in range(args.batch)]
    seeds_cur = [0] * args.batch

    def _reset_slot(i: int) -> None:
        nonlocal next_seed
        qb = getattr(agent, "_queued_buy", None)
        if isinstance(qb, dict):
            qb.pop(id(envs[i]), None)
        s = next_seed
        next_seed += 1
        seeds_cur[i] = s
        ob, inf = envs[i].reset(seed=s)
        obs_list[i] = ob
        info_list[i] = inf
        trajs[i] = []

    for i in range(args.batch):
        obs_list.append(None)
        info_list.append({})
        _reset_slot(i)

    while len(collected) < args.target and next_seed < args.seed_start + 25000:
        ob_batch = {k: np.stack([obs_list[i][k] for i in range(args.batch)], axis=0) for k in obs_list[0].keys()}
        acts = agent.choose_factored(envs, ob_batch, np.zeros((args.batch, 1), dtype=np.bool_))
        for i in range(args.batch):
            env = envs[i]
            vg = env.view_game()
            ph = str(vg.phase)
            ante = int(vg.ante)
            fa = acts[i]
            eng_act = factored_to_engine_action(fa, vg)

            if (
                ph in phase_quota
                and 1 <= ante <= 8
                and not isinstance(eng_act, (act.SortHand, act.SwapHandLeft, act.SwapHandRight, act.CashOut))
                and bucket_counts[(ante, ph)] < phase_quota[ph]
            ):
                trajs[i].append((vg.clone(), ante, ph, eng_act))

            try:
                ob, _rew, term, trunc, inf = env.step_factored(fa)
            except Exception:
                _reset_slot(i)
                continue
            obs_list[i] = ob
            info_list[i] = inf
            if term or trunc:
                games += 1
                won = bool(inf.get("balatro/won", False) or int(inf.get("balatro/ante_reached", 1)) >= 9)
                if won:
                    wins += 1
                    # Shuffle trajectory turns before capping per-game contribution so all Antes/rounds get fair representation
                    traj = trajs[i]
                    rng.shuffle(traj)
                    for g_snap, a, p_name, a_obj in traj:
                        if len(collected) >= args.target:
                            break
                        if bucket_counts[(a, p_name)] >= phase_quota[p_name]:
                            continue
                        if p_name == "selecting_hand":
                            clr = _find_exact_clear_play(g_snap)
                            if clr is not None:
                                a_obj = clr
                                polishes += 1
                        tool_json = _action_to_tool_json(a_obj)
                        if not tool_json:
                            continue
                        if not parse_action(tool_json, g_snap).legal_ok:
                            continue
                        collected.append(
                            {
                                "seed": seeds_cur[i],
                                "phase": p_name,
                                "state": render_state(g_snap),
                                "completion": tool_json,
                            }
                        )
                        bucket_counts[(a, p_name)] += 1
                    if wins % 25 == 0 or len(collected) >= args.target:
                        print(
                            f"[Uniform20k] {len(collected)}/{args.target} | wins={wins}/{games} ({100*wins/max(1,games):.1f}%) "
                            f"| polishes={polishes} | {time.perf_counter()-t0:.1f}s",
                            flush=True,
                        )
                _reset_slot(i)
                if len(collected) >= args.target:
                    break

    rng.shuffle(collected)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        for row in collected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    ph_tot = Counter(r["phase"] for r in collected)
    print(f"[Uniform20k] SAVED {len(collected)} rows -> {args.out} ({args.out.stat().st_size/1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
    print(f"  Phases: {dict(ph_tot)}", flush=True)
    for a in range(1, 9):
        row_s = {p_name: bucket_counts[(a, p_name)] for p_name in phase_quota}
        print(f"  Ante {a}: {row_s}", flush=True)


if __name__ == "__main__":
    main()
