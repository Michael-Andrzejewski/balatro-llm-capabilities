"""Generate 10,000 Targeted Boss-Blind + Pre-Boss Shop + Hard-Survival v5 Action-Only Winning Turns on CPU.

Uses strictly disjoint seeds (30000..45000) and deferred rendering (zero wasted render_state on losses).
Specifically targets the 16.2% selecting_hand / Boss-Blind under-representation in v5_action_25k.jsonl.gz!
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


_bt = _load_mod("balatro_text_v5_boss", AMBITIOUS_DIR / "src" / "balatro_text.py")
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
            if forced and any(f not in comb for f in forced):
                continue
            if face_down_idx and any(i in face_down_idx for i in comb):
                continue
            try:
                prev = vg.preview_play(list(comb))
                sc = float(prev.total)
                ht = str(prev.hand_type)
            except Exception:
                continue
            if bkey == "bl_eye" and ht in played_set:
                continue
            if bkey == "bl_mouth" and played_set and ht not in played_set:
                continue
            if sc >= need and sc > best_sc:
                best_sc = sc
                best_comb = list(comb)
    return act.PlayHand(card_indices=best_comb) if best_comb is not None else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        type=str,
        default=str(BALATRO_BOT_DIR / "runs" / "exp20_ambition_v111_consolidate_real_40M" / "best_winrate.pt"),
    )
    ap.add_argument("--out", type=str, default=str(AMBITIOUS_DIR / "data" / "v5_boss_pack_10k.jsonl.gz"))
    ap.add_argument("--target", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--hard-retries", type=int, default=2)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[v5-BossPack] Loading {args.ckpt} on CPU (disjoint seeds 30000..45000)...", flush=True)
    agent_det = ArenaPureRLAgent(args.ckpt, device="cpu", deterministic=True)
    agent_sto = ArenaPureRLAgent(args.ckpt, device="cpu", deterministic=False)

    rng = random.Random(20261212)
    seed_pool = list(range(30000, 45000))
    rng.shuffle(seed_pool)
    seed_idx = 0

    all_examples: list[dict[str, str]] = []
    phase_counts: Counter[str] = Counter()
    boss_counts: Counter[str] = Counter()
    total_runs, won_runs, hard_wins = 0, 0, 0

    envs = [
        BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=600)
        for _ in range(args.batch)
    ]
    obs_list: list[Any] = []
    raw_traces: list[list[tuple[Any, Any, str, bool, str]]] = [[] for _ in range(args.batch)]
    steps_in_ep = [0] * args.batch
    slot_seed = [0] * args.batch
    slot_retry = [0] * args.batch

    for i, env in enumerate(envs):
        s = seed_pool[seed_idx]
        seed_idx += 1
        slot_seed[i] = s
        obs, _ = env.reset(seed=s)
        obs_list.append(obs)

    while len(all_examples) < args.target and seed_idx < len(seed_pool):
        det_idx = [i for i in range(args.batch) if slot_retry[i] == 0]
        sto_idx = [i for i in range(args.batch) if slot_retry[i] > 0]
        chosen: list[Any] = [None] * args.batch
        if det_idx:
            ob = {k: np.stack([obs_list[i][k] for i in det_idx], axis=0) for k in obs_list[0].keys()}
            acts = agent_det.choose_factored([envs[i] for i in det_idx], ob, np.zeros((len(det_idx), 1), dtype=np.bool_))
            for i, a in zip(det_idx, acts):
                chosen[i] = a
        if sto_idx:
            ob = {k: np.stack([obs_list[i][k] for i in sto_idx], axis=0) for k in obs_list[0].keys()}
            acts = agent_sto.choose_factored([envs[i] for i in sto_idx], ob, np.zeros((len(sto_idx), 1), dtype=np.bool_))
            for i, a in zip(sto_idx, acts):
                chosen[i] = a

        for i, env in enumerate(envs):
            fa = chosen[i]
            vg = env.view_game()
            phase = str(vg.phase)
            eng_act = factored_to_engine_action(fa, vg)
            b = vg.blind
            is_boss = bool(b is not None and b.boss)
            bkey = str(b.key) if is_boss else ""
            # Keep ALL Boss-Blind selecting_hand turns, ALL tight-margin hard-retry turns, and pre-Boss shops (round % 3 == 2)!
            keep_turn = (
                (phase == "selecting_hand" and (is_boss or int(vg.hands_left) <= 2 or slot_retry[i] > 0))
                or (phase in ("shop", "pack_opening") and (int(vg.round) % 3 == 2 or slot_retry[i] > 0))
            )
            if keep_turn and not isinstance(eng_act, (act.SortHand, act.SwapHandLeft, act.SwapHandRight, act.CashOut)):
                raw_traces[i].append((vg.clone(), eng_act, phase, is_boss, bkey))

            try:
                obs, _rew, term, trunc, info = env.step_factored(fa)
            except Exception:
                raw_traces[i] = []
                steps_in_ep[i] = 0
                agent_det._queued_buy.pop(id(env), None)
                agent_sto._queued_buy.pop(id(env), None)
                s = seed_pool[seed_idx]
                seed_idx += 1
                slot_seed[i] = s
                slot_retry[i] = 0
                obs_list[i], _ = env.reset(seed=s)
                continue

            obs_list[i] = obs
            steps_in_ep[i] += 1

            if term or trunc or steps_in_ep[i] >= 500:
                total_runs += 1
                agent_det._queued_buy.pop(id(env), None)
                agent_sto._queued_buy.pop(id(env), None)
                won = bool(info.get("balatro/won", False) or int(info.get("balatro/ante_reached", 1)) >= 9)
                if won and raw_traces[i]:
                    won_runs += 1
                    if slot_retry[i] > 0:
                        hard_wins += 1
                    for g_snap, e_act, ph, is_b, bk in raw_traces[i]:
                        if len(all_examples) >= args.target:
                            break
                        if ph == "selecting_hand" and isinstance(e_act, (act.PlayHand, act.Discard)):
                            c_act = _find_exact_clear_play(g_snap)
                            if c_act is not None:
                                e_act = c_act
                        tool_json = _action_to_tool_json(e_act)
                        if tool_json and parse_action(tool_json, g_snap).legal_ok:
                            all_examples.append({"phase": ph, "state": render_state(g_snap), "completion": tool_json})
                            phase_counts[ph] += 1
                            if is_b:
                                boss_counts[bk] += 1
                    if won_runs % 20 == 0 or len(all_examples) >= args.target:
                        el = time.perf_counter() - t0
                        print(
                            f"  [v5-BossPack] {len(all_examples):5d}/{args.target} ex | wins={won_runs}/{total_runs} "
                            f"(hard={hard_wins}) | phases={dict(phase_counts)} | {el:.1f}s",
                            flush=True,
                        )
                    s = seed_pool[seed_idx]
                    seed_idx += 1
                    slot_seed[i] = s
                    slot_retry[i] = 0
                elif slot_retry[i] < args.hard_retries:
                    slot_retry[i] += 1
                else:
                    s = seed_pool[seed_idx]
                    seed_idx += 1
                    slot_seed[i] = s
                    slot_retry[i] = 0

                raw_traces[i] = []
                steps_in_ep[i] = 0
                obs_list[i], _ = env.reset(seed=slot_seed[i])

    rng.shuffle(all_examples)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex) + "\n")
    print(f"\nDONE! Saved {len(all_examples)} Boss/Tight-Survival examples to {out_path} ({out_path.stat().st_size/1024:.0f} KB) in {time.perf_counter()-t0:.1f}s")
    print("Top bosses:", boss_counts.most_common(10))


if __name__ == "__main__":
    main()
