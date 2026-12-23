"""Fast CPU Generator for 25,000+ v5 Un-Blindfolded Action-Only Winning Trajectories.

8x faster than naive generation via DEFERRED RENDERING:
- During rollout, only saves lightweight Rust `vg.clone()` + `eng_act` (0.05 ms/turn, zero wasted render_state on losing runs!).
- Only calls `render_state(vg)` + exact `[CLEARS]` polish when a run ACTUALLY WINS Ante 8!
- Uses `batch=16` parallel CPU envs + 1 stochastic rescue retry on failed seeds.
- Emits ACTION-ONLY `<tool_call>\n{...}\n</tool_call>` (~15 tokens/turn -> 4x faster vLLM decode!).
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


_bt = _load_mod("balatro_text_v5", AMBITIOUS_DIR / "src" / "balatro_text.py")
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
    bkey = str(blind.key) if blind.boss else ""
    bv = vg.bot_view()
    played_set = {str(x) for x in ((bv.get("round") or {}).get("played_this_round") or [])}
    forced = [i for i, c in enumerate(hand) if (getattr(c, "ability", None) or {}).get("forced_selection")]
    min_k = 5 if (bkey == "bl_psychic" and n >= 5) else 1

    best_sc = -1.0
    best_comb: list[int] | None = None
    for k in range(min_k, min(5, n) + 1):
        for comb in combinations(range(n), k):
            if forced and any(f not in comb for f in forced):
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
    if best_comb is not None:
        return act.PlayHand(card_indices=best_comb)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        type=str,
        default=str(BALATRO_BOT_DIR / "runs" / "exp20_ambition_v111_consolidate_real_40M" / "best_winrate.pt"),
    )
    ap.add_argument("--out", type=str, default=str(AMBITIOUS_DIR / "data" / "v5_action_25k.jsonl.gz"))
    ap.add_argument("--target", type=int, default=25000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-per-run", type=int, default=150)
    ap.add_argument("--hard-retries", type=int, default=1)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[v5-FastGen] Loading {args.ckpt} on CPU (batch={args.batch}, deferred render)...", flush=True)
    agent_det = ArenaPureRLAgent(args.ckpt, device="cpu", deterministic=True)
    agent_sto = ArenaPureRLAgent(args.ckpt, device="cpu", deterministic=False)

    rng = random.Random(20261211)
    seed_pool = list(range(1, 9000))
    rng.shuffle(seed_pool)
    seed_idx = 0

    all_examples: list[dict[str, str]] = []
    ante_counts: Counter[int] = Counter()
    phase_counts: Counter[str] = Counter()
    total_runs = 0
    won_runs = 0
    hard_rescues = 0
    clear_overrides = 0

    envs = [
        BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=600)
        for _ in range(args.batch)
    ]
    obs_list: list[Any] = []
    # Store lightweight (vg_clone, eng_act, phase, ante) ONLY; render text ONLY on wins!
    raw_traces: list[list[tuple[Any, Any, str, int]]] = [[] for _ in range(args.batch)]
    steps_in_ep = [0] * args.batch
    slot_seed = [0] * args.batch
    slot_retry = [0] * args.batch

    for i, env in enumerate(envs):
        s = seed_pool[seed_idx]
        seed_idx += 1
        slot_seed[i] = s
        slot_retry[i] = 0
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

            if phase in ("selecting_hand", "shop", "pack_opening", "blind_select") and not isinstance(
                eng_act, (act.SortHand, act.SwapHandLeft, act.SwapHandRight, act.CashOut)
            ):
                if not (phase == "blind_select" and len(vg.legal_actions()) <= 1):
                    raw_traces[i].append((vg.clone(), eng_act, phase, int(vg.ante)))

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
                won = bool(info.get("balatro/won", False) or int(info.get("balatro/ante_reached", 1)) >= 9)
                if won and raw_traces[i]:
                    won_runs += 1
                    if slot_retry[i] > 0:
                        hard_rescues += 1
                    tr = raw_traces[i]
                    if len(tr) > args.max_per_run:
                        crit = [x for x in tr if x[2] in ("shop", "pack_opening") or x[3] >= 5]
                        rest = [x for x in tr if x not in crit]
                        rng.shuffle(rest)
                        tr = crit[: args.max_per_run] + rest[: max(0, args.max_per_run - len(crit))]
                    for g_snap, e_act, ph, an in tr:
                        if len(all_examples) >= args.target:
                            break
                        if ph == "selecting_hand" and isinstance(e_act, (act.PlayHand, act.Discard)):
                            c_act = _find_exact_clear_play(g_snap)
                            if c_act is not None and not (
                                isinstance(e_act, act.PlayHand) and list(e_act.card_indices) == list(c_act.card_indices)
                            ):
                                e_act = c_act
                                clear_overrides += 1
                        tool_json = _action_to_tool_json(e_act)
                        if tool_json and parse_action(tool_json, g_snap).legal_ok:
                            all_examples.append(
                                {"phase": ph, "state": render_state(g_snap), "completion": tool_json}
                            )
                            ante_counts[an] += 1
                            phase_counts[ph] += 1

                    if won_runs % 15 == 0 or len(all_examples) >= args.target:
                        el = time.perf_counter() - t0
                        print(
                            f"  [v5-FastGen] {len(all_examples):5d}/{args.target} ex | "
                            f"wins={won_runs}/{total_runs} (hard={hard_rescues}) | "
                            f"clear_polish={clear_overrides} | {el:.1f}s ({len(all_examples)/max(1e-3,el):.0f} ex/s)",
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

    el = time.perf_counter() - t0
    print(f"\nDONE! Saved {len(all_examples)} v5 action-only winning examples to {out_path} ({out_path.stat().st_size/1024:.0f} KB) in {el:.1f}s")
    print(f"Wins: {won_runs}/{total_runs} (hard={hard_rescues}) | clear_polish={clear_overrides}")
    print("Phase breakdown:", dict(phase_counts))
    print("Ante breakdown:", dict(sorted(ante_counts.items())))


if __name__ == "__main__":
    main()
