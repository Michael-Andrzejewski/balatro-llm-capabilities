"""Local PC CPU Nemesis-Seed Rescue Worker -> teacher_rescue_drop.jsonl.gz.

Reads `nemesis_seeds.json` ({"active": [...], "retired": [...]}) exported by Colab's
`train_tree_rft.py`, solves those exact Balatro runs (`seed=f"BQL{s:06d}"`) using
`ArenaPureRLAgent` (1 deterministic + 15 stochastic parallel slots, early-stop on win),
renders high-signal v5 action-only turns (blind_select, shop, pack_opening, plus Boss
or <=2-hand selecting_hand turns with exact-clear polish), and atomically writes ONLY
newly solved seeds to `teacher_rescue_drop.jsonl.gz`.

Run with balatro-bot's venv:
  <USER_HOME>\\.gemini\\antigravity\\scratch\\balatro-bot\\.venv\\Scripts\\python.exe \\
    <USER_HOME>\\.gemini\\antigravity\\scratch\\balatro-qwen-rl-ambitious\\scripts\\cpu_nemesis_rescue.py \\
    --nemesis-json <path> --out <path/teacher_rescue_drop.jsonl.gz>
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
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


_bt = _load_mod("balatro_text_v5_nemesis", AMBITIOUS_DIR / "src" / "balatro_text.py")
parse_action = _bt.parse_action
render_state = _bt.render_state


class _BQLStartShim:
    """Forces BalatroGymnasiumEnv.reset(seed=int) to use seed=f'BQL{seed:06d}' matching BalatroSkillEnv."""

    def next(self, seed: str | None = None) -> tuple[str, int, str]:
        assert seed is not None, "Seed must be provided to _BQLStartShim"
        return ("b_red", 1, f"BQL{int(seed):06d}")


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


def _clear_queued(agent_det: Any, agent_sto: Any, env: Any) -> None:
    for ag in (agent_det, agent_sto):
        qb = getattr(ag, "_queued_buy", None)
        if isinstance(qb, dict):
            qb.pop(id(env), None)


def solve_single_seed(
    seed_int: int,
    agent_det: Any,
    agent_sto: Any,
    n_slots: int = 16,
    max_rounds: int = 2,
    max_steps: int = 2200,
) -> list[dict[str, Any]] | None:
    """Try to solve `BQL{seed_int:06d}` using 1 det + (n_slots-1) sto parallel slots."""
    expected_seed = f"BQL{seed_int:06d}"
    envs: list[BalatroGymnasiumEnv] = []
    for _ in range(n_slots):
        e = BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=max_steps)
        e._starts = _BQLStartShim()
        envs.append(e)

    try:
        for attempt_wave in range(max_rounds):
            obs_list: list[Any] = []
            info_list: list[dict[str, Any]] = []
            active = [True] * n_slots
            # Store (vg_snapshot, phase, action_obj, is_boss, hands_left)
            trajs: list[list[tuple[Any, str, Any, bool, int]]] = [[] for _ in range(n_slots)]

            for i, env in enumerate(envs):
                _clear_queued(agent_det, agent_sto, env)
                ob, inf = env.reset(seed=seed_int)
                if i == 0 and attempt_wave == 0:
                    actual_seed = str(env.game.seed)
                    assert actual_seed == expected_seed, f"Seed mismatch: got {actual_seed}, expected {expected_seed}"
                obs_list.append(ob)
                info_list.append(inf)

            for _step in range(max_steps):
                live_idxs = [i for i in range(n_slots) if active[i]]
                if not live_idxs:
                    break

                # Slot 0 on wave 0 is deterministic; all other slots/waves are stochastic
                det_idxs = [i for i in live_idxs if i == 0 and attempt_wave == 0]
                sto_idxs = [i for i in live_idxs if not (i == 0 and attempt_wave == 0)]

                actions_by_idx: dict[int, Any] = {}
                if det_idxs:
                    ob_d = {k: np.stack([obs_list[i][k] for i in det_idxs], axis=0) for k in obs_list[0].keys()}
                    acts_d = agent_det.choose_factored([envs[i] for i in det_idxs], ob_d, np.zeros((len(det_idxs), 1), dtype=np.bool_))
                    for idx, a in zip(det_idxs, acts_d):
                        actions_by_idx[idx] = a
                if sto_idxs:
                    ob_s = {k: np.stack([obs_list[i][k] for i in sto_idxs], axis=0) for k in obs_list[0].keys()}
                    acts_s = agent_sto.choose_factored([envs[i] for i in sto_idxs], ob_s, np.zeros((len(sto_idxs), 1), dtype=np.bool_))
                    for idx, a in zip(sto_idxs, acts_s):
                        actions_by_idx[idx] = a

                for i in live_idxs:
                    env = envs[i]
                    vg = env.view_game()
                    phase = str(vg.phase)
                    fa = actions_by_idx[i]
                    eng_act = factored_to_engine_action(fa, vg)

                    # Filter high-signal turns only (strip SwapJokersLeft/Right to prevent Markovian 2-cycle loops!)
                    if not isinstance(
                        eng_act,
                        (
                            act.SortHand,
                            act.SwapHandLeft,
                            act.SwapHandRight,
                            act.SwapJokersLeft,
                            act.SwapJokersRight,
                            act.CashOut,
                        ),
                    ):
                        keep = False
                        is_boss = bool(vg.blind and vg.blind.boss)
                        hl = int(vg.hands_left)
                        if phase in ("blind_select", "shop", "pack_opening"):
                            keep = True
                        elif phase == "selecting_hand" and (is_boss or hl <= 2):
                            keep = True
                        if keep:
                            trajs[i].append((vg.clone(), phase, eng_act, is_boss, hl))

                    try:
                        ob, _rew, term, trunc, inf = env.step_factored(fa)
                    except Exception:
                        active[i] = False
                        continue
                    obs_list[i] = ob
                    info_list[i] = inf
                    if term or trunc:
                        active[i] = False
                        won = bool(inf.get("balatro/won", False) or int(inf.get("balatro/ante_reached", 1)) >= 9)
                        if won:
                            # Early-stop! Render winning trajectory in v5 format (dedup identical states, keeping last action!)
                            by_state: dict[str, dict[str, Any]] = {}
                            order_states: list[str] = []
                            for g_snap, ph, a_obj, _ib, _hl in trajs[i]:
                                if ph == "selecting_hand":
                                    clr = _find_exact_clear_play(g_snap)
                                    if clr is not None:
                                        a_obj = clr
                                tool_json = _action_to_tool_json(a_obj)
                                if not tool_json:
                                    continue
                                parsed = parse_action(tool_json, g_snap)
                                if not parsed.legal_ok:
                                    continue
                                st_txt = render_state(g_snap)
                                if st_txt not in by_state:
                                    order_states.append(st_txt)
                                by_state[st_txt] = {
                                    "seed": seed_int,
                                    "phase": ph,
                                    "state": st_txt,
                                    "completion": tool_json,
                                }
                            return [by_state[k] for k in order_states]
    finally:
        for env in envs:
            _clear_queued(agent_det, agent_sto, env)
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nemesis-json", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--done-json", type=Path, default=AMBITIOUS_DIR / "data" / "rescued_nemesis_done.json")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--max-seeds", type=int, default=12)
    p.add_argument("--n-slots", type=int, default=16)
    p.add_argument("--max-rounds", type=int, default=2)
    args = p.parse_args()

    nem = json.loads(args.nemesis_json.read_text(encoding="utf-8-sig"))
    retired = [int(x) for x in nem.get("retired", [])]
    active = [int(x) for x in nem.get("active", [])]
    ordered_seeds = retired + [s for s in active if s not in set(retired)]

    done_set: set[int] = set()
    if args.done_json.exists():
        done_set = set(int(x) for x in json.loads(args.done_json.read_text(encoding="utf-8")))

    todo = [s for s in ordered_seeds if s not in done_set][: args.max_seeds]
    print(f"[NemesisRescue] retired={len(retired)} active={len(active)} done={len(done_set)} todo={todo}", flush=True)
    if not todo:
        print("[NemesisRescue] No new nemesis seeds to solve.", flush=True)
        return

    t0 = time.perf_counter()
    agent_det = ArenaPureRLAgent(str(args.model), device="cpu", deterministic=True)
    agent_sto = ArenaPureRLAgent(str(args.model), device="cpu", deterministic=False)

    all_turns: list[dict[str, Any]] = []
    newly_solved: list[int] = []
    phase_counts: Counter[str] = Counter()

    for s in todo:
        ts = time.perf_counter()
        turns = solve_single_seed(s, agent_det, agent_sto, n_slots=args.n_slots, max_rounds=args.max_rounds)
        dt = time.perf_counter() - ts
        if turns:
            all_turns.extend(turns)
            newly_solved.append(s)
            for t in turns:
                phase_counts[t["phase"]] += 1
            print(f"  [SOLVED] BQL{s:06d} -> {len(turns)} high-signal turns in {dt:.1f}s", flush=True)
        else:
            print(f"  [MISS]   BQL{s:06d} (unsolved in {args.n_slots * args.max_rounds} tries, {dt:.1f}s)", flush=True)

    if not all_turns:
        print("[NemesisRescue] 0 seeds solved this batch; not overwriting output.", flush=True)
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(args.out.suffix + ".tmp")
    with gzip.open(tmp_out, "wt", encoding="utf-8") as f:
        for row in all_turns:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_out, args.out)

    done_set.update(newly_solved)
    args.done_json.parent.mkdir(parents=True, exist_ok=True)
    args.done_json.write_text(json.dumps(sorted(done_set), indent=2), encoding="utf-8")

    print(
        f"[NemesisRescue] DONE! solved={len(newly_solved)}/{len(todo)} | turns={len(all_turns)} "
        f"| phases={dict(phase_counts)} | out={args.out} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
