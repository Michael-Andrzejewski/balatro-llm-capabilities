"""Generate disjoint Ambition-exp12 oracle calibration dataset (CPU-only).

Runs Ambition-exp12 (`exp12_ambition_v84_huber_splitadv_40M/best_winrate.pt`) on
disjoint seeds 1..200 (strictly disjoint from eval seeds 10000..10049), renders
exact Qwen3.5-2B observations via read-only `balatro-qwen-rl/src/balatro_text.py`,
translates every chosen action to a verified-legal `<tool_call>` string, and
captures exp12's 768-dim pooled state representation (`v_in`) and scalar `V(s)`.

Outputs inside `weight-space programming experiments/data/`:
  - `exp12_cal_turns.jsonl`       (balanced ~4,000-4,800 turns across all 4 phases)
  - `exp12_cal_latents.pt`        (`[N, 768]` float32 + `values [N]` + `phases` + metadata)
  - `exp12_cal_turns_full.jsonl`  (all winning-run turns)
  - `exp12_cal_latents_full.pt`   (matching full latents)
  - `exp12_cal_summary.json`      (verification summary)
"""

from __future__ import annotations

import os

# Force strict CPU-only execution so the GPU stays 100% free for wsp-experimenter.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import importlib.util
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Read-only external repos
BALATRO_BOT_ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-bot")
BALATRO_QWEN_RL_SRC = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-qwen-rl\src")
WSP_ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments")
DATA_DIR = WSP_ROOT / "data"
CKPT_PATH = BALATRO_BOT_ROOT / "runs" / "exp12_ambition_v84_huber_splitadv_40M" / "best_winrate.pt"

sys.path.insert(0, str(BALATRO_BOT_ROOT))

from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.action_space import ActionType, FactoredAction
from jackdaw.core import IllegalActionError
from jackdaw.env.rust_gym import OBS_LEN
from src.action_pack import (
    DECK_FEAT_DIM,
    MAX_PACK_ACTIONS,
    SWAP_BUY_ATYPE,
    append_swap_buy_actions,
    compute_deck_feats,
    enrich_obs_row_from_game,
    pack_action_table_row,
    read_hand_played_counts,
)
from src.evaluate import _pack_obs_dict, load_model_from_checkpoint


def _load_balatro_text() -> Any:
    bt_key = "_bql_balatro_text"
    if bt_key in sys.modules:
        return sys.modules[bt_key]
    bt_path = BALATRO_QWEN_RL_SRC / "balatro_text.py"
    spec = importlib.util.spec_from_file_location(bt_key, str(bt_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[bt_key] = mod
    spec.loader.exec_module(mod)
    return mod


balatro_text = _load_balatro_text()

# ActionType integer IDs from jackdaw.env.action_space.ActionType
AT_PLAY_HAND = int(ActionType.PlayHand)          # 0
AT_DISCARD = int(ActionType.Discard)             # 1
AT_SELECT_BLIND = int(ActionType.SelectBlind)    # 2
AT_SKIP_BLIND = int(ActionType.SkipBlind)        # 3
AT_CASH_OUT = int(ActionType.CashOut)            # 4
AT_REROLL = int(ActionType.Reroll)               # 5
AT_NEXT_ROUND = int(ActionType.NextRound)        # 6
AT_SKIP_PACK = int(ActionType.SkipPack)          # 7
AT_BUY_CARD = int(ActionType.BuyCard)            # 8
AT_SELL_JOKER = int(ActionType.SellJoker)        # 9
AT_SELL_CONS = int(ActionType.SellConsumable)    # 10
AT_USE_CONS = int(ActionType.UseConsumable)      # 11
AT_REDEEM_VOUCHER = int(ActionType.RedeemVoucher)  # 12
AT_OPEN_BOOSTER = int(ActionType.OpenBooster)    # 13
AT_PICK_PACK = int(ActionType.PickPackCard)      # 14
AT_SWAP_J_LEFT = int(ActionType.SwapJokersLeft)  # 15
AT_SWAP_J_RIGHT = int(ActionType.SwapJokersRight)  # 16
AT_SWAP_H_LEFT = int(ActionType.SwapHandLeft)    # 17
AT_SWAP_H_RIGHT = int(ActionType.SwapHandRight)  # 18
AT_SORT_RANK = int(ActionType.SortHandRank)      # 19
AT_SORT_SUIT = int(ActionType.SortHandSuit)      # 20
AT_REROLL_BOSS = int(ActionType.RerollBoss)      # 21
AT_BUY_AND_USE = int(ActionType.BuyAndUse)       # 22

TARGET_PHASES = ("blind_select", "selecting_hand", "shop", "pack_opening")


def format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    payload = json.dumps({"name": name, "arguments": arguments}, separators=(", ", ": "))
    return f"<tool_call>\n{payload}\n</tool_call>"


def translate_primitive_action(
    atype: int,
    ent: int | None,
    cards: list[int] | None,
) -> tuple[str, dict[str, Any]] | None:
    """Translate a jackdaw action_table entry `(atype, ent, cards)` to `(tool_name, tool_args)`.

    Returns None for non-LLM UI actions (CashOut, SortHand*, SwapHand*).
    """
    if atype == AT_PLAY_HAND:
        return "play_hand", {"cards": [int(c) for c in (cards or [])]}
    if atype == AT_DISCARD:
        return "discard", {"cards": [int(c) for c in (cards or [])]}
    if atype == AT_SELECT_BLIND:
        return "select_blind", {}
    if atype == AT_SKIP_BLIND:
        return "skip_blind", {}
    if atype == AT_REROLL_BOSS:
        return "reroll_boss", {}
    if atype == AT_REROLL:
        return "reroll", {}
    if atype == AT_NEXT_ROUND:
        return "next_round", {}
    if atype == AT_SKIP_PACK:
        return "skip_pack", {}
    if atype == AT_BUY_CARD:
        assert ent is not None
        return "buy_card", {"index": int(ent)}
    if atype == AT_BUY_AND_USE:
        assert ent is not None
        args: dict[str, Any] = {"index": int(ent)}
        if cards:
            args["targets"] = [int(c) for c in cards]
        return "buy_and_use", args
    if atype == AT_OPEN_BOOSTER:
        assert ent is not None
        return "open_booster", {"index": int(ent)}
    if atype == AT_REDEEM_VOUCHER:
        assert ent is not None
        return "redeem_voucher", {"index": int(ent)}
    if atype == AT_SELL_JOKER:
        assert ent is not None
        return "sell_card", {"area": "jokers", "index": int(ent)}
    if atype == AT_SELL_CONS:
        assert ent is not None
        return "sell_card", {"area": "consumables", "index": int(ent)}
    if atype == AT_USE_CONS:
        assert ent is not None
        args = {"index": int(ent)}
        if cards:
            args["targets"] = [int(c) for c in cards]
        return "use_consumable", args
    if atype == AT_PICK_PACK:
        assert ent is not None
        args = {"index": int(ent)}
        if cards:
            args["targets"] = [int(c) for c in cards]
        return "pick_pack", args
    if atype == AT_SWAP_J_LEFT:
        assert ent is not None
        return "swap_joker", {"index": int(ent), "direction": "left"}
    if atype == AT_SWAP_J_RIGHT:
        assert ent is not None
        return "swap_joker", {"index": int(ent), "direction": "right"}
    # CashOut (4), SwapHandLeft (17), SwapHandRight (18), SortHandRank (19), SortHandSuit (20)
    return None


def _build_obs_row(
    obs_dict: dict[str, np.ndarray],
    env: BalatroGymnasiumEnv,
    cached_ante: int,
    cached_boss: float,
) -> tuple[np.ndarray, int, float]:
    row = np.empty((OBS_LEN,), dtype=np.float32)
    _pack_obs_dict(obs_dict, row)
    np.nan_to_num(row, copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
    cur_a = int(round(float(row[10]) * 8.0))
    if row[2] > 0.5:
        cached_ante = -1
        enrich_obs_row_from_game(row, lambda: env.game, cached_boss=cached_boss)
    elif cur_a != cached_ante:
        cached_boss = enrich_obs_row_from_game(row, lambda: env.game, cached_boss=None)
        cached_ante = cur_a
    else:
        enrich_obs_row_from_game(row, lambda: env.game, cached_boss=cached_boss)
    return row, cached_ante, cached_boss


def run_seed_batch(
    model: torch.nn.Module,
    seeds: list[int],
    captured_vin: list[torch.Tensor],
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]], dict[int, list[np.ndarray]], Counter]:
    """Roll out a batch of seeds on CPU, recording turns and 768-dim v_in latents."""
    n = len(seeds)
    envs = [
        BalatroGymnasiumEnv(
            adapter_factory=DirectAdapter,
            reward_fn=ShapedReward(loss=0.0),
            max_steps=2500,
            end_on_win=True,
        )
        for _ in seeds
    ]
    obs_list = [e.reset(seed=s)[0] for e, s in zip(envs, seeds)]
    active = list(range(n))

    obs_buf = np.empty((n, OBS_LEN), dtype=np.float32)
    apack_buf = np.zeros((n, MAX_PACK_ACTIONS), dtype=np.int32)
    n_prim_buf = np.zeros((n,), dtype=np.int32)
    rplay_buf = np.zeros((n, 12), dtype=np.float32)
    rplay_state = np.zeros((n, 12), dtype=np.float32)
    deckf_buf = np.zeros((n, DECK_FEAT_DIM), dtype=np.float32)
    deckf_state = np.zeros((n, DECK_FEAT_DIM), dtype=np.float32)
    deckf_dirty = [True] * n
    round_start_counts = np.zeros((n, 12), dtype=np.int32)
    cached_ante = [-1] * n
    cached_boss = [0.0] * n
    step_in_ep = [0] * n

    turns_by_seed: dict[int, list[dict[str, Any]]] = {s: [] for s in seeds}
    latents_by_seed: dict[int, list[np.ndarray]] = {s: [] for s in seeds}
    ep_summaries: list[dict[str, Any]] = []
    diag = Counter()

    with torch.no_grad():
        while active:
            m = len(active)
            max_a = 1
            tbls: list[list[tuple[int, int | None, list[int] | None]]] = []

            for row, i in enumerate(active):
                _pack_obs_dict(obs_list[i], obs_buf[row])
                np.nan_to_num(obs_buf[row], copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
                cur_a = int(round(float(obs_buf[row, 10]) * 8.0))
                if obs_buf[row, 2] > 0.5:
                    cached_ante[i] = -1
                    enrich_obs_row_from_game(obs_buf[row], lambda e=envs[i]: e.game, cached_boss=cached_boss[i])
                elif cur_a != cached_ante[i]:
                    cached_boss[i] = enrich_obs_row_from_game(obs_buf[row], lambda e=envs[i]: e.game, cached_boss=None)
                    cached_ante[i] = cur_a
                else:
                    enrich_obs_row_from_game(obs_buf[row], lambda e=envs[i]: e.game, cached_boss=cached_boss[i])

                rplay_buf[row] = rplay_state[i]
                if deckf_dirty[i]:
                    compute_deck_feats(envs[i].game, deckf_state[i])
                    deckf_dirty[i] = False
                deckf_buf[row] = deckf_state[i]

                tbl = envs[i]._core.action_table()
                tbls.append(tbl)
                k_prim = pack_action_table_row(tbl, apack_buf[row])
                n_prim_buf[row] = k_prim
                if obs_buf[row, 3] > 0.5:
                    k = append_swap_buy_actions(envs[i].game, obs_buf[row], apack_buf[row], k_prim)
                else:
                    k = k_prim
                if k > max_a:
                    max_a = k

            obs_t = torch.from_numpy(obs_buf[:m])
            ap_t = torch.from_numpy(apack_buf[:m, :max_a])
            rp_t = torch.from_numpy(rplay_buf[:m])
            df_t = torch.from_numpy(deckf_buf[:m])

            captured_vin.clear()
            logits, values = model(obs_t, ap_t, round_played=rp_t, deck_feats=df_t)
            assert len(captured_vin) == 1, f"Expected 1 captured v_in, got {len(captured_vin)}"
            vin_batch = captured_vin[0].detach().float().cpu().numpy()  # [m, 768]
            vals_np = values.detach().float().cpu().numpy()
            chosen = logits.argmax(dim=-1).cpu().numpy()

            next_active: list[int] = []
            for row, i in enumerate(active):
                seed = seeds[i]
                env = envs[i]
                g = env.game
                phase = str(g.phase)
                a_idx = int(chosen[row])
                pw = int(apack_buf[row, a_idx])
                k_prim = int(n_prim_buf[row])
                atype = (pw >> 17) & 0x3F
                v_est = float(vals_np[row])
                lat_vec = vin_batch[row].copy()
                step_in_ep[i] += 1

                def _record_turn(game_obj: Any, t_name: str, t_args: dict[str, Any], val_f: float, vec_768: np.ndarray, is_swap_part: str | None = None) -> bool:
                    t_phase = str(game_obj.phase)
                    if t_phase not in TARGET_PHASES:
                        diag[f"skip_phase_{t_phase}"] += 1
                        return False
                    if t_phase == "blind_select" and len(game_obj.legal_actions()) <= 1:
                        diag["skip_trivial_blind_select"] += 1
                        return False
                    tc_str = format_tool_call(t_name, t_args)
                    parse = balatro_text.parse_action(tc_str, game_obj)
                    if not (parse.format_ok and parse.tool_exists and parse.legal_ok):
                        diag["illegal_translation"] += 1
                        diag[f"illegal_{t_name}_{parse.error_type}"] += 1
                        return False
                    prompt_text = balatro_text.render_state(
                        game_obj,
                        include_legal_hint=True,
                        include_boss_rules=True,
                        include_top_plays=True,
                    )
                    turns_by_seed[seed].append(
                        {
                            "seed": seed,
                            "phase": t_phase,
                            "ante": int(game_obj.ante),
                            "round": int(game_obj.round),
                            "dollars": int(game_obj.dollars),
                            "prompt_text": prompt_text,
                            "target_tool_call": tc_str,
                            "tool_name": t_name,
                            "exp12_value": round(float(val_f), 6),
                            "from_swap_buy": is_swap_part,
                        }
                    )
                    latents_by_seed[seed].append(vec_768)
                    diag["recorded_turns"] += 1
                    return True

                # Execute action (handling atomic SwapBuyJoker cleanly as sell_card -> buy_card)
                if a_idx >= k_prim and atype == SWAP_BUY_ATYPE:
                    sell_j = ((pw >> 12) & 0x1F) - 1
                    buy_s = (pw & 0xFFF) - 1
                    diag["swap_buy_chosen"] += 1
                    _record_turn(g, "sell_card", {"area": "jokers", "index": int(sell_j)}, v_est, lat_vec, is_swap_part="sell")
                    o1, _, tm1, tr1, inf1 = env.step_factored(
                        FactoredAction(action_type=AT_SELL_JOKER, entity_target=sell_j, card_target=None)
                    )
                    if tm1 or tr1:
                        o, term, trunc, info = o1, bool(tm1), bool(tr1), inf1
                    else:
                        # Compute exact intermediate latent + V(s) for the buy_card step
                        mid_obs_row, cached_ante[i], cached_boss[i] = _build_obs_row(
                            o1, env, cached_ante[i], cached_boss[i]
                        )
                        compute_deck_feats(env.game, deckf_state[i])
                        deckf_dirty[i] = False
                        captured_vin.clear()
                        _, _, mid_val, _, _, _, _ = model.encode_state(
                            torch.from_numpy(mid_obs_row[None, :]),
                            round_played=torch.from_numpy(rplay_state[i : i + 1]),
                            deck_feats=torch.from_numpy(deckf_state[i : i + 1]),
                        )
                        mid_vin = captured_vin[0].detach().float().cpu().numpy()[0].copy()
                        mid_v = float(mid_val.item())
                        buy_tc = format_tool_call("buy_card", {"index": int(buy_s)})
                        buy_parse = balatro_text.parse_action(buy_tc, env.game)
                        if buy_parse.format_ok and buy_parse.tool_exists and buy_parse.legal_ok:
                            _record_turn(env.game, "buy_card", {"index": int(buy_s)}, mid_v, mid_vin, is_swap_part="buy")
                            try:
                                o2, _, tm2, tr2, inf2 = env.step_factored(
                                    FactoredAction(action_type=AT_BUY_CARD, entity_target=buy_s, card_target=None)
                                )
                                o, term, trunc, info = o2, bool(tm2), bool(tr2), inf2
                            except (IllegalActionError, ValueError, IndexError):
                                diag["swap_buy_second_step_failed"] += 1
                                o, term, trunc, info = o1, bool(tm1), bool(tr1), inf1
                        else:
                            diag["swap_buy_second_step_skipped"] += 1
                            o, term, trunc, info = o1, bool(tm1), bool(tr1), inf1
                else:
                    t_raw, e_raw, c_raw = tbls[row][a_idx]
                    translated = translate_primitive_action(int(t_raw), e_raw, c_raw)
                    if translated is not None:
                        t_name, t_args = translated
                        _record_turn(g, t_name, t_args, v_est, lat_vec)
                    else:
                        diag[f"skip_non_llm_atype_{int(t_raw)}"] += 1
                    o, _, tm, tr, info = env.step(a_idx)
                    term, trunc = bool(tm), bool(tr)

                if term or trunc:
                    ep_summaries.append(
                        {
                            "seed": seed,
                            "won": bool(info.get("balatro/won", False)),
                            "ante": int(info.get("balatro/ante_reached", env.game.ante)),
                            "blinds": int(info.get("balatro/rounds_beaten", 0)),
                            "steps": step_in_ep[i],
                            "recorded_turns": len(turns_by_seed[seed]),
                        }
                    )
                else:
                    if atype == AT_REROLL_BOSS:
                        cached_ante[i] = -1
                    if atype in (AT_PLAY_HAND, AT_BUY_CARD, AT_USE_CONS, AT_PICK_PACK, AT_BUY_AND_USE, SWAP_BUY_ATYPE):
                        deckf_dirty[i] = True
                    if atype == AT_SELECT_BLIND:
                        rplay_state[i].fill(0.0)
                        round_start_counts[i] = read_hand_played_counts(env.game)
                    elif atype == AT_PLAY_HAND and o["global"][1] > 0.5:
                        cur_c = read_hand_played_counts(env.game)
                        rplay_state[i] = (cur_c > round_start_counts[i]).astype(np.float32)
                    elif o["global"][1] < 0.5:
                        rplay_state[i].fill(0.0)
                    obs_list[i] = o
                    next_active.append(i)

            active = next_active

    return ep_summaries, turns_by_seed, latents_by_seed, diag


def stratified_subsample(
    indices: list[int],
    turns: list[dict[str, Any]],
    target_k: int,
    rng: random.Random,
) -> list[int]:
    """Stratified subsample by (ante, tool_name) so all antes and rare tools are preserved."""
    if len(indices) <= target_k:
        return list(indices)

    buckets: dict[tuple[int, str], list[int]] = defaultdict(list)
    for idx in indices:
        t = turns[idx]
        buckets[(int(t["ante"]), str(t["tool_name"]))].append(idx)

    # Shuffle each bucket
    for b in buckets.values():
        rng.shuffle(b)

    # Round-robin / proportional allocation with minimum 1 per non-empty bucket
    selected: list[int] = []
    # First pass: proportional quota
    total = len(indices)
    leftovers: list[int] = []
    for key in sorted(buckets.keys()):
        b = buckets[key]
        quota = max(1, int(round(target_k * len(b) / total)))
        quota = min(quota, len(b))
        selected.extend(b[:quota])
        leftovers.extend(b[quota:])

    if len(selected) > target_k:
        rng.shuffle(selected)
        selected = selected[:target_k]
    elif len(selected) < target_k and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: target_k - len(selected)])

    selected.sort()
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare disjoint Ambition-exp12 calibration dataset (CPU-only).")
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--seed-end", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--target-wins", type=int, default=42)
    parser.add_argument("--max-per-phase", type=int, default=1250)
    args = parser.parse_args()

    # Safety guard: NEVER touch eval seeds 10000..10049
    assert args.seed_start >= 1 and args.seed_end <= 250, "Calibration seeds must be strictly within 1..250!"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    device = torch.device("cpu")
    print(f"[prep_exp12_cal] Loading Ambition-exp12 on {device} from {CKPT_PATH} ...")
    model, _ = load_model_from_checkpoint(str(CKPT_PATH), device)
    model.eval()

    # Capture exact 768-dim v_in passed to model.value_head
    captured_vin: list[torch.Tensor] = []

    def _vin_hook(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        captured_vin.append(inp[0])

    hook_handle = model.value_head.register_forward_pre_hook(_vin_hook)

    all_ep_summaries: list[dict[str, Any]] = []
    win_turns: list[dict[str, Any]] = []
    win_latents: list[np.ndarray] = []
    total_diag = Counter()
    wins_collected = 0
    seeds_run = 0

    try:
        for batch_start in range(args.seed_start, args.seed_end + 1, args.batch_size):
            batch_end = min(args.seed_end, batch_start + args.batch_size - 1)
            batch_seeds = list(range(batch_start, batch_end + 1))
            tb = time.perf_counter()
            ep_sums, turns_by_seed, latents_by_seed, diag = run_seed_batch(model, batch_seeds, captured_vin)
            total_diag.update(diag)
            all_ep_summaries.extend(ep_sums)
            seeds_run += len(batch_seeds)

            batch_wins = 0
            for ep in ep_sums:
                if ep["won"]:
                    batch_wins += 1
                    s = ep["seed"]
                    win_turns.extend(turns_by_seed[s])
                    win_latents.extend(latents_by_seed[s])
            wins_collected += batch_wins

            phase_counts_now = Counter(t["phase"] for t in win_turns)
            print(
                f"  Seeds {batch_start:3d}..{batch_end:3d}: +{batch_wins}/{len(batch_seeds)} wins "
                f"(total wins={wins_collected}/{seeds_run}, {len(win_turns)} win-turns, "
                f"phases={dict(phase_counts_now)}) in {time.perf_counter() - tb:.1f}s",
                flush=True,
            )

            if wins_collected >= args.target_wins:
                break
    finally:
        hook_handle.remove()

    assert len(win_turns) == len(win_latents) and len(win_turns) > 0, "No winning turns collected!"
    assert total_diag["illegal_translation"] == 0, f"Found illegal translations: {total_diag}"

    # Verify latent shapes & finiteness
    full_latents_np = np.stack(win_latents, axis=0).astype(np.float32)  # [N_full, 768]
    assert full_latents_np.shape == (len(win_turns), 768), f"Unexpected latent shape: {full_latents_np.shape}"
    assert np.isfinite(full_latents_np).all(), "Non-finite values in latents!"

    # Verify value_head(v_in) reproduces exp12_value to float precision
    with torch.no_grad():
        check_v = model.value_head(torch.from_numpy(full_latents_np[:64])).squeeze(-1).numpy()
        ref_v = np.array([win_turns[k]["exp12_value"] for k in range(min(64, len(win_turns)))], dtype=np.float32)
        max_v_err = float(np.max(np.abs(check_v - ref_v)))
    assert max_v_err < 1e-4, f"value_head(v_in) mismatch: max_err={max_v_err}"

    # Build balanced calibration subset (~4,000-4,800 turns across all 4 phases)
    rng = random.Random(42)
    by_phase: dict[str, list[int]] = defaultdict(list)
    for idx, t in enumerate(win_turns):
        by_phase[t["phase"]].append(idx)

    bal_indices: list[int] = []
    for ph in TARGET_PHASES:
        ph_idxs = by_phase[ph]
        bal_indices.extend(stratified_subsample(ph_idxs, win_turns, args.max_per_phase, rng))
    bal_indices.sort()

    # Save balanced calibration dataset (primary output)
    bal_jsonl_path = DATA_DIR / "exp12_cal_turns.jsonl"
    bal_pt_path = DATA_DIR / "exp12_cal_latents.pt"
    with bal_jsonl_path.open("w", encoding="utf-8") as f:
        for new_idx, orig_idx in enumerate(bal_indices):
            rec = dict(win_turns[orig_idx])
            rec["latent_idx"] = new_idx
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    bal_latents_t = torch.from_numpy(full_latents_np[bal_indices].copy())
    bal_values_t = torch.tensor([win_turns[i]["exp12_value"] for i in bal_indices], dtype=torch.float32)
    bal_phases = [win_turns[i]["phase"] for i in bal_indices]
    bal_tools = [win_turns[i]["tool_name"] for i in bal_indices]
    bal_seeds = [win_turns[i]["seed"] for i in bal_indices]
    bal_antes = [win_turns[i]["ante"] for i in bal_indices]

    torch.save(
        {
            "latents": bal_latents_t,
            "values": bal_values_t,
            "phases": bal_phases,
            "tool_names": bal_tools,
            "seeds": bal_seeds,
            "antes": bal_antes,
            "latent_layout": "v_in = [g_ctx (0:192), hand_mean (192:384), joker_mean (384:576), shop_mean (576:768)]",
            "checkpoint": str(CKPT_PATH),
        },
        bal_pt_path,
    )

    # Also save full winning-run dataset
    full_jsonl_path = DATA_DIR / "exp12_cal_turns_full.jsonl"
    full_pt_path = DATA_DIR / "exp12_cal_latents_full.pt"
    with full_jsonl_path.open("w", encoding="utf-8") as f:
        for idx, orig in enumerate(win_turns):
            rec = dict(orig)
            rec["latent_idx"] = idx
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    torch.save(
        {
            "latents": torch.from_numpy(full_latents_np),
            "values": torch.tensor([t["exp12_value"] for t in win_turns], dtype=torch.float32),
            "phases": [t["phase"] for t in win_turns],
            "tool_names": [t["tool_name"] for t in win_turns],
            "seeds": [t["seed"] for t in win_turns],
            "antes": [t["ante"] for t in win_turns],
            "latent_layout": "v_in = [g_ctx (0:192), hand_mean (192:384), joker_mean (384:576), shop_mean (576:768)]",
            "checkpoint": str(CKPT_PATH),
        },
        full_pt_path,
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "checkpoint": str(CKPT_PATH),
        "device": "cpu",
        "seeds_range": [args.seed_start, args.seed_start + seeds_run - 1],
        "seeds_run": seeds_run,
        "winning_runs": wins_collected,
        "win_rate": round(wins_collected / max(1, seeds_run), 4),
        "elapsed_sec": round(elapsed, 2),
        "legality_verified_pct": 100.0 if total_diag["illegal_translation"] == 0 else -1.0,
        "illegal_translations": int(total_diag["illegal_translation"]),
        "value_head_reconstruction_max_err": max_v_err,
        "latent_shape_balanced": list(bal_latents_t.shape),
        "latent_shape_full": list(full_latents_np.shape),
        "latent_layout": "v_in = [g_ctx (0:192), hand_mean (192:384), joker_mean (384:576), shop_mean (576:768)]",
        "balanced_total_turns": len(bal_indices),
        "balanced_phase_counts": dict(Counter(bal_phases)),
        "balanced_tool_counts": dict(Counter(bal_tools)),
        "balanced_ante_counts": {str(k): v for k, v in sorted(Counter(bal_antes).items())},
        "full_total_turns": len(win_turns),
        "full_phase_counts": dict(Counter(t["phase"] for t in win_turns)),
        "full_tool_counts": dict(Counter(t["tool_name"] for t in win_turns)),
        "diagnostics": dict(total_diag),
        "files": {
            "balanced_jsonl": str(bal_jsonl_path),
            "balanced_latents_pt": str(bal_pt_path),
            "full_jsonl": str(full_jsonl_path),
            "full_latents_pt": str(full_pt_path),
        },
    }
    summary_path = DATA_DIR / "exp12_cal_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== EXP12 CALIBRATION DATASET READY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
