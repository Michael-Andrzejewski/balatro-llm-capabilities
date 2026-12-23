"""100% Human-Equivalent `player_view(episode_key)` Wrapper for `Ambition` (`BalatroEntityActionNet`, 1.36M).

Compliance guarantees:
  - Consumes EXCLUSIVELY `pv = env.player_view` and `legal = env.legal_actions` (`Legality.VANILLA`).
  - Reconstructs a strictly redacted Arena view via `Game.from_player_view(pv)` (zero access to
    raw `env._game`, zero hidden cards, zero draw-pile order, zero RNG, zero `preview_play`).
  - Maps 100% of Ambition's actions (including `SwapBuyJoker` 2-step Sell->Buy and right-to-left
    swap normalization) cleanly into our 18-tool `L22` QR-orthogonal residual vector `z_act`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
import numpy as np
import torch
from jackdaw.core import Game, ViewTracker
from jackdaw.env.action_space import ActionType
from jackdaw.env.observation import center_key_id, encode_observation
from jackdaw.env.rust_gym import ENTITY_INFO, OBS_LEN

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ambition_brain.action_pack import (
    BLIND_KEY_TO_ID,
    DECK_FEAT_DIM,
    HAND_ORDER,
    MAX_PACK_ACTIONS,
    SWAP_BUY_ATYPE,
    _EDITION_TO_ID,
    _PACK_OFFSET,
    _PACK_WIDTH,
    append_swap_buy_actions,
    compute_deck_feats,
    pack_action_table_row,
)
from src.ambition_brain.evaluate import _pack_obs_dict, load_model_from_checkpoint
from src.frankenstein_v2.residual_graft_2b import encode_tool_call_to_z_act
from src.human_balatro_env import (
    HumanBalatroEnv,
    format_score_compact,
    parse_tool_call,
    sanitize_hand_score_decimal,
)
from src.overseer_audit import audit_run, official_arithmetic_mean

AT_PLAY_HAND = int(ActionType.PlayHand)            # 0
AT_DISCARD = int(ActionType.Discard)               # 1
AT_SELECT_BLIND = int(ActionType.SelectBlind)      # 2
AT_SKIP_BLIND = int(ActionType.SkipBlind)          # 3
AT_REROLL = int(ActionType.Reroll)                 # 5
AT_NEXT_ROUND = int(ActionType.NextRound)          # 6
AT_SKIP_PACK = int(ActionType.SkipPack)            # 7
AT_BUY_CARD = int(ActionType.BuyCard)              # 8
AT_SELL_JOKER = int(ActionType.SellJoker)          # 9
AT_SELL_CONS = int(ActionType.SellConsumable)      # 10
AT_USE_CONS = int(ActionType.UseConsumable)        # 11
AT_REDEEM_VOUCHER = int(ActionType.RedeemVoucher)  # 12
AT_OPEN_BOOSTER = int(ActionType.OpenBooster)      # 13
AT_PICK_PACK = int(ActionType.PickPackCard)        # 14
AT_SWAP_J_LEFT = int(ActionType.SwapJokersLeft)    # 15
AT_SWAP_J_RIGHT = int(ActionType.SwapJokersRight)  # 16
AT_SWAP_H_LEFT = int(ActionType.SwapHandLeft)      # 17
AT_SWAP_H_RIGHT = int(ActionType.SwapHandRight)    # 18
AT_SORT_RANK = int(ActionType.SortHandRank)        # 19
AT_SORT_SUIT = int(ActionType.SortHandSuit)        # 20
AT_REROLL_BOSS = int(ActionType.RerollBoss)        # 21
AT_BUY_AND_USE = int(ActionType.BuyAndUse)         # 22


def _enrich_obs_from_pv(obs_row: np.ndarray, pv: dict[str, Any]) -> None:
    if obs_row[4] > 0.5:
        cards = (pv.get("pack") or {}).get("cards") or []
        for k, c in enumerate(cards[:5]):
            base = _PACK_OFFSET + k * _PACK_WIDTH
            obs_row[base + 14] = center_key_id(c.get("key") or "") / 299.0
            ed = c.get("edition")
            if ed:
                obs_row[base + 4] = _EDITION_TO_ID.get(str(ed).lower(), obs_row[base + 4])
    bkey = str(((pv.get("blinds") or {}).get("Boss") or {}).get("key") or "")
    if not bkey:
        bkey = str((pv.get("blind") or {}).get("key") or "")
    if bkey and bkey not in ("bl_small", "bl_big"):
        obs_row[26] = BLIND_KEY_TO_ID.get(bkey, 0) / 30.0


def _translate_to_tool_call(
    atype: int, ent: int | None, cards: list[int] | None
) -> tuple[str, dict[str, Any]] | None:
    """Translate action_table entry to canonical `(tool_name, args)` in our 18-tool L22 vocabulary."""
    if atype == AT_PLAY_HAND:
        return "play_hand", {"cards": sorted(int(c) for c in (cards or []))}
    if atype == AT_DISCARD:
        return "discard", {"cards": sorted(int(c) for c in (cards or []))}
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
    if atype == AT_BUY_CARD and ent is not None:
        return "buy_card", {"index": int(ent)}
    if atype == AT_BUY_AND_USE and ent is not None:
        args: dict[str, Any] = {"index": int(ent)}
        if cards:
            args["targets"] = sorted(int(c) for c in cards)
        return "buy_and_use", args
    if atype == AT_OPEN_BOOSTER and ent is not None:
        return "open_booster", {"index": int(ent)}
    if atype == AT_REDEEM_VOUCHER and ent is not None:
        return "redeem_voucher", {"index": int(ent)}
    if atype == AT_SELL_JOKER and ent is not None:
        return "sell_card", {"area": "jokers", "index": int(ent)}
    if atype == AT_SELL_CONS and ent is not None:
        return "sell_card", {"area": "consumables", "index": int(ent)}
    if atype == AT_USE_CONS and ent is not None:
        args = {"index": int(ent)}
        if cards:
            args["targets"] = sorted(int(c) for c in cards)
        return "use_consumable", args
    if atype == AT_PICK_PACK and ent is not None:
        args = {"index": int(ent)}
        if cards:
            args["targets"] = sorted(int(c) for c in cards)
        return "pick_pack", args
    # Normalize right-swap(i) -> left-swap(i+1) for exact 18-tool L22 compatibility!
    if atype == AT_SWAP_J_LEFT and ent is not None:
        return "swap_joker", {"index": int(ent), "direction": "left"}
    if atype == AT_SWAP_J_RIGHT and ent is not None:
        return "swap_joker", {"index": int(ent) + 1, "direction": "left"}
    if atype == AT_SWAP_H_LEFT and ent is not None:
        return "swap_hand", {"index": int(ent), "direction": "left"}
    if atype == AT_SWAP_H_RIGHT and ent is not None:
        return "swap_hand", {"index": int(ent) + 1, "direction": "left"}
    return None


def _encode_view_to_obs_row(vg: Game, pv: dict[str, Any], enrich_pv: bool) -> np.ndarray:
    gobs = encode_observation(vg).to_game_observation()
    obs_dict: dict[str, np.ndarray] = {"global": gobs.global_context.astype(np.float32)}
    counts: list[int] = []
    for name, max_count, feat_dim in ENTITY_INFO:
        arr = gobs.entities.get(name)
        padded = np.zeros((max_count, feat_dim), dtype=np.float32)
        if arr is not None and arr.shape[0] > 0:
            n = min(arr.shape[0], max_count)
            padded[:n] = arr[:n]
            counts.append(n)
        else:
            counts.append(0)
        obs_dict[name] = padded
    obs_dict["entity_counts"] = np.array(counts, dtype=np.float32)
    row = np.empty((OBS_LEN,), dtype=np.float32)
    _pack_obs_dict(obs_dict, row)
    np.nan_to_num(row, copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
    if enrich_pv:
        _enrich_obs_from_pv(row, pv)
    return row


class AmbitionPlayerViewPolicy:
    """Strictly `player_view(episode_key)`-only inference wrapper for `BalatroEntityActionNet` (1.36M)."""

    def __init__(self, ckpt_path: str | Path, device: str = "cuda") -> None:
        self.ckpt_path = Path(ckpt_path)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.model, self.ckpt = load_model_from_checkpoint(str(self.ckpt_path), self.device)
        self.model.eval()
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.enrich_pv = bool(self.model.cfg.use_pack_center_emb or self.model.cfg.use_boss_blind_emb)
        self.use_rs = bool(getattr(self.model.cfg, "use_round_state", False))
        self.use_sb = bool(getattr(self.model.cfg, "use_swap_buy", False))
        self.use_ef = bool(getattr(self.model.cfg, "use_endless_feats", False))
        self._rng_state = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x123456789ABCDEF1)
        self._queued_buy: dict[int, int] = {}
        self._free_streak: dict[int, int] = {}
        self._shop_streak: dict[int, int] = {}
        self._trackers: dict[int, ViewTracker] = {}

    def reset_slot(self, slot_id: int) -> None:
        self._queued_buy.pop(slot_id, None)
        self._free_streak.pop(slot_id, None)
        self._shop_streak.pop(slot_id, None)
        self._trackers.pop(slot_id, None)

    def _get_view_game(self, slot_id: int, pv: dict[str, Any]) -> Game:
        tr = self._trackers.setdefault(slot_id, ViewTracker())
        try:
            return tr.update(pv)
        except Exception:
            tr.reset()
            return tr.update(pv)

    def _step_tracker(self, slot_id: int, vanilla_actions: list[Any]) -> None:
        tr = self._trackers.get(slot_id)
        if tr is None:
            return
        for va in vanilla_actions:
            try:
                tr.step(va)
            except Exception:
                break

    @torch.no_grad()
    def decide(
        self,
        pv: dict[str, Any],
        legal: list[Any],
        *,
        slot_id: int = 0,
    ) -> tuple[str, dict[str, Any], np.ndarray, str]:
        """Choose the best legal move strictly from `(pv, legal)`.

        Returns `(tool_name, tool_args, z_act_50, canonical_tc_str)`.
        """
        phase = str(pv.get("phase") or "")

        # 1. Execute queued second half of atomic SwapBuyJoker if still in shop & legal
        if slot_id in self._queued_buy:
            buy_s = self._queued_buy.pop(slot_id)
            if phase == "shop":
                tc_cand = f'<tool_call>\n{json.dumps({"name": "buy_card", "arguments": {"index": buy_s}}, separators=(",", ":"))}\n</tool_call>'
                p_cand = parse_tool_call(tc_cand, pv, legal, enable_macros=True)
                if p_cand.legal_ok:
                    self._get_view_game(slot_id, pv)
                    self._step_tracker(slot_id, p_cand.vanilla_actions)
                    self._free_streak[slot_id] = 0
                    self._shop_streak[slot_id] = self._shop_streak.get(slot_id, 0) + 1
                    args = {"index": buy_s}
                    return "buy_card", args, encode_tool_call_to_z_act("buy_card", args), tc_cand

        # Safety guard against infinite shop loops
        if phase == "shop" and self._shop_streak.get(slot_id, 0) >= 55:
            tc_nr = '<tool_call>\n{"name":"next_round","arguments":{}}\n</tool_call>'
            p_nr = parse_tool_call(tc_nr, pv, legal, enable_macros=True)
            if p_nr.legal_ok:
                self._get_view_game(slot_id, pv)
                self._step_tracker(slot_id, p_nr.vanilla_actions)
                self._shop_streak[slot_id] = 0
                return "next_round", {}, encode_tool_call_to_z_act("next_round", {}), tc_nr

        # 2. Reconstruct strictly redacted Arena view purely from `pv` via ViewTracker
        vg = self._get_view_game(slot_id, pv)
        obs_row = _encode_view_to_obs_row(vg, pv, enrich_pv=self.enrich_pv)

        rplay = np.zeros((1, 12), dtype=np.float32)
        if self.use_rs and phase == "selecting_hand":
            hands_pv = pv.get("hands") or {}
            for h_idx, h_name in enumerate(HAND_ORDER):
                rplay[0, h_idx] = 1.0 if (hands_pv.get(h_name) or {}).get("played_this_round", 0) > 0 else 0.0

        deckf = np.zeros((1, DECK_FEAT_DIM), dtype=np.float32)
        if self.use_ef:
            compute_deck_feats(vg, deckf[0])

        raw_tbl, self._rng_state = vg._g.action_table(self._rng_state)
        # Filter out sort_hand (19, 20) — outside 18-tool L22 vocab; also stop free-swap streaks >= 5
        if self._free_streak.get(slot_id, 0) >= 5:
            filtered = [a for a in raw_tbl if not (15 <= a[0] <= 20)]
        else:
            filtered = [a for a in raw_tbl if a[0] not in (AT_SORT_RANK, AT_SORT_SUIT)]
        if filtered:
            raw_tbl = filtered

        apack = np.zeros((1, MAX_PACK_ACTIONS), dtype=np.int32)
        k_prim = pack_action_table_row(raw_tbl, apack[0])
        if self.use_sb and phase == "shop":
            k_tot = append_swap_buy_actions(vg, obs_row, apack[0], k_prim)
        else:
            k_tot = k_prim

        obs_t = torch.from_numpy(obs_row).unsqueeze(0).to(self.device)
        ap_t = torch.from_numpy(apack[:, : max(1, k_tot)]).to(self.device)
        rp_t = torch.from_numpy(rplay).to(self.device) if self.use_rs else None
        df_t = torch.from_numpy(deckf).to(self.device) if self.use_ef else None

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            logits, _ = self.model(obs_t, ap_t, round_played=rp_t, deck_feats=df_t)
        order = logits[0, : max(1, k_tot)].float().argsort(descending=True).cpu().tolist()

        # Pick highest-scoring action verified 100% legal under HumanBalatroEnv's Legality.VANILLA
        for ai in order:
            pw = int(apack[0, ai])
            atype = (pw >> 17) & 0x3F
            if atype == SWAP_BUY_ATYPE and ai >= k_prim:
                sell_j = ((pw >> 12) & 0x1F) - 1
                buy_s = (pw & 0xFFF) - 1
                tname, targs = "sell_card", {"area": "jokers", "index": sell_j}
                tc = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
                p_sb = parse_tool_call(tc, pv, legal, enable_macros=True)
                if p_sb.legal_ok:
                    self._step_tracker(slot_id, p_sb.vanilla_actions)
                    self._queued_buy[slot_id] = buy_s
                    self._free_streak[slot_id] = 0
                    self._shop_streak[slot_id] = self._shop_streak.get(slot_id, 0) + 1
                    return tname, targs, encode_tool_call_to_z_act(tname, targs), tc
                continue

            if ai >= len(raw_tbl):
                continue
            t, e, c = raw_tbl[ai]
            tr = _translate_to_tool_call(t, e, c)
            if tr is None:
                continue
            tname, targs = tr
            tc = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
            p_ok = parse_tool_call(tc, pv, legal, enable_macros=True)
            if p_ok.legal_ok:
                self._step_tracker(slot_id, p_ok.vanilla_actions)
                if tname in ("swap_joker", "swap_hand"):
                    self._free_streak[slot_id] = self._free_streak.get(slot_id, 0) + 1
                else:
                    self._free_streak[slot_id] = 0
                self._shop_streak[slot_id] = (self._shop_streak.get(slot_id, 0) + 1) if phase == "shop" else 0
                return tname, targs, encode_tool_call_to_z_act(tname, targs), tc

        # Ultra-rare fallback: first legal vanilla action
        if legal:
            a0 = legal[0]
            if isinstance(a0, act.NextRound):
                tname, targs = "next_round", {}
            elif isinstance(a0, act.SelectBlind):
                tname, targs = "select_blind", {}
            elif isinstance(a0, act.SkipPack):
                tname, targs = "skip_pack", {}
            elif isinstance(a0, act.PlayHand):
                tname, targs = "play_hand", {"cards": list(a0.card_indices)}
            else:
                tname, targs = "play_hand", {"cards": [0]}
        else:
            tname, targs = "next_round", {}
        tc = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
        return tname, targs, encode_tool_call_to_z_act(tname, targs), tc


def evaluate_ambition_pv_standalone(
    ckpt_path: Path,
    *,
    seeds: list[str],
    run_id: str,
    deck: str = "b_red",
    stake: int = 1,
    device: str = "cuda",
) -> dict[str, Any]:
    """Evaluate Ambition strictly through `HumanBalatroEnv` (`player_view` ONLY) + Overseer Tier-1 audit!"""
    pol = AmbitionPlayerViewPolicy(ckpt_path, device=device)
    logs_dir = PROJECT_ROOT / "logs" / run_id / "transcripts"
    res_dir = PROJECT_ROOT / "results" / run_id
    aud_dir = PROJECT_ROOT / "audits" / run_id
    logs_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    scores: list[Decimal] = []
    antes: list[int] = []
    a8_wins = 0
    legal_turns = total_turns = 0
    t0 = time.perf_counter()

    for idx, seed in enumerate(seeds):
        pol.reset_slot(idx)
        env = HumanBalatroEnv(
            back=deck, stake=stake, endless=True, enable_macros=True,
            auto_advance_cashout=True, invalid_action_mode="retry_then_forfeit", max_turns=2500,
        )
        env.reset(
            seed=seed, run_id=run_id,
            model_id="Ambition-PV-1.36M (player_view-only)",
            checkpoint_path=str(ckpt_path), checkpoint_sha256="ambition_pv",
            decoding={"temperature": 0.0, "unconstrained": True},
        )
        while not env.done:
            _, _, _, tc = pol.decide(env.player_view, env.legal_actions, slot_id=idx)
            sr = env.step(tc)
            total_turns += 1
            if sr.legal_ok:
                legal_turns += 1
        ep_sum = env.finalize_episode(transcript_path=logs_dir / f"seed_{seed}_stake{stake}.jsonl")
        sc = sanitize_hand_score_decimal(ep_sum.best_hand_decimal)
        scores.append(sc)
        antes.append(int(ep_sum.final_ante or 1))
        if bool(ep_sum.won_ante8):
            a8_wins += 1

    mean_res = official_arithmetic_mean(scores)
    mean_dec = sanitize_hand_score_decimal(mean_res["arith_mean_str"])
    log10s = [math.log10(max(1.0, float(min(s, Decimal("1e300"))))) for s in scores]
    geo = 10.0 ** (sum(log10s) / max(1, len(log10s)))
    max_dec = max(scores) if scores else Decimal(0)
    aud_rep = audit_run(PROJECT_ROOT / "logs" / run_id, aud_dir, run_id=run_id)
    ov_passed = bool(aud_rep.get("all_passed") or aud_rep.get("overall_pass") or aud_rep.get("passed"))

    summary = {
        "run_id": run_id,
        "n_seeds": len(seeds),
        "param_count": pol.param_count,
        "arith_mean_str": mean_res["arith_mean_str"],
        "arith_mean_compact": format_score_compact(mean_dec, is_target=False),
        "geo_mean": round(geo, 2),
        "max_hand_str": format_score_compact(max_dec, is_target=False),
        "ante8_wins": a8_wins,
        "ante8_win_rate": round(a8_wins / max(1, len(seeds)), 4),
        "mean_ante": round(sum(antes) / max(1, len(antes)), 2),
        "max_ante": max(antes) if antes else 1,
        "legal_rate": round(legal_turns / max(1, total_turns), 5),
        "total_turns": total_turns,
        "overseer_all_passed": ov_passed,
        "overseer_flags": int(aud_rep.get("total_flags", aud_rep.get("overseer_flags_total", 0))),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== STANDALONE Ambition-PV ({run_id}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    from src.eval_highscore import SEED_SUITES
    from src.run_judge_50 import parse_seeds_input

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/ambition_brain/exp20_init.pt")
    ap.add_argument("--suite", type=str, default="dev20")
    ap.add_argument("--seeds-file", type=str, default=None)
    ap.add_argument("--run-id", type=str, default="ambition_pv_dev20")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    if args.seeds_file:
        seeds = parse_seeds_input(seeds_file=args.seeds_file)
        deck, stake = "b_red", 1
    else:
        spec = SEED_SUITES[args.suite]
        seeds = list(spec["seeds"])
        deck, stake = str(spec["deck"]), int(spec["stake"])

    evaluate_ambition_pv_standalone(
        PROJECT_ROOT / args.ckpt, seeds=seeds, run_id=args.run_id, deck=deck, stake=stake, device=args.device,
    )


if __name__ == "__main__":
    main()
