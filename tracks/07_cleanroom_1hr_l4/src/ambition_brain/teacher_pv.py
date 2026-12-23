"""Standalone `player_view(episode_key)`-only wrapper for offline training teacher `Ambition-exp24` (1.36M).

Used strictly during offline dataset generation & Stage-3 training-time DAgger (NEVER at evaluation time!).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
import numpy as np
import torch
from jackdaw.core import Game, ViewTracker
from jackdaw.env.action_space import ActionType
from jackdaw.env.observation import center_key_id, encode_observation
from jackdaw.env.rust_gym import ENTITY_INFO, OBS_LEN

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
from src.ambition_brain.model import BalatroEntityActionNet, ModelConfig
from src.human_balatro_env import parse_tool_call

AT_PLAY_HAND = int(ActionType.PlayHand)
AT_DISCARD = int(ActionType.Discard)
AT_SELECT_BLIND = int(ActionType.SelectBlind)
AT_SKIP_BLIND = int(ActionType.SkipBlind)
AT_REROLL = int(ActionType.Reroll)
AT_NEXT_ROUND = int(ActionType.NextRound)
AT_SKIP_PACK = int(ActionType.SkipPack)
AT_BUY_CARD = int(ActionType.BuyCard)
AT_SELL_JOKER = int(ActionType.SellJoker)
AT_SELL_CONS = int(ActionType.SellConsumable)
AT_USE_CONS = int(ActionType.UseConsumable)
AT_REDEEM_VOUCHER = int(ActionType.RedeemVoucher)
AT_OPEN_BOOSTER = int(ActionType.OpenBooster)
AT_PICK_PACK = int(ActionType.PickPackCard)
AT_SWAP_J_LEFT = int(ActionType.SwapJokersLeft)
AT_SWAP_J_RIGHT = int(ActionType.SwapJokersRight)
AT_SWAP_H_LEFT = int(ActionType.SwapHandLeft)
AT_SWAP_H_RIGHT = int(ActionType.SwapHandRight)
AT_SORT_RANK = int(ActionType.SortHandRank)
AT_SORT_SUIT = int(ActionType.SortHandSuit)
AT_REROLL_BOSS = int(ActionType.RerollBoss)
AT_BUY_AND_USE = int(ActionType.BuyAndUse)


def _pack_obs_dict(obs: dict[str, np.ndarray], out_row: np.ndarray) -> None:
    o = 0
    for k in ("global", "hand_card", "joker", "consumable", "shop_item", "pack_card", "entity_counts"):
        arr = obs[k].reshape(-1)
        n = arr.shape[0]
        out_row[o : o + n] = arr
        o += n


def load_ambition_checkpoint(
    ckpt_path: str | Path, device: torch.device
) -> tuple[BalatroEntityActionNet, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mc = dict(ckpt["model_config"])
    for k, default_v in (
        ("use_pack_center_emb", False),
        ("use_boss_blind_emb", False),
        ("use_slot_pos_emb", False),
        ("use_joker_score_feats", False),
        ("use_center_meta", False),
        ("use_aux_score_head", False),
        ("use_round_state", False),
        ("use_swap_buy", False),
        ("use_endless_feats", False),
        ("use_shop_synergy_feats", False),
        ("use_drspectred_v9", False),
        ("use_stier_shop_prior", False),
        ("use_death_order_feats", False),
        ("use_death_pack_prior", False),
        ("deck_feat_dim", 10),
    ):
        mc.setdefault(k, default_v)
    mcfg = ModelConfig(**mc)
    model = BalatroEntityActionNet(mcfg).to(device)
    model.load_weights_flexible(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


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


class AmbitionTeacherPV:
    """Strictly `player_view`-only offline training teacher (`Ambition-exp24`), banning swap_hand/swap_joker loops."""

    def __init__(self, ckpt_path: str | Path, device: str = "cpu") -> None:
        self.ckpt_path = Path(ckpt_path)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.model, self.ckpt = load_ambition_checkpoint(self.ckpt_path, self.device)
        self.model.eval()
        self.enrich_pv = bool(self.model.cfg.use_pack_center_emb or self.model.cfg.use_boss_blind_emb)
        self.use_rs = bool(getattr(self.model.cfg, "use_round_state", False))
        self.use_sb = bool(getattr(self.model.cfg, "use_swap_buy", False))
        self.use_ef = bool(getattr(self.model.cfg, "use_endless_feats", False))
        self._rng_state = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x123456789ABCDEF1)
        self._queued_buy: dict[int, int] = {}
        self._shop_streak: dict[int, int] = {}
        self._trackers: dict[int, ViewTracker] = {}

    def reset_slot(self, slot_id: int) -> None:
        self._queued_buy.pop(slot_id, None)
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
        forbid_swaps: bool = True,
    ) -> tuple[str, dict[str, Any], str]:
        phase = str(pv.get("phase") or "")
        if slot_id in self._queued_buy:
            buy_s = self._queued_buy.pop(slot_id)
            if phase == "shop":
                tc_cand = f'<tool_call>\n{json.dumps({"name": "buy_card", "arguments": {"index": buy_s}}, separators=(",", ":"))}\n</tool_call>'
                p_cand = parse_tool_call(tc_cand, pv, legal, enable_macros=True)
                if p_cand.legal_ok:
                    self._get_view_game(slot_id, pv)
                    self._step_tracker(slot_id, p_cand.vanilla_actions)
                    self._shop_streak[slot_id] = self._shop_streak.get(slot_id, 0) + 1
                    return "buy_card", {"index": buy_s}, tc_cand

        if phase == "shop" and self._shop_streak.get(slot_id, 0) >= 40:
            tc_nr = '<tool_call>\n{"name":"next_round","arguments":{}}\n</tool_call>'
            p_nr = parse_tool_call(tc_nr, pv, legal, enable_macros=True)
            if p_nr.legal_ok:
                self._get_view_game(slot_id, pv)
                self._step_tracker(slot_id, p_nr.vanilla_actions)
                self._shop_streak[slot_id] = 0
                return "next_round", {}, tc_nr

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
        if forbid_swaps:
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
                    self._shop_streak[slot_id] = self._shop_streak.get(slot_id, 0) + 1
                    return tname, targs, tc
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
                self._shop_streak[slot_id] = (self._shop_streak.get(slot_id, 0) + 1) if phase == "shop" else 0
                return tname, targs, tc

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
        return tname, targs, tc
