"""Live CPU `Ambition-exp12` (`1.36M`) Coprocessor Wrapper for `Qwen/Qwen3.5-2B` Augmentation.

Strictly read-only imports from `balatro-bot` and `balatro-qwen-rl`.
Runs `Ambition-exp12` on CPU in <1ms/turn directly on live `BalatroSkillEnv.game` objects,
returning:
  - `v_in`: `[B, 768]` pooled entity latent `[g_ctx, hand_mean, joker_mean, shop_mean]`
  - `values`: `[B]` calibrated win-value `V_exp12(s)`
  - `action_dists`: per-state legal `<tool_call>` action strings + exact `exp12` log-probs / probs
  - `entropies`: per-state policy entropy `H(pi_exp12)`
  - `top1_margins`: per-state logit margin `logit(a_1) - logit(a_2)`

Also handles `SwapBuyJoker` cleanly (translating to `sell_card` on turn t and queuing
`buy_card` on turn t+1 if the model chooses that sell).
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

BALATRO_BOT_ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-bot")
EXP12_CKPT_PATH = BALATRO_BOT_ROOT / "runs" / "exp12_ambition_v84_huber_splitadv_40M" / "best_winrate.pt"

from jackdaw.env.action_space import ActionType
from jackdaw.env.observation import encode_observation
from jackdaw.env.rust_gym import ENTITY_INFO, OBS_LEN

# ActionType integer IDs
AT_PLAY_HAND = int(ActionType.PlayHand)            # 0
AT_DISCARD = int(ActionType.Discard)               # 1
AT_SELECT_BLIND = int(ActionType.SelectBlind)      # 2
AT_SKIP_BLIND = int(ActionType.SkipBlind)          # 3
AT_CASH_OUT = int(ActionType.CashOut)              # 4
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


def _load_balatro_bot_modules() -> tuple[Any, Any]:
    """Import `action_pack` and `evaluate` read-only from `balatro-bot/src` without colliding with local `src`."""
    ap_key = "_bb_action_pack"
    ev_key = "_bb_evaluate"
    if ap_key in sys.modules and ev_key in sys.modules:
        return sys.modules[ap_key], sys.modules[ev_key]

    bb_src = BALATRO_BOT_ROOT / "src"
    # Save existing `src` modules to avoid collisions
    saved = {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}
    try:
        dummy = types.ModuleType("src")
        dummy.__path__ = [str(bb_src)]  # type: ignore[attr-defined]
        sys.modules["src"] = dummy
        for sub in ("center_meta", "action_pack", "model", "evaluate"):
            p = bb_src / f"{sub}.py"
            if p.exists():
                spec = importlib.util.spec_from_file_location(f"src.{sub}", str(p))
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                sys.modules[f"src.{sub}"] = mod
                spec.loader.exec_module(mod)
        ap_mod = sys.modules["src.action_pack"]
        ev_mod = sys.modules["src.evaluate"]
        sys.modules[ap_key] = ap_mod
        sys.modules[ev_key] = ev_mod
    finally:
        # Restore original `src` namespace cleanly
        for k in list(sys.modules.keys()):
            if k == "src" or k.startswith("src."):
                del sys.modules[k]
        sys.modules.update(saved)

    return ap_mod, ev_mod


_bb_action_pack, _bb_evaluate = _load_balatro_bot_modules()

DECK_FEAT_DIM: int = _bb_action_pack.DECK_FEAT_DIM
MAX_PACK_ACTIONS: int = _bb_action_pack.MAX_PACK_ACTIONS
SWAP_BUY_ATYPE: int = _bb_action_pack.SWAP_BUY_ATYPE
HAND_ORDER: list[str] = list(_bb_action_pack.HAND_ORDER)
append_swap_buy_actions = _bb_action_pack.append_swap_buy_actions
compute_deck_feats = _bb_action_pack.compute_deck_feats
enrich_obs_row_from_game = _bb_action_pack.enrich_obs_row_from_game
pack_action_table_row = _bb_action_pack.pack_action_table_row
read_hand_played_counts = _bb_action_pack.read_hand_played_counts
_pack_obs_dict = _bb_evaluate._pack_obs_dict
load_model_from_checkpoint = _bb_evaluate.load_model_from_checkpoint


def format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    payload = json.dumps({"name": name, "arguments": arguments}, separators=(", ", ": "))
    return f"<tool_call>\n{payload}\n</tool_call>"


def translate_primitive_action(
    atype: int,
    ent: int | None,
    cards: list[int] | None,
) -> tuple[str, dict[str, Any]] | None:
    """Translate a jackdaw action_table entry `(atype, ent, cards)` to `(tool_name, tool_args)`."""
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
    return None


def game_to_obs_row(game: Any) -> np.ndarray:
    """Convert a live `jackdaw.core.Game` directly into `exp12`'s enriched `OBS_LEN` float32 vector."""
    gobs = encode_observation(game).to_game_observation()
    obs_dict: dict[str, np.ndarray] = {
        "global": gobs.global_context.astype(np.float32),
    }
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
    enrich_obs_row_from_game(row, lambda: game, cached_boss=None)
    return row


class Exp12Coprocessor:
    """Frozen `Ambition-exp12` (`1,364,754` params) running on CPU in <1ms/turn."""

    def __init__(
        self,
        ckpt_path: str | Path = EXP12_CKPT_PATH,
        device: str = "cpu",
    ) -> None:
        self.ckpt_path = Path(ckpt_path)
        self.device = torch.device(device)
        self.model, _ = load_model_from_checkpoint(str(self.ckpt_path), self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.num_params: int = sum(p.numel() for p in self.model.parameters())

        # Hook `value_head` input to capture exact 768-dim `v_in`
        self._captured_vin: list[torch.Tensor] = []
        self._hook = self.model.value_head.register_forward_pre_hook(self._vin_hook)

        # Deterministic RNG state for Rust action_table sampling
        self._rng_state = (
            0x9E3779B97F4A7C15,
            0xBF58476D1CE4E5B9,
            0x94D049BB133111EB,
            0x123456789ABCDEF1,
        )
        # Per-env episode trackers (keyed by env_id)
        self._round_start_counts: dict[int, np.ndarray] = {}
        self._last_round: dict[int, int] = {}
        self._queued_buy: dict[int, int] = {}
        self._swap_streak: dict[int, int] = {}

    def _vin_hook(self, _mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        self._captured_vin.append(inp[0].detach())

    def reset_env_state(self, env_id: int) -> None:
        self._round_start_counts.pop(env_id, None)
        self._last_round.pop(env_id, None)
        self._queued_buy.pop(env_id, None)
        self._swap_streak.pop(env_id, None)

    def _get_round_played(self, env_id: int, game: Any, obs_row: np.ndarray) -> np.ndarray:
        rp = np.zeros((12,), dtype=np.float32)
        cur_round = int(game.round)
        if obs_row[1] > 0.5:  # selecting_hand
            if self._last_round.get(env_id) != cur_round:
                self._last_round[env_id] = cur_round
                self._round_start_counts[env_id] = read_hand_played_counts(game)
            else:
                cur_c = read_hand_played_counts(game)
                base_c = self._round_start_counts.get(env_id, cur_c)
                rp = (cur_c > base_c).astype(np.float32)
        else:
            self._last_round.pop(env_id, None)
            self._round_start_counts.pop(env_id, None)
        return rp

    def notify_action_taken(self, env_id: int, game: Any, tool_name: str | None, swap_buy_map: dict[str, int] | None = None) -> None:
        """Track SwapBuyJoker follow-up buys and prevent infinite swap_joker loops."""
        if tool_name == "swap_joker":
            self._swap_streak[env_id] = self._swap_streak.get(env_id, 0) + 1
        else:
            self._swap_streak[env_id] = 0

        if swap_buy_map and tool_name == "sell_card":
            # If the chosen sell_card was part of an atomic SwapBuyJoker, queue its buy_card
            if str(game.phase) == "shop":
                pass  # handled via exact tc match in caller if needed

    @torch.no_grad()
    def infer_batch(
        self,
        games: list[Any],
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Run batched CPU inference on live `jackdaw.core.Game` objects.

        Returns dict with:
          - `v_in`: `Tensor[B, 768]` float32
          - `values`: `Tensor[B]` float32
          - `entropies`: `list[float]`
          - `top1_margins`: `list[float]`
          - `action_dists`: `list[dict[str, float]]` mapping legal `<tool_call>` str -> probability
          - `top_actions`: `list[str]` exp12's argmax `<tool_call>` str
          - `swap_buy_targets`: `list[dict[str, int]]` mapping sell `<tool_call>` str -> shop_index
        """
        m = len(games)
        if env_ids is None:
            env_ids = [id(g) for g in games]

        obs_buf = np.empty((m, OBS_LEN), dtype=np.float32)
        apack_buf = np.zeros((m, MAX_PACK_ACTIONS), dtype=np.int32)
        rplay_buf = np.zeros((m, 12), dtype=np.float32)
        deckf_buf = np.zeros((m, DECK_FEAT_DIM), dtype=np.float32)
        n_prims = [0] * m
        tbls: list[list[tuple[int, int | None, list[int] | None]]] = []
        max_a = 1

        for row, (g, eid) in enumerate(zip(games, env_ids)):
            obs_buf[row] = game_to_obs_row(g)
            rplay_buf[row] = self._get_round_played(eid, g, obs_buf[row])
            compute_deck_feats(g, deckf_buf[row])

            raw_tbl, self._rng_state = g._g.action_table(self._rng_state)
            # Guard against swap_joker free-move loops
            if self._swap_streak.get(eid, 0) >= 4:
                filtered = [a for a in raw_tbl if not (15 <= a[0] <= 20)]
                if filtered:
                    raw_tbl = filtered
            tbls.append(raw_tbl)
            k_prim = pack_action_table_row(raw_tbl, apack_buf[row])
            n_prims[row] = k_prim
            if obs_buf[row, 3] > 0.5:  # shop
                k = append_swap_buy_actions(g, obs_buf[row], apack_buf[row], k_prim)
            else:
                k = k_prim
            if k > max_a:
                max_a = k

        self._captured_vin.clear()
        logits, values = self.model(
            torch.from_numpy(obs_buf).to(self.device),
            torch.from_numpy(apack_buf[:, :max_a]).to(self.device),
            round_played=torch.from_numpy(rplay_buf).to(self.device),
            deck_feats=torch.from_numpy(deckf_buf).to(self.device),
        )
        v_in = self._captured_vin[0].float().cpu()  # [m, 768]
        values_cpu = values.float().cpu()  # [m]

        action_dists: list[dict[str, float]] = []
        top_actions: list[str] = []
        entropies: list[float] = []
        top1_margins: list[float] = []
        swap_buy_targets: list[dict[str, int]] = []

        for row, (g, eid) in enumerate(zip(games, env_ids)):
            # Check if we have a queued buy_card from a previous SwapBuyJoker sell_card
            if eid in self._queued_buy:
                buy_s = self._queued_buy.pop(eid)
                if str(g.phase) == "shop":
                    tc_buy = format_tool_call("buy_card", {"index": int(buy_s)})
                    action_dists.append({tc_buy: 1.0})
                    top_actions.append(tc_buy)
                    entropies.append(0.0)
                    top1_margins.append(10.0)
                    swap_buy_targets.append({})
                    continue

            row_logits = logits[row].float().cpu()
            valid_mask = apack_buf[row, :max_a] != 0
            k_valid = int(valid_mask.sum())
            if k_valid <= 0:
                action_dists.append({})
                top_actions.append("")
                entropies.append(0.0)
                top1_margins.append(0.0)
                swap_buy_targets.append({})
                continue

            l_valid = row_logits[:k_valid]
            probs_all = F.softmax(l_valid, dim=-1)
            # Entropy & margin on exp12's native distribution
            ent = float(-(probs_all * probs_all.clamp_min(1e-12).log()).sum().item())
            if k_valid >= 2:
                top2 = torch.topk(l_valid, k=2).values
                margin = float((top2[0] - top2[1]).item())
            else:
                margin = 10.0

            # Aggregate probabilities onto legal `<tool_call>` strings
            tc_probs: dict[str, float] = {}
            sb_map: dict[str, int] = {}
            sb_best_p: dict[str, float] = {}
            k_prim = n_prims[row]

            for ai in range(k_valid):
                p_ai = float(probs_all[ai].item())
                if p_ai < 1e-6:
                    continue
                pw = int(apack_buf[row, ai])
                atype = (pw >> 17) & 0x3F
                if ai >= k_prim and atype == SWAP_BUY_ATYPE:
                    sell_j = ((pw >> 12) & 0x1F) - 1
                    buy_s = (pw & 0xFFF) - 1
                    tc = format_tool_call("sell_card", {"area": "jokers", "index": int(sell_j)})
                    tc_probs[tc] = tc_probs.get(tc, 0.0) + p_ai
                    if p_ai > sb_best_p.get(tc, -1.0):
                        sb_best_p[tc] = p_ai
                        sb_map[tc] = int(buy_s)
                else:
                    t_raw, e_raw, c_raw = tbls[row][ai]
                    tr = translate_primitive_action(int(t_raw), e_raw, c_raw)
                    if tr is not None:
                        tc = format_tool_call(tr[0], tr[1])
                        tc_probs[tc] = tc_probs.get(tc, 0.0) + p_ai

            # Renormalize over LLM-translatable actions
            total_p = sum(tc_probs.values())
            if total_p > 1e-9:
                tc_probs = {k: v / total_p for k, v in tc_probs.items()}
                best_tc = max(tc_probs.items(), key=lambda kv: kv[1])[0]
            else:
                best_tc = ""

            action_dists.append(tc_probs)
            top_actions.append(best_tc)
            entropies.append(ent)
            top1_margins.append(margin)
            swap_buy_targets.append(sb_map)

        return {
            "v_in": v_in,
            "values": values_cpu,
            "entropies": entropies,
            "top1_margins": top1_margins,
            "action_dists": action_dists,
            "top_actions": top_actions,
            "swap_buy_targets": swap_buy_targets,
        }

    def queue_swap_buy_if_matched(self, env_id: int, chosen_tc: str, swap_buy_map: dict[str, int]) -> None:
        if chosen_tc in swap_buy_map:
            self._queued_buy[env_id] = swap_buy_map[chosen_tc]

    def close(self) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
