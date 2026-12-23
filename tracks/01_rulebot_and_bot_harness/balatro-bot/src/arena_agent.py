"""Drop-in Jackdaw Arena (red-1) & Live BalatroBot wrapper for Ambition Pure-RL Policy (v1..v8).

100% Arena-legal:
  - Uses ONLY `obs` and `env.player_view()` / `env.view_game()` (zero hidden information!).
  - Works with `ArenaEnv(view=True)` via `step_factored` AND locally with `BalatroGymnasiumEnv`.
  - Supports atomic `SwapBuyJoker` by emitting `SellJoker(j)` on step t and queued `BuyCard(s)` on step t+1.
"""

from __future__ import annotations

import numpy as np
import torch
from jackdaw.env import FactoredAction
from jackdaw.env.observation import center_key_id
from jackdaw.env.rust_gym import OBS_LEN

from src.action_pack import (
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
from src.evaluate import _pack_obs_dict, load_model_from_checkpoint


def enrich_obs_from_player_view(obs_row: np.ndarray, pv: dict) -> None:
    """Identical enrichment to training, reading strictly from `env.player_view()` (zero hidden info)."""
    in_pack = obs_row[4] > 0.5
    if in_pack:
        pack = pv.get("pack") or {}
        cards = pack.get("cards") or []
        for k, c in enumerate(cards[:5]):
            base = _PACK_OFFSET + k * _PACK_WIDTH
            obs_row[base + 14] = center_key_id(c.get("key") or "") / 299.0
            ed = c.get("edition")
            if ed:
                obs_row[base + 4] = _EDITION_TO_ID.get(str(ed).lower(), obs_row[base + 4])

    blinds = pv.get("blinds") or {}
    boss = blinds.get("Boss") or {}
    bkey = boss.get("key") or ""
    if bkey:
        obs_row[26] = BLIND_KEY_TO_ID.get(bkey, 0) / 30.0


class ArenaPureRLAgent:
    """Arena-legal pure neural RL chooser compatible with `jackdaw_arena.evaluate(..., view=True)`."""

    def __init__(self, ckpt_path: str, device: str | None = None, deterministic: bool = True) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.ckpt = load_model_from_checkpoint(ckpt_path, self.device)
        self.deterministic = deterministic
        self.enrich_pv = self.model.cfg.use_pack_center_emb or self.model.cfg.use_boss_blind_emb
        self.use_rs = getattr(self.model.cfg, "use_round_state", False)
        self.use_sb = getattr(self.model.cfg, "use_swap_buy", False)
        self.use_ef = getattr(self.model.cfg, "use_endless_feats", False)
        self._rng_state = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x123456789ABCDEF1)
        self._free_streak: dict[int, int] = {}
        self._queued_buy: dict[int, int] = {}

    @torch.no_grad()
    def choose_factored(self, envs: list, obs_batch: dict[str, np.ndarray], masks: np.ndarray) -> list[FactoredAction]:
        """Chooser for `ArenaEnv(view=True)` / `BalatroGymnasiumEnv` returning FactoredActions."""
        m = len(envs)
        obs_buf = np.empty((m, OBS_LEN), dtype=np.float32)
        apack_buf = np.zeros((m, MAX_PACK_ACTIONS), dtype=np.int32)
        rplay_buf = np.zeros((m, 12), dtype=np.float32)
        deckf_buf = np.zeros((m, DECK_FEAT_DIM), dtype=np.float32)
        tbls = []
        n_prims = [0] * m
        max_a = 1
        queued_out: dict[int, FactoredAction] = {}

        for row, env in enumerate(envs):
            eid = id(env)
            obs_i = {k: v[row] for k, v in obs_batch.items()}
            _pack_obs_dict(obs_i, obs_buf[row])
            np.nan_to_num(obs_buf[row], copy=False, nan=0.0, posinf=50.0, neginf=-50.0)

            # Finish second half of atomic SwapBuyJoker if queued and still in Shop
            if eid in self._queued_buy:
                buy_s = self._queued_buy.pop(eid)
                if obs_buf[row, 3] > 0.5:
                    self._free_streak[eid] = 0
                    queued_out[row] = FactoredAction(action_type=8, entity_target=buy_s, card_target=None)
                    tbls.append([])
                    continue

            pv = env.player_view()
            if self.enrich_pv:
                enrich_obs_from_player_view(obs_buf[row], pv)
            if self.use_rs:
                hands_pv = pv.get("hands") or {}
                for h_idx, h_name in enumerate(HAND_ORDER):
                    rplay_buf[row, h_idx] = 1.0 if (hands_pv.get(h_name) or {}).get("played_this_round", 0) > 0 else 0.0
            vg = env.view_game()
            if self.use_ef:
                compute_deck_feats(vg, deckf_buf[row])
            raw_tbl, self._rng_state = vg._g.action_table(self._rng_state)
            if self._free_streak.get(eid, 0) >= 5:
                filtered = [a for a in raw_tbl if not (15 <= a[0] <= 20)]
                if filtered:
                    raw_tbl = filtered
            tbls.append(raw_tbl)
            k_prim = pack_action_table_row(raw_tbl, apack_buf[row])
            n_prims[row] = k_prim
            if self.use_sb and obs_buf[row, 3] > 0.5:
                k = append_swap_buy_actions(vg, obs_buf[row], apack_buf[row], k_prim)
            else:
                k = k_prim
            if k > max_a:
                max_a = k

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            rp_t = torch.from_numpy(rplay_buf).to(self.device) if self.use_rs else None
            df_t = torch.from_numpy(deckf_buf).to(self.device) if self.use_ef else None
            logits, _ = self.model(
                torch.from_numpy(obs_buf).to(self.device),
                torch.from_numpy(apack_buf[:, :max_a]).to(self.device),
                round_played=rp_t,
                deck_feats=df_t,
            )
        if self.deterministic:
            chosen = logits.argmax(dim=-1).cpu().numpy()
        else:
            chosen = torch.distributions.Categorical(logits=logits).sample().cpu().numpy()

        out: list[FactoredAction] = []
        for row, a_idx in enumerate(chosen):
            if row in queued_out:
                out.append(queued_out[row])
                continue
            ai = int(a_idx)
            pw = int(apack_buf[row, ai])
            atype = (pw >> 17) & 0x3F
            eid = id(envs[row])
            if atype == SWAP_BUY_ATYPE and ai >= n_prims[row]:
                sell_j = ((pw >> 12) & 0x1F) - 1
                buy_s = (pw & 0xFFF) - 1
                self._queued_buy[eid] = buy_s
                self._free_streak[eid] = 0
                out.append(FactoredAction(action_type=9, entity_target=sell_j, card_target=None))
                continue
            t, e, c = tbls[row][ai]
            if 15 <= t <= 20:
                self._free_streak[eid] = self._free_streak.get(eid, 0) + 1
            else:
                self._free_streak[eid] = 0
            out.append(FactoredAction(action_type=t, entity_target=e, card_target=tuple(c) if c is not None else None))
        return out
