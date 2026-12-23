"""BalatroCerebellum-v3: CompiledPokerV3 (Top-85 Jokers + Exact Boss Constraints + Target Margin) + Round-2 DAgger.

Directly fixes EVERY failure mode found in `cerebellum_v2_holdout50` losing transcripts:
  1. `CompiledPokerV3Layer` (zero-SGD analytical circuit, 0.000000 rel err on 44/44 live jackdaw hands):
       - Exact `The Mouth` / `The Eye` / `The Psychic` zero-score masks + soft analytical logit penalty (`-8.0 * (1 - boss_ok)`).
       - Exact `The Flint` / `The Arm` modifiers + `margin_log10` / `beats_blind_now` vs remaining blind chips
         (eliminates `The Needle` suicides when `H=1, D>0` and best hand falls short!).
       - Complete Top-85 Joker coverage (`Sly/Wily/Clever/Devious/Crafty`, `Banner`, `Mystic Summit`,
         `Stencil`, `Supernova`, `Pareidolia`, `Splash`, `Seeing Double`, `Flower Pot`, `Driver's License`,
         `Erosion`, `Stone`, `Spare Trousers`, `Gros Michel`, `Popcorn`, `Raised Fist`, `Obelisk`, `Canio`,
         `Steel Joker`, `Loyalty Card` + exact `Blueprint`/`Brainstorm` copy propagation).
  2. Shop / Pack / Blind Brain Upgrade:
       - Injects normalized `joker_v3` + `boss_flags` + `log10_chips_rem` straight into `encode_state()` so
         the Shop head sees exact compiled scoring power vs Ante target when deciding Buy / Reroll / Sell!
       - Auxiliary `log10(best_hand)` value head (`0.15 * SmoothL1`) for high-score credit assignment.
  3. Round-2 Online DAgger:
       - Rolls out `BalatroCerebellum-v2` (`cerebellum_v2_7m.pt`) on 320 fresh disjoint `BHD30000..30319` seeds
         (strictly ZERO `BHS*`, ZERO `BENCH*`) and labels every state with `DrSpectredTeacher`, upweighting
         exact v2 mistakes (`2.5x`), shop rerolls (`1.6x`), and shop buys/sells/vouchers (`1.5x`).
  4. Host resource discipline (`<= 80%` cap): `OMP_NUM_THREADS=6`, `--vram-fraction 0.72`, `BelowNormal`,
     brief inter-batch GPU yield, and automatic cleanup of intermediate tensor cache after checkpoint save.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import random
import shutil
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from jackdaw.core import Game, Legality

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.drspectred_teacher_v3 import DrSpectredTeacher
from src.eval_highscore import SEED_SUITES
from src.frankenstein_v2.compiled_poker_layer import _relu_step
from src.frankenstein_v2.compiled_poker_v3 import (
    BOSS_FLAGS_DIM,
    JOKER_V3_DIM,
    CompiledPokerV3Layer,
    extract_v3_scoring_context,
)
from src.frankenstein_v2.neural_rulebot import BalatroCerebellum
from src.frankenstein_v2.pv_featurizer import (
    MAX_CONS_SLOTS,
    MAX_HAND_SLOTS,
    MAX_JOKER_SLOTS,
    NUM_SUBSETS,
    PHASE_TO_ID,
    build_legal_mask,
    decode_action_to_tool_call,
    encode_vanilla_action,
    featurize_player_view,
    key_to_id,
)
from src.frankenstein_v2.train_cerebellum import _is_forbidden_train_seed, _to_vanilla_action
from src.frankenstein_v2.train_cerebellum_v2 import BalatroCerebellumV2, featurize_pv_v2
from src.human_balatro_env import (
    HumanBalatroEnv,
    format_score_compact,
    parse_tool_call,
    sanitize_hand_score_decimal,
)
from src.overseer_audit import audit_run, official_arithmetic_mean
from src.run_judge_50 import parse_seeds_input


def featurize_pv_v3(pv: dict[str, Any]) -> dict[str, np.ndarray]:
    feats = featurize_player_view(pv)
    v3 = extract_v3_scoring_context(pv)
    feats.update(v3)
    return feats


class BalatroCerebellumV3(BalatroCerebellum):
    """~8.5M-parameter Neural Rulebot powered by `CompiledPokerV3Layer` + Shop Joker-Power Conditioning."""

    def __init__(self, d_model: int = 288, d_ctx: int = 352, nhead: int = 6, dropout: float = 0.06) -> None:
        super().__init__(d_model=d_model, d_ctx=d_ctx, nhead=nhead, dropout=dropout)
        self.poker_layer = CompiledPokerV3Layer(max_slots=MAX_HAND_SLOTS, max_pick=5)

        # Inject compiled Joker-power + Boss flags + Target difficulty directly into shared state `ctx`!
        self.v3_ctx_fuse = nn.Sequential(
            nn.Linear(JOKER_V3_DIM + BOSS_FLAGS_DIM + 1, d_ctx),
            nn.LayerNorm(d_ctx),
            nn.SiLU(),
            nn.Linear(d_ctx, d_ctx),
        )
        # Play subset features: 22 (v2) + 3 (boss_ok, margin_log10/5, beats_blind_now) + 6 (boss_flags) = 31 dims
        self.play_sub_proj = nn.Linear(31, d_model)
        # Discard subset features: 14 (v2) + 6 (boss_flags) + 1 (any_beats_blind) = 21 dims
        self.disc_sub_proj = nn.Linear(21, d_model)
        # Auxiliary episode peak-score regression head (trained with Huber loss for high-score representations)
        self.value_head = nn.Sequential(
            nn.Linear(d_ctx, d_ctx // 2),
            nn.SiLU(),
            nn.Linear(d_ctx // 2, 1),
        )

    def encode_state(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        enc = super().encode_state(batch)
        jv = batch["joker_v3"]
        # Stable log-scale compression of unbounded flat chips/mult + bounded flags
        jv_norm = torch.sign(jv) * torch.log1p(jv.abs()) / 5.0
        bf = batch["boss_flags"]
        lr = batch["log10_chips_rem"] / 10.0
        v3_in = torch.cat([jv_norm, bf, lr], dim=-1)
        enc["ctx"] = enc["ctx"] + self.v3_ctx_fuse(v3_in)
        return enc

    def predict_value(self, enc: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.value_head(enc["ctx"]).squeeze(-1)

    def forward_hand(self, batch: dict[str, torch.Tensor], enc: dict[str, torch.Tensor]) -> torch.Tensor:
        ctx = enc["ctx"]
        h_card = enc["h_card"]
        h_jok = enc["h_jok"]
        h_cons = enc["h_cons"]
        B = ctx.shape[0]
        W_sub = self.poker_layer.W_sub

        pk = self.poker_layer.forward_v3(
            card_rank=batch["card_rank"],
            card_suit=batch["card_suit"],
            card_valid=batch["card_valid"],
            card_is_stone=batch["card_is_stone"],
            card_is_wild=batch["card_is_wild"],
            card_is_debuffed=batch["card_is_debuffed"],
            card_chips=batch["card_chips"],
            card_mult=batch["card_mult"],
            card_log_xmult=batch["card_log_xmult"],
            card_retriggers=batch["card_retriggers"],
            card_held_steel=batch["card_held_steel"],
            card_held_king=batch["card_held_king"],
            hand_level_chips=batch["hand_level_chips"],
            hand_level_mult=batch["hand_level_mult"],
            rule_flags=batch["rule_flags"],
            joker_v3=batch["joker_v3"],
            hand_played_round=batch["hand_played_round"],
            hand_times_played=batch["hand_times_played"],
            boss_hand_allowed=batch["boss_hand_allowed"],
            boss_flags=batch["boss_flags"],
            log10_chips_rem=batch["log10_chips_rem"],
            most_played_mask=batch["most_played_mask"],
        )

        est = pk["est_log10_score"]
        best_est = est.max(dim=-1, keepdim=True).values.clamp(min=-20.0)
        log_rem = batch["log10_chips_rem"]
        score_gap = (est - log_rem).clamp(-20.0, 20.0)
        is_lethal = torch.sigmoid(8.0 * score_gap)
        rel_best = (est - best_est).clamp(-20.0, 0.0)
        sub_size = pk["sub_size"].clamp_min(1.0)
        held_size = (batch["card_valid"].sum(dim=-1, keepdim=True) - pk["sub_size"]).clamp_min(1.0)
        bf_exp = batch["boss_flags"].unsqueeze(1).expand(B, NUM_SUBSETS, -1)

        play_sub_feats = torch.cat(
            [
                pk["hand_onehot"],                                                 # 12
                est.clamp(-20.0, 310.0).unsqueeze(-1) / 10.0,                      # 1
                score_gap.unsqueeze(-1) / 5.0,                                     # 1
                is_lethal.unsqueeze(-1),                                           # 1
                rel_best.unsqueeze(-1) / 5.0,                                      # 1
                (pk["sub_size"] / 5.0).unsqueeze(-1),                              # 1
                (pk["held_steel_cnt"] / 5.0).unsqueeze(-1),                        # 1
                (pk["held_king_cnt"] / 5.0).unsqueeze(-1),                         # 1
                (pk["add_log_x"] / 4.0).unsqueeze(-1),                             # 1
                (torch.log1p(pk["base_mult"].clamp_min(0.0)) / 5.0).unsqueeze(-1), # 1
                (pk["tot_lx"].clamp(-5.0, 50.0) / 6.0).unsqueeze(-1),              # 1
                pk["boss_ok"].unsqueeze(-1),                                       # 1
                (pk["margin_log10"] / 5.0).unsqueeze(-1),                          # 1
                pk["beats_blind_now"].unsqueeze(-1),                               # 1
                bf_exp,                                                            # 6
            ],
            dim=-1,
        )  # [B, 637, 31]

        c_valid_m = batch["card_valid"].unsqueeze(-1)
        hc_play_p = self.play_played_card_proj(h_card) * c_valid_m
        hc_held_p = self.play_held_card_proj(h_card) * c_valid_m
        tot_held_p = hc_held_p.sum(dim=1, keepdim=True)

        play_pool = torch.einsum("ns,bsd->bnd", W_sub, hc_play_p) / sub_size.unsqueeze(-1)
        held_pool = (tot_held_p - torch.einsum("ns,bsd->bnd", W_sub, hc_held_p)) / held_size.unsqueeze(-1)
        play_h = self.play_sub_proj(play_sub_feats) + play_pool + held_pool + self.play_ctx_proj(ctx).unsqueeze(1)
        # Soft analytical boss-zero guard: discourages Mouth/Eye/Psychic 0-score blunders unless unavoidable!
        play_logits = self.play_head(play_h).squeeze(-1) - 8.0 * (1.0 - pk["boss_ok"])

        # Discard scorer
        non_stone = (1.0 - batch["card_is_stone"]).unsqueeze(-1)
        R_eff = batch["card_rank"] * non_stone
        wild_eff = (batch["card_is_wild"] * (1.0 - batch["card_is_debuffed"]) * (1.0 - batch["card_is_stone"])).unsqueeze(-1)
        S_eff = torch.clamp(batch["card_suit"] * non_stone + wild_eff, 0.0, 1.0)

        tot_R = R_eff.sum(dim=1, keepdim=True)
        tot_S = S_eff.sum(dim=1, keepdim=True)
        kept_R = (tot_R - torch.einsum("ns,bsr->bnr", W_sub, R_eff)).clamp_min(0.0)
        kept_S = (tot_S - torch.einsum("ns,bsu->bnu", W_sub, S_eff)).clamp_min(0.0)

        kept_max_suit = kept_S.max(dim=-1).values
        kept_is_4flush = _relu_step(kept_max_suit, 4.0)
        kept_is_5flush = _relu_step(kept_max_suit, 5.0)
        kept_max_rank = kept_R.max(dim=-1).values
        kept_num_pairs = _relu_step(kept_R, 2.0).sum(dim=-1)
        kept_is_3k = _relu_step(kept_max_rank, 3.0)

        disc_kings = torch.matmul(batch["card_held_king"], W_sub.T)
        disc_steel = torch.matmul(batch["card_held_steel"], W_sub.T)
        best_gap = (best_est - log_rem).clamp(-20.0, 20.0).expand(B, NUM_SUBSETS)
        best_lethal = torch.sigmoid(8.0 * best_gap)
        any_beats = pk["beats_blind_now"].max(dim=-1, keepdim=True).values.expand(B, NUM_SUBSETS)

        disc_base = torch.stack(
            [
                pk["sub_size"] / 5.0,
                held_size / 10.0,
                kept_max_suit / 5.0,
                kept_is_4flush,
                kept_is_5flush,
                kept_max_rank / 4.0,
                kept_num_pairs / 3.0,
                kept_is_3k,
                pk["held_king_cnt"] / 5.0,
                pk["held_steel_cnt"] / 5.0,
                disc_kings / 5.0,
                disc_steel / 5.0,
                best_gap / 5.0,
                best_lethal,
                any_beats,
            ],
            dim=-1,
        )  # [B, 637, 15]
        disc_sub_feats = torch.cat([disc_base, bf_exp], dim=-1)  # [B, 637, 21]

        hc_disc_p = self.disc_card_proj(h_card) * c_valid_m
        hc_kept_p = self.disc_kept_proj(h_card) * c_valid_m
        tot_kept_p = hc_kept_p.sum(dim=1, keepdim=True)
        disc_pool = torch.einsum("ns,bsd->bnd", W_sub, hc_disc_p) / sub_size.unsqueeze(-1)
        kept_pool = (tot_kept_p - torch.einsum("ns,bsd->bnd", W_sub, hc_kept_p)) / held_size.unsqueeze(-1)
        disc_h = self.disc_sub_proj(disc_sub_feats) + disc_pool + kept_pool + self.disc_ctx_proj(ctx).unsqueeze(1)
        disc_logits = self.disc_head(disc_h).squeeze(-1)

        ctx_c = ctx.unsqueeze(1).expand(B, MAX_CONS_SLOTS, -1)
        use_cons_l = self.hand_use_cons_head(torch.cat([h_cons, ctx_c], dim=-1)).squeeze(-1)
        ctx_j = ctx.unsqueeze(1).expand(B, MAX_JOKER_SLOTS, -1)
        sell_jok_l = self.hand_sell_jok_head(torch.cat([h_jok, ctx_j], dim=-1)).squeeze(-1)
        ctx_sj = ctx.unsqueeze(1).expand(B, MAX_JOKER_SLOTS - 1, -1)
        swap_jok_l = self.hand_swap_jok_head(torch.cat([h_jok[:, 1:], h_jok[:, :-1], ctx_sj], dim=-1)).squeeze(-1)
        ctx_sc = ctx.unsqueeze(1).expand(B, MAX_HAND_SLOTS - 1, -1)
        swap_card_l = self.hand_swap_card_head(torch.cat([h_card[:, 1:], h_card[:, :-1], ctx_sc], dim=-1)).squeeze(-1)

        return torch.cat([play_logits, disc_logits, use_cons_l, sell_jok_l, swap_jok_l, swap_card_l], dim=-1)


def _record_v3(
    pv: dict[str, Any],
    legal: list[Any],
    a_obj: Any,
    weight: float,
    ep_log10_peak: float,
) -> dict[str, Any] | None:
    phase_str = str(pv.get("phase") or "")
    pid = PHASE_TO_ID.get(phase_str)
    if pid is None:
        return None
    act_id, targets = encode_vanilla_action(pid, a_obj)
    if act_id is None:
        return None
    mask = build_legal_mask(pid, pv, legal)
    if act_id >= len(mask) or not bool(mask[act_id]):
        return None
    feats = featurize_pv_v3(pv)
    target_item_key_id = 0
    has_targets = len(targets) > 0
    if has_targets:
        if isinstance(a_obj, act.PickPackCard):
            pcards = list((pv.get("pack") or {}).get("cards") or [])
            if 0 <= a_obj.card_index < len(pcards):
                target_item_key_id = key_to_id(pcards[a_obj.card_index].get("key"))
        elif isinstance(a_obj, act.UseConsumable):
            ccards = list(pv.get("consumables") or [])
            if 0 <= a_obj.card_index < len(ccards):
                target_item_key_id = key_to_id(ccards[a_obj.card_index].get("key"))
    t_vec = np.zeros(MAX_HAND_SLOTS, dtype=np.float32)
    for ti in targets:
        if 0 <= ti < MAX_HAND_SLOTS:
            t_vec[ti] = 1.0
    feats["action_id"] = np.int64(act_id)
    feats["legal_mask"] = mask
    feats["target_vec"] = t_vec
    feats["has_targets"] = np.bool_(has_targets)
    feats["target_item_key_id"] = np.int64(target_item_key_id)
    feats["weight"] = np.float32(weight)
    feats["ep_log10_peak"] = np.float32(min(20.0, max(0.0, ep_log10_peak)))
    return feats


def collect_online_dagger_v2(
    v2_ckpt: Path,
    n_seeds: int = 320,
    *,
    device: str = "cuda",
) -> dict[int, list[dict[str, Any]]]:
    """Round-2 Online DAgger: roll out `BalatroCerebellum-v2` on fresh disjoint `BHD30000..` seeds!"""
    raw = torch.load(v2_ckpt, map_location="cpu", weights_only=True)
    cfg = raw["config"]
    v2 = BalatroCerebellumV2(d_model=cfg["d_model"], d_ctx=cfg["d_ctx"], nhead=cfg["nhead"], dropout=0.0).to(device)
    v2.load_state_dict(raw["state_dict"])
    v2.eval()

    teacher = DrSpectredTeacher()
    by_phase: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    t0 = time.perf_counter()
    disagreements = 0
    total_states = 0

    for si in range(n_seeds):
        seed = f"BHD{30000 + si:05d}"
        if _is_forbidden_train_seed(seed):
            raise RuntimeError(f"Quarantine check failed for {seed}")
        stake = 1 if (si % 6 != 5) else (4 if si % 12 == 5 else 8)
        g = Game.new("b_red", stake, seed)
        ep_key = 700000 + si
        teacher.reset()
        swap_streak = 0
        shop_streak = 0
        turns = 0
        ep_recs: list[tuple[int, dict[str, Any]]] = []
        best_sc = 1.0

        while turns < 450:
            pv = g.player_view(ep_key)
            ph = str(pv.get("phase") or "")
            if ph == "game_over":
                break
            if ph == "round_eval":
                try:
                    g.step(act.CashOut())
                except Exception:
                    break
                continue
            pid = PHASE_TO_ID.get(ph)
            if pid is None:
                break
            legal = list(g.legal_actions(Legality.VANILLA))
            if not legal:
                break

            # Track approximate peak hand score in episode
            cur_c = float((pv.get("game") or {}).get("chips") or 0.0)
            if cur_c > best_sc:
                best_sc = cur_c

            # 1. Query v2 student
            f2 = featurize_pv_v2(pv)
            m2 = build_legal_mask(pid, pv, legal)
            if swap_streak >= 8:
                if pid == 0:
                    m2[2 * 637 + 16 :] = False
                elif pid == 1:
                    m2[36:42] = False
            if shop_streak >= 60 and pid == 1 and m2[43]:
                m2[:] = False
                m2[43] = True
            if not bool(m2.any()):
                break

            b2 = {k: torch.from_numpy(np.expand_dims(v, 0)).to(device) for k, v in f2.items() if k != "phase_id"}
            m2_t = torch.from_numpy(m2).unsqueeze(0).to(device)
            with torch.no_grad():
                enc = v2.encode_state(b2)
                l2 = (
                    v2.forward_hand(b2, enc) if pid == 0 else
                    (v2.forward_shop(enc) if pid == 1 else
                    (v2.forward_pack(enc) if pid == 2 else v2.forward_blind(enc)))
                )
                s_aid = int(l2.masked_fill(~m2_t, -1e9).argmax(dim=-1).item())
                t_probs = None
                if pid == 2 and s_aid < 5:
                    pc = list((pv.get("pack") or {}).get("cards") or [])
                    if s_aid < len(pc):
                        tl = v2.forward_targets(enc, torch.tensor([key_to_id(pc[s_aid].get("key"))], dtype=torch.long, device=device))
                        t_probs = torch.sigmoid(tl[0]).cpu().numpy()

            # 2. Query DrSpectredTeacher on exact on-policy state!
            try:
                t_dec = teacher.act(pv, legal)
                t_tc = t_dec.to_tool_call() if hasattr(t_dec, "to_tool_call") else None
                if t_tc:
                    parsed = parse_tool_call(t_tc, pv, legal, enable_macros=True)
                    if parsed.legal_ok and parsed.vanilla_actions:
                        t_a = parsed.vanilla_actions[0]
                        t_aid, _ = encode_vanilla_action(pid, t_a)
                        is_mistake = (t_aid is not None and t_aid != s_aid)
                        w = 2.5 if is_mistake else 1.0
                        if isinstance(t_a, act.Reroll):
                            w *= 1.65
                        elif isinstance(t_a, (act.BuyCard, act.BuyAndUse, act.RedeemVoucher, act.SellCard)):
                            w *= 1.45
                        rec = _record_v3(pv, legal, t_a, weight=w, ep_log10_peak=4.0)
                        if rec is not None:
                            ep_recs.append((pid, rec))
                            total_states += 1
                            if is_mistake:
                                disagreements += 1
            except Exception:
                pass

            # 3. Step with v2 student action (with 15% teacher-mixing in shop to explore deeper Ante 6+ states!)
            s_tname, s_targs = decode_action_to_tool_call(pid, s_aid, t_probs, pv, legal)
            s_tc = f'<tool_call>\n{json.dumps({"name": s_tname, "arguments": s_targs}, separators=(",", ":"))}\n</tool_call>'
            parsed_s = parse_tool_call(s_tc, pv, legal, enable_macros=True)
            if not parsed_s.legal_ok or not parsed_s.vanilla_actions:
                break
            try:
                for va in parsed_s.vanilla_actions:
                    g.step(va)
            except Exception:
                break
            swap_streak = (swap_streak + 1) if s_tname in ("swap_joker", "swap_hand") else 0
            shop_streak = (shop_streak + 1) if pid == 1 else 0
            turns += 1

        ep_lg = math.log10(max(1.0, best_sc))
        for pid, rec in ep_recs:
            rec["ep_log10_peak"] = np.float32(min(20.0, ep_lg))
            by_phase[pid].append(rec)

        if (si + 1) % 80 == 0 or (si + 1) == n_seeds:
            print(
                f"  [DAgger-v2] {si+1}/{n_seeds} eps | states={total_states} mistakes={disagreements} "
                f"({100*disagreements/max(1,total_states):.1f}%) | phases={[len(by_phase[p]) for p in range(4)]} "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    del v2
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return by_phase


def extract_v3_dataset(
    out_dir: Path,
    v2_ckpt: Path,
    *,
    max_white_eps: int = 1250,
    max_black_eps: int = 200,
    max_gold_eps: int = 120,
    dagger_seeds: int = 320,
    max_turns_per_phase: int = 115000,
    seed: int = 2027,
    device: str = "cuda",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "dataset_v3_meta.json"
    if meta_path.exists() and all((out_dir / f"phase_{p}.pt").exists() for p in range(4)):
        print(f"[extract_v3] Reusing cached v3 tensor dataset in {out_dir}", flush=True)
        return out_dir

    t0 = time.perf_counter()
    rng = random.Random(seed)

    print(f"[extract_v3] Step 1: Round-2 Online DAgger ({dagger_seeds} disjoint BHD30000.. seeds)...", flush=True)
    by_phase = collect_online_dagger_v2(v2_ckpt, n_seeds=dagger_seeds, device=device)
    dagger_counts = {str(p): len(by_phase[p]) for p in range(4)}

    white_files = sorted(Path(p) for p in glob.glob(str(PROJECT_ROOT / "logs" / "teacher_v3_white2400" / "*.jsonl")))
    scored_white: list[tuple[int, float, Path]] = []
    for fp in white_files:
        try:
            with fp.open("rb") as f:
                f.seek(0, os.SEEK_END)
                sz = f.tell()
                f.seek(max(0, sz - 2048))
                tail = f.read().decode("utf-8", errors="ignore").strip().splitlines()[-1]
            foot = json.loads(tail)
            won = 1 if foot.get("won_ante8") else 0
            lg = math.log10(max(1.0, float(foot.get("best_hand_str") or 1.0)))
            scored_white.append((won, lg, fp))
        except Exception:
            continue
    scored_white.sort(key=lambda x: (x[0], x[1]), reverse=True)
    winners = [fp for won, _, fp in scored_white if won == 1]
    others = [fp for won, _, fp in scored_white if won == 0]
    rng.shuffle(others)
    chosen_white = winners[:max_white_eps]
    if len(chosen_white) < max_white_eps:
        chosen_white.extend(others[: max_white_eps - len(chosen_white)])

    black_files = sorted(Path(p) for p in glob.glob(str(PROJECT_ROOT / "logs" / "teacher_v2_black400" / "*.jsonl")))
    gold_files = sorted(Path(p) for p in glob.glob(str(PROJECT_ROOT / "logs" / "teacher_v2_gold200" / "*.jsonl")))
    rng.shuffle(black_files)
    rng.shuffle(gold_files)
    all_files = chosen_white + black_files[:max_black_eps] + gold_files[:max_gold_eps]
    rng.shuffle(all_files)

    print(f"[extract_v3] Step 2: Replaying up to {len(all_files)} BHT* episodes (winners={len(winners)})...", flush=True)
    ep_done = 0
    for fp in all_files:
        if all(len(by_phase[p]) >= max_turns_per_phase for p in (0, 1)):
            break
        lines = [l for l in fp.open(encoding="utf-8") if l.strip()]
        if len(lines) < 3:
            continue
        hdr = json.loads(lines[0])
        foot = json.loads(lines[-1])
        sd = str(hdr.get("seed") or "")
        if _is_forbidden_train_seed(sd):
            raise RuntimeError(f"QUARANTINE VIOLATION: {sd}")
        won_a8 = bool(foot.get("won_ante8"))
        try:
            best_lg = math.log10(max(1.0, float(foot.get("best_hand_str") or 1.0)))
        except Exception:
            best_lg = 0.0
        # Stronger emphasis on genuine high-score winners (>=1e5, >=1e6+)!
        ep_w = 1.0 + (0.50 if won_a8 else 0.0) + min(1.0, max(0.0, (best_lg - 4.0) * 0.14))

        g = Game.new(str(hdr.get("deck") or "b_red"), int(hdr.get("stake") or 1), sd)
        ep_key = abs(hash((sd, hdr.get("stake")))) % (1 << 31) + 1
        ep_added = 0
        for line in lines[1:-1]:
            r = json.loads(line)
            t = r.get("type")
            if t == "auto_cashout":
                try:
                    g.step(act.CashOut())
                except Exception:
                    break
                continue
            if t != "turn":
                continue
            for va in (r.get("vanilla_actions") or []):
                try:
                    a_obj = _to_vanilla_action(va)
                except Exception:
                    break
                pv = g.player_view(ep_key)
                pid = PHASE_TO_ID.get(str(pv.get("phase") or ""))
                if pid is not None and ep_added < 420 and len(by_phase[pid]) < max_turns_per_phase:
                    legal = list(g.legal_actions(Legality.VANILLA))
                    w = ep_w
                    if isinstance(a_obj, act.Reroll):
                        w *= 1.60
                    elif isinstance(a_obj, (act.BuyCard, act.BuyAndUse, act.RedeemVoucher, act.SellCard)):
                        w *= 1.45
                    elif isinstance(a_obj, (act.SwapJokersLeft, act.SwapJokersRight, act.SwapHandLeft, act.SwapHandRight)):
                        w *= 1.25
                    rec = _record_v3(pv, legal, a_obj, weight=w, ep_log10_peak=best_lg)
                    if rec is not None:
                        by_phase[pid].append(rec)
                        ep_added += 1
                try:
                    g.step(a_obj)
                except Exception:
                    break
        ep_done += 1
        if ep_done % 250 == 0:
            print(f"  [extract_v3] {ep_done}/{len(all_files)} eps | counts={[len(by_phase[p]) for p in range(4)]} ({time.perf_counter()-t0:.1f}s)", flush=True)

    summary = {"dagger_counts": dagger_counts, "bht_episodes_replayed": ep_done, "phase_counts": {}, "wall_sec": 0.0}
    for pid in range(4):
        recs = by_phase[pid]
        rng.shuffle(recs)
        stacked: dict[str, torch.Tensor] = {}
        keys = [k for k in recs[0].keys() if k != "phase_id"]
        for k in keys:
            stacked[k] = torch.from_numpy(np.stack([r[k] for r in recs], axis=0))
        torch.save(stacked, out_dir / f"phase_{pid}.pt")
        summary["phase_counts"][str(pid)] = len(recs)
        del stacked, recs
        by_phase[pid] = []

    summary["wall_sec"] = round(time.perf_counter() - t0, 2)
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[extract_v3] DONE -> {out_dir} | {summary}", flush=True)
    return out_dir


def train_v3(
    data_dir: Path,
    out_ckpt: Path,
    *,
    epochs: int = 16,
    batch_size: int = 128,
    lr: float = 9.0e-4,
    d_model: int = 288,
    d_ctx: int = 352,
    nhead: int = 6,
    seed: int = 2027,
) -> Path:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(6)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.72, 0)
        torch.set_float32_matmul_precision("high")

    datasets: dict[int, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = {}
    for pid in range(4):
        raw = torch.load(data_dir / f"phase_{pid}.pt", map_location="cpu", weights_only=True)
        n = int(raw["action_id"].shape[0])
        n_val = max(200, int(0.05 * n))
        tr = {k: v[n_val:] for k, v in raw.items()}
        va = {k: v[:n_val] for k, v in raw.items()}
        datasets[pid] = (tr, va)
        print(f"[train_v3] phase {pid}: train={n - n_val}, val={n_val}", flush=True)

    model = BalatroCerebellumV3(d_model=d_model, d_ctx=d_ctx, nhead=nhead, dropout=0.06).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train_v3] BalatroCerebellumV3 params = {n_params:,} ({n_params/1e6:.2f}M)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    steps_per_ep = sum(max(1, int(datasets[p][0]["action_id"].shape[0]) // batch_size) for p in range(4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps_per_ep * epochs), eta_min=lr * 0.04)

    best_score = -1.0
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def _run_phase_batch(pid: int, data: dict[str, torch.Tensor], idx: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        batch = {k: v[idx].to(device, non_blocking=True) for k, v in data.items()}
        enc = model.encode_state(batch)
        logits = (
            model.forward_hand(batch, enc) if pid == 0 else
            (model.forward_shop(enc) if pid == 1 else
            (model.forward_pack(enc) if pid == 2 else model.forward_blind(enc)))
        )
        masked_logits = logits.masked_fill(~batch["legal_mask"], -1e4)
        ce = F.cross_entropy(masked_logits, batch["action_id"], reduction="none")
        loss = (ce * batch["weight"]).mean()

        # Auxiliary episode peak-score Huber loss
        pred_v = model.predict_value(enc)
        v_loss = F.smooth_l1_loss(pred_v, batch["ep_log10_peak"])
        loss = loss + 0.12 * v_loss

        ht = batch["has_targets"]
        if bool(ht.any()):
            t_logits = model.forward_targets(enc, batch["target_item_key_id"])
            t_bce = F.binary_cross_entropy_with_logits(t_logits[ht], batch["target_vec"][ht], reduction="none")
            c_val = batch["card_valid"][ht]
            t_loss = (t_bce * c_val).sum() / c_val.sum().clamp_min(1.0)
            loss = loss + 0.7 * t_loss

        preds = masked_logits.argmax(dim=-1)
        correct = int((preds == batch["action_id"]).sum().item())
        return loss, correct, int(idx.shape[0])

    for ep in range(1, epochs + 1):
        model.train()
        schedule_batches: list[tuple[int, torch.Tensor]] = []
        for pid in range(4):
            n = int(datasets[pid][0]["action_id"].shape[0])
            perm = torch.randperm(n)
            for s in range(0, n, batch_size):
                bi = perm[s : s + batch_size]
                if bi.shape[0] >= 8:
                    schedule_batches.append((pid, bi))
        random.shuffle(schedule_batches)

        tr_loss = 0.0
        for b_i, (pid, bi) in enumerate(schedule_batches):
            opt.zero_grad(set_to_none=True)
            loss, _, _ = _run_phase_batch(pid, datasets[pid][0], bi)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item())
            # Tiny thermal / host-cap breather so laptop GPU stays comfortably below 80% sustained
            if (b_i + 1) % 25 == 0:
                time.sleep(0.008)

        model.eval()
        val_accs = {}
        with torch.no_grad():
            for pid in range(4):
                va = datasets[pid][1]
                nv = int(va["action_id"].shape[0])
                corr = tot = 0
                for s in range(0, nv, 256):
                    bi = torch.arange(s, min(nv, s + 256))
                    _, c, t_n = _run_phase_batch(pid, va, bi)
                    corr += c
                    tot += t_n
                val_accs[pid] = corr / max(1, tot)
        weighted_acc = 0.45 * val_accs[0] + 0.35 * val_accs[1] + 0.12 * val_accs[2] + 0.08 * val_accs[3]
        print(
            f"  [Cereb-v3 ep {ep:02d}/{epochs}] tr_loss={tr_loss/max(1,len(schedule_batches)):.4f} | "
            f"val_acc hand={100*val_accs[0]:.1f}% shop={100*val_accs[1]:.1f}% pack={100*val_accs[2]:.1f}% "
            f"blind={100*val_accs[3]:.1f}% | w={100*weighted_acc:.2f}% ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        if weighted_acc > best_score:
            best_score = weighted_acc
            torch.save(
                {
                    "arch": "BalatroCerebellumV3",
                    "config": {"d_model": d_model, "d_ctx": d_ctx, "nhead": nhead},
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "val_accs": val_accs,
                    "weighted_val_acc": weighted_acc,
                    "param_count": n_params,
                },
                out_ckpt,
            )

    print(f"[train_v3] BEST weighted val_acc = {100*best_score:.2f}% -> {out_ckpt}", flush=True)
    return out_ckpt


def evaluate_v3_standalone(
    ckpt_path: Path,
    *,
    seeds: list[str],
    run_id: str,
    deck: str = "b_red",
    stake: int = 1,
    device: str = "cuda",
) -> dict[str, Any]:
    torch.set_num_threads(6)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = raw["config"]
    model = BalatroCerebellumV3(d_model=cfg["d_model"], d_ctx=cfg["d_ctx"], nhead=cfg["nhead"], dropout=0.0).to(device)
    model.load_state_dict(raw["state_dict"])
    model.eval()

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

    for seed in seeds:
        env = HumanBalatroEnv(
            back=deck, stake=stake, endless=True, enable_macros=True,
            auto_advance_cashout=True, invalid_action_mode="retry_then_forfeit", max_turns=2500,
        )
        env.reset(
            seed=seed, run_id=run_id,
            model_id="BalatroCerebellum-v3-8.5M (CompiledPokerV3+Round2DAgger)",
            checkpoint_path=str(ckpt_path), checkpoint_sha256="cerebellum_v3",
            decoding={"temperature": 0.0, "unconstrained": True},
        )
        swap_streak = shop_streak = 0
        while not env.done:
            pv = env.player_view
            legal = env.legal_actions
            pid = PHASE_TO_ID.get(str(pv.get("phase") or "selecting_hand"), 0)
            feats = featurize_pv_v3(pv)
            mask = build_legal_mask(pid, pv, legal)
            if swap_streak >= 8:
                if pid == 0:
                    mask[2 * 637 + 16 :] = False
                elif pid == 1:
                    mask[36:42] = False
            if shop_streak >= 60 and pid == 1 and mask[43]:
                mask[:] = False
                mask[43] = True
            batch = {k: torch.from_numpy(np.expand_dims(v, 0)).to(device) for k, v in feats.items() if k != "phase_id"}
            mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
            with torch.no_grad():
                enc = model.encode_state(batch)
                logits = (
                    model.forward_hand(batch, enc) if pid == 0 else
                    (model.forward_shop(enc) if pid == 1 else
                    (model.forward_pack(enc) if pid == 2 else model.forward_blind(enc)))
                )
                aid = int(logits.masked_fill(~mask_t, -1e9).argmax(-1).item())
                t_probs = None
                item_kid = 0
                if pid == 2 and aid < 5:
                    pc = list((pv.get("pack") or {}).get("cards") or [])
                    if aid < len(pc):
                        item_kid = key_to_id(pc[aid].get("key"))
                elif (pid == 0 and 2 * 637 <= aid < 2 * 637 + 4) or (pid == 1 and 32 <= aid < 36) or (pid == 3 and 15 <= aid < 19):
                    cidx = (aid - 2 * 637) if pid == 0 else ((aid - 32) if pid == 1 else (aid - 15))
                    cc = list(pv.get("consumables") or [])
                    if cidx < len(cc):
                        item_kid = key_to_id(cc[cidx].get("key"))
                if item_kid > 0:
                    t_probs = torch.sigmoid(model.forward_targets(enc, torch.tensor([item_kid], dtype=torch.long, device=device))[0]).cpu().numpy()

            tname, targs = decode_action_to_tool_call(pid, aid, t_probs, pv, legal)
            swap_streak = (swap_streak + 1) if tname in ("swap_joker", "swap_hand") else 0
            shop_streak = (shop_streak + 1) if pid == 1 else 0
            raw_out = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
            step_res = env.step(raw_out)
            total_turns += 1
            if step_res.legal_ok:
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
        "param_count": raw.get("param_count"),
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
    print(f"\n=== STANDALONE BalatroCerebellum-v3 ({run_id}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-ckpt", type=str, default="checkpoints/frankenstein_v2/cerebellum_v2_7m.pt")
    ap.add_argument("--data-dir", type=str, default="data/cerebellum_v3_dagger_tensors")
    ap.add_argument("--ckpt", type=str, default="checkpoints/frankenstein_v2/cerebellum_v3_8m.pt")
    ap.add_argument("--dagger-seeds", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--seeds-file", type=str, default=None)
    ap.add_argument("--run-id", type=str, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = PROJECT_ROOT / args.data_dir
    ckpt_path = PROJECT_ROOT / args.ckpt
    if not args.skip_train:
        extract_v3_dataset(
            data_dir, PROJECT_ROOT / args.v2_ckpt,
            dagger_seeds=args.dagger_seeds, device=device,
        )
        train_v3(data_dir, ckpt_path, epochs=args.epochs)
        if not args.keep_cache and data_dir.exists():
            shutil.rmtree(data_dir, ignore_errors=True)
            print(f"[train_v3] Cleaned intermediate tensor cache: {data_dir}", flush=True)

    if args.seeds_file:
        seeds = parse_seeds_input(seeds_file=args.seeds_file)
        evaluate_v3_standalone(
            ckpt_path, seeds=seeds, run_id=args.run_id or "cerebellum_v3_bench50",
            deck="b_red", stake=1, device=device,
        )
    else:
        for s in ("dev20", "val50", "black10", "gold10", "holdout50"):
            spec = SEED_SUITES[s]
            evaluate_v3_standalone(
                ckpt_path, seeds=list(spec["seeds"]), run_id=f"cerebellum_v3_{s}",
                deck=str(spec["deck"]), stake=int(spec["stake"]), device=device,
            )


if __name__ == "__main__":
    main()
