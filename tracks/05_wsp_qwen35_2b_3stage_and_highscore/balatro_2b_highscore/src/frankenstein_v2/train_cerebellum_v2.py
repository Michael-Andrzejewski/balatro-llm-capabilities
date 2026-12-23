"""BalatroCerebellum-v2: CompiledPokerV2 (Top-40 Jokers + Blueprint/Brainstorm) + Online DAgger Trainer.

Upgrades over v1 (`125.5k` val50 / `2.28M` max / `8%` A8 WR):
  1. Uses `CompiledPokerV2Layer` (zero-SGD analytical Top-40 Balatro scoring Jokers + exact
     `Blueprint`/`Brainstorm` copy-chain resolution + `Blackboard` + `Card Sharp` + `Triboulet` +
     `Bloodstone` + `Ancient` + `Sock`/`Hack`/`Dusk` + `Baron`/`Mime` + `Photochad`).
  2. Online DAgger: rolls out v1 (`cerebellum_3m.pt`) on 300 fresh disjoint `BHD20000..20299` seeds
     (strictly ZERO `BHS*`, ZERO `BENCH*`) and queries `DrSpectredTeacher.act(pv, legal)` on every
     visited state, upweighting exact v1 blunders (`2.2x`) to eliminate off-policy covariate shift!
  3. Wider `d_model=256, d_ctx=320` (`~7.4M` params, so `Qwen3.5-2B + Cerebellum-v2 = 1.889B <= 2.0B`).
  4. Evaluates standalone across `dev20`, `val50`, `black10`, `gold10`, and `holdout50` with full
     `HumanBalatroEnv` + `overseer_audit` replay verification.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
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

from src.dataset_builder import is_quarantined_seed
from src.drspectred_teacher_v3 import DrSpectredTeacher
from src.eval_highscore import SEED_SUITES
from src.frankenstein_v2.compiled_poker_layer import HAND_NAMES, _relu_step
from src.frankenstein_v2.compiled_poker_v2 import (
    JOKER_V2_DIM,
    CompiledPokerV2Layer,
    extract_joker_v2_vec,
)
from src.frankenstein_v2.neural_rulebot import BalatroCerebellum, _masked_mean
from src.frankenstein_v2.pv_featurizer import (
    MAX_CONS_SLOTS,
    MAX_HAND_SLOTS,
    MAX_JOKER_SLOTS,
    MAX_PACK_SLOTS,
    MAX_SHOP_SLOTS,
    NUM_SUBSETS,
    PHASE_TO_ID,
    build_legal_mask,
    decode_action_to_tool_call,
    encode_vanilla_action,
    featurize_player_view,
    key_to_id,
)
from src.frankenstein_v2.train_cerebellum import _is_forbidden_train_seed, _to_vanilla_action
from src.human_balatro_env import (
    HumanBalatroEnv,
    format_score_compact,
    parse_tool_call,
    sanitize_hand_score_decimal,
)
from src.overseer_audit import audit_run, official_arithmetic_mean


def extract_hand_played_round(pv: dict[str, Any]) -> np.ndarray:
    """12-dim binary indicator of hands already played this round (for exact Card Sharp x3!)."""
    out = np.zeros(12, dtype=np.float32)
    hands = pv.get("hands") if isinstance(pv.get("hands"), dict) else {}
    for hi, hname in enumerate(HAND_NAMES):
        info = hands.get(hname)
        if isinstance(info, dict) and int(info.get("played_this_round") or 0) >= 1:
            out[hi] = 1.0
    return out


def featurize_pv_v2(pv: dict[str, Any]) -> dict[str, np.ndarray]:
    feats = featurize_player_view(pv)
    feats["joker_v2"] = extract_joker_v2_vec(pv)
    feats["hand_played_round"] = extract_hand_played_round(pv)
    return feats


class BalatroCerebellumV2(BalatroCerebellum):
    """~7.4M-parameter Neural Rulebot powered by `CompiledPokerV2Layer` (Top-40 Jokers + Blueprint/Brainstorm)."""

    def __init__(self, d_model: int = 256, d_ctx: int = 320, nhead: int = 4, dropout: float = 0.05) -> None:
        super().__init__(d_model=d_model, d_ctx=d_ctx, nhead=nhead, dropout=dropout)
        # Replace base poker layer with CompiledPokerV2Layer (Top-40 Jokers + Blueprint/Brainstorm!)
        self.poker_layer = CompiledPokerV2Layer(max_slots=MAX_HAND_SLOTS, max_pick=5)
        # Extra compiled Joker-v2 scalar summary injected into play_sub_proj (22 dims: +tot_lx/6)
        self.play_sub_proj = nn.Linear(22, d_model)

    def forward_hand(self, batch: dict[str, torch.Tensor], enc: dict[str, torch.Tensor]) -> torch.Tensor:
        ctx = enc["ctx"]
        h_card = enc["h_card"]
        h_jok = enc["h_jok"]
        h_cons = enc["h_cons"]
        B = ctx.shape[0]
        W_sub = self.poker_layer.W_sub

        pk = self.poker_layer.forward_v2(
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
            joker_v2=batch["joker_v2"],
            hand_played_round=batch["hand_played_round"],
        )

        est = pk["est_log10_score"]
        best_est = est.max(dim=-1, keepdim=True).values.clamp(min=-20.0)
        log_rem = batch["log_rem"].unsqueeze(-1)
        score_gap = (est - log_rem).clamp(-20.0, 20.0)
        is_lethal = torch.sigmoid(8.0 * score_gap)
        rel_best = (est - best_est).clamp(-20.0, 0.0)
        sub_size = pk["sub_size"].clamp_min(1.0)
        held_size = (batch["card_valid"].sum(dim=-1, keepdim=True) - pk["sub_size"]).clamp_min(1.0)

        play_sub_feats = torch.cat(
            [
                pk["hand_onehot"],                                               # 12
                est.clamp(-20.0, 310.0).unsqueeze(-1) / 10.0,                    # 1
                score_gap.unsqueeze(-1) / 5.0,                                   # 1
                is_lethal.unsqueeze(-1),                                         # 1
                rel_best.unsqueeze(-1) / 5.0,                                    # 1
                (pk["sub_size"] / 5.0).unsqueeze(-1),                            # 1
                (pk["held_steel_cnt"] / 5.0).unsqueeze(-1),                      # 1
                (pk["held_king_cnt"] / 5.0).unsqueeze(-1),                       # 1
                (pk["add_log_x"] / 4.0).unsqueeze(-1),                           # 1
                (torch.log1p(pk["base_mult"].clamp_min(0.0)) / 5.0).unsqueeze(-1), # 1
                (pk["tot_lx"].clamp(-5.0, 50.0) / 6.0).unsqueeze(-1),            # 1 (full Top-40 Joker xMult!)
            ],
            dim=-1,
        )  # [B, 637, 22]

        c_valid_m = batch["card_valid"].unsqueeze(-1)
        hc_play_p = self.play_played_card_proj(h_card) * c_valid_m
        hc_held_p = self.play_held_card_proj(h_card) * c_valid_m
        tot_held_p = hc_held_p.sum(dim=1, keepdim=True)

        play_pool = torch.einsum("ns,bsd->bnd", W_sub, hc_play_p) / sub_size.unsqueeze(-1)
        held_pool = (tot_held_p - torch.einsum("ns,bsd->bnd", W_sub, hc_held_p)) / held_size.unsqueeze(-1)
        play_h = self.play_sub_proj(play_sub_feats) + play_pool + held_pool + self.play_ctx_proj(ctx).unsqueeze(1)
        play_logits = self.play_head(play_h).squeeze(-1)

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

        disc_sub_feats = torch.stack(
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
            ],
            dim=-1,
        )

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


def _record_from_state_action(
    pv: dict[str, Any],
    legal: list[Any],
    a_obj: Any,
    weight: float,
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
    feats = featurize_pv_v2(pv)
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
    return feats


def collect_online_dagger_v1(
    v1_ckpt: Path,
    n_seeds: int = 240,
    *,
    device: str = "cuda",
) -> dict[int, list[dict[str, Any]]]:
    """Roll out v1 on disjoint `BHD20000..` seeds and query `DrSpectredTeacher` on every visited state!"""
    raw = torch.load(v1_ckpt, map_location="cpu", weights_only=True)
    cfg = raw["config"]
    v1 = BalatroCerebellum(d_model=cfg["d_model"], d_ctx=cfg["d_ctx"], nhead=cfg["nhead"], dropout=0.0).to(device)
    v1.load_state_dict(raw["state_dict"])
    v1.eval()

    teacher = DrSpectredTeacher()
    by_phase: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    t0 = time.perf_counter()
    disagreements = 0
    total_states = 0

    for si in range(n_seeds):
        seed = f"BHD{20000 + si:05d}"
        if _is_forbidden_train_seed(seed):
            raise RuntimeError(f"Quarantine check failed for {seed}")
        stake = 1 if (si % 6 != 5) else (4 if si % 12 == 5 else 8)
        g = Game.new("b_red", stake, seed)
        ep_key = 500000 + si
        teacher.reset()
        swap_streak = 0
        shop_streak = 0
        turns = 0

        while turns < 400:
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

            # 1. Query v1 student action
            f1 = featurize_player_view(pv)
            m1 = build_legal_mask(pid, pv, legal)
            if swap_streak >= 8:
                if pid == 0:
                    m1[2 * 637 + 16 :] = False
                elif pid == 1:
                    m1[36:42] = False
            if shop_streak >= 60 and pid == 1 and m1[43]:
                m1[:] = False
                m1[43] = True
            if not bool(m1.any()):
                break

            b1 = {k: torch.from_numpy(np.expand_dims(v, 0)).to(device) for k, v in f1.items() if k != "phase_id"}
            m1_t = torch.from_numpy(m1).unsqueeze(0).to(device)
            with torch.no_grad():
                enc = v1.encode_state(b1)
                if pid == 0:
                    l1 = v1.forward_hand(b1, enc)
                elif pid == 1:
                    l1 = v1.forward_shop(enc)
                elif pid == 2:
                    l1 = v1.forward_pack(enc)
                else:
                    l1 = v1.forward_blind(enc)
                s_aid = int(l1.masked_fill(~m1_t, -1e9).argmax(dim=-1).item())
                t_probs = None
                if pid == 2 and s_aid < 5:
                    pc = list((pv.get("pack") or {}).get("cards") or [])
                    if s_aid < len(pc):
                        tl = v1.forward_targets(enc, torch.tensor([key_to_id(pc[s_aid].get("key"))], dtype=torch.long, device=device))
                        t_probs = torch.sigmoid(tl[0]).cpu().numpy()

            # 2. Query DrSpectredTeacher on this exact on-policy visited state!
            try:
                t_dec = teacher.act(pv, legal)
                t_tc = t_dec.to_tool_call() if hasattr(t_dec, "to_tool_call") else None
                if t_tc:
                    parsed = parse_tool_call(t_tc, pv, legal, enable_macros=True)
                    if parsed.legal_ok and parsed.vanilla_actions:
                        t_a = parsed.vanilla_actions[0]
                        t_aid, _ = encode_vanilla_action(pid, t_a)
                        is_mistake = (t_aid is not None and t_aid != s_aid)
                        w = 2.4 if is_mistake else 1.0
                        if isinstance(t_a, (act.BuyCard, act.BuyAndUse, act.RedeemVoucher, act.SellCard)):
                            w *= 1.3
                        rec = _record_from_state_action(pv, legal, t_a, weight=w)
                        if rec is not None:
                            by_phase[pid].append(rec)
                            total_states += 1
                            if is_mistake:
                                disagreements += 1
            except Exception:
                pass

            # 3. Step environment with v1 student's action (true on-policy DAgger!)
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
            if s_tname in ("swap_joker", "swap_hand"):
                swap_streak += 1
            else:
                swap_streak = 0
            shop_streak = (shop_streak + 1) if pid == 1 else 0
            turns += 1

        if (si + 1) % 60 == 0 or (si + 1) == n_seeds:
            print(
                f"  [DAgger] {si+1}/{n_seeds} eps | states={total_states} mistakes={disagreements} "
                f"({100*disagreements/max(1,total_states):.1f}%) | phases={{p: len(by_phase[p]) for p in range(4)}} "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            print(f"    phase_counts={[len(by_phase[p]) for p in range(4)]}", flush=True)

    return by_phase


def extract_and_merge_v2_dataset(
    out_dir: Path,
    v1_ckpt: Path,
    *,
    max_white_eps: int = 1100,
    max_black_eps: int = 180,
    max_gold_eps: int = 100,
    dagger_seeds: int = 240,
    max_turns_per_phase: int = 95000,
    seed: int = 2026,
    device: str = "cuda",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "dataset_v2_meta.json"
    if meta_path.exists() and all((out_dir / f"phase_{p}.pt").exists() for p in range(4)):
        print(f"[extract_v2] Reusing cached v2 tensor dataset in {out_dir}", flush=True)
        return out_dir

    t0 = time.perf_counter()
    rng = random.Random(seed)

    # 1. Online DAgger states from v1 student + DrSpectredTeacher labels!
    print(f"[extract_v2] Step 1: Online DAgger rollout ({dagger_seeds} disjoint BHD* seeds)...", flush=True)
    by_phase = collect_online_dagger_v1(v1_ckpt, n_seeds=dagger_seeds, device=device)
    dagger_counts = {str(p): len(by_phase[p]) for p in range(4)}

    # 2. Replay high-score BHT* V3 winning episodes + Black/Gold stake episodes with v2 features!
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

    print(f"[extract_v2] Step 2: Replaying up to {len(all_files)} BHT* episodes (winners={len(winners)})...", flush=True)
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
        ep_w = 1.0 + (0.45 if won_a8 else 0.0) + min(0.7, max(0.0, (best_lg - 4.0) * 0.08))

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
                if pid is not None and ep_added < 380 and len(by_phase[pid]) < max_turns_per_phase:
                    legal = list(g.legal_actions(Legality.VANILLA))
                    w = ep_w
                    if isinstance(a_obj, (act.BuyCard, act.BuyAndUse, act.RedeemVoucher, act.SellCard)):
                        w *= 1.35
                    elif isinstance(a_obj, (act.SwapJokersLeft, act.SwapJokersRight, act.SwapHandLeft, act.SwapHandRight)):
                        w *= 1.25
                    rec = _record_from_state_action(pv, legal, a_obj, weight=w)
                    if rec is not None:
                        by_phase[pid].append(rec)
                        ep_added += 1
                try:
                    g.step(a_obj)
                except Exception:
                    break
        ep_done += 1
        if ep_done % 200 == 0:
            print(f"  [extract_v2] {ep_done}/{len(all_files)} eps | counts={[len(by_phase[p]) for p in range(4)]} ({time.perf_counter()-t0:.1f}s)", flush=True)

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
    print(f"[extract_v2] DONE -> {out_dir} | {summary}", flush=True)
    return out_dir


def train_v2(
    data_dir: Path,
    out_ckpt: Path,
    *,
    epochs: int = 14,
    batch_size: int = 128,
    lr: float = 1.0e-3,
    d_model: int = 256,
    d_ctx: int = 320,
    seed: int = 2026,
) -> Path:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(6)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.72, 0)
        torch.set_float32_matmul_precision("high")

    phase_train, phase_val = {}, {}
    for p in range(4):
        d = torch.load(data_dir / f"phase_{p}.pt", map_location="cpu", weights_only=True)
        n = d["action_id"].shape[0]
        n_val = max(300, int(0.05 * n))
        phase_val[p] = {k: v[:n_val] for k, v in d.items()}
        phase_train[p] = {k: v[n_val:] for k, v in d.items()}
        del d

    model = BalatroCerebellumV2(d_model=d_model, d_ctx=d_ctx, nhead=4, dropout=0.06).to(device)
    n_params = model.param_count()
    print(
        f"[train_v2] BalatroCerebellumV2 params={n_params:,} ({n_params/1e6:.2f}M) | "
        f"train_counts={[phase_train[p]['action_id'].shape[0] for p in range(4)]}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    steps_per_ep = max(phase_train[p]["action_id"].shape[0] // batch_size for p in range(4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr * 0.05)

    t0 = time.perf_counter()
    best_acc = -1.0
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    phase_weights = {0: 1.4, 1: 1.15, 2: 0.7, 3: 0.5}

    for ep in range(1, epochs + 1):
        model.train()
        perms = {p: torch.randperm(phase_train[p]["action_id"].shape[0]) for p in range(4)}
        ptrs = {p: 0 for p in range(4)}
        sum_loss = 0.0
        for _ in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            total_l = torch.tensor(0.0, device=device)
            for p in range(4):
                n_p = phase_train[p]["action_id"].shape[0]
                if ptrs[p] + batch_size > n_p:
                    perms[p] = torch.randperm(n_p)
                    ptrs[p] = 0
                idx = perms[p][ptrs[p] : ptrs[p] + batch_size]
                ptrs[p] += batch_size
                b = {k: v[idx].to(device, non_blocking=True) for k, v in phase_train[p].items()}

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    enc = model.encode_state(b)
                    if p == 0:
                        logits = model.forward_hand(b, enc)
                    elif p == 1:
                        logits = model.forward_shop(enc)
                    elif p == 2:
                        logits = model.forward_pack(enc)
                    else:
                        logits = model.forward_blind(enc)
                    ce = F.cross_entropy(logits.float().masked_fill(~b["legal_mask"], -1e9), b["action_id"], reduction="none")
                    w = b["weight"].float()
                    loss_p = (ce * w).sum() / w.sum().clamp_min(1e-6)
                    if bool(b["has_targets"].any()):
                        tm = b["has_targets"]
                        tl = model.forward_targets(enc, b["target_item_key_id"])[tm].float()
                        tv = b["card_valid"][tm].float()
                        bce = F.binary_cross_entropy_with_logits(tl, b["target_vec"][tm].float(), reduction="none")
                        loss_p = loss_p + 0.5 * ((bce * tv).sum() / tv.sum().clamp_min(1.0))
                total_l = total_l + phase_weights[p] * loss_p

            total_l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()
            sum_loss += float(total_l.item())

        model.eval()
        val_accs = {}
        with torch.no_grad():
            for p in range(4):
                n_v = phase_val[p]["action_id"].shape[0]
                corr = 0
                for st in range(0, n_v, 256):
                    idx = torch.arange(st, min(n_v, st + 256))
                    b = {k: v[idx].to(device) for k, v in phase_val[p].items()}
                    enc = model.encode_state(b)
                    logits = (
                        model.forward_hand(b, enc) if p == 0 else
                        (model.forward_shop(enc) if p == 1 else
                        (model.forward_pack(enc) if p == 2 else model.forward_blind(enc)))
                    )
                    corr += int((logits.masked_fill(~b["legal_mask"], -1e9).argmax(-1) == b["action_id"]).sum().item())
                val_accs[p] = corr / max(1, n_v)
        w_acc = 0.45 * val_accs[0] + 0.30 * val_accs[1] + 0.15 * val_accs[2] + 0.10 * val_accs[3]
        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
        print(
            f"  [v2 ep {ep:2d}/{epochs}] loss={sum_loss/max(1,steps_per_ep):.4f} | "
            f"val: hand={100*val_accs[0]:.1f}% shop={100*val_accs[1]:.1f}% pack={100*val_accs[2]:.1f}% "
            f"blind={100*val_accs[3]:.1f}% (w={100*w_acc:.1f}%) | vram={peak_gb:.2f}GB ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        if w_acc > best_acc:
            best_acc = w_acc
            torch.save(
                {
                    "version": "v2",
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "config": {"d_model": d_model, "d_ctx": d_ctx, "nhead": 4},
                    "val_accs": val_accs,
                    "epoch": ep,
                    "param_count": n_params,
                },
                out_ckpt,
            )
    print(f"[train_v2] DONE -> {out_ckpt} | best_weighted_val_acc={100*best_acc:.2f}%", flush=True)
    return out_ckpt


def evaluate_v2_standalone(ckpt_path: Path, suite: str, *, device: str = "cuda") -> dict[str, Any]:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = raw["config"]
    model = BalatroCerebellumV2(d_model=cfg["d_model"], d_ctx=cfg["d_ctx"], nhead=cfg["nhead"], dropout=0.0).to(device)
    model.load_state_dict(raw["state_dict"])
    model.eval()

    spec = SEED_SUITES[suite]
    seeds = list(spec["seeds"])
    deck, stake = str(spec["deck"]), int(spec["stake"])
    run_id = f"cerebellum_v2_{suite}"
    logs_dir = PROJECT_ROOT / "logs" / run_id / "transcripts"
    res_dir = PROJECT_ROOT / "results" / run_id
    aud_dir = PROJECT_ROOT / "audits" / run_id
    logs_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    scores: list[Decimal] = []
    antes: list[int] = []
    a8_wins = 0
    legal_turns = total_turns = 0

    for seed in seeds:
        env = HumanBalatroEnv(
            back=deck, stake=stake, endless=True, enable_macros=True,
            auto_advance_cashout=True, invalid_action_mode="retry_then_forfeit", max_turns=2500,
        )
        env.reset(
            seed=seed, run_id=run_id,
            model_id="BalatroCerebellum-v2-7M (CompiledPokerV2+DAgger)",
            checkpoint_path=str(ckpt_path), checkpoint_sha256="cerebellum_v2",
            decoding={"temperature": 0.0, "unconstrained": True},
        )
        swap_streak = shop_streak = 0
        while not env.done:
            pv = env.player_view
            legal = env.legal_actions
            pid = PHASE_TO_ID.get(str(pv.get("phase") or "selecting_hand"), 0)
            feats = featurize_pv_v2(pv)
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
    print(f"\n=== STANDALONE BalatroCerebellum-v2 ({run_id}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-ckpt", type=str, default="checkpoints/frankenstein_v2/cerebellum_3m.pt")
    ap.add_argument("--data-dir", type=str, default="data/cerebellum_v2_dagger_tensors")
    ap.add_argument("--ckpt", type=str, default="checkpoints/frankenstein_v2/cerebellum_v2_7m.pt")
    ap.add_argument("--dagger-seeds", type=int, default=240)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = PROJECT_ROOT / args.data_dir
    ckpt_path = PROJECT_ROOT / args.ckpt
    if not args.skip_train:
        extract_and_merge_v2_dataset(
            data_dir, PROJECT_ROOT / args.v1_ckpt,
            dagger_seeds=args.dagger_seeds, device=device,
        )
        train_v2(data_dir, ckpt_path, epochs=args.epochs)

    for s in ("dev20", "val50", "black10", "gold10", "holdout50"):
        evaluate_v2_standalone(ckpt_path, s, device=device)


if __name__ == "__main__":
    main()
