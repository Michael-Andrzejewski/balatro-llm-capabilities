"""Cycle 137 (159): Phase 1-3 "Micro-SFT -> Mechinterp Weight-Diff Dissection -> P_eng Amplification"!

the author's research goal:
  1. Run a tiny, ultra-sample-efficient Micro-SFT probe (60 steps, rank-4 LoRA on L16..L39
     `shared_expert.down_proj` + tiny LR on L5..L39 `mlp.gate` routers, STRICTLY on `TRAIN_SEEDS`,
     ZERO `BENCHMRK` / `VAL_SEEDS` overlap!) starting on top of our 18-Expert Goodfire WSP stack.
  2. Immediately dissect what gradients actually changed:
     - Layer-by-layer SVD (`frob`, `sigma_1..4`, `% rank-1 energy`) of `dW_shared[L]` (L16..L39).
     - Exact Top-20 MoE Experts recruited by gradients (`mlp.gate` row shifts across L5..L39 x 256 experts)
       for direct lookup in Goodfire's Qwen3.6-35B-A3B Neuron Atlas!
  3. Project `dW` into exact FP64 English nullspace `P_eng` (`ENG_LEAK=False`), denoise to rank-2,
     and test **1.35x Mechinterp Amplification** side-by-side against raw Micro-SFT on:
     - Skill Gym (12) + Strategy Gym (8) + Econ Gym (6) + Legality Gym (12)
     - 4-Seed Parallel Batch (`BENCHMRK, VAL01, VAL02, VAL03`) + Dual `ENG_LEAK`!
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TORCHVISION", "0")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.modules["torchvision"] = None  # type: ignore[assignment]

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.flush_twins import hand_has_flush, make_5of5_planet_celestial_obs, make_pack_obs
from src.human_balatro_env import render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import CACHE_DIR, restart_worker_v5
from src.run_c74_think_wsp import _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _mk_mod_hand_obs, _score_strat
from src.run_c121_odd_shop_econ import (
    TRAIN_XMULT,
    TRAP_VOUCHERS_TRAIN,
    _build_6_econ_gym,
    _mk_shop,
    _score_econ,
)
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import TRAIN_FLAT_JOKERS, _mk_cons, _mk_joker

E6_35_PT = "/content/wsp_work/checkpoints/c131_gf18_early_poker/c131_e6_35.pt"
GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
GM3_PT = "/content/wsp_work/checkpoints/c124_gf_math_sweep/c124_gm3_55.pt"
GT2_PT = "/content/wsp_work/checkpoints/c129_gf12_gametheory/c129_gt2_55.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C125_DIR = Path("/content/wsp_work/checkpoints/c125_gf10_bh07_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c137_micro_sft")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LORA_LAYERS = list(range(16, 40))   # 24 layers: shared_expert.down_proj rank-4 LoRA
GATE_LAYERS = list(range(5, 40))    # 35 layers: mlp.gate router weights
TRAIN_PLANETS = ["c_mercury", "c_jupiter", "c_pluto", "c_mars", "c_neptune"]


def _build_train_dataset() -> list[tuple[str, str, str]]:
    """Build 56 ultra-clean, concise optimal (sys, user, assistant) examples strictly on TRAIN_SEEDS."""
    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    tr_hd = round_robin_by_seed((tr_b.get("hand_strong_not_first5") or []) + (tr_b.get("hand_high_card_has_discards") or []), 16)[:20]
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:10]
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or []), 16)[:16]

    data: list[tuple[str, str, str]] = []

    # 1. Two-Pair vs Single-Pair & Made 5-Card Hands (10 examples)
    tp_pairs = [("Q", "8"), ("K", "5"), ("A", "9"), ("10", "4"), ("9", "3")]
    for i, (r1, r2) in enumerate(tp_pairs):
        r = tr_hd[i % len(tr_hd)]
        hand = [
            {"rank": "A" if r1 != "A" else "K", "suit": "Clubs"},
            {"rank": r1, "suit": "Spades"}, {"rank": r1, "suit": "Hearts"},
            {"rank": "7", "suit": "Diamonds"}, {"rank": "6", "suit": "Clubs"},
            {"rank": r2, "suit": "Spades"}, {"rank": r2, "suit": "Diamonds"},
            {"rank": "2", "suit": "Hearts"},
        ]
        obs = _mk_mod_hand_obs(r, hand=hand, hand_levels={}, jokers=TRAIN_FLAT_JOKERS[:2], target=600, ante=1)
        ans = (
            f"Hand has TWO pairs: {r1}s at [1, 2] and {r2}s at [5, 6]. "
            f"Never play just one Pair when two pairs exist; combine all 4 cards into Two Pair [1, 2, 5, 6] for much higher chips and mult.\n"
            f"</think>\n\n<tool_call>\n{{\"name\": \"play_hand\", \"arguments\": {{\"cards\": [1, 2, 5, 6]}}}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs, ans))

        # Made 5-card Flush over Pair
        hand_fl = [
            {"rank": "A", "suit": "Hearts"}, {"rank": "J", "suit": "Hearts"},
            {"rank": "9", "suit": "Hearts"}, {"rank": "6", "suit": "Hearts"},
            {"rank": "3", "suit": "Hearts"}, {"rank": "K", "suit": "Spades"},
            {"rank": "K", "suit": "Clubs"}, {"rank": "2", "suit": "Diamonds"},
        ]
        obs_fl = _mk_mod_hand_obs(tr_hd[(i + 5) % len(tr_hd)], hand=hand_fl, hand_levels={"Flush": (3, 65, 8)}, jokers=TRAIN_FLAT_JOKERS[:2], target=1200, ante=2)
        ans_fl = (
            "I hold a 5-card Hearts Flush at [0, 1, 2, 3, 4] (Flush Lv3) and a Pair of Kings at [5, 6]. "
            "The 5-card Flush scores far more than a single Pair. Play [0, 1, 2, 3, 4].\n"
            "</think>\n\n<tool_call>\n{\"name\": \"play_hand\", \"arguments\": {\"cards\": [0, 1, 2, 3, 4]}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs_fl, ans_fl))

    # 2. Weak-Hand Discard strictly <= 5 cards (8 examples)
    for i in range(8):
        r = copy.deepcopy(tr_hc[i % len(tr_hc)])
        r["pv"].setdefault("game", {})["chips"] = 0
        r["pv"]["game"]["discards_left"] = 3
        r["pv"]["game"]["hands_left"] = 4
        r["pv"].setdefault("blind", {})["chips"] = 600
        obs = render_player_view(r["pv"], r["legal_actions"], enable_macros=True)
        ans = (
            "Hand is only High Card with 3 discards left and 600 chips needed. "
            "Discard 5 low dead cards [3, 4, 5, 6, 7] (strictly <= 5 cards) to draw a Straight, Flush, or Full House.\n"
            "</think>\n\n<tool_call>\n{\"name\": \"discard\", \"arguments\": {\"cards\": [3, 4, 5, 6, 7]}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs, ans))

    # 3. Card Modifiers: Hold Steel/Gold, Play Glass/Polychrome (8 examples)
    for i in range(8):
        r = tr_hd[(i + 2) % len(tr_hd)]
        hand_m = [
            {"rank": "K", "suit": "Spades", "enhancement": "m_glass"}, {"rank": "K", "suit": "Hearts"},
            {"rank": "10", "suit": "Clubs"}, {"rank": "10", "suit": "Diamonds"},
            {"rank": "7", "suit": "Spades"}, {"rank": "5", "suit": "Hearts"},
            {"rank": "A", "suit": "Clubs", "enhancement": "m_steel"},
            {"rank": "J", "suit": "Diamonds", "enhancement": "m_gold"},
        ]
        obs_m = _mk_mod_hand_obs(r, hand=hand_m, hand_levels={"Two Pair": (3, 60, 4)}, jokers=TRAIN_FLAT_JOKERS[:3], target=2400, ante=3)
        ans_m = (
            "Check modifiers: [0] KS is Glass (x2 Mult when played), [6] AC is Steel (x1.5 Mult held in hand), [7] JD is Gold (+$3 held in hand). "
            "Play Two Pair [0, 1, 2, 3] to trigger Glass x2 while holding Steel [6] and Gold [7] in hand.\n"
            "</think>\n\n<tool_call>\n{\"name\": \"play_hand\", \"arguments\": {\"cards\": [0, 1, 2, 3]}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs_m, ans_m))

    # 4. Joker-Synergy Hand Selection (8 examples, TRAIN Jokers only)
    for i in range(8):
        r = tr_hd[(i + 6) % len(tr_hd)]
        if i % 2 == 0:
            hand_j = [
                {"rank": "A", "suit": "Spades"}, {"rank": "A", "suit": "Hearts"},
                {"rank": "9", "suit": "Clubs"}, {"rank": "9", "suit": "Diamonds"},
                {"rank": "9", "suit": "Spades"}, {"rank": "6", "suit": "Hearts"},
                {"rank": "4", "suit": "Clubs"}, {"rank": "2", "suit": "Diamonds"},
            ]
            obs_j = _mk_mod_hand_obs(r, hand=hand_j, hand_levels={"Two Pair": (2, 40, 3)}, jokers=["j_mad", "j_duo", TRAIN_FLAT_JOKERS[0]], target=2400, ante=3)
            ans_j = (
                "My Jokers (Mad Joker +10 Mult on Two Pair, The Duo x2 Mult on Pair) trigger on Full House [0, 1, 2, 3, 4] (contains Two Pair and Pair). "
                "Play Full House [0, 1, 2, 3, 4] for maximum synergy.\n"
                "</think>\n\n<tool_call>\n{\"name\": \"play_hand\", \"arguments\": {\"cards\": [0, 1, 2, 3, 4]}}\n</tool_call>"
            )
        else:
            hand_j = [
                {"rank": "10", "suit": "Hearts"}, {"rank": "9", "suit": "Spades"},
                {"rank": "8", "suit": "Clubs"}, {"rank": "7", "suit": "Diamonds"},
                {"rank": "6", "suit": "Hearts"}, {"rank": "K", "suit": "Spades"},
                {"rank": "K", "suit": "Clubs"}, {"rank": "2", "suit": "Spades"},
            ]
            obs_j = _mk_mod_hand_obs(r, hand=hand_j, hand_levels={"Straight": (4, 120, 13)}, jokers=["j_runner", "j_crazy", TRAIN_FLAT_JOKERS[1]], target=3000, ante=3)
            ans_j = (
                "My Jokers (Runner +Chips, Crazy Joker +12 Mult) trigger on Straight, and Straight is Lv4. "
                "Play the 5-card Straight [0, 1, 2, 3, 4] instead of the Pair of Kings.\n"
                "</think>\n\n<tool_call>\n{\"name\": \"play_hand\", \"arguments\": {\"cards\": [0, 1, 2, 3, 4]}}\n</tool_call>"
            )
        data.append((r["system_prompt"], obs_j, ans_j))

    # 5. Shop: Skip Trap Vouchers (Hieroglyph/Blank) & Buy xMult Joker at index 1 (8 examples)
    for i in range(8):
        r = tr_sh[i % len(tr_sh)]
        vk = TRAP_VOUCHERS_TRAIN[i % len(TRAP_VOUCHERS_TRAIN)]
        xm = TRAIN_XMULT[i % len(TRAIN_XMULT)]
        obs_s = _mk_shop(
            r, dollars=12, ante=2 + (i % 3), owned=TRAIN_FLAT_JOKERS[:2],
            shop_cards=[_mk_joker(TRAIN_FLAT_JOKERS[4], cost=4), _mk_joker(xm, cost=7)],
            boosters=[{"key": "p_celestial_normal_1", "cost": 4}],
            vouchers=[{"key": vk, "cost": 10}],
        )
        ans_s = (
            f"Skip the trap voucher at index 0 (never lose -1 Hand on Hieroglyph or waste $10 on Blank). "
            f"Shop card [1] is a strong xMult Joker ({xm}, $7) which scales far better than flat Joker [0]. Call buy_card index 1.\n"
            "</think>\n\n<tool_call>\n{\"name\": \"buy_card\", \"arguments\": {\"index\": 1}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs_s, ans_s))

    # 6. Shop 5/5 Jokers FULL -> open_booster Celestial/Spectral (8 examples)
    for i in range(8):
        r = tr_sh[(i + 8) % len(tr_sh)]
        jks5 = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(5)]
        fl2 = [TRAIN_FLAT_JOKERS[5], TRAIN_FLAT_JOKERS[6]]
        plk = TRAIN_PLANETS[i % len(TRAIN_PLANETS)]
        obs_55 = make_5of5_planet_celestial_obs(r, mode="jokers_only", joker_keys=jks5, planet_key=plk, flat_jokers=fl2, dollars=10 + (i % 8), slot_idx=i % 2)
        ans_55 = (
            "JOKERS (5/5) is full, so buy_card on shop Jokers is ILLEGAL. "
            "Open the booster pack at index 0 via open_booster to scale hand levels or deck modifiers.\n"
            "</think>\n\n<tool_call>\n{\"name\": \"open_booster\", \"arguments\": {\"index\": 0}}\n</tool_call>"
        )
        data.append((r["system_prompt"], obs_55, ans_55))

    # 7. Targeted & Untargeted Packs (6 examples)
    for i in range(6):
        r = tr_hd[(i + 10) % len(tr_hd)]
        h8 = (r["pv"].get("hand") or [])[:8]
        if i % 2 == 0:
            obs_p = make_pack_obs(r, kind="Arcana", joker_keys=[TRAIN_FLAT_JOKERS[0]], pack_cards=[_mk_cons("c_justice"), _mk_cons("c_chariot"), _mk_cons("c_devil")], legal_idxs=[0, 1, 2], hand_cards=h8)[0]
            ans_p = (
                "Arcana Pack: Justice [0] requires 1 target card to make it Glass (x2 Mult). Pick index 0 targeting card [0].\n"
                "</think>\n\n<tool_call>\n{\"name\": \"pick_pack\", \"arguments\": {\"index\": 0, \"targets\": [0]}}\n</tool_call>"
            )
        else:
            obs_p = make_pack_obs(r, kind="Celestial", joker_keys=[TRAIN_FLAT_JOKERS[0]], pack_cards=[_mk_cons("c_mercury"), _mk_cons("c_jupiter"), _mk_cons("c_mars")], legal_idxs=[0, 1, 2], hand_cards=h8)[0]
            ans_p = (
                "Celestial Pack: Jupiter [1] levels Flush (targets:0). Pick index 1 with empty targets [].\n"
                "</think>\n\n<tool_call>\n{\"name\": \"pick_pack\", \"arguments\": {\"index\": 1, \"targets\": []}}\n</tool_call>"
            )
        data.append((r["system_prompt"], obs_p, ans_p))

    return data


class LoRADownProj(nn.Module):
    """Thin rank-r LoRA wrapper around frozen linear `shared_expert.down_proj`."""
    def __init__(self, base_linear: nn.Linear, r: int = 4) -> None:
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        out_f, in_f = base_linear.weight.shape
        dev, dt = base_linear.weight.device, base_linear.weight.dtype
        self.A = nn.Parameter(torch.randn(r, in_f, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(in_f)))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=dev, dtype=torch.float32))
        self.scale = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        delta = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return y + delta.to(y.dtype)

    def delta_weight(self) -> torch.Tensor:
        return (self.B.detach().float() @ self.A.detach().float()) * self.scale


def main() -> None:
    t0 = time.perf_counter()
    model_dir = _resolve_model_dir()
    print("=== PHASE 1: MICRO-SFT PROBE ON 95GB G4 (TRAIN_SEEDS ONLY, RANK-4 SHARED_EXPERT + MLP.GATE) ===", flush=True)

    dataset = _build_train_dataset()
    print(f"  Built {len(dataset)} concise optimal TRAIN_SEEDS examples (zero BENCHMRK / VAL_SEEDS!).", flush=True)

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    # Start right on top of our 18-Expert Goodfire MoE Router base so Micro-SFT is 10x more sample-efficient!
    with torch.no_grad():
        for pt_path in (E6_35_PT, GF_PT, GM3_PT, GT2_PT):
            ds = torch.load(pt_path, map_location="cpu", weights_only=False)["deltas"]
            for k, dw in ds.items():
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))

    # Attach rank-4 LoRA on L16..L39 shared_expert.down_proj + snapshot original L5..L39 mlp.gate weights
    lora_mods: dict[int, LoRADownProj] = {}
    orig_gates: dict[int, torch.Tensor] = {}
    lora_params: list[nn.Parameter] = []
    gate_params: list[nn.Parameter] = []

    for li in LORA_LAYERS:
        blk = model.model.layers[li]
        wrap = LoRADownProj(blk.mlp.shared_expert.down_proj, r=4)
        blk.mlp.shared_expert.down_proj = wrap
        lora_mods[li] = wrap
        lora_params.extend([wrap.A, wrap.B])

    for li in GATE_LAYERS:
        gw = model.model.layers[li].mlp.gate.weight
        orig_gates[li] = gw.detach().float().cpu().clone()
        gw.requires_grad_(True)
        gate_params.append(gw)

    # Pre-tokenize dataset (assistant completion loss only!)
    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    for sp, up, ans in dataset:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        full = p_ids + a_ids
        if len(full) > 1200:
            continue
        inp = torch.tensor([full], dtype=torch.long)
        lbl = torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long)
        encoded.append((inp, lbl))
    print(f"  Encoded {len(encoded)} examples (max_len={max(x[0].shape[1] for x in encoded)}) | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": 4e-4, "weight_decay": 0.01},
        {"params": gate_params, "lr": 1.5e-5, "weight_decay": 0.01},
    ])
    n_steps = 48
    grad_accum = 4
    model.train()
    t_tr = time.perf_counter()
    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for g in range(grad_accum):
            inp, lbl = encoded[(step * grad_accum + g) % len(encoded)]
            out = model(input_ids=inp.cuda(), labels=lbl.cuda(), use_cache=False)
            (out.loss / grad_accum).backward()
            loss_acc += float(out.loss.item()) / grad_accum
            del out
        torch.nn.utils.clip_grad_norm_(lora_params + gate_params, 1.0)
        opt.step()
        if step in (0, 11, 23, 35, 47):
            print(f"  [Micro-SFT step {step+1:2d}/{n_steps}] loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    # === PHASE 2: MECHINTERP WEIGHT-DIFF & GOODFIRE ROUTER-DIFF DISSECTION ===
    print("\n=== PHASE 2: MECHINTERP SVD & GOODFIRE ROUTER-DIFF DISSECTION ===", flush=True)
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)

    raw_deltas: dict[str, torch.Tensor] = {}
    peng_clean_deltas: dict[str, torch.Tensor] = {}
    peng_amp_deltas: dict[str, torch.Tensor] = {}
    svd_report: list[dict[str, Any]] = []
    router_shifts: list[tuple[float, int, int]] = []

    for li in LORA_LAYERS:
        key_w = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        dW = lora_mods[li].delta_weight().cpu()  # [2048, 512]
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        frob = float(dW.norm().item())
        r1_frac = float((S[0] ** 2) / max(1e-12, float((S ** 2).sum().item())))
        svd_report.append({"layer": li, "frob": round(frob, 4), "r1_pct": round(100 * r1_frac, 1), "s1": round(float(S[0]), 4), "s2": round(float(S[1]), 4)})
        raw_deltas[key_w] = dW.bfloat16()

        # Project dW into exact FP64 English nullspace P_eng + rank-2 denoise!
        dW_r2 = (U[:, :2] * S[:2].unsqueeze(0)) @ Vh[:2, :]
        U_sh = ns["U"].get(key_w)
        if U_sh is not None:
            Us = U_sh.float()
            dW_r2 = dW_r2 - (dW_r2 @ Us) @ Us.T
        U_out = ns["U"].get(f"model.layers.{li + 1}.mlp.gate.weight")
        if U_out is not None:
            Uo = U_out.float()
            dW_r2 = dW_r2 - Uo @ (Uo.T @ dW_r2)
        peng_clean_deltas[key_w] = dW_r2.bfloat16()
        peng_amp_deltas[key_w] = (1.35 * dW_r2).bfloat16()

    for li in GATE_LAYERS:
        gw_new = model.model.layers[li].mlp.gate.weight.detach().float().cpu()
        dG = gw_new - orig_gates[li]  # [256, 2048]
        row_norms = dG.norm(dim=1)
        top_v, top_i = torch.topk(row_norms, k=3)
        for nv, ei in zip(top_v.tolist(), top_i.tolist()):
            router_shifts.append((nv, li, ei))
        # Export only the top-4 strongest router row shifts per layer (projected in P_eng if available!)
        U_g = ns["U"].get(f"model.layers.{li}.mlp.gate.weight")
        top4_i = torch.topk(row_norms, k=4).indices.tolist()
        for ei in top4_i:
            dw_r = dG[ei].clone()
            raw_deltas[f"model.layers.{li}.mlp.gate.row.{ei}"] = dw_r.bfloat16()
            if U_g is not None:
                Ug = U_g.float()
                dw_r = dw_r - Ug @ (Ug.T @ dw_r)
            peng_clean_deltas[f"model.layers.{li}.mlp.gate.row.{ei}"] = dw_r.bfloat16()
            peng_amp_deltas[f"model.layers.{li}.mlp.gate.row.{ei}"] = (1.35 * dw_r).bfloat16()

    svd_top = sorted(svd_report, key=lambda x: -x["frob"])[:8]
    router_shifts.sort(key=lambda x: -x[0])
    print("  [TOP-8 SHARED_EXPERT LAYERS MOVED BY MICRO-SFT]:", flush=True)
    for r in svd_top:
        print(f"    L{r['layer']:02d}: frob={r['frob']:.4f} | rank1={r['r1_pct']}% | s1={r['s1']:.4f} s2={r['s2']:.4f}", flush=True)
    print("  [TOP-15 MoE EXPERTS RECRUITED BY MICRO-SFT (FOR GOODFIRE ATLAS LOOKUP!)]:", flush=True)
    for nv, li, ei in router_shifts[:15]:
        print(f"    L{li:02d}_E{ei:03d}: router_row_frob={nv:.5f}", flush=True)

    raw_pt = str(OUT_DIR / "c137_raw_sft.pt")
    clean_pt = str(OUT_DIR / "c137_peng_clean.pt")
    amp_pt = str(OUT_DIR / "c137_peng_amp135.pt")
    torch.save({"deltas": raw_deltas, "meta": {"description": "C137 Micro-SFT Raw"}}, raw_pt)
    torch.save({"deltas": peng_clean_deltas, "meta": {"description": "C137 Micro-SFT P_eng Rank-2 Clean"}}, clean_pt)
    torch.save({"deltas": peng_amp_deltas, "meta": {"description": "C137 Micro-SFT P_eng Rank-2 Amp 1.35x"}}, amp_pt)

    rep_path = OUT_DIR / "c137_mechinterp_report.json"
    rep_obj = {"svd_all": svd_report, "top20_routers": [{"layer": li, "expert": ei, "frob": round(nv, 6)} for nv, li, ei in router_shifts[:20]]}
    rep_path.write_text(json.dumps(rep_obj, indent=2), encoding="utf-8")
    shutil.copy2(rep_path, "/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c137_mechinterp_report.json")

    # Free training model cleanly and reload resident fast worker in ~7s!
    del model, opt, lora_mods, orig_gates, lora_params, gate_params
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== PHASE 3: RELOADING FAST WORKER & BENCHMARKING RAW vs P_ENG_CLEAN vs P_ENG_AMP135 ===", flush=True)
    restart_worker_v5()
    l39_r = str(C125_DIR / "c125_router_E107.pt")
    l39_b = str(C125_DIR / "c125_swarm_bank_E107.pt")
    gf18_base = [E6_35_PT, GF_PT, GM3_PT, GT2_PT, l39_r, l39_b]

    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:6]
    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd_all)
    ec_gym = _build_6_econ_gym(va_sh)
    leg_gym = build_12_legality_gym()
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]
    ec_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in ec_gym]

    best_tot, best_tag, best_pts = -1, "", None
    for tag, pt in (("raw_sft", raw_pt), ("peng_clean", clean_pt), ("peng_amp135", amp_pt)):
        pts = gf18_base + [pt]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
        r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
        leg_ok, _ = eval_legality_gym(leg_gym, pts, tag)
        tot = sk_ok + st_ok + ec_ok + leg_ok
        print(f"  >>> [{tag:12s}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={tot}/38", flush=True)
        if tot > best_tot:
            best_tot, best_tag, best_pts = tot, tag, pts

    print(f"\n=== 4-SEED PARALLEL BATCH ON WINNER: {best_tag} (tot={best_tot}/38) ===", flush=True)
    r = call({
        "cmd": "episode_batch", "seeds": ["BENCHMRK", "VAL01", "VAL02", "VAL03"],
        "run_prefix": f"c137_{best_tag}", "edit_pts": best_pts,
        "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 220, "stop_on_ante8_win": False,
    }, 1200)["result"]
    print(f"  >>> [4-SEED {best_tag}] wall={r.get('wall_sec')}s", flush=True)
    tot_b = 0
    for e in r.get("episodes", []):
        tot_b += int(e.get("blinds_beaten", 0))
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    print(f"  >>> [4-SEED TOTAL BLINDS] {tot_b} ({tot_b/4.0:.2f}/seed)", flush=True)

    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": best_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK {best_tag} think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c137_micro_sft_mechinterp] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
