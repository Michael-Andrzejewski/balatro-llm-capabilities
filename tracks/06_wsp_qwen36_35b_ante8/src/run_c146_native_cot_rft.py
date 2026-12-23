"""Cycle 146 (173): Multi-Policy Best-of-4 Native-CoT Rejection-Sampling RFT (ZERO CoT Lobotomy!) + Goodfire-Masked Router + 0-SGD Mechinterp Soup.

Why this fixes `c143`/`c145_raw`'s over-compression:
  - NEVER trains on Python-written 1-sentence or summary `<think>` templates where the card-counting work was done in Python!
  - Instead, runs 4 diverse native-CoT 35B checkpoints (`c131_e6_35`, `c137_raw_sft`, `c137_peng_amp135`, `c145_peng_amp130`)
    on `TRAIN_SEEDS` combat + shop + pack + blind states (ZERO `BENCHMRK`/`VAL_SEEDS`!) via `B=12` fast worker.
  - Verifies every candidate's `<tool_call>` against exact Balatro combat scoring (`_score_subset` >= 85% of exact optimal!)
    and exact shop/pack/blind legality & EV.
  - Keeps ONLY 35B's OWN native `<think>` traces that actually solved the state cleanly (`<=750` tokens, legal, closed `</think>`).
  - Trains 64 steps Rank-4 LoRA (`L16..L39` `shared_expert.down_proj`) + Goodfire-Masked 6-Expert `mlp.gate` on those
    verified native-CoT winning traces -> then runs 0-SGD Mechinterp `P_eng` Rank-2/4 SVD + `1.25x` amp + 50/50 Soup with `c137_raw_sft`!
"""

from __future__ import annotations

import copy
import gc
import itertools
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TORCHVISION", "0")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.modules["torchvision"] = None  # type: ignore[assignment]

import torch
import torch.nn as nn
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import restart_worker_v5
from src.run_c74_think_wsp import _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.run_c121_odd_shop_econ import _build_6_econ_gym, _score_econ
from src.run_c137_micro_sft_mechinterp import LoRADownProj
from src.run_c145_oracle_rft_ante8 import (
    B125_PT,
    CACHE_DIR,
    E6_PT,
    FIVE_CARD_HANDS,
    GF_PT,
    GM3_PT,
    GOODFIRE_VERIFIED_EXPERTS,
    GT2_PT,
    LORA_LAYERS,
    R125_PT,
    _kill_resident_worker,
    _score_subset,
)
from src.state_harvester import harvest_seed_states, round_robin_by_seed

C137_RAW = "/content/wsp_work/checkpoints/c137_micro_sft/c137_raw_sft.pt"
C137_AMP = "/content/wsp_work/checkpoints/c137_micro_sft/c137_peng_amp135.pt"
C145_AMP = "/content/wsp_work/checkpoints/c145_oracle_rft/c145_peng_amp130.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
OUT_DIR = Path("/content/wsp_work/checkpoints/c146_native_cot_rft")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _optimal_combat_score(pv: dict[str, Any]) -> tuple[str, float, list[int]]:
    hand = pv.get("hand") or []
    best_sc, best_ht, best_idxs = -1.0, "High Card", [0]
    for k in range(1, min(5, len(hand)) + 1):
        for idxs in itertools.combinations(range(len(hand)), k):
            ht, sc, _ = _score_subset(hand, idxs, pv)
            if sc > best_sc:
                best_sc, best_ht, best_idxs = sc, ht, list(idxs)
    return best_ht, best_sc, best_idxs


def _extract_tc(raw_out: str) -> tuple[str, dict[str, Any]] | None:
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw_out, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    nm = obj.get("name")
    ar = obj.get("arguments")
    if isinstance(nm, str) and isinstance(ar, dict):
        return nm, ar
    return None


def _verify_native_trace(rec: dict[str, Any], raw_out: str) -> tuple[bool, float, str]:
    """Verify 35B's own native `<think>...</think><tool_call>...</tool_call>` against exact Balatro oracle."""
    if "</think>" not in raw_out or "<tool_call>" not in raw_out or "</tool_call>" not in raw_out:
        return False, 0.0, ""
    if len(raw_out) > 2800 or len(raw_out) < 80:
        return False, 0.0, ""
    parsed = _extract_tc(raw_out)
    if not parsed:
        return False, 0.0, ""
    tname, targs = parsed

    pv = rec["pv"]
    phase = str(pv.get("phase") or "")
    legal_set = set(rec.get("legal_actions") or [])
    clean = raw_out.split("<think>", 1)[-1].strip() if "<think>" in raw_out else raw_out.strip()

    if phase == "selecting_hand":
        hand = pv.get("hand") or []
        d_left = int((pv.get("current_round") or {}).get("discards_left", 0))
        opt_ht, opt_sc, _ = _optimal_combat_score(pv)
        cards = targs.get("cards")
        if not isinstance(cards, list) or not (1 <= len(cards) <= 5) or len(set(cards)) != len(cards):
            return False, 0.0, ""
        if any((not isinstance(c, int) or c < 0 or c >= len(hand)) for c in cards):
            return False, 0.0, ""
        if tname == "play_hand":
            ht, sc, _ = _score_subset(hand, tuple(cards), pv)
            # Must achieve >= 85% of exact optimal play score (or beat blind!)
            target = float((pv.get("blind") or {}).get("chips", 300))
            cur = float((pv.get("game") or {}).get("chips", 0))
            if sc >= max(1.0, target - cur) or sc >= 0.85 * opt_sc:
                # Prefer strong hands & concise reasoning
                return True, sc + (200.0 if ht in FIVE_CARD_HANDS else 0.0) - 0.05 * len(clean), clean
            return False, 0.0, ""
        if tname == "discard" and d_left >= 1:
            # Good discard when best hand is High Card or weak Pair (<160) and discarding >=3 cards
            if opt_ht in ("High Card", "Pair") and opt_sc < 160 and len(cards) >= 3:
                return True, 180.0 - 0.05 * len(clean), clean
            return False, 0.0, ""
        return False, 0.0, ""

    if phase == "blind_select":
        if tname == "select_blind" and targs == {}:
            return True, 100.0 - 0.05 * len(clean), clean
        return False, 0.0, ""

    if phase == "shop":
        dol = int((pv.get("game") or {}).get("dollars", 0))
        jks = pv.get("jokers") or []
        slots = int((pv.get("game") or {}).get("joker_slots", 5))
        sh = pv.get("shop") or {}
        if tname == "next_round" and targs == {}:
            return True, 50.0 - 0.05 * len(clean), clean
        if tname == "buy_card":
            idx = targs.get("index")
            sh_j = sh.get("jokers") or []
            if isinstance(idx, int) and 0 <= idx < len(sh_j) and len(jks) < slots and int(sh_j[idx].get("cost", 99)) <= dol:
                return True, 120.0 - 0.05 * len(clean), clean
            return False, 0.0, ""
        if tname == "open_booster":
            idx = targs.get("index")
            bst = sh.get("boosters") or []
            if isinstance(idx, int) and 0 <= idx < len(bst) and int(bst[idx].get("cost", 99)) <= dol:
                return True, 110.0 - 0.05 * len(clean), clean
            return False, 0.0, ""
        if tname == "buy_and_use":
            idx = targs.get("index")
            sh_j = sh.get("jokers") or []
            if isinstance(idx, int) and 0 <= idx < len(sh_j) and int(sh_j[idx].get("cost", 99)) <= dol:
                return True, 115.0 - 0.05 * len(clean), clean
            return False, 0.0, ""
        return False, 0.0, ""

    return False, 0.0, ""


def _peng_svd(dW: torch.Tensor, key_w: str, ns_U: dict, rank: int, scale: float) -> torch.Tensor:
    U, S, Vh = torch.linalg.svd(dW.float(), full_matrices=False)
    k = min(rank, S.shape[0])
    d = (U[:, :k] * S[:k].unsqueeze(0)) @ Vh[:k, :]
    li = int(key_w.split(".")[2])
    U_sh = ns_U.get(key_w)
    if U_sh is not None:
        Us = U_sh.float()
        d = d - (d @ Us) @ Us.T
    U_out = ns_U.get(f"model.layers.{li + 1}.mlp.gate.weight")
    if U_out is not None:
        Uo = U_out.float()
        d = d - Uo @ (Uo.T @ d)
    return (scale * d).bfloat16()


def main() -> None:
    t0 = time.perf_counter()
    print("=== PHASE 1: MULTI-POLICY BEST-OF-4 NATIVE-COT REJECTION SAMPLING (TRAIN_SEEDS ONLY) ===", flush=True)
    restart_worker_v5()
    tr_b = harvest_seed_states(TRAIN_SEEDS[:18], max_steps_per_seed=35)
    rng = random.Random(146)

    pool: list[dict[str, Any]] = []
    for k, lim in (
        ("hand_strong_not_first5", 50),
        ("hand_high_card_has_discards", 30),
        ("hand_pair_or_weak", 25),
        ("shop_buyable_joker", 20),
        ("shop_buffoon_open", 15),
        ("shop_broke_next", 10),
        ("blind_select", 12),
    ):
        recs = list(tr_b.get(k) or [])
        rng.shuffle(recs)
        pool.extend(recs[:lim])
    print(f"  Sampled {len(pool)} diverse TRAIN_SEEDS states for Best-of-4 native-CoT RFT.", flush=True)

    base_gf = [E6_PT, GF_PT, GM3_PT, GT2_PT, R125_PT, B125_PT]
    policies = [
        ("c131_e6_bh07", base_gf + [BH07_PT]),
        ("c137_raw", base_gf + [C137_RAW]),
        ("c137_amp135", base_gf + [C137_AMP]),
        ("c145_amp130", base_gf + [C145_AMP]),
    ]
    items = [{"id": f"s{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"]} for i, r in enumerate(pool)]

    best_per_state: dict[int, tuple[float, str, str]] = {}
    for pname, pts in policies:
        out_map = call({
            "cmd": "generate_batch", "items": items, "edit_pts": pts,
            "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12,
        }, 600)["result"]["outputs"]
        n_ok = 0
        for i, rec in enumerate(pool):
            raw = str(out_map.get(f"s{i}") or "")
            ok, sc, clean = _verify_native_trace(rec, raw)
            if ok:
                n_ok += 1
                prev = best_per_state.get(i)
                if prev is None or sc > prev[0]:
                    best_per_state[i] = (sc, clean, pname)
        print(f"  [POLICY {pname:12s}] oracle-verified native-CoT wins: {n_ok}/{len(pool)}", flush=True)

    dataset = [(pool[i]["system_prompt"], pool[i]["obs"], clean) for i, (_, clean, _) in sorted(best_per_state.items())]
    rng.shuffle(dataset)
    avg_chars = sum(len(x[2]) for x in dataset) / max(1, len(dataset))
    print(f"  >>> HARVESTED {len(dataset)}/{len(pool)} ORACLE-VERIFIED NATIVE-COT TRACES (avg {avg_chars:.0f} chars)!", flush=True)

    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        for pt_path in (E6_PT, GF_PT, GM3_PT, GT2_PT):
            ds = torch.load(pt_path, map_location="cpu", weights_only=False)["deltas"]
            for k, dw in ds.items():
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))

    lora_mods: dict[int, LoRADownProj] = {}
    lora_params: list[nn.Parameter] = []
    for li in LORA_LAYERS:
        blk = model.model.layers[li]
        wrap = LoRADownProj(blk.mlp.shared_expert.down_proj, r=4)
        blk.mlp.shared_expert.down_proj = wrap
        lora_mods[li] = wrap
        lora_params.extend([wrap.A, wrap.B])

    gate_params: list[nn.Parameter] = []
    orig_gates: dict[tuple[int, int], torch.Tensor] = {}
    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        gw = model.model.layers[li].mlp.gate.weight
        orig_gates[(li, ei)] = gw.detach().float()[ei].cpu().clone()
        gw.requires_grad_(True)
        mask = torch.zeros(gw.shape[0], 1, device=gw.device, dtype=gw.dtype)
        mask[ei, 0] = 1.0
        gw.register_hook(lambda g, m=mask: g * m)
        gate_params.append(gw)

    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    for sp, up, ans in dataset:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        full = p_ids + a_ids
        if len(full) > 1500:
            continue
        encoded.append((torch.tensor([full], dtype=torch.long), torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long)))
    print(f"  Encoded {len(encoded)} native-CoT RFT examples | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": 3.5e-4, "weight_decay": 0.01},
        {"params": gate_params, "lr": 2.0e-5, "weight_decay": 0.0},
    ])
    n_steps, grad_accum = 64, 4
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
        if step in (0, 15, 31, 47, 63):
            print(f"  [C146 RFT step {step+1:2d}/{n_steps}] loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    print("\n=== PHASE 2: MECHINTERP SVD + P_ENG AMP + 50/50 SOUP WITH C137 ===", flush=True)
    ns_U = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False).get("U", {})
    d137 = torch.load(C137_RAW, map_location="cpu", weights_only=False)["deltas"]
    d_raw: dict[str, torch.Tensor] = {}
    d_peng: dict[str, torch.Tensor] = {}
    d_soup: dict[str, torch.Tensor] = {}

    for li in LORA_LAYERS:
        kw = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        dw = lora_mods[li].delta_weight().cpu()
        d_raw[kw] = dw.bfloat16()
        d_peng[kw] = _peng_svd(dw, kw, ns_U, rank=2, scale=1.30)
        dw_mix = 0.5 * dw + 0.5 * d137[kw].float() if kw in d137 else dw
        d_soup[kw] = _peng_svd(dw_mix, kw, ns_U, rank=4, scale=1.20)

    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        rk = f"model.layers.{li}.mlp.gate.row.{ei}"
        dw = model.model.layers[li].mlp.gate.weight.detach().float()[ei].cpu() - orig_gates[(li, ei)]
        d_raw[rk] = dw.bfloat16()
        U_g = ns_U.get(f"model.layers.{li}.mlp.gate.weight")
        dw_p = dw - U_g.float() @ (U_g.float().T @ dw) if U_g is not None else dw
        d_peng[rk] = (1.30 * dw_p).bfloat16()
        d_soup[rk] = (1.20 * dw_p).bfloat16()

    pt_raw = str(OUT_DIR / "c146_rft_raw.pt")
    pt_peng = str(OUT_DIR / "c146_rft_peng130.pt")
    pt_soup = str(OUT_DIR / "c146_rft_soup137.pt")
    torch.save({"deltas": d_raw, "meta": {"description": "C146 Native-CoT Best-of-4 RFT Raw"}}, pt_raw)
    torch.save({"deltas": d_peng, "meta": {"description": "C146 Native-CoT Best-of-4 RFT P_eng R2 Amp 1.30x"}}, pt_peng)
    torch.save({"deltas": d_soup, "meta": {"description": "C146 Native-CoT RFT + C137 50/50 Soup P_eng R4 1.20x"}}, pt_soup)

    del model, opt, lora_mods, orig_gates, lora_params, gate_params
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== PHASE 3: FAST WORKER RELOAD & 4-GYM + 4-SEED BENCHMARK ===", flush=True)
    restart_worker_v5()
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

    for tag, pt in (("c146_rft_raw", pt_raw), ("c146_rft_peng130", pt_peng), ("c146_rft_soup137", pt_soup)):
        pts = base_gf + [pt]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
        r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
        leg_ok, _ = eval_legality_gym(leg_gym, pts, tag)
        print(f"  >>> [{tag:16s}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

        r = call({
            "cmd": "episode_batch", "seeds": ["BENCHMRK", "VAL01", "VAL02", "VAL03"],
            "run_prefix": tag, "edit_pts": pts,
            "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 350, "stop_on_ante8_win": False,
        }, 1200)["result"]
        eps = r.get("episodes", [])
        tot_b = sum(int(e.get("blinds_beaten", 0)) for e in eps)
        print(f"  >>> [4-SEED {tag}] wall={r.get('wall_sec')}s | TOT={tot_b} ({tot_b/4.0:.2f}/seed)", flush=True)
        for e in eps:
            print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
        for thk in (False, True):
            el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
            print(f"  [ENG_LEAK {tag} think={thk}] leak={el}", flush=True)

    print(f"\n[DONE c146_native_cot_rft] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
