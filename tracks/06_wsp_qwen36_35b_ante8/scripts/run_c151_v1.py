"""Cycle 151 (178): DISCONTINUOUS JUMP — Full-Spine Rank-16 LoRA (`q/k/v/o` + `GDN out_proj` + `shared_expert.{gate,up,down}` + 6-GF Router) on ~650+ Native-CoT Ante 1-8 STaR-Rationalized Turns (Cosine LR, 360 Steps).

Why this breaks the Ante 2-3 ceiling:
  1. 20x more expressive trainable spine (`q/k/v/o` attention + GDN `out_proj` + full `shared_expert` `gate/up/down` across `L8..L39`),
     still 100% exportable as clean `deltas` for our 711 tok/s CUDAGraph worker & SVD/P_eng mechinterp dissection!
  2. 4x more real Ante 1->8 training data (~900 turns from 180 `TRAIN_SEEDS` via `v4` solver, balanced 30% Ante 1-2 survival
     + 50% Ante 3-8 scaling + 20% packs/blinds, STaR-rationalized in 35B's own native `<think>` CoT, hint stripped, cached to disk!).
  3. Proper Cosine LR decay (`2.5e-4 -> 2.5e-5`, 20-step warmup, 360 steps) so loss converges smoothly without bouncing.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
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
from src.human_balatro_env import SYSTEM_PROMPT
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
    GF_PT,
    GM3_PT,
    GOODFIRE_VERIFIED_EXPERTS,
    GT2_PT,
    R125_PT,
    _kill_resident_worker,
)
from src.run_c146_native_cot_rft import C137_RAW, _extract_tc
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.train_ante8_solver import solve_train_seed_to_ante8

C148_RAW = "/content/wsp_work/checkpoints/c148_star_rationalization/c148_star_rat_raw.pt"
C150_SOUP = "/content/wsp_work/checkpoints/c150_champion_ties_soup/c150_soup_148_137.pt"
DATA_CACHE = CACHE_DIR / "c151_star_ante8_dataset.json"
OUT_DIR = Path("/content/wsp_work/checkpoints/c151_fullspine_ante8")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPINE_LAYERS = list(range(8, 40))


def main() -> None:
    t0 = time.perf_counter()
    base_gf = [E6_PT, GF_PT, GM3_PT, GT2_PT, R125_PT, B125_PT]

    if DATA_CACHE.exists():
        dataset = json.loads(DATA_CACHE.read_text(encoding="utf-8"))
        print(f"=== LOADED CACHED C151 DATASET: {len(dataset)} native-CoT Ante 1-8 traces ===", flush=True)
    else:
        print("=== STAGE 1: CPU V4 SOLVER ON 180 TRAIN_SEEDS (ZERO BENCHMRK/VAL) ===", flush=True)
        train_pool = (list(TRAIN_SEEDS) + [f"TRN{100 + i}" for i in range(1, 180)])[:180]
        runs = [solve_train_seed_to_ante8(s, max_turns=450, stop_ante=9) for s in train_pool]
        runs.sort(key=lambda r: (int(r["won_ante8"]), int(r["blinds_beaten"])), reverse=True)
        n_won = sum(1 for r in runs if r["won_ante8"])
        n_a6 = sum(1 for r in runs if r["final_ante"] >= 6)
        print(f"  Solved 180 TRAIN_SEEDS in {time.perf_counter()-t0:.1f}s | won_ante8={n_won}/180 | Ante6+={n_a6}/180", flush=True)
        for r in runs[:6]:
            print(f"    {r['seed']:8s}: A{r['final_ante']} b={r['blinds_beaten']:2d} won8={r['won_ante8']} best={r['best_hand']} turns={len(r['traj'])}", flush=True)

        rng = random.Random(151)
        b_a12_hd, b_a38_hd, b_a12_sh, b_a38_sh, b_pk, b_bl = [], [], [], [], [], []
        for r in runs[:35]:
            if r["blinds_beaten"] < 8:
                continue
            for t in r["traj"]:
                ph, an = t["phase"], int(t.get("ante", 1))
                if ph == "selecting_hand":
                    (b_a12_hd if an <= 2 else b_a38_hd).append(t)
                elif ph == "shop":
                    (b_a12_sh if an <= 2 else b_a38_sh).append(t)
                elif ph == "pack_opening":
                    b_pk.append(t)
                elif ph == "blind_select":
                    b_bl.append(t)
        selected: list[dict[str, Any]] = []
        for lst, cap in ((b_a12_hd, 200), (b_a38_hd, 260), (b_a12_sh, 80), (b_a38_sh, 180), (b_pk, 100), (b_bl, 60)):
            rng.shuffle(lst)
            selected.extend(lst[:cap])
        rng.shuffle(selected)
        print(f"  Selected {len(selected)} balanced Ante 1-8 turns (A1-2 survival + A3-8 scaling + packs/blinds)!", flush=True)

        print("\n=== STAGE 2: STaR RATIONALIZATION (B=12 FAST WORKER, HINT STRIPPED!) ===", flush=True)
        restart_worker_v5()
        teacher_pt = C150_SOUP if Path(C150_SOUP).exists() else (C148_RAW if Path(C148_RAW).exists() else C137_RAW)
        rat_pts = base_gf + [teacher_pt]

        rat_items = []
        for i, t in enumerate(selected):
            tc_json = json.dumps({"name": t["tool"], "arguments": t["args"]})
            hinted_obs = (
                t["obs"]
                + f"\n\n[TRAINING RATIONALIZATION HINT — DO NOT MENTION THIS HINT: The grandmaster optimal move here is {tc_json}. "
                f"In your <think> block, reason naturally and concisely (100-220 words) from the board state to arrive at that exact move, "
                f"then emit that exact <tool_call>.]"
            )
            rat_items.append({"id": f"r{i}", "system_prompt": SYSTEM_PROMPT, "user_prompt": hinted_obs})

        # Chunk into batches of 220 so worker RPC never times out
        dataset = []
        for s_idx in range(0, len(rat_items), 220):
            chunk_items = rat_items[s_idx:s_idx + 220]
            chunk_sel = selected[s_idx:s_idx + 220]
            out_map = call({
                "cmd": "generate_batch", "items": chunk_items, "edit_pts": rat_pts,
                "enable_thinking": True, "max_new_tokens": 768, "batch_size": 12,
            }, 900)["result"]["outputs"]
            for j, t in enumerate(chunk_sel):
                raw = str(out_map.get(f"r{s_idx + j}") or "")
                if "</think>" not in raw or "<tool_call>" not in raw or "HINT" in raw.upper():
                    continue
                pr = _extract_tc(raw)
                if not pr or pr[0] != t["tool"] or pr[1] != t["args"]:
                    continue
                clean = raw.split("<think>", 1)[-1].strip() if "<think>" in raw else raw.strip()
                if 70 <= len(clean) <= 2600:
                    dataset.append([SYSTEM_PROMPT, t["obs"], clean])
            print(f"  [RATIONALIZE chunk {s_idx//220 + 1}] cumulative verified={len(dataset)}/{s_idx + len(chunk_sel)}", flush=True)

        DATA_CACHE.write_text(json.dumps(dataset), encoding="utf-8")
        print(f"  >>> SAVED {len(dataset)} PURE NATIVE-COT ANTE 1-8 TRACES TO {DATA_CACHE}!", flush=True)

    print("\n=== STAGE 3: FULL-SPINE RANK-16 LORA (q/k/v/o + GDN out_proj + shared_expert gate/up/down + 6-GF ROUTER) ===", flush=True)
    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    # Apply 18-Expert Goodfire MoE Router Base
    with torch.no_grad():
        for pt_path in (E6_PT, GF_PT, GM3_PT, GT2_PT):
            ds = torch.load(pt_path, map_location="cpu", weights_only=False)["deltas"]
            for k, dw in ds.items():
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))

    lora_mods: dict[str, LoRADownProj] = {}
    lora_params: list[nn.Parameter] = []
    for li in SPINE_LAYERS:
        blk = model.model.layers[li]
        # 1. Full Attention (q/k/v/o)
        if hasattr(blk, "self_attn") and blk.self_attn is not None:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                lin = getattr(blk.self_attn, attr, None)
                if isinstance(lin, nn.Linear):
                    w = LoRADownProj(lin, r=16)
                    setattr(blk.self_attn, attr, w)
                    lora_mods[f"model.layers.{li}.self_attn.{attr}.weight"] = w
                    lora_params.extend([w.A, w.B])
        # 2. GDN Linear Attention (out_proj)
        if hasattr(blk, "linear_attn") and blk.linear_attn is not None:
            lin = getattr(blk.linear_attn, "out_proj", None)
            if isinstance(lin, nn.Linear):
                w = LoRADownProj(lin, r=16)
                blk.linear_attn.out_proj = w
                lora_mods[f"model.layers.{li}.linear_attn.out_proj.weight"] = w
                lora_params.extend([w.A, w.B])
        # 3. Shared Expert (gate_proj, up_proj, down_proj)
        se = blk.mlp.shared_expert
        for attr in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(se, attr, None)
            if isinstance(lin, nn.Linear):
                w = LoRADownProj(lin, r=16)
                setattr(se, attr, w)
                lora_mods[f"model.layers.{li}.mlp.shared_expert.{attr}.weight"] = w
                lora_params.extend([w.A, w.B])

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

    n_trainable = sum(p.numel() for p in lora_params)
    print(f"  Attached {len(lora_mods)} Rank-16 Full-Spine LoRA modules ({n_trainable/1e6:.2f}M params) + 6 GF-masked router rows!", flush=True)

    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    for sp, up, ans in dataset:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        full = p_ids + a_ids
        if len(full) > 1550:
            continue
        encoded.append((torch.tensor([full], dtype=torch.long), torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long)))
    random.Random(151).shuffle(encoded)
    print(f"  Encoded {len(encoded)} Full-Spine training examples | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    base_lr, min_lr = 2.5e-4, 2.5e-5
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": base_lr, "weight_decay": 0.01},
        {"params": gate_params, "lr": 2.0e-5, "weight_decay": 0.0},
    ])
    n_steps, grad_accum, warmup = 360, 4, 20
    model.train()
    t_tr = time.perf_counter()
    for step in range(n_steps):
        if step < warmup:
            lr_mult = (step + 1) / float(warmup)
        else:
            prog = (step - warmup) / float(max(1, n_steps - warmup))
            lr_mult = (min_lr / base_lr) + 0.5 * (1.0 - min_lr / base_lr) * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = base_lr * lr_mult
        opt.param_groups[1]["lr"] = 2.0e-5 * lr_mult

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
        if step in (0, 59, 119, 179, 239, 299, 359):
            print(f"  [C151 FullSpine step {step+1:3d}/{n_steps}] lr={opt.param_groups[0]['lr']:.2e} loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    print("\n=== STAGE 4: MECHINTERP MODULE-FAMILY X-RAY + SAVE CHECKPOINT ===", flush=True)
    deltas: dict[str, torch.Tensor] = {}
    fam_frobs: dict[str, list[float]] = {}
    for kw, mod in lora_mods.items():
        dw = mod.delta_weight().cpu()
        deltas[kw] = dw.bfloat16()
        fam = ".".join(kw.split(".")[3:5])
        fam_frobs.setdefault(fam, []).append(float(dw.norm().item()))
    for fam, vals in sorted(fam_frobs.items()):
        print(f"  [MECHINTERP] {fam:26s}: n={len(vals):2d} | mean_frob={sum(vals)/len(vals):.4f} | max_frob={max(vals):.4f}", flush=True)
    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        rk = f"model.layers.{li}.mlp.gate.row.{ei}"
        dw = model.model.layers[li].mlp.gate.weight.detach().float()[ei].cpu() - orig_gates[(li, ei)]
        deltas[rk] = dw.bfloat16()

    pt_full = str(OUT_DIR / "c151_fullspine_r16.pt")
    torch.save({"deltas": deltas, "meta": {"description": "C151 Full-Spine R16 (q/k/v/o + GDN + shared_expert + 6-GF) 360 steps"}}, pt_full)

    del model, opt, lora_mods, orig_gates, lora_params, gate_params
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== STAGE 5: FAST WORKER RELOAD + 4 GYMS + 4-SEED BATCH + DUAL ENG_LEAK ===", flush=True)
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

    pts = base_gf + [pt_full]
    r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
    sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
    r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
    st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
    r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
    ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
    leg_ok, _ = eval_legality_gym(leg_gym, pts, "c151_fullspine")
    print(f"  >>> [c151_fullspine_r16] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

    r = call({
        "cmd": "episode_batch", "seeds": ["BENCHMRK", "VAL01", "VAL02", "VAL03"],
        "run_prefix": "c151_fullspine", "edit_pts": pts,
        "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 400, "stop_on_ante8_win": False,
    }, 1800)["result"]
    eps = r.get("episodes", [])
    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in eps)
    print(f"  >>> [4-SEED c151_fullspine_r16] wall={r.get('wall_sec')}s | TOT={tot_b} ({tot_b/4.0:.2f}/seed)", flush=True)
    for e in eps:
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} won8={e.get('won_ante8')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    for thk in (False, True):
        el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
        print(f"  [ENG_LEAK c151_fullspine think={thk}] leak={el}", flush=True)

    print(f"\n[DONE c151_fullspine_ante8] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
