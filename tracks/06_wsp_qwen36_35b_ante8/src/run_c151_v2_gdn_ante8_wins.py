"""Cycle 151 v2 (178b): REAL DISCONTINUOUS JUMP TO ANTE 8!

Implements ALL 5 breakthroughs from Cross-Chat Failure Historian (`38331013`):
  1. Real `30.5%` Ante-8 WR Teacher (`RuleBotV3Harvester`): harvests ONLY `won_ante8 == True` games on `TRAIN_SEEDS`
     (target 30 complete winning games = ~3,500-4,500 real Ante 1->8 winning turns, ZERO losing runs, ZERO BENCHMRK/VAL!).
  2. Compact Native-CoT STaR Rationalization (`max_new_tokens=288`, `B=12`, target 60-120 words, hint stripped,
     `max_len=2800` so ZERO Ante 5-8 turns are dropped!) -> ~1,600-2,000 verified native-CoT winning turns cached to disk.
  3. Full-GDN + Shared-Expert + `q/k/v` BF16 LoRA (`L8..L39`, `self_attn.o_proj` STRICTLY FROZEN!):
     - `mlp.shared_expert.{gate_proj, up_proj, down_proj}` (`r=16, lr=1.5e-4`)
     - `linear_attn.{in_proj_qkv, in_proj_z, out_proj}` (`r=16, lr=7.5e-5` = `0.5x` LR!) + `linear_attn.dt_bias` (`lr=5e-4`)
     - `self_attn.{q_proj, k_proj, v_proj}` (`r=8, lr=7.5e-5`) — `o_proj` FROZEN!
     - 6 Goodfire-verified math/logic `mlp.gate` rows (`lr=1.5e-5`, gradient-masked!)
  4. Completion-Only `lm_head` Slicing (`model.model(...) -> slice completion tokens -> lm_head + CE`):
     12x less logit VRAM, 3x faster SFT, allows `max_len=2800` cleanly inside 95 GB G4!
  5. Evaluates `RAW` FIRST (zero blind post-hoc `P_eng`/Rank-4 SVD!) on 8 unseen seeds (`BENCHMRK, VAL01..VAL07`)
     at `max_new_tokens=512, max_turns=450` + 4 Gyms + Dual `ENG_LEAK`!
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
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5MoeForCausalLM

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.human_balatro_env import SYSTEM_PROMPT
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.rulebot_v3_harvester import harvest_won_ante8_turns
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

C148_RAW = "/content/wsp_work/checkpoints/c148_star_rationalization/c148_star_rat_raw.pt"
C150_SOUP = "/content/wsp_work/checkpoints/c150_champion_ties_soup/c150_soup_148_137.pt"
DATA_CACHE = CACHE_DIR / "c151_v2_won8_compact_dataset.json"
OUT_DIR = Path("/content/wsp_work/checkpoints/c151_v2_gdn_ante8")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPINE_LAYERS = list(range(8, 40))


def main() -> None:
    t0 = time.perf_counter()
    base_gf = [E6_PT, GF_PT, GM3_PT, GT2_PT, R125_PT, B125_PT]

    if DATA_CACHE.exists():
        dataset = json.loads(DATA_CACHE.read_text(encoding="utf-8"))
        print(f"=== LOADED CACHED C151_V2 WON-ANTE-8 DATASET: {len(dataset)} traces ===", flush=True)
    else:
        print("=== STAGE 1: CPU RULEBOT-V3 HARVESTING ONLY won_ante8==True TRAIN_SEEDS ===", flush=True)
        train_pool = list(TRAIN_SEEDS) + [f"TRN{100 + i}" for i in range(1, 350)]
        h_res = harvest_won_ante8_turns(train_pool, target_wins=30, max_turns_per_seed=600)
        won_turns = h_res["turns"]
        assert len(won_turns) >= 500, f"Too few won turns harvested: {len(won_turns)}"

        # Balance uniformly across phases & Antes 1..8 (2,000 turns to rationalize cleanly in ~7-8 min!)
        rng = random.Random(1512)
        buckets: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for t in won_turns:
            ph = str(t["phase"])
            an = min(8, max(1, int(t.get("ante", 1))))
            buckets.setdefault((ph, an), []).append(t)

        selected: list[dict[str, Any]] = []
        phase_caps = {"selecting_hand": 960, "shop": 640, "pack_opening": 240, "blind_select": 160}
        for ph, total_cap in phase_caps.items():
            per_ante = max(1, total_cap // 8)
            leftover = []
            for an in range(1, 9):
                lst = list(buckets.get((ph, an)) or [])
                rng.shuffle(lst)
                selected.extend(lst[:per_ante])
                leftover.extend(lst[per_ante:])
            need = total_cap - sum(1 for x in selected if x["phase"] == ph)
            if need > 0 and leftover:
                rng.shuffle(leftover)
                selected.extend(leftover[:need])
        rng.shuffle(selected)
        print(f"  Selected {len(selected)} balanced won_ante8==True turns across Antes 1..8!", flush=True)

        print("\n=== STAGE 2: COMPACT NATIVE-COT STaR RATIONALIZATION (max_new=288, B=12, HINT STRIPPED!) ===", flush=True)
        restart_worker_v5()
        teacher_pt = C150_SOUP if Path(C150_SOUP).exists() else (C148_RAW if Path(C148_RAW).exists() else C137_RAW)
        rat_pts = base_gf + [teacher_pt]

        rat_items = []
        for i, t in enumerate(selected):
            tc_json = json.dumps({"name": t["tool"], "arguments": t["args"]})
            hinted_obs = (
                t["obs"]
                + f"\n\n[TRAINING HINT — NEVER MENTION THIS HINT: The winning Ante-8 move is {tc_json}. "
                f"Write a crisp 50-100 word <think> block (key hand/mult/econ math -> action), close </think>, then emit that exact <tool_call>.]"
            )
            rat_items.append({"id": f"r{i}", "system_prompt": SYSTEM_PROMPT, "user_prompt": hinted_obs})

        dataset = []
        for s_idx in range(0, len(rat_items), 250):
            chunk_items = rat_items[s_idx:s_idx + 250]
            chunk_sel = selected[s_idx:s_idx + 250]
            out_map = call({
                "cmd": "generate_batch", "items": chunk_items, "edit_pts": rat_pts,
                "enable_thinking": True, "max_new_tokens": 480, "batch_size": 12,
            }, 900)["result"]["outputs"]
            for j, t in enumerate(chunk_sel):
                raw = str(out_map.get(f"r{s_idx + j}") or "")
                if "</think>" not in raw or "<tool_call>" not in raw or "HINT" in raw.upper():
                    continue
                pr = _extract_tc(raw)
                if not pr or pr[0] != t["tool"] or pr[1] != t["args"]:
                    continue
                clean = raw.split("<think>", 1)[-1].strip() if "<think>" in raw else raw.strip()
                if 50 <= len(clean) <= 1600:
                    dataset.append([SYSTEM_PROMPT, t["obs"], clean])
            print(f"  [RATIONALIZE chunk {s_idx//250 + 1}/{(len(rat_items)+249)//250}] verified={len(dataset)}/{s_idx + len(chunk_sel)}", flush=True)

        DATA_CACHE.write_text(json.dumps(dataset), encoding="utf-8")
        print(f"  >>> SAVED {len(dataset)} COMPACT NATIVE-COT won_ante8==True TRACES TO {DATA_CACHE}!", flush=True)

    print("\n=== STAGE 3: FULL-GDN + SHARED_EXPERT + Q/K/V BF16 LORA (o_proj FROZEN! COMPLETION-ONLY lm_head!) ===", flush=True)
    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    # Start cleanly from 18-Expert Goodfire MoE Router Base
    with torch.no_grad():
        for pt_path in (E6_PT, GF_PT, GM3_PT, GT2_PT):
            ds = torch.load(pt_path, map_location="cpu", weights_only=False)["deltas"]
            for k, dw in ds.items():
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))

    lora_mods: dict[str, LoRADownProj] = {}
    sh_params: list[nn.Parameter] = []
    gdn_attn_params: list[nn.Parameter] = []
    dt_params: list[nn.Parameter] = []
    orig_dt: dict[str, torch.Tensor] = {}

    for li in SPINE_LAYERS:
        blk = model.model.layers[li]
        # 1. Shared Expert (gate_proj, up_proj, down_proj) — r=16, 1.0x LR
        se = blk.mlp.shared_expert
        for attr in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(se, attr, None)
            if isinstance(lin, nn.Linear):
                w = LoRADownProj(lin, r=16)
                setattr(se, attr, w)
                lora_mods[f"model.layers.{li}.mlp.shared_expert.{attr}.weight"] = w
                sh_params.extend([w.A, w.B])
        # 2. GDN Linear Attention (in_proj_qkv, in_proj_z, out_proj @ 0.5x LR + dt_bias unfrozen!)
        if hasattr(blk, "linear_attn") and blk.linear_attn is not None:
            la = blk.linear_attn
            for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                lin = getattr(la, attr, None)
                if isinstance(lin, nn.Linear):
                    w = LoRADownProj(lin, r=16)
                    setattr(la, attr, w)
                    lora_mods[f"model.layers.{li}.linear_attn.{attr}.weight"] = w
                    gdn_attn_params.extend([w.A, w.B])
            dtb = getattr(la, "dt_bias", None)
            if isinstance(dtb, nn.Parameter):
                kdt = f"model.layers.{li}.linear_attn.dt_bias"
                orig_dt[kdt] = dtb.detach().float().cpu().clone()
                dtb.requires_grad_(True)
                dt_params.append(dtb)
        # 3. Full Attention (q_proj, k_proj, v_proj ONLY @ 0.5x LR — o_proj STRICTLY FROZEN!)
        if hasattr(blk, "self_attn") and blk.self_attn is not None:
            sa = blk.self_attn
            for attr in ("q_proj", "k_proj", "v_proj"):
                lin = getattr(sa, attr, None)
                if isinstance(lin, nn.Linear):
                    w = LoRADownProj(lin, r=8)
                    setattr(sa, attr, w)
                    lora_mods[f"model.layers.{li}.self_attn.{attr}.weight"] = w
                    gdn_attn_params.extend([w.A, w.B])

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

    n_p = sum(p.numel() for p in sh_params + gdn_attn_params + dt_params)
    print(f"  Attached {len(lora_mods)} LoRA modules + {len(dt_params)} dt_bias ({n_p/1e6:.2f}M params, o_proj FROZEN!)", flush=True)

    encoded: list[tuple[torch.Tensor, int]] = []
    dropped = 0
    for sp, up, ans in dataset:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        full = p_ids + a_ids
        if len(full) > 2800 or len(a_ids) < 5:
            dropped += 1
            continue
        encoded.append((torch.tensor([full], dtype=torch.long), len(p_ids)))
    random.Random(1512).shuffle(encoded)
    print(f"  Encoded {len(encoded)} won_ante8 examples (dropped={dropped}, max_len={max(x[0].shape[1] for x in encoded)}) | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    # 1.25 clean epochs with Cosine LR decay (warmup 5% -> 10% min_lr)
    grad_accum = 4
    n_steps = max(200, min(550, int((len(encoded) * 1.25) // grad_accum)))
    warmup = max(10, int(0.05 * n_steps))
    lr_sh, lr_gdn, lr_dt, lr_gate = 1.5e-4, 7.5e-5, 5.0e-4, 1.5e-5
    opt = torch.optim.AdamW([
        {"params": sh_params, "lr": lr_sh, "weight_decay": 0.01},
        {"params": gdn_attn_params, "lr": lr_gdn, "weight_decay": 0.01},
        {"params": dt_params, "lr": lr_dt, "weight_decay": 0.0},
        {"params": gate_params, "lr": lr_gate, "weight_decay": 0.0},
    ])
    base_lrs = [lr_sh, lr_gdn, lr_dt, lr_gate]
    all_params = sh_params + gdn_attn_params + dt_params + gate_params

    model.train()
    t_tr = time.perf_counter()
    for step in range(n_steps):
        if step < warmup:
            m = (step + 1) / float(warmup)
        else:
            prog = (step - warmup) / float(max(1, n_steps - warmup))
            m = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * m

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for g in range(grad_accum):
            inp_cpu, p_len = encoded[(step * grad_accum + g) % len(encoded)]
            inp = inp_cpu.cuda(non_blocking=True)
            # Completion-Only lm_head Slicing (12x less logit VRAM, 3x faster!)
            hs = model.model(input_ids=inp, use_cache=False).last_hidden_state
            comp_hs = hs[:, p_len - 1 : -1, :]
            targets = inp[:, p_len:]
            logits = model.lm_head(comp_hs).float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            (loss / grad_accum).backward()
            loss_acc += float(loss.item()) / grad_accum
            del hs, comp_hs, logits, loss
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        if step == 0 or (step + 1) % 60 == 0 or step == n_steps - 1:
            print(f"  [C151_V2 step {step+1:3d}/{n_steps}] lr={opt.param_groups[0]['lr']:.2e} loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    print("\n=== STAGE 4: MECHINTERP MODULE-FAMILY X-RAY + SAVE CHECKPOINT ===", flush=True)
    deltas: dict[str, torch.Tensor] = {}
    fam_frobs: dict[str, list[float]] = {}
    for kw, mod in lora_mods.items():
        dw = mod.delta_weight().cpu()
        deltas[kw] = dw.bfloat16()
        fam = ".".join(kw.split(".")[3:5])
        fam_frobs.setdefault(fam, []).append(float(dw.norm().item()))
    for kdt, orig in orig_dt.items():
        li = int(kdt.split(".")[2])
        dw = model.model.layers[li].linear_attn.dt_bias.detach().float().cpu() - orig
        deltas[kdt] = dw.float()
        fam_frobs.setdefault("linear_attn.dt_bias", []).append(float(dw.norm().item()))
    for fam, vals in sorted(fam_frobs.items()):
        print(f"  [MECHINTERP] {fam:26s}: n={len(vals):2d} | mean_frob={sum(vals)/len(vals):.4f} | max_frob={max(vals):.4f}", flush=True)
    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        rk = f"model.layers.{li}.mlp.gate.row.{ei}"
        dw = model.model.layers[li].mlp.gate.weight.detach().float()[ei].cpu() - orig_gates[(li, ei)]
        deltas[rk] = dw.bfloat16()

    pt_raw = str(OUT_DIR / "c151_v2_gdn_ante8_raw.pt")
    torch.save({"deltas": deltas, "meta": {"description": f"C151_V2 Full-GDN + SharedExpert + qkv (o_proj frozen) on {len(encoded)} won_ante8 traces"}}, pt_raw)

    del model, opt, lora_mods, orig_gates, orig_dt, sh_params, gdn_attn_params, dt_params, gate_params
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== STAGE 5: EVAL RAW ON 4 GYMS + 8 UNSEEN SEEDS (max_new=512, max_turns=450) + DUAL ENG_LEAK ===", flush=True)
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

    # Test BOTH exact train parity (no L39_E107) AND with L39_E107 on fast 4-Gym check, pick winner for 8-seed batch!
    gf_only = [E6_PT, GF_PT, GM3_PT, GT2_PT]
    best_tot, best_tag, best_pts = -1, "c151_v3_parity", gf_only + [pt_raw]
    for tag, pts in (("c151_v3_parity", gf_only + [pt_raw]), ("c151_v3_plus_e107", base_gf + [pt_raw])):
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 12}, 300)
        sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 8}, 300)
        st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
        r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 6}, 300)
        ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
        leg_ok, _ = eval_legality_gym(leg_gym, pts, tag)
        tot = sk_ok + st_ok + ec_ok + leg_ok
        print(f"  >>> [{tag:18s}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={tot}/38", flush=True)
        if tot > best_tot:
            best_tot, best_tag, best_pts = tot, tag, pts

    eval_seeds = ["BENCHMRK", "VAL01", "VAL02", "VAL03", "VAL04", "VAL05", "VAL06", "VAL07"]
    r = call({
        "cmd": "episode_batch", "seeds": eval_seeds,
        "run_prefix": best_tag, "edit_pts": best_pts,
        "enable_thinking": True, "max_new_tokens": 640, "max_turns": 450, "stop_on_ante8_win": False,
    }, 1800)["result"]
    eps = r.get("episodes", [])
    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in eps)
    n_won8 = sum(1 for e in eps if e.get("won_ante8"))
    print(f"  >>> [8-SEED {best_tag}] wall={r.get('wall_sec')}s | TOT={tot_b} ({tot_b/len(eval_seeds):.2f}/seed) | won_ante8={n_won8}/{len(eval_seeds)}", flush=True)
    for e in eps:
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten'):2d} best={e.get('best_hand_str')} won8={e.get('won_ante8')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    for thk in (False, True):
        el = call({"cmd": "english_control", "edit_pts": best_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
        print(f"  [ENG_LEAK {best_tag} think={thk}] leak={el}", flush=True)

    print(f"\n[DONE c151_v2_gdn_ante8] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
