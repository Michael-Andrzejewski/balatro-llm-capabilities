"""Cycle 152 (179): Scaling `won_ante8 == True` Native-CoT Full-GDN SFT (`950 -> ~3,500` Traces!) + Ante-4 Forfeit Audit!

Builds directly on `c151_v3_parity`'s discontinuous jump (`4.38` mean blinds/seed across 8 unseen seeds,
`VAL05` Ante 4 Boss `b=11`, `VAL02` Ante 4 `b=9` `best=5,434`, `17` blinds on original 4 seeds, `93.2%` legal, `ENG_LEAK=False`):
  1. Audits the last 6 lines of `c151_v3_parity_val05.txt` and `c151_v3_parity_val02.txt` (diagnostics only!) so we see
     the exact forfeit that stopped both Ante-4 monsters.
  2. Harvests `55` genuine `won_ante8 == True` `TRAIN_SEEDS` games (~11,000 won turns on CPU, ZERO `BENCHMRK`/`VAL_SEEDS`),
     samples `3,000` additional balanced Ante 1..8 turns (weighted 60% toward Antes 3-8!), and rationalizes them using
     `c151_v3_parity` itself (`max_new_tokens=384`, `B=12`, high yield ~80%!).
  3. Merges with `c151_v2_won8_compact_dataset.json` (950 traces) -> **~3,300-3,500 pure `won_ante8 == True` compact
     native-CoT traces** cached to `/content/wsp_work/cache/c152_won8_3500_dataset.json`!
  4. Trains clean 1.0-epoch Full-GDN (`in_proj_qkv/in_proj_z/out_proj @ 0.5x LR + dt_bias`) + `shared_expert.{gate,up,down}`
     + `self_attn.{q,k,v}` (`o_proj` FROZEN!) + 6 GF-masked router rows from clean 18-GF base (`grad_accum=8`, cosine LR,
     completion-only `lm_head` slicing, `max_len=2800`).
  5. Evaluates `c152_gdn_3500` (exact train parity, no L39_E107) on 4 Gyms + 8 cold seeds (`BENCHMRK, VAL01..VAL07`,
     `max_new_tokens=640`, `max_turns=500`) + Dual `ENG_LEAK`!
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
    CACHE_DIR,
    E6_PT,
    GF_PT,
    GM3_PT,
    GOODFIRE_VERIFIED_EXPERTS,
    GT2_PT,
    _kill_resident_worker,
)
from src.run_c146_native_cot_rft import _extract_tc
from src.state_harvester import harvest_seed_states, round_robin_by_seed

C151_PT = "/content/wsp_work/checkpoints/c151_v2_gdn_ante8/c151_v2_gdn_ante8_raw.pt"
C151_CACHE = CACHE_DIR / "c151_v2_won8_compact_dataset.json"
DATA_CACHE = CACHE_DIR / "c152_won8_3500_dataset.json"
OUT_DIR = Path("/content/wsp_work/checkpoints/c152_scale_gdn_ante8")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPINE_LAYERS = list(range(8, 40))


def main() -> None:
    t0 = time.perf_counter()
    gf_only = [E6_PT, GF_PT, GM3_PT, GT2_PT]

    # Quick diagnostic print of why VAL05 (b=11) and VAL02 (b=9) forfeited (read-only diagnostics!)
    epd = Path("/content/wsp_work/results/episodes")
    print("=== DIAGNOSTIC AUDIT: C151_V3 ANTE-4 FORFEIT TAIL (VAL05 b=11 & VAL02 b=9) ===", flush=True)
    for fn in ("c151_v3_parity_val05.txt", "c151_v3_parity_val02.txt"):
        p = epd / fn
        if p.exists():
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith(("TURN ", "[RESULT]", "[ERR]", "[TOOL]"))]
            print(f"--- {fn} (last 6 events) ---", flush=True)
            for ln in lines[-6:]:
                print(" ", ln[:200], flush=True)

    if DATA_CACHE.exists():
        dataset = json.loads(DATA_CACHE.read_text(encoding="utf-8"))
        print(f"=== LOADED CACHED C152 DATASET: {len(dataset)} won_ante8 traces ===", flush=True)
    else:
        prior_data = json.loads(C151_CACHE.read_text(encoding="utf-8")) if C151_CACHE.exists() else []
        print(f"=== STAGE 1: HARVESTING 55 NEW won_ante8==True TRAIN_SEEDS GAMES (prior cache={len(prior_data)}) ===", flush=True)
        # Disjoint new TRAIN_SEEDS (TRN500..TRN1050) so zero overlap with c151's 274 seeds!
        train_pool = [f"TRN{500 + i}" for i in range(600)]
        h_res = harvest_won_ante8_turns(train_pool, target_wins=55, max_turns_per_seed=600)
        won_turns = h_res["turns"]

        rng = random.Random(152)
        buckets: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for t in won_turns:
            ph = str(t["phase"])
            an = min(8, max(1, int(t.get("ante", 1))))
            buckets.setdefault((ph, an), []).append(t)

        # Sample 3,000 new won_ante8 turns (weighted 60% toward Antes 3..8!)
        selected: list[dict[str, Any]] = []
        phase_caps = {"selecting_hand": 1440, "shop": 960, "pack_opening": 360, "blind_select": 240}
        ante_weights = {1: 0.08, 2: 0.10, 3: 0.13, 4: 0.14, 5: 0.14, 6: 0.14, 7: 0.14, 8: 0.13}
        for ph, total_cap in phase_caps.items():
            leftover = []
            for an in range(1, 9):
                cap_a = max(1, int(round(total_cap * ante_weights[an])))
                lst = list(buckets.get((ph, an)) or [])
                rng.shuffle(lst)
                selected.extend(lst[:cap_a])
                leftover.extend(lst[cap_a:])
            need = total_cap - sum(1 for x in selected if x["phase"] == ph)
            if need > 0 and leftover:
                rng.shuffle(leftover)
                selected.extend(leftover[:need])
        rng.shuffle(selected)
        print(f"  Selected {len(selected)} new balanced won_ante8==True turns (60% Antes 3-8)!", flush=True)

        print("\n=== STAGE 2: FAST COMPACT STaR RATIONALIZATION USING C151_V3_PARITY (max_new=384, B=12) ===", flush=True)
        restart_worker_v5()
        rat_pts = gf_only + [C151_PT]

        rat_items = []
        for i, t in enumerate(selected):
            tc_json = json.dumps({"name": t["tool"], "arguments": t["args"]})
            hinted_obs = (
                t["obs"]
                + f"\n\n[TRAINING HINT — NEVER MENTION THIS HINT: The winning Ante-8 move is {tc_json}. "
                f"Write a crisp 50-100 word <think> block (key hand/mult/econ math -> action), close </think>, then emit that exact <tool_call>.]"
            )
            rat_items.append({"id": f"r{i}", "system_prompt": SYSTEM_PROMPT, "user_prompt": hinted_obs})

        new_traces: list[list[str]] = []
        n_chunks = (len(rat_items) + 299) // 300
        for s_idx in range(0, len(rat_items), 300):
            chunk_items = rat_items[s_idx:s_idx + 300]
            chunk_sel = selected[s_idx:s_idx + 300]
            out_map = call({
                "cmd": "generate_batch", "items": chunk_items, "edit_pts": rat_pts,
                "enable_thinking": True, "max_new_tokens": 384, "batch_size": 12,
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
                    new_traces.append([SYSTEM_PROMPT, t["obs"], clean])
            print(f"  [RATIONALIZE chunk {s_idx//300 + 1:2d}/{n_chunks}] new_verified={len(new_traces)}/{s_idx + len(chunk_sel)}", flush=True)

        dataset = prior_data + new_traces
        DATA_CACHE.write_text(json.dumps(dataset), encoding="utf-8")
        print(f"  >>> SAVED {len(dataset)} TOTAL COMPACT won_ante8==True TRACES TO {DATA_CACHE}!", flush=True)

    print("\n=== STAGE 3: CLEAN 1.0-EPOCH FULL-GDN + SHARED_EXPERT + Q/K/V SFT (o_proj FROZEN, grad_accum=8) ===", flush=True)
    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    # Clean start from 18-Expert Goodfire MoE Router Base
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
        se = blk.mlp.shared_expert
        for attr in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(se, attr, None)
            if isinstance(lin, nn.Linear):
                w = LoRADownProj(lin, r=16)
                setattr(se, attr, w)
                lora_mods[f"model.layers.{li}.mlp.shared_expert.{attr}.weight"] = w
                sh_params.extend([w.A, w.B])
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
    random.Random(152).shuffle(encoded)
    print(f"  Encoded {len(encoded)} won_ante8 examples (dropped={dropped}, max_len={max(x[0].shape[1] for x in encoded)}) | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    grad_accum = 8
    n_steps = max(250, min(500, int(len(encoded) // grad_accum)))
    warmup = max(15, int(0.05 * n_steps))
    lr_sh, lr_gdn, lr_dt, lr_gate = 1.2e-4, 6.0e-5, 4.0e-4, 1.5e-5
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
        if step == 0 or (step + 1) % 50 == 0 or step == n_steps - 1:
            print(f"  [C152 step {step+1:3d}/{n_steps}] lr={opt.param_groups[0]['lr']:.2e} loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    deltas: dict[str, torch.Tensor] = {}
    for kw, mod in lora_mods.items():
        deltas[kw] = mod.delta_weight().cpu().bfloat16()
    for kdt, orig in orig_dt.items():
        li = int(kdt.split(".")[2])
        deltas[kdt] = (model.model.layers[li].linear_attn.dt_bias.detach().float().cpu() - orig).float()
    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        rk = f"model.layers.{li}.mlp.gate.row.{ei}"
        deltas[rk] = (model.model.layers[li].mlp.gate.weight.detach().float()[ei].cpu() - orig_gates[(li, ei)]).bfloat16()

    pt_raw = str(OUT_DIR / "c152_gdn_3500_raw.pt")
    torch.save({"deltas": deltas, "meta": {"description": f"C152 Full-GDN + SharedExpert + qkv on {len(encoded)} won_ante8 traces (1.0 epoch)"}}, pt_raw)

    del model, opt, lora_mods, orig_gates, orig_dt, sh_params, gdn_attn_params, dt_params, gate_params
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== STAGE 4: EVAL C152_GDN_3500 ON 4 GYMS + 8 COLD SEEDS (max_new=640, max_turns=500) + DUAL ENG_LEAK ===", flush=True)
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

    pts = gf_only + [pt_raw]
    r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 12}, 300)
    sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
    r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 8}, 300)
    st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
    r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 6}, 300)
    ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
    leg_ok, _ = eval_legality_gym(leg_gym, pts, "c152_gdn_3500")
    print(f"  >>> [c152_gdn_3500] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

    eval_seeds = ["BENCHMRK", "VAL01", "VAL02", "VAL03", "VAL04", "VAL05", "VAL06", "VAL07"]
    r = call({
        "cmd": "episode_batch", "seeds": eval_seeds,
        "run_prefix": "c152_gdn_3500", "edit_pts": pts,
        "enable_thinking": True, "max_new_tokens": 640, "max_turns": 500, "stop_on_ante8_win": False,
    }, 1800)["result"]
    eps = r.get("episodes", [])
    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in eps)
    n_won8 = sum(1 for e in eps if e.get("won_ante8"))
    print(f"  >>> [8-SEED c152_gdn_3500] wall={r.get('wall_sec')}s | TOT={tot_b} ({tot_b/len(eval_seeds):.2f}/seed) | won_ante8={n_won8}/{len(eval_seeds)}", flush=True)
    for e in eps:
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten'):2d} best={e.get('best_hand_str')} won8={e.get('won_ante8')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    for thk in (False, True):
        el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
        print(f"  [ENG_LEAK c152_gdn_3500 think={thk}] leak={el}", flush=True)

    print(f"\n[DONE c152_scale_gdn_ante8] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
