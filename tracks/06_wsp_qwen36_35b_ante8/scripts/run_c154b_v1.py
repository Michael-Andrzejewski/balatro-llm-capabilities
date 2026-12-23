"""Cycle 154B (Case 2 Fallback): Uniform-Ante 3,000 `won_ante8 == True` (`max_new=480`) + High-Yield `gf_only` DAgger!

Fixes EVERY flaw of `c152` (which truncated at 384, starved Ante 1 to 8%, and under-trained at grad_accum=8)
AND fixes `c153`'s 15% DAgger rationalization bottleneck (by rationalizing failure/retry states with `gf_only`
+ `force_prefix="Let's check LEGAL TOOLS first: "` so entrenched `c151/c153` attractors cannot override the hint!).

Trains 1.25 epochs from clean 18-GF base using `c151_v3`'s exact winning hyperparams (`grad_accum=4`, `lr_sh=1.5e-4`,
`lr_gdn=7.5e-5`, `lr_dt=5e-4`, `o_proj` FROZEN, target `loss <= 0.18`), then evaluates on 4 Gyms + 16 cold seeds + Dual ENG_LEAK!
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
from src.multiseed_wsp import VAL_SEEDS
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
from src.run_c153_dagger_recovery import harvest_onpolicy_failures
from src.state_harvester import harvest_seed_states, round_robin_by_seed

C151_PT = "/content/wsp_work/checkpoints/c151_v2_gdn_ante8/c151_v2_gdn_ante8_raw.pt"
C153_PT = "/content/wsp_work/checkpoints/c153_dagger_recovery/c153_dagger_merged.pt"
C151_CACHE = CACHE_DIR / "c151_v2_won8_compact_dataset.json"
UNI3K_CACHE = CACHE_DIR / "c154b_uniform_3k_dagger_dataset.json"
OUT_DIR = Path("/content/wsp_work/checkpoints/c154b_uniform_3k_dagger")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPINE_LAYERS = list(range(8, 40))


def _norm_args(a: dict[str, Any], obs: str) -> dict[str, Any]:
    out_a = dict(a)
    if isinstance(out_a.get("cards"), list):
        out_a["cards"] = sorted(out_a["cards"])
    if isinstance(out_a.get("targets"), list) and "c_death" not in obs:
        out_a["targets"] = sorted(out_a["targets"])
    return out_a


def main() -> None:
    t0 = time.perf_counter()
    gf_only = [E6_PT, GF_PT, GM3_PT, GT2_PT]
    rollout_pt = C153_PT if Path(C153_PT).exists() else C151_PT
    rollout_pts = gf_only + [rollout_pt]

    if UNI3K_CACHE.exists():
        dataset = json.loads(UNI3K_CACHE.read_text(encoding="utf-8"))
        print(f"=== LOADED CACHED C154B UNIFORM-3K + DAGGER DATASET: {len(dataset)} traces ===", flush=True)
    else:
        prior_data = json.loads(C151_CACHE.read_text(encoding="utf-8")) if C151_CACHE.exists() else []
        print(f"=== STAGE 1: HARVESTING 50 NEW won_ante8==True TRAIN_SEEDS (UNIFORM ANTES 1..8) ===", flush=True)
        train_pool = [f"TRN{4000 + i}" for i in range(600)]
        h_res = harvest_won_ante8_turns(train_pool, target_wins=50, max_turns_per_seed=600)
        won_turns = h_res["turns"]

        rng = random.Random(154)
        buckets: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for t in won_turns:
            ph = str(t["phase"])
            an = min(8, max(1, int(t.get("ante", 1))))
            buckets.setdefault((ph, an), []).append(t)

        # STRICT UNIFORM ANTE WEIGHTS (12.5% per Ante 1..8 — cures Ante-1 starvation!)
        selected: list[dict[str, Any]] = []
        phase_caps = {"selecting_hand": 1200, "shop": 800, "pack_opening": 300, "blind_select": 200}
        for ph, total_cap in phase_caps.items():
            per_a = max(1, total_cap // 8)
            leftover = []
            for an in range(1, 9):
                lst = list(buckets.get((ph, an)) or [])
                rng.shuffle(lst)
                selected.extend(lst[:per_a])
                leftover.extend(lst[per_a:])
            need = total_cap - sum(1 for x in selected if x["phase"] == ph)
            if need > 0 and leftover:
                rng.shuffle(leftover)
                selected.extend(leftover[:need])
        rng.shuffle(selected)
        print(f"  Selected {len(selected)} uniform-Ante won_ante8==True turns!", flush=True)

        print("\n=== STAGE 2A: RATIONALIZE 2,500 UNIFORM-ANTE TURNS AT FULL max_new=480 ===", flush=True)
        _kill_resident_worker()
        restart_worker_v5()
        rat_items = []
        for i, t in enumerate(selected):
            tc_json = json.dumps({"name": t["tool"], "arguments": t["args"]})
            hinted_obs = (
                t["obs"]
                + f"\n\n[TRAINING HINT — NEVER MENTION THIS HINT: The winning Ante-8 move is {tc_json}. "
                f"Write a crisp 50-110 word <think> block (key hand/mult/econ math -> action), close </think>, then emit that exact <tool_call>.]"
            )
            rat_items.append({"id": f"u{i}", "system_prompt": SYSTEM_PROMPT, "user_prompt": hinted_obs})

        uni_traces: list[list[str]] = []
        for s_idx in range(0, len(rat_items), 250):
            ch_it = rat_items[s_idx : s_idx + 250]
            ch_sel = selected[s_idx : s_idx + 250]
            out_map = call({
                "cmd": "generate_batch", "items": ch_it, "edit_pts": rollout_pts,
                "enable_thinking": True, "max_new_tokens": 480, "batch_size": 12,
            }, 900)["result"]["outputs"]
            for j, t in enumerate(ch_sel):
                raw = str(out_map.get(f"u{s_idx + j}") or "")
                if "</think>" not in raw or "<tool_call>" not in raw or "HINT" in raw.upper():
                    continue
                pr = _extract_tc(raw)
                if not pr or pr[0] != t["tool"] or _norm_args(pr[1], t["obs"]) != _norm_args(t["args"], t["obs"]):
                    continue
                clean = raw.split("<think>", 1)[-1].strip() if "<think>" in raw else raw.strip()
                if 50 <= len(clean) <= 1800:
                    uni_traces.append([SYSTEM_PROMPT, t["obs"], clean])
            print(f"  [UNIFORM RAT {s_idx//250 + 1}/{(len(rat_items)+249)//250}] verified={len(uni_traces)}/{s_idx + len(ch_sel)}", flush=True)

        print("\n=== STAGE 2B: HIGH-YIELD `gf_only` + `force_prefix` DAGGER + ERROR-RETRY HARVEST (24 SEEDS) ===", flush=True)
        dag_seeds = [f"TRN{5000 + i}" for i in range(24)]
        dag_temps = [0.0] * 16 + [0.35] * 8
        raw_fail = harvest_onpolicy_failures(rollout_pts, dag_seeds, dag_temps)
        seen = set()
        uniq_fail = []
        for s in raw_fail:
            k = (s["obs"][:220], s["tool"], json.dumps(s["args"], sort_keys=True))
            if k not in seen:
                seen.add(k)
                uniq_fail.append(s)
        print(f"  Harvested {len(uniq_fail)} unique on-policy failure/retry states; rationalizing with gf_only + force_prefix!", flush=True)

        dag_items = []
        for i, s in enumerate(uniq_fail):
            tc_json = json.dumps({"name": s["tool"], "arguments": s["args"]})
            hinted_obs = (
                s["obs"]
                + f"\n\n[TRAINING HINT — NEVER MENTION THIS HINT: Check the LEGAL TOOLS list carefully. The strictly legal optimal move is {tc_json}. "
                f"Explain briefly why it is legal and optimal, close </think>, then emit that exact <tool_call>.]"
            )
            dag_items.append({
                "id": f"df{i}", "system_prompt": SYSTEM_PROMPT, "user_prompt": hinted_obs,
                "force_prefix": "Let's check LEGAL TOOLS first: ", "temperature": 0.25,
            })

        dag_traces: list[list[str]] = []
        for s_idx in range(0, len(dag_items), 240):
            ch_it = dag_items[s_idx : s_idx + 240]
            ch_st = uniq_fail[s_idx : s_idx + 240]
            # CRITICAL: Use `gf_only` (NOT rollout_pts) so entrenched illegal attractors cannot override the hint!
            out_map = call({
                "cmd": "generate_batch", "items": ch_it, "edit_pts": gf_only,
                "enable_thinking": True, "max_new_tokens": 480, "batch_size": 12,
            }, 900)["result"]["outputs"]
            for j, s in enumerate(ch_st):
                raw = str(out_map.get(f"df{s_idx + j}") or "")
                if "</think>" not in raw or "<tool_call>" not in raw:
                    continue
                pr = _extract_tc(raw)
                if not pr or pr[0] != s["tool"] or _norm_args(pr[1], s["obs"]) != _norm_args(s["args"], s["obs"]):
                    continue
                clean = raw.split("<think>", 1)[-1].strip() if "<think>" in raw else raw.strip()
                if 40 <= len(clean) <= 1800:
                    dag_traces.append([SYSTEM_PROMPT, s["obs"], clean])
            print(f"  [GF_ONLY DAGGER RAT] verified={len(dag_traces)}/{s_idx + len(ch_st)}", flush=True)

        dataset = prior_data + uni_traces + dag_traces + dag_traces
        UNI3K_CACHE.write_text(json.dumps(dataset), encoding="utf-8")
        print(f"  >>> SAVED {len(dataset)} TOTAL TRACES ({len(prior_data)} c151 + {len(uni_traces)} uniform + {len(dag_traces)}x2 gf_only DAgger)!", flush=True)

    print("\n=== STAGE 3: CLEAN 1.25-EPOCH FULL-GDN SFT (c151_v3 WINNING HYPERPARAMS: grad_accum=4, lr=1.5e-4, o_proj FROZEN) ===", flush=True)
    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        for pt_path in gf_only:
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
    random.Random(154).shuffle(encoded)
    print(f"  Encoded {len(encoded)} examples (dropped={dropped}) | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    grad_accum = 4
    n_steps = min(850, max(400, int(1.25 * len(encoded) // grad_accum)))
    warmup = max(20, int(0.05 * n_steps))
    lr_sh, lr_gdn, lr_dt, lr_gate = 1.5e-4, 7.5e-5, 5.0e-4, 2.0e-5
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
        if step == 0 or (step + 1) % 100 == 0 or step == n_steps - 1:
            print(f"  [C154B step {step+1:3d}/{n_steps}] lr={opt.param_groups[0]['lr']:.2e} loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    deltas: dict[str, torch.Tensor] = {}
    for kw, mod in lora_mods.items():
        deltas[kw] = mod.delta_weight().cpu().bfloat16()
    for kdt, orig in orig_dt.items():
        li = int(kdt.split(".")[2])
        deltas[kdt] = (model.model.layers[li].linear_attn.dt_bias.detach().float().cpu() - orig).float()
    for li, ei in GOODFIRE_VERIFIED_EXPERTS:
        rk = f"model.layers.{li}.mlp.gate.row.{ei}"
        deltas[rk] = (model.model.layers[li].mlp.gate.weight.detach().float()[ei].cpu() - orig_gates[(li, ei)]).bfloat16()

    pt_raw = str(OUT_DIR / "c154b_uniform_3k_dagger_raw.pt")
    torch.save({"deltas": deltas, "meta": {"description": f"C154B Uniform-Ante 3K + gf_only DAgger ({len(encoded)} traces, 1.25ep, grad_accum=4)"}}, pt_raw)

    del model, opt, lora_mods, orig_gates, orig_dt, sh_params, gdn_attn_params, dt_params, gate_params
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== STAGE 4: EVAL C154B ON 4 GYMS + 16 COLD SEEDS (2x B=8) + DUAL ENG_LEAK ===", flush=True)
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
    leg_ok, _ = eval_legality_gym(leg_gym, pts, "c154b_uni3k")
    print(f"  >>> [c154b_uni3k] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

    eval_batches = [
        ("c154b_uni3k_b1", ["BENCHMRK", "VAL01", "VAL02", "VAL03", "VAL04", "VAL05", "VAL06", "VAL07"]),
        ("c154b_uni3k_b2", ["VAL08", "VAL09", "VAL10", "VAL11", "VAL12", "VAL13", "VAL14", "VAL15"]),
    ]
    all_eps = []
    for pref, b_seeds in eval_batches:
        r = call({
            "cmd": "episode_batch", "seeds": b_seeds,
            "run_prefix": pref, "edit_pts": pts,
            "enable_thinking": True, "max_new_tokens": 640, "max_turns": 500, "stop_on_ante8_win": False,
        }, 1800)["result"]
        all_eps.extend(r.get("episodes", []))

    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in all_eps)
    n_won8 = sum(1 for e in all_eps if e.get("won_ante8"))
    tot_leg = sum(int(e.get("legal_turns", 0)) for e in all_eps)
    tot_trn = sum(int(e.get("total_turns", 0)) for e in all_eps)
    n_forf = sum(1 for e in all_eps if e.get("termination_reason") == "forfeit")
    print(
        f"  >>> [16-SEED c154b_uni3k] TOT={tot_b} ({tot_b/len(all_eps):.2f}/seed) | won_ante8={n_won8}/{len(all_eps)} "
        f"| legal={tot_leg}/{tot_trn} ({100.0*tot_leg/max(1,tot_trn):.2f}%) | forfeits={n_forf}/{len(all_eps)}",
        flush=True,
    )
    for e in all_eps:
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten'):2d} best={e.get('best_hand_str')} won8={e.get('won_ante8')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    for thk in (False, True):
        el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
        print(f"  [ENG_LEAK c154b_uni3k think={thk}] leak={el}", flush=True)

    print(f"\n[DONE c154b_uniform_3k_dagger] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
