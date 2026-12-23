"""Cycle 157B (Option B): Pure On-Policy Self-Play RFT Strictly on Layer-Gated `L16..L36` (ZERO `RuleBotV3`!).

Implements all 4 hygiene guards from Iteration 13 audit:
  1. Phase-conditional sampling (`T_shop=0.50`, `T_combat=0.30`) across 36 disjoint `TRAIN_SEEDS` (`B=12` CUDAGraphs).
  2. Forfeit-tail stripping: keeps ONLY `legal_ok == True` turns with closed `</think>` + `<tool_call>`; drops any
     episode that forfeited before Ante 4, and strips the last 10 turns (`traj[:-10]`) of any Ante 4+ forfeit!
  3. Ante balance: keeps episodes with `won_ante8 == True` or `blinds >= 10` (or top 25% of seeds by `blinds_beaten`),
     upweights Antes 3-8 by 2x while keeping Antes 1-2 at 1x (never 0x!).
  4. Gentle `L16..L36`-only update (`1.0` epoch, `lr_sh=2.5e-5`, `lr_gdn=1.25e-5`, `grad_accum=4`, `L00..L15`,
     `L37..L39`, and `o_proj` STRICTLY FROZEN!) -> evaluates on 4 Gyms + 16 cold seeds + Dual `ENG_LEAK`!
"""

from __future__ import annotations

import argparse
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
from src.human_balatro_env import HumanBalatroEnv, SYSTEM_PROMPT
from src.multiseed_wsp import VAL_SEEDS
from src.run_c64_fast_core import restart_worker_v5
from src.run_c74_think_wsp import _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c119_legality_gym import build_12_legality_gym, eval_legality_gym
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.run_c121_odd_shop_econ import _build_6_econ_gym, _score_econ
from src.run_c137_micro_sft_mechinterp import LoRADownProj
from src.run_c145_oracle_rft_ante8 import CACHE_DIR, E6_PT, GF_PT, GM3_PT, GT2_PT, _kill_resident_worker
from src.run_c153_dagger_recovery import _apply_delta_pt_inplace
from src.state_harvester import harvest_seed_states, round_robin_by_seed

C156B_PT = "/content/wsp_work/checkpoints/c154_cf_dpo_ante8/c156b_cfdpo_c151_cf_dpo_merged.pt"
C151_PT = "/content/wsp_work/checkpoints/c151_v2_gdn_ante8/c151_v2_gdn_ante8_raw.pt"
OUT_DIR = Path("/content/wsp_work/checkpoints/c157b_selfplay_rft")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RFT_LAYERS = list(range(16, 37))  # Strict L16..L36 layer gating!


def harvest_selfplay_trajs(
    base_pts: list[str],
    seeds: list[str],
    t_shop: float = 0.50,
    t_combat: float = 0.30,
    max_new_tokens: int = 512,
    chunk_size: int = 12,
) -> list[list[str]]:
    t0 = time.perf_counter()
    ep_records: list[dict[str, Any]] = []

    for st in range(0, len(seeds), chunk_size):
        b_seeds = seeds[st : st + chunk_size]
        slots = []
        for s in b_seeds:
            env = HumanBalatroEnv(
                back="b_red", stake=1, endless=True,
                max_turns=360, invalid_action_mode="retry_then_forfeit",
                auto_advance_cashout=True, enable_macros=True, enable_thinking=True,
            )
            obs = env.reset(seed=s, run_id=f"sp_{s}")
            slots.append({"seed": s, "env": env, "obs": obs, "turns": []})

        while True:
            active = [sl for sl in slots if not sl["env"].done and not sl["env"].won_ante8]
            if not active:
                break
            items = []
            meta = []
            for idx, sl in enumerate(active):
                pv = sl["env"].player_view or {}
                ph = str(pv.get("phase") or "")
                ante = int((pv.get("game") or {}).get("ante", 1))
                temp = t_shop if ph in ("shop", "pack_opening", "blind_select") else t_combat
                meta.append((ante, sl["obs"]))
                items.append({
                    "id": f"s{idx}", "system_prompt": SYSTEM_PROMPT,
                    "user_prompt": sl["obs"], "temperature": temp,
                })
            out_map = call({
                "cmd": "generate_batch", "items": items, "edit_pts": base_pts,
                "enable_thinking": True, "max_new_tokens": max_new_tokens, "batch_size": chunk_size,
            }, 600)["result"]["outputs"]

            for idx, sl in enumerate(active):
                raw = str(out_map.get(f"s{idx}") or "")
                ante, obs_now = meta[idx]
                out = sl["env"].step(raw)
                if out.legal_ok and "</think>" in raw and "<tool_call>" in raw:
                    clean = raw.split("<think>", 1)[-1].strip() if "<think>" in raw else raw.strip()
                    if 30 <= len(clean) <= 1800:
                        sl["turns"].append((ante, obs_now, clean))
                sl["obs"] = out.observation

        for sl in slots:
            sm = sl["env"].finalize_episode()
            ep_records.append({
                "seed": sl["seed"], "blinds": int(sm.blinds_beaten), "ante": int(sm.final_ante),
                "won8": bool(sm.won_ante8), "term": str(sm.termination_reason), "turns": sl["turns"],
            })
        print(f"  [SELFPLAY chunk {st//chunk_size + 1}/{(len(seeds)+chunk_size-1)//chunk_size}] eps={len(ep_records)} max_b={max(r['blinds'] for r in ep_records)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Ante-1 b=0/b=1 Combat Counterfactual Rescue (K=4 short retries at T_combat=0.65, max_turns=16!)
    a1_fail_seeds = [r["seed"] for r in ep_records if r["blinds"] <= 1][:12]
    rescue_turns: list[list[str]] = []
    if a1_fail_seeds:
        rb_jobs = [(s, k_i) for s in a1_fail_seeds for k_i in range(4)]
        n_a1_rescued = 0
        for st in range(0, len(rb_jobs), chunk_size):
            batch = rb_jobs[st : st + chunk_size]
            r_slots = []
            for s, k_i in batch:
                env = HumanBalatroEnv(
                    back="b_red", stake=1, endless=True,
                    max_turns=16, invalid_action_mode="retry_then_forfeit",
                    auto_advance_cashout=True, enable_macros=True, enable_thinking=True,
                )
                obs = env.reset(seed=s, run_id=f"a1rb_{s}_{k_i}")
                r_slots.append({"seed": s, "env": env, "obs": obs, "turns": [], "cleared": False})
            while True:
                active = [sl for sl in r_slots if (not sl["env"].done) and (not sl["cleared"])]
                if not active:
                    break
                items = [{"id": f"a{i}", "system_prompt": SYSTEM_PROMPT, "user_prompt": sl["obs"], "temperature": 0.65} for i, sl in enumerate(active)]
                out_map = call({
                    "cmd": "generate_batch", "items": items, "edit_pts": base_pts,
                    "enable_thinking": True, "max_new_tokens": max_new_tokens, "batch_size": chunk_size,
                }, 600)["result"]["outputs"]
                for i, sl in enumerate(active):
                    raw = str(out_map.get(f"a{i}") or "")
                    obs_now = sl["obs"]
                    out = sl["env"].step(raw)
                    if out.legal_ok and "</think>" in raw and "<tool_call>" in raw:
                        clean = raw.split("<think>", 1)[-1].strip() if "<think>" in raw else raw.strip()
                        if 30 <= len(clean) <= 1800:
                            sl["turns"].append([SYSTEM_PROMPT, obs_now, clean])
                    sl["obs"] = out.observation
                    if int(sl["env"].blinds_beaten) >= 1:
                        sl["cleared"] = True
            for sl in r_slots:
                sl["env"].finalize_episode()
                if sl["cleared"] and sl["turns"]:
                    n_a1_rescued += 1
                    rescue_turns.extend(sl["turns"])
        print(f"  [ANTE-1 COMBAT RESCUE] {n_a1_rescued}/{len(rb_jobs)} retries cleared Blind 1 -> +{len(rescue_turns)} Ante-1 combat rescue turns!", flush=True)

    # Filter to won_ante8 or blinds >= 8 (or top 25% of non-early-forfeit episodes)
    eligible = [r for r in ep_records if not (r["term"] == "forfeit" and r["ante"] < 4)]
    eligible.sort(key=lambda r: (-int(r["won8"]), -r["blinds"]))
    top_k = max(6, len(ep_records) // 4)
    kept = [r for i, r in enumerate(eligible) if r["won8"] or r["blinds"] >= 8 or i < top_k]

    dataset: list[list[str]] = list(rescue_turns[:350])
    for r in kept:
        tr = r["turns"]
        if r["term"] == "forfeit":
            tr = tr[:-10]  # Strip forfeit drift tail!
        for ante, obs, clean in tr:
            dataset.append([SYSTEM_PROMPT, obs, clean])
            if ante >= 3:
                dataset.append([SYSTEM_PROMPT, obs, clean])  # 2x weight Antes 3..8, 1x Antes 1..2!
    random.Random(157).shuffle(dataset)
    print(f"  [SELFPLAY FILTER] kept {len(kept)}/{len(ep_records)} elite eps (blinds={[r['blinds'] for r in kept]}) + {min(350, len(rescue_turns))} A1 rescues -> {len(dataset)} turns!", flush=True)
    return dataset[:1100]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pt", type=str, default=C151_PT)
    ap.add_argument("--cold-seeds", type=int, default=36)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--tag", type=str, default="c157b_rft")
    args = ap.parse_args()

    # 1-second diagnostic print of a b=0 Ante-1 death log so we see Pair-spam vs skip_blind!
    epd = Path("/content/wsp_work/results/episodes")
    for fn in ("c156b_cfdpo_c151_b1_val02.txt", "soup50_c151_c156b_b1_val04.txt"):
        p = epd / fn
        if p.exists():
            print(f"=== DIAGNOSTIC b=0 DEATH: {fn} ===", flush=True)
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith(("TURN ", "[RESULT]"))]
            for ln in lines[:10]:
                print(" ", ln[:180], flush=True)

    t0 = time.perf_counter()
    gf_only = [E6_PT, GF_PT, GM3_PT, GT2_PT]
    init_pt = args.init_pt
    base_pts = gf_only + [init_pt]
    sp_cache = CACHE_DIR / f"{args.tag}_dataset.json"
    print(f"=== {args.tag.upper()} ON-POLICY SELF-PLAY RFT (L16..L36 ONLY) | init_pt={init_pt} ===", flush=True)

    if sp_cache.exists():
        dataset = json.loads(sp_cache.read_text(encoding="utf-8"))
        print(f"=== LOADED CACHED SELF-PLAY DATASET: {len(dataset)} turns ===", flush=True)
    else:
        _kill_resident_worker()
        restart_worker_v5()
        pong = call({"cmd": "ping"}, 30)["result"]
        assert "v8g" in str(pong.get("version", "")), f"Expected worker_35b_v8g, got {pong}"
        sp_seeds = [f"TRN{7000 + args.seed_offset + i}" for i in range(args.cold_seeds)]
        dataset = harvest_selfplay_trajs(base_pts, sp_seeds)
        sp_cache.write_text(json.dumps(dataset), encoding="utf-8")

    if len(dataset) < 60:
        print(f"  [ABORT] Only {len(dataset)} elite turns harvested (< 60); skipping RFT.", flush=True)
        return

    print(f"\n=== STAGE 2: GENTLE 1.0-EPOCH L16..L36-ONLY ON-POLICY RFT ({len(dataset)} turns, lr=2.5e-5/1.25e-5) ===", flush=True)
    _kill_resident_worker()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    for pt_path in gf_only:
        _apply_delta_pt_inplace(model, pt_path)
    init_deltas = _apply_delta_pt_inplace(model, init_pt)

    lora_mods: dict[str, LoRADownProj] = {}
    sh_params: list[nn.Parameter] = []
    gdn_attn_params: list[nn.Parameter] = []
    for li in RFT_LAYERS:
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
        if hasattr(blk, "self_attn") and blk.self_attn is not None:
            sa = blk.self_attn
            for attr in ("q_proj", "k_proj", "v_proj"):
                lin = getattr(sa, attr, None)
                if isinstance(lin, nn.Linear):
                    w = LoRADownProj(lin, r=8)
                    setattr(sa, attr, w)
                    lora_mods[f"model.layers.{li}.self_attn.{attr}.weight"] = w
                    gdn_attn_params.extend([w.A, w.B])

    encoded: list[tuple[torch.Tensor, int]] = []
    for sp, up, ans in dataset:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        full = p_ids + a_ids
        if len(full) <= 2800 and len(a_ids) >= 5:
            encoded.append((torch.tensor([full], dtype=torch.long), len(p_ids)))

    grad_accum = 4
    n_steps = max(40, min(250, len(encoded) // grad_accum))
    warmup = max(8, int(0.08 * n_steps))
    lr_sh, lr_gdn = 2.5e-5, 1.25e-5
    opt = torch.optim.AdamW([
        {"params": sh_params, "lr": lr_sh, "weight_decay": 0.01},
        {"params": gdn_attn_params, "lr": lr_gdn, "weight_decay": 0.01},
    ])
    all_params = sh_params + gdn_attn_params

    model.train()
    t_tr = time.perf_counter()
    for step in range(n_steps):
        m = (step + 1) / float(warmup) if step < warmup else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - warmup) / float(max(1, n_steps - warmup)))))
        opt.param_groups[0]["lr"] = lr_sh * m
        opt.param_groups[1]["lr"] = lr_gdn * m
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
        if step == 0 or (step + 1) % 40 == 0 or step == n_steps - 1:
            print(f"  [{args.tag} step {step+1:3d}/{n_steps}] lr={opt.param_groups[0]['lr']:.2e} loss={loss_acc:.4f} dt={time.perf_counter()-t_tr:.1f}s", flush=True)

    merged: dict[str, torch.Tensor] = {k: v.clone() for k, v in init_deltas.items()}
    for kw, mod in lora_mods.items():
        dw = mod.delta_weight().cpu().float()
        merged[kw] = (merged[kw].float() + dw).bfloat16() if kw in merged else dw.bfloat16()

    pt_merged = str(OUT_DIR / f"{args.tag}_merged.pt")
    torch.save({"deltas": merged, "meta": {"description": f"{args.tag} L16..L36 On-Policy Self-Play RFT ({len(encoded)} turns)"}}, pt_merged)
    del model, opt, lora_mods, sh_params, gdn_attn_params
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== STAGE 3: EVAL ON 4 GYMS + 16 COLD SEEDS + DUAL ENG_LEAK ===", flush=True)
    restart_worker_v5()
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:6]
    sk_gym, st_gym, ec_gym, leg_gym = _build_12_skill_gym(), _build_6_strategy_gym(va_hd_all), _build_6_econ_gym(va_sh), build_12_legality_gym()
    pts = gf_only + [pt_merged]
    r1 = call({"cmd": "generate_batch", "items": [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym], "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 12}, 300)
    sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
    r2 = call({"cmd": "generate_batch", "items": [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym], "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 8}, 300)
    st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
    r3 = call({"cmd": "generate_batch", "items": [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in ec_gym], "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 6}, 300)
    ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
    leg_ok, _ = eval_legality_gym(leg_gym, pts, args.tag)
    print(f"  >>> [{args.tag}] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

    eval_batches = [
        (f"{args.tag}_b1", ["BENCHMRK", "VAL01", "VAL02", "VAL03", "VAL04", "VAL05", "VAL06", "VAL07"]),
        (f"{args.tag}_b2", ["VAL08", "VAL09", "VAL10", "VAL11", "VAL12", "VAL13", "VAL14", "VAL15"]),
    ]
    all_eps = []
    for pref, b_seeds in eval_batches:
        r = call({"cmd": "episode_batch", "seeds": b_seeds, "run_prefix": pref, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "max_turns": 500, "stop_on_ante8_win": False}, 1800)["result"]
        all_eps.extend(r.get("episodes", []))

    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in all_eps)
    n_won8 = sum(1 for e in all_eps if e.get("won_ante8"))
    tot_leg = sum(int(e.get("legal_turns", 0)) for e in all_eps)
    tot_trn = sum(int(e.get("total_turns", 0)) for e in all_eps)
    n_forf = sum(1 for e in all_eps if e.get("termination_reason") == "forfeit")
    print(f"  >>> [16-SEED {args.tag}] TOT={tot_b} ({tot_b/len(all_eps):.2f}/seed) | won_ante8={n_won8}/{len(all_eps)} | legal={tot_leg}/{tot_trn} ({100.0*tot_leg/max(1,tot_trn):.2f}%) | forfeits={n_forf}/{len(all_eps)}", flush=True)
    for e in all_eps:
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten'):2d} best={e.get('best_hand_str')} won8={e.get('won_ante8')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    for thk in (False, True):
        el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
        print(f"  [ENG_LEAK {args.tag} think={thk}] leak={el}", flush=True)
    print(f"\n[DONE {args.tag}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
