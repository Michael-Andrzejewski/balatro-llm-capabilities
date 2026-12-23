"""Cycle 154 (181): Layer-Gated (L16..L36) Counterfactual Shop-Rollback DPO on Full-GDN (`c152/c153 -> c154`).

Ported from `balatro-qwen-rl/scripts/train_counterfactual_dpo.py` for `Qwen3.6-35B-A3B` using our CUDAGraph-safe
Gumbel-Max per-slot `temperature` hook (`worker_35b_v8g.py`):
  1. Plays 24 disjoint `TRAIN_SEEDS` (`TRN3000..TRN3023`, `B=12`, `T_shop=0.55 / T_combat=0.0`), recording the exact
     `raw_outputs` action prefix at each shop entry.
  2. For every Ante 2-8 death, deterministically replays to the last shop (~0.01s CPU) and runs `K=4` counterfactual
     rollbacks at `T_shop=0.70 / T_combat=0.0` (early-stopped at `orig_blinds + 3` or `won_ante8`).
  3. Whenever a retry beats `>= +2` more blinds (or wins Ante 8) AND emits a DIFFERENT `<tool_call>` at that exact
     shop state `s`, harvests a strictly within-phase preference pair `(shop_obs, y_win, y_lose)`.
  4. Caches exact reference log-probs under the current champion (completion-only `lm_head`, zero extra VRAM),
     trains 1.0 epoch of Layer-Gated (`L16..L36` ONLY; `L00..L15`, `L37..L39`, `o_proj` FROZEN) KL-anchored DPO
     (`beta=0.15`, `sft_weight=0.40`, `lr_sh=8e-6`, `lr_gdn=4e-6`, early stop if `pref_acc > 70%`).
  5. Evaluates on 4 Gyms + 16 unseen cold seeds (`BENCHMRK, VAL01..VAL15`, `do_sample=False`) + Dual `ENG_LEAK`!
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
from src.run_c145_oracle_rft_ante8 import (
    CACHE_DIR,
    E6_PT,
    GF_PT,
    GM3_PT,
    GT2_PT,
    _kill_resident_worker,
)
from src.run_c146_native_cot_rft import _extract_tc
from src.run_c153_dagger_recovery import _apply_delta_pt_inplace
from src.state_harvester import harvest_seed_states, round_robin_by_seed

C151_PT = "/content/wsp_work/checkpoints/c151_v2_gdn_ante8/c151_v2_gdn_ante8_raw.pt"
C153_PT = "/content/wsp_work/checkpoints/c153_dagger_recovery/c153_dagger_merged.pt"
PAIRS_CACHE = CACHE_DIR / "c154_cf_dpo_pairs.json"
SELFPLAY_WINS_CACHE = CACHE_DIR / "c154_selfplay_wins.json"
OUT_DIR = Path("/content/wsp_work/checkpoints/c154_cf_dpo_ante8")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DPO_LAYERS = list(range(16, 37))  # Strict L16..L36 layer gating!


def _phase_temp(env: HumanBalatroEnv, t_shop: float) -> float:
    ph = str((env.player_view or {}).get("phase") or "")
    return t_shop if ph in ("shop", "pack_opening", "blind_select") else 0.0


def _replay_env(seed: str, prefix_outputs: list[str], max_turns: int = 120) -> tuple[HumanBalatroEnv, str]:
    env = HumanBalatroEnv(
        back="b_red", stake=1, endless=True,
        max_turns=len(prefix_outputs) + max_turns,
        invalid_action_mode="retry_then_forfeit",
        auto_advance_cashout=True, enable_macros=True, enable_thinking=True,
    )
    obs = env.reset(seed=seed, run_id=f"rb_{seed}")
    for raw in prefix_outputs:
        out = env.step(raw)
        obs = out.observation
    return env, obs


def harvest_cf_pairs(
    base_pts: list[str],
    seeds: list[str],
    t_shop: float = 0.55,
    t_rollback: float = 0.70,
    rollback_k: int = 4,
    rollback_max_seeds: int = 20,
    max_new_tokens: int = 512,
    min_gain: int = 2,
    chunk_size: int = 12,
) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    death_snaps: list[dict[str, Any]] = []
    cold_wins = 0

    for st in range(0, len(seeds), chunk_size):
        b_seeds = seeds[st : st + chunk_size]
        slots = []
        for s in b_seeds:
            env = HumanBalatroEnv(
                back="b_red", stake=1, endless=True,
                max_turns=320, invalid_action_mode="retry_then_forfeit",
                auto_advance_cashout=True, enable_macros=True, enable_thinking=True,
            )
            obs = env.reset(seed=s, run_id=f"cf_{s}")
            slots.append({
                "seed": s, "env": env, "obs": obs, "history": [],
                "prev_phase": "", "shop_snaps": [], "legal_turns": [],
            })

        while True:
            active = [sl for sl in slots if not sl["env"].done and not sl["env"].won_ante8]
            if not active:
                break
            items = []
            pending: list[dict[str, Any] | None] = []
            for idx, sl in enumerate(active):
                ph = str((sl["env"].player_view or {}).get("phase") or "")
                if ph == "shop" and sl["prev_phase"] != "shop":
                    pending.append({
                        "prefix": list(sl["history"]),
                        "obs": sl["obs"],
                        "blinds_at_snap": int(sl["env"].blinds_beaten),
                    })
                else:
                    pending.append(None)
                sl["prev_phase"] = ph
                items.append({
                    "id": f"c{idx}", "system_prompt": SYSTEM_PROMPT,
                    "user_prompt": sl["obs"], "temperature": _phase_temp(sl["env"], t_shop),
                })

            out_map = call({
                "cmd": "generate_batch", "items": items, "edit_pts": base_pts,
                "enable_thinking": True, "max_new_tokens": max_new_tokens, "batch_size": chunk_size,
            }, 600)["result"]["outputs"]

            for idx, sl in enumerate(active):
                raw = str(out_map.get(f"c{idx}") or "")
                obs_now = sl["obs"]
                out = sl["env"].step(raw)
                clean = raw.split("<think>", 1)[-1].strip() if "<think>" in raw else raw.strip()
                if out.legal_ok:
                    sl["legal_turns"].append([SYSTEM_PROMPT, obs_now, clean])
                if pending[idx] is not None:
                    snap = dict(pending[idx])
                    snap["lose_comp"] = clean
                    sl["shop_snaps"].append(snap)
                    if len(sl["shop_snaps"]) > 2:
                        sl["shop_snaps"] = sl["shop_snaps"][-2:]
                sl["history"].append(raw)
                sl["obs"] = out.observation

        selfplay_wins: list[list[str]] = []
        for sl in slots:
            sm = sl["env"].finalize_episode()
            if sm.won_ante8 or sm.final_ante >= 7:
                selfplay_wins.extend(sl["legal_turns"])
            if sm.won_ante8:
                cold_wins += 1
            elif (sm.final_ante >= 2 or sm.blinds_beaten >= 1) and sl["shop_snaps"]:
                for snap in sl["shop_snaps"][-2:]:
                    death_snaps.append({
                        "seed": sl["seed"], "orig_blinds": int(sm.blinds_beaten),
                        "prefix": snap["prefix"], "shop_obs": snap["obs"],
                        "lose_comp": snap["lose_comp"],
                    })
        if selfplay_wins:
            prev_sp = json.loads(SELFPLAY_WINS_CACHE.read_text(encoding="utf-8")) if SELFPLAY_WINS_CACHE.exists() else []
            SELFPLAY_WINS_CACHE.write_text(json.dumps(prev_sp + selfplay_wins), encoding="utf-8")
            print(f"  [SELFPLAY BONUS] Saved +{len(selfplay_wins)} Ante7+/Won8 on-policy 35B turns to {SELFPLAY_WINS_CACHE}!", flush=True)

    death_snaps.sort(key=lambda x: -x["orig_blinds"])
    chosen = death_snaps[:rollback_max_seeds]
    print(f"  [CF-DPO COLD] {len(seeds)} seeds done ({cold_wins} wins, {len(death_snaps)} Ante2+ deaths -> {len(chosen)} rollback targets) in {time.perf_counter()-t0:.1f}s", flush=True)

    rb_jobs = []
    for ds in chosen:
        for k_i in range(rollback_k):
            rb_jobs.append((ds, k_i))

    pairs: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    n_rescues = 0

    for st in range(0, len(rb_jobs), chunk_size):
        batch = rb_jobs[st : st + chunk_size]
        slots = []
        for ds, k_i in batch:
            env, obs = _replay_env(ds["seed"], ds["prefix"], max_turns=90)
            slots.append({
                "ds": ds, "k_i": k_i, "env": env, "obs": obs,
                "first_comp": None, "done_early": False,
            })

        while True:
            active = [sl for sl in slots if (not sl["env"].done) and (not sl["env"].won_ante8) and (not sl["done_early"])]
            if not active:
                break
            items = []
            for idx, sl in enumerate(active):
                items.append({
                    "id": f"r{idx}", "system_prompt": SYSTEM_PROMPT,
                    "user_prompt": sl["obs"], "temperature": _phase_temp(sl["env"], t_rollback),
                })
            out_map = call({
                "cmd": "generate_batch", "items": items, "edit_pts": base_pts,
                "enable_thinking": True, "max_new_tokens": max_new_tokens, "batch_size": chunk_size,
            }, 600)["result"]["outputs"]

            for idx, sl in enumerate(active):
                raw = str(out_map.get(f"r{idx}") or "")
                out = sl["env"].step(raw)
                if sl["first_comp"] is None and out.legal_ok:
                    sl["first_comp"] = raw.split("<think>", 1)[-1].strip() if "<think>" in raw else raw.strip()
                sl["obs"] = out.observation
                if int(sl["env"].blinds_beaten) >= int(sl["ds"]["orig_blinds"]) + 3:
                    sl["done_early"] = True

        for sl in slots:
            sm = sl["env"].finalize_episode()
            ds = sl["ds"]
            gain = int(sm.blinds_beaten) - int(ds["orig_blinds"])
            if (sm.won_ante8 or gain >= min_gain) and sl["first_comp"]:
                n_rescues += 1
                w_tc = _extract_tc(sl["first_comp"])
                l_tc = _extract_tc(ds["lose_comp"])
                if w_tc and l_tc and w_tc != l_tc:
                    key = (ds["seed"], json.dumps(w_tc, sort_keys=True))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        pairs.append({
                            "seed": ds["seed"], "obs": ds["shop_obs"],
                            "win": sl["first_comp"], "lose": ds["lose_comp"],
                            "gain": gain + (3 if sm.won_ante8 else 0),
                        })

        print(f"  [CF-DPO RB chunk {st//chunk_size + 1}/{(len(rb_jobs)+chunk_size-1)//chunk_size}] rescues={n_rescues} pairs={len(pairs)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    return pairs


def _seq_avg_logp(model: nn.Module, p_ids: list[int], c_ids: list[int], max_len: int = 2800) -> tuple[torch.Tensor, torch.Tensor]:
    full = (p_ids + c_ids)[:max_len]
    p_len = min(len(p_ids), len(full) - 1)
    inp = torch.tensor([full], dtype=torch.long, device="cuda:0")
    hs = model.model(input_ids=inp, use_cache=False).last_hidden_state
    comp_hs = hs[:, p_len - 1 : -1, :]
    targets = inp[:, p_len:]
    logits = model.lm_head(comp_hs).float()
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    return -nll, nll


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pt", type=str, default=C153_PT if Path(C153_PT).exists() else C151_PT)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--margin-scale", type=float, default=60.0)
    ap.add_argument("--cold-seeds", type=int, default=24)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--min-gain", type=int, default=2)
    ap.add_argument("--prior-pairs", type=str, default="")
    ap.add_argument("--tag", type=str, default="c154")
    args = ap.parse_args()
    t0 = time.perf_counter()
    gf_only = [E6_PT, GF_PT, GM3_PT, GT2_PT]
    init_pt = args.init_pt
    base_pts = gf_only + [init_pt]
    pairs_cache = CACHE_DIR / f"{args.tag}_cf_dpo_pairs.json"
    print(f"=== {args.tag.upper()} LAYER-GATED (L16..L36) CF-DPO | init_pt={init_pt} max_new={args.max_new_tokens} ===", flush=True)

    if pairs_cache.exists():
        pairs = json.loads(pairs_cache.read_text(encoding="utf-8"))
        print(f"=== LOADED CACHED {args.tag.upper()} CF-DPO PAIRS: {len(pairs)} ===", flush=True)
    else:
        prior_p = []
        if args.prior_pairs and Path(args.prior_pairs).exists():
            prior_p = json.loads(Path(args.prior_pairs).read_text(encoding="utf-8"))
            print(f"  Loaded {len(prior_p)} prior verified CF-DPO pairs from {args.prior_pairs}", flush=True)
        _kill_resident_worker()
        restart_worker_v5()
        pong = call({"cmd": "ping"}, 30)["result"]
        assert "v8g" in str(pong.get("version", "")), f"Expected worker_35b_v8g for Gumbel-max temp, got {pong}"
        cf_seeds = [f"TRN{3000 + args.seed_offset + i}" for i in range(args.cold_seeds)]
        new_p = harvest_cf_pairs(base_pts, cf_seeds, rollback_max_seeds=min(36, args.cold_seeds), max_new_tokens=args.max_new_tokens, min_gain=args.min_gain)
        pairs = prior_p + new_p
        pairs_cache.write_text(json.dumps(pairs), encoding="utf-8")
        print(f"  >>> SAVED {len(pairs)} TOTAL VERIFIED WITHIN-PHASE SHOP CF-DPO PAIRS ({len(prior_p)} prior + {len(new_p)} new)!", flush=True)

    if len(pairs) < 8:
        print(f"  [ABORT] Only {len(pairs)} pairs harvested (< 8); skipping DPO update.", flush=True)
        return

    print(f"\n=== STAGE 2: LAYER-GATED L16..L36 CHAMPION-ANCHORED DPO ({len(pairs)} pairs, beta=0.15, sft=0.40) ===", flush=True)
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

    # Encode pairs and cache exact reference avg-logp under current champion (zero extra VRAM!)
    enc_pairs = []
    model.eval()
    with torch.no_grad():
        for pr in pairs:
            p_str = tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": pr["obs"]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True,
            )
            p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
            w_ids = tok(pr["win"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
            l_ids = tok(pr["lose"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
            if len(p_ids) + max(len(w_ids), len(l_ids)) > 2800 or len(w_ids) < 5 or len(l_ids) < 5:
                continue
            rw, _ = _seq_avg_logp(model, p_ids, w_ids)
            rl, _ = _seq_avg_logp(model, p_ids, l_ids)
            enc_pairs.append((p_ids, w_ids, l_ids, float(rw.item()), float(rl.item())))
    print(f"  Cached reference log-probs for {len(enc_pairs)} pairs | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    # Strict L16..L36 LoRA attachment (L00..L15, L37..L39, o_proj FROZEN!)
    lora_mods: dict[str, LoRADownProj] = {}
    sh_params: list[nn.Parameter] = []
    gdn_attn_params: list[nn.Parameter] = []
    for li in DPO_LAYERS:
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

    lr_sh, lr_gdn = 8.0e-6, 4.0e-6
    beta, sft_weight = 0.15, 0.40
    grad_accum = 2 if len(enc_pairs) < 24 else 4
    n_epochs = 2 if len(enc_pairs) < 40 else 1
    opt = torch.optim.AdamW([
        {"params": sh_params, "lr": lr_sh, "weight_decay": 0.01},
        {"params": gdn_attn_params, "lr": lr_gdn, "weight_decay": 0.01},
    ])
    all_params = sh_params + gdn_attn_params

    rng = random.Random(154)
    model.train()
    opt.zero_grad(set_to_none=True)
    sum_dpo, sum_sft, sum_acc, n_seen, micro = 0.0, 0.0, 0.0, 0, 0
    stop_early = False

    for ep in range(n_epochs):
        if stop_early:
            break
        rng.shuffle(enc_pairs)
        for p_ids, w_ids, l_ids, ref_w, ref_l in enc_pairs:
            pol_w, ce_w = _seq_avg_logp(model, p_ids, w_ids)
            pol_l, _ = _seq_avg_logp(model, p_ids, l_ids)
            margin = float(args.margin_scale) * ((pol_w - ref_w) - (pol_l - ref_l))
            dpo_loss = -F.logsigmoid(beta * margin)
            loss = (dpo_loss + sft_weight * ce_w) / grad_accum
            loss.backward()
            sum_dpo += float(dpo_loss.item())
            sum_sft += float(ce_w.item())
            sum_acc += 1.0 if float(margin.item()) > 0.0 else 0.0
            n_seen += 1
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                acc_now = sum_acc / n_seen
                print(f"  [C154 DPO ep={ep+1}/{n_epochs} pair {n_seen:3d}] dpo={sum_dpo/n_seen:.4f} sft={sum_sft/n_seen:.4f} pref_acc={100*acc_now:.1f}%", flush=True)
                if n_seen >= 24 and acc_now > 0.70:
                    print("  [EARLY STOP] pref_acc > 70% — stopping DPO to prevent over-fitting!", flush=True)
                    stop_early = True
                    break
    if micro % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    merged: dict[str, torch.Tensor] = {k: v.clone() for k, v in init_deltas.items()}
    for kw, mod in lora_mods.items():
        dw = mod.delta_weight().cpu().float()
        merged[kw] = (merged[kw].float() + dw).bfloat16() if kw in merged else dw.bfloat16()

    pt_merged = str(OUT_DIR / f"{args.tag}_cf_dpo_merged.pt")
    torch.save({"deltas": merged, "meta": {"description": f"{args.tag.upper()} L16..L36 CF-DPO ({n_seen} pairs, beta={beta}) merged on {Path(init_pt).name}"}}, pt_merged)

    del model, opt, lora_mods, sh_params, gdn_attn_params
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== STAGE 3: EVAL C154_CF_DPO ON 4 GYMS + 16 COLD SEEDS (2x B=8) + DUAL ENG_LEAK ===", flush=True)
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

    pts = gf_only + [pt_merged]
    r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 12}, 300)
    sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
    r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 8}, 300)
    st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
    r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 6}, 300)
    ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
    leg_ok, _ = eval_legality_gym(leg_gym, pts, "c154_cf_dpo")
    print(f"  >>> [c154_cf_dpo] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

    eval_batches = [
        (f"{args.tag}_b1", ["BENCHMRK", "VAL01", "VAL02", "VAL03", "VAL04", "VAL05", "VAL06", "VAL07"]),
        (f"{args.tag}_b2", ["VAL08", "VAL09", "VAL10", "VAL11", "VAL12", "VAL13", "VAL14", "VAL15"]),
    ]
    all_eps = []
    for pref, b_seeds in eval_batches:
        r = call({
            "cmd": "episode_batch", "seeds": b_seeds,
            "run_prefix": pref, "edit_pts": pts,
            "enable_thinking": True, "max_new_tokens": max(160, args.max_new_tokens), "max_turns": 500, "stop_on_ante8_win": False,
        }, 1800)["result"]
        all_eps.extend(r.get("episodes", []))

    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in all_eps)
    n_won8 = sum(1 for e in all_eps if e.get("won_ante8"))
    tot_leg = sum(int(e.get("legal_turns", 0)) for e in all_eps)
    tot_trn = sum(int(e.get("total_turns", 0)) for e in all_eps)
    n_forf = sum(1 for e in all_eps if e.get("termination_reason") == "forfeit")
    print(
        f"  >>> [16-SEED c154_cf_dpo] TOT={tot_b} ({tot_b/len(all_eps):.2f}/seed) | won_ante8={n_won8}/{len(all_eps)} "
        f"| legal={tot_leg}/{tot_trn} ({100.0*tot_leg/max(1,tot_trn):.2f}%) | forfeits={n_forf}/{len(all_eps)}",
        flush=True,
    )
    for e in all_eps:
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten'):2d} best={e.get('best_hand_str')} won8={e.get('won_ante8')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)
    for thk in (False, True):
        el = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)["result"].get("leak")
        print(f"  [ENG_LEAK c154_cf_dpo think={thk}] leak={el}", flush=True)

    print(f"\n[DONE c154_cf_dpo_ante8] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
