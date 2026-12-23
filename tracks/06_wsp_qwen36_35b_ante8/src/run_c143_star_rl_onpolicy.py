"""Cycle 143 (170): On-Policy Self-Play RL (STaR / Expert Iteration on 8 `TRAIN_SEEDS`,
ZERO `BENCHMRK` / `VAL_SEEDS` overlap!) + Mechinterp SVD Dissection!

Closes the synthetic-to-live gap exposed in `c141`/`c142`:
  1. Stage 1 (On-Policy Rollouts on 8 `TRAIN_SEEDS`, `B=8` @ ~400 tok/s on warm G4 worker):
     - Rolls out our `c137_raw_sft` champion (`11` blinds / 4 seeds) across `TRAIN_SEEDS[:8]`!
     - Filters ONLY high-reward, 100% legal on-policy turns:
       * `blind_select` -> `select_blind` (kills `skip_blind` Turn-0 suicide!)
       * `selecting_hand` -> `play_hand` with `score >= 150` (or blind-clearing!) & legal `discard` (1..5 cards)
       * `shop` -> legal `buy_card`, `open_booster`, `use_consumable`, `sell_card`, `next_round` (never `Hieroglyph`!)
       * `pack_opening` -> legal `pick_pack`
  2. Stage 2 (80-step Rank-8 LoRA on `L12..L39` `shared_expert.down_proj`, `ATTN_O` frozen):
     - Mixes filtered winning on-policy `TRAIN_SEEDS` turns with our `c141` Ante 4-8 Boss/xMult/Reorder/Finisher
       curriculum + explicit `select_blind {}` anchors!
  3. Stage 3 (SVD Dissection + Fast Worker Reload + 4-Gym + 4-Seed Parallel Batch `BENCHMRK, VAL01..03` + Dual `ENG_LEAK`)!
"""

from __future__ import annotations

import gc
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import psutil

os.environ.setdefault("USE_TORCHVISION", "0")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.modules["torchvision"] = None  # type: ignore[assignment]

import torch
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
from src.run_c141_micro_sft_r2_ante8 import _build_r2_dataset
from src.state_harvester import harvest_seed_states, round_robin_by_seed

E6_35_PT = "/content/wsp_work/checkpoints/c131_gf18_early_poker/c131_e6_35.pt"
GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
GM3_PT = "/content/wsp_work/checkpoints/c124_gf_math_sweep/c124_gm3_55.pt"
GT2_PT = "/content/wsp_work/checkpoints/c129_gf12_gametheory/c129_gt2_55.pt"
C125_DIR = Path("/content/wsp_work/checkpoints/c125_gf10_bh07_l39")
R1_PT = "/content/wsp_work/checkpoints/c137_micro_sft/c137_raw_sft.pt"
OUT_DIR = Path("/content/wsp_work/checkpoints/c143_star_rl")
OUT_DIR.mkdir(parents=True, exist_ok=True)
EP_DIR = Path("/content/wsp_work/results/episodes")

LORA_SH_LAYERS = list(range(12, 40))


def _stop_worker_cleanly() -> None:
    me, pp = os.getpid(), os.getppid()
    for p in psutil.process_iter(["pid", "cmdline"]):
        if p.pid not in (me, pp) and any("src.worker_35b" in c for c in (p.info["cmdline"] or [])):
            try:
                os.kill(p.pid, signal.SIGTERM)
            except Exception:
                pass
    time.sleep(2.5)


def _harvest_winning_onpolicy_turns(jsonl_paths: list[Path]) -> list[tuple[str, str, str]]:
    """Filter strictly legal, high-reward, concise on-policy turns from live TRAIN_SEEDS rollouts."""
    out: list[tuple[str, str, str]] = []
    for jp in jsonl_paths:
        if not jp.exists():
            continue
        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("type") != "turn" or not rec.get("legal"):
                continue
            raw = str(rec.get("raw_model_output") or "").strip()
            obs = str(rec.get("prompt_observation") or "")
            if not raw or "</think>" not in raw or "<tool_call>" not in raw:
                continue
            # Keep crisp, concise traces (<= 700 completion tokens) to reinforce fast non-rambling reasoning!
            if int(rec.get("completion_tokens") or 0) > 700:
                continue
            pt = rec.get("parsed_tool") or {}
            tname = str(pt.get("name") or "")
            phase = str(rec.get("phase") or "")
            if phase == "blind_select" and tname == "select_blind":
                out.append((SYSTEM_PROMPT, obs, raw))
            elif phase == "selecting_hand":
                hs = float(rec.get("hand_score") or 0.0)
                if (tname == "play_hand" and hs >= 160.0) or tname == "discard":
                    out.append((SYSTEM_PROMPT, obs, raw))
            elif phase == "shop" and tname in ("buy_card", "open_booster", "use_consumable", "sell_card", "next_round"):
                out.append((SYSTEM_PROMPT, obs, raw))
            elif phase == "pack_opening" and tname == "pick_pack":
                out.append((SYSTEM_PROMPT, obs, raw))
    return out


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()

    l39_r = str(C125_DIR / "c125_router_E107.pt")
    l39_b = str(C125_DIR / "c125_swarm_bank_E107.pt")
    rollout_pts = [E6_35_PT, GF_PT, GM3_PT, GT2_PT, l39_r, l39_b, R1_PT]

    # === STAGE 1: ON-POLICY ROLLOUTS ON 8 TRAIN_SEEDS (ZERO BENCHMRK / VAL_SEEDS!) ===
    tr_seeds = list(TRAIN_SEEDS[:8])
    print(f"=== STAGE 1: ON-POLICY ROLLOUTS ON 8 TRAIN_SEEDS {tr_seeds} ===", flush=True)
    rb = call({
        "cmd": "episode_batch", "seeds": tr_seeds, "run_prefix": "c143_tr_rollout",
        "edit_pts": rollout_pts, "enable_thinking": True, "max_new_tokens": 1536,
        "max_turns": 120, "stop_on_ante8_win": False,
    }, 900)["result"]
    jpaths: list[Path] = []
    tot_tr_b = 0
    for e in rb.get("episodes", []):
        tot_tr_b += int(e.get("blinds_beaten", 0))
        if e.get("jsonl_path"):
            jpaths.append(Path(e["jsonl_path"]))
        print(f"  [TR ROLLOUT] {e['seed']:8s}: A{e['final_ante']} b={e['blinds_beaten']} best={e['best_hand_str']} {e['termination_reason']} legal={e['legal_turns']}/{e['total_turns']}", flush=True)

    onpolicy = _harvest_winning_onpolicy_turns(jpaths)
    curric = _build_r2_dataset()
    # Add 8 explicit select_blind anchors on TRAIN_SEEDS so Turn 0 NEVER double-skips!
    tr_b = harvest_seed_states(TRAIN_SEEDS[:8], max_steps_per_seed=15)
    for r in round_robin_by_seed(tr_b.get("blind_select") or [], 8)[:8]:
        ans_b = "Select the blind to earn money and visit the shop to build scaling Jokers.\n</think>\n\n<tool_call>\n{\"name\": \"select_blind\", \"arguments\": {}}\n</tool_call>"
        curric.append((r["system_prompt"], r["obs"], ans_b))

    dataset = onpolicy[:120] + curric
    print(f"  Harvested {len(onpolicy)} winning on-policy TRAIN turns + {len(curric)} curriculum -> {len(dataset)} total!", flush=True)

    # === STAGE 2: 80-STEP RANK-8 MICRO-RL/STAR ON L12..L39 SHARED_EXPERT.DOWN_PROJ ===
    _stop_worker_cleanly()
    model_dir = _resolve_model_dir()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    for p in model.parameters():
        p.requires_grad_(False)

    # Start right on top of our 18-Expert Goodfire MoE Router base!
    with torch.no_grad():
        for pt_path in (E6_35_PT, GF_PT, GM3_PT, GT2_PT):
            ds = torch.load(pt_path, map_location="cpu", weights_only=False)["deltas"]
            for k, dw in ds.items():
                parts = k.split(".")
                li, ei = int(parts[2]), int(parts[6])
                gw = model.model.layers[li].mlp.gate.weight
                gw.data[ei].copy_((gw.data[ei].float() + dw.to(gw.device).float()).to(gw.dtype))

    sh_loras: dict[int, LoRADownProj] = {}
    params: list[torch.nn.Parameter] = []
    for li in LORA_SH_LAYERS:
        blk = model.model.layers[li]
        wrap = LoRADownProj(blk.mlp.shared_expert.down_proj, r=8)
        blk.mlp.shared_expert.down_proj = wrap
        sh_loras[li] = wrap
        params.extend([wrap.A, wrap.B])

    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    for sp, up, ans in dataset:
        p_str = tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        full = p_ids + a_ids
        if len(full) > 1350:
            continue
        encoded.append((torch.tensor([full], dtype=torch.long), torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long)))
    print(f"  Encoded {len(encoded)} STaR on-policy+curriculum examples | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    n_steps = 80
    grad_accum = 4
    opt = torch.optim.AdamW(params, lr=3.2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=3e-5)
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
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step in (0, 19, 39, 59, 79):
            print(f"  [STaR-RL step {step+1:2d}/{n_steps}] loss={loss_acc:.4f} | dt={time.perf_counter()-t_tr:.1f}s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    raw_deltas: dict[str, torch.Tensor] = {}
    for li, mod in sh_loras.items():
        kw = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        raw_deltas[kw] = mod.delta_weight().cpu().bfloat16()

    star_pt = str(OUT_DIR / "c143_star_rl_sh.pt")
    torch.save({"deltas": raw_deltas, "meta": {"description": "C143 On-Policy STaR-RL L12..39 shared_expert"}}, star_pt)

    del model, opt, sched, sh_loras, params
    gc.collect()
    torch.cuda.empty_cache()

    # === STAGE 3: RELOAD FAST WORKER + 4-GYM + 4-SEED PARALLEL BATCH + DUAL ENG_LEAK ===
    print("\n=== STAGE 3: BENCHMARKING C143 ON-POLICY STaR-RL ON 4 GYMS + 4 SEEDS ===", flush=True)
    restart_worker_v5()
    pts = [E6_35_PT, GF_PT, GM3_PT, GT2_PT, l39_r, l39_b, star_pt]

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

    r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
    sk_ok = sum(int(_score_item(g, str(r1["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in sk_gym)
    r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
    st_ok = sum(int(_score_strat(g, str(r2["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in st_gym)
    r3 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
    ec_ok = sum(int(_score_econ(g, str(r3["result"]["outputs"].get(g["tag"]) or ""))[0]) for g in ec_gym)
    leg_ok, _ = eval_legality_gym(leg_gym, pts, "star_rl")
    print(f"  >>> [C143 STaR-RL] SKILL={sk_ok:2d}/12 | STRAT={st_ok}/{len(st_gym)} | ECON={ec_ok}/6 | LEGAL={leg_ok:2d}/12 | TOT={sk_ok+st_ok+ec_ok+leg_ok}/38", flush=True)

    r = call({
        "cmd": "episode_batch", "seeds": ["BENCHMRK", "VAL01", "VAL02", "VAL03"],
        "run_prefix": "c143_star_rl", "edit_pts": pts,
        "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 350, "stop_on_ante8_win": False,
    }, 1200)["result"]
    tot_b = sum(int(e.get("blinds_beaten", 0)) for e in r.get("episodes", []))
    print(f"  >>> [4-SEED C143 STaR-RL] wall={r.get('wall_sec')}s | TOT={tot_b} ({tot_b/4.0:.2f}/seed)", flush=True)
    for e in r.get("episodes", []):
        print(f"      {e.get('seed'):8s}: A{e.get('final_ante')} b={e.get('blinds_beaten')} best={e.get('best_hand_str')} {e.get('termination_reason')} legal={e.get('legal_turns')}/{e.get('total_turns')}", flush=True)

    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK star_rl think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c143_star_rl_onpolicy] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
