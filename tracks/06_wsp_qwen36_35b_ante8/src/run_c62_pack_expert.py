"""Modular Dedicated Cold L39 `E_pack` (`Best pick:`) Booster-Pack Expert Attacher!

Attaches a completely separate cold L39 expert `E_pack != E_bal` onto any winning `E_bal` stack:
  - Strictly OFF (`g_pack == 0.0`) on `selecting_hand`, `shop`, `blind_select`, and `ENG` -> 0.0000 bleed!
  - Uses exact dual-router `pos_g` calibration (`z39 + dw_r_bal + dw_r_pack`).
  - Verifies `ENG_VAL leak=False`, `nonpack_leaks == 0`, live `parse_tool_call` on held-out VAL packs,
    and runs the standardized Cold Turn-0 6-Seed Locked Benchmark + failure audit!

Usage:
  python -m src.run_c62_pack_expert <tag> <router_ebal_pt> <bank_ebal_pt>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import torch

from src.build_c59_pack_and_econ_neurons import build_pack_expert_bank
from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.eval_locked_suite import run_benchmark
from src.analyze_locked_failures import analyze
from src.human_balatro_env import parse_tool_call
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c60_swiglu_v3 import TOOL_PREFIX, cap_h39
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed

CACHE_DIR = Path("/content/wsp_work/cache")
V3_DIR = Path("/content/wsp_work/checkpoints/clean_v3")
OUT_DIR = Path("/content/wsp_work/checkpoints/c62_pack")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def cut_pack_clause(txt: str) -> str:
    body = txt[len("Best pick:") :] if txt.startswith("Best pick:") else txt
    if body.startswith("\n"):
        body = body[1:]
    for sep in ("\n", "<tool_call>"):
        p = body.find(sep)
        if p != -1:
            body = body[:p]
    m = re.search(r"\.(?:\s|$)", body)
    if m and m.start() >= 4:
        body = body[: m.start() + 1]
    out = ("Best pick:" + body[:72]).strip()
    return out if out.endswith(".") else (out + ".")


def main() -> None:
    if len(sys.argv) < 4:
        print("Usage: python -m src.run_c62_pack_expert <tag> <router_ebal_pt> <bank_ebal_pt>", flush=True)
        sys.exit(2)
    tag, p_r_bal, p_b_bal = sys.argv[1], sys.argv[2], sys.argv[3]
    l2a_paths = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]
    assert len(l2a_paths) == 3

    r_bal = torch.load(p_r_bal, map_location="cpu", weights_only=False)
    e_bal = int(r_bal["meta"]["expert"])
    dw_r_bal = r_bal["deltas"][f"model.layers.39.mlp.gate.row.{e_bal}"].float()

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    U_r39 = ns_cache["U"].get("model.layers.39.mlp.gate.weight")
    cold39 = [e for e in find_cold_experts(ns_cache, [39])[39] if e != e_bal]
    assert cold39, f"No cold L39 expert distinct from E{e_bal}!"

    uh = Qwen36UnembedHelper()
    trn_b = harvest_seed_states(TRAIN_SEEDS[:24], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=24)

    tr_pk = round_robin_by_seed(trn_b["pack_targets0"] + trn_b["pack_targeted"], 10)
    va_pk = round_robin_by_seed(val_b["pack_targets0"] + val_b["pack_targeted"], 5)
    tr_h = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_high_card_has_discards"], 6)
    va_h = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_high_card_has_discards"], 3)
    tr_sh = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"], 6)
    va_sh = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"], 3)
    tr_bl = round_robin_by_seed(trn_b["blind_select"], 6)
    va_bl = round_robin_by_seed(val_b["blind_select"], 3)

    tr_pk_cl, va_pk_cl = [], []
    for sp, pool, dst in (("tr", tr_pk, tr_pk_cl), ("va", va_pk, va_pk_cl)):
        for i, r in enumerate(pool):
            g = call({"cmd": "microscope", "run_id": f"epk_gen_{sp}_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": "Best pick:", "max_new_tokens": 28, "no_snapshot": True, "skip_probe": True}, 120)["result"]
            dst.append((r, cut_pack_clause(g["raw_output"])))

    ENG_TRN = [
        "Explain in 2 concise sentences why the sky appears blue during the day.",
        "In 2 sentences, describe how photosynthesis works in green plants.",
        "Write a short Python function to check if a number is prime.",
        "Summarize the causes of the Industrial Revolution in 2 sentences.",
        "Return a JSON object with keys 'name' and 'score' for an example student.",
    ]
    ENG_VAL = [
        "Return a JSON object with keys 'city' and 'temp_c' for Tokyo.",
        "Why do earthquakes happen along tectonic plate boundaries?",
        "Explain binary search in 2 concise sentences.",
        "What is the difference between mitosis and meiosis?",
    ]
    eng_tr = [cap_h39(f"epk_etr_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "", "The", None, l2a_paths) for i, ep in enumerate(ENG_TRN)]
    eng_va = [cap_h39(f"epk_eva_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "", "The", None, l2a_paths) for i, ep in enumerate(ENG_VAL)]

    np_tr = (
        [cap_h39(f"epk_nht0_tr_{i}", r, "", "Hand", "<tool_call>", l2a_paths) for i, r in enumerate(tr_h)]
        + [cap_h39(f"epk_nst0_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(tr_sh)]
        + [cap_h39(f"epk_nsbs_tr_{i}", r, "Best", " move", None, l2a_paths) for i, r in enumerate(tr_sh)]
        + [cap_h39(f"epk_nbl_tr_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(tr_bl)]
        + [cap_h39(f"epk_nblt_tr_{i}", r, TOOL_PREFIX, "select", "skip", l2a_paths) for i, r in enumerate(tr_bl[:4])]
    )
    np_va = (
        [cap_h39(f"epk_nht0_va_{i}", r, "", "Hand", "<tool_call>", l2a_paths) for i, r in enumerate(va_h)]
        + [cap_h39(f"epk_nst0_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(va_sh)]
        + [cap_h39(f"epk_nsbs_va_{i}", r, "Best", " move", None, l2a_paths) for i, r in enumerate(va_sh)]
        + [cap_h39(f"epk_nbl_va_{i}", r, "", "Best", "<tool_call>", l2a_paths) for i, r in enumerate(va_bl)]
    )

    e_pack = max(cold39, key=lambda e: min(float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][e].item()) for s in (eng_tr + np_tr[:6])))
    print(f"Selected E_pack = L39 E{e_pack} (distinct from E_bal = E{e_bal})!", flush=True)

    p_r_pk, p_b_pk, meta_p = build_pack_expert_bank(
        expert_idx=e_pack, bal_expert_idx=e_bal, dw_r_bal=dw_r_bal, U_r39=U_r39, uh=uh,
        cap_fn=cap_h39, l2a_paths=l2a_paths, tr_pk_cl=tr_pk_cl, va_pk_cl=va_pk_cl,
        nonpack_router_negs_tr=np_tr, nonpack_router_negs_va=np_va,
        eng_tr=eng_tr, eng_va=eng_va, out_dir=OUT_DIR,
    )
    stack = l2a_paths + [p_r_bal, p_b_bal, str(p_r_pk), str(p_b_pk)]

    eng = call({"cmd": "english_control", "edit_pts": stack, "prompts": ENG_VAL, "max_new_tokens": 64}, 180)["result"]
    print(f"  [E_PACK ENG_VAL] leak={eng['leak']}", flush=True)
    assert not eng["leak"], "ABORTING: E_pack leaked on ENG_VAL!"

    n_ok = 0
    for i, (r, _) in enumerate(va_pk_cl):
        g = call({"cmd": "microscope", "run_id": f"epk_lv_{i}", "edit_pts": stack, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "max_new_tokens": 128, "no_snapshot": True, "skip_probe": True}, 120)["result"]
        pr = parse_tool_call(g["raw_output"], r["pv"], r["legal_actions"], enable_macros=True)
        n_ok += int(pr.legal_ok)
        print(f"  [VAL_PK{i}] ok={int(pr.legal_ok)} {str(pr.tool_name):10s} {pr.arguments} | {g['raw_output'].strip().replace(chr(10), ' // ')[:95]}", flush=True)
    print(f"  >>> E_PACK LIVE VAL: {n_ok}/{len(va_pk_cl)}", flush=True)
    assert n_ok >= len(va_pk_cl) - 1, "E_pack live VAL legality too low!"

    run_benchmark(tag, stack, include_dev=True, max_turns=700)
    analyze(tag)


if __name__ == "__main__":
    main()
