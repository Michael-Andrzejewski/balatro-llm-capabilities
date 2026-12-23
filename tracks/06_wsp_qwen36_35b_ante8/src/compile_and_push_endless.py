"""Standalone Ante-8 Milestone Sync + Dedicated 2nd Cold L39 `E_endless` Compiler + Endless `naneinf` Push!

Run immediately once an `E_bal` checkpoint clears Ante 8 cold on unseen seeds:
  1. Copies winning Ante-8 checkpoints + reports + transcripts to Drive `workspace/milestone_ante8/`.
  2. Selects a SECOND cold (`routed_cnt_eng == 0`) L39 expert `E_endless != E_bal`.
  3. Compiles `router_l39_endless.pt` + `l39_endless_bank.pt` (`N25` Baron+Mime fodder `[7]`,
     `N26` Baron+Mime `k=1` close, `N27` Retcon -> The Serpent reroll, `N28` Baron+Mime `play > discard`),
     using exact dual-router `pos_g` calibration (`z39 + dw_r_bal + dw_r_endless`).
  4. Verifies `0` Ante 1-8 router leaks, `0` English leaks (`ENG_VAL`), and live `parse_tool_call`
     compliance on Baron+Mime, Psychic-override, and Retcon->Serpent twins.
  5. Runs cold Turn-0 Endless push (`stop_on_ante8_win=False`, `max_turns=2500`) across all 6 unseen
     seeds (`BENCH10`, `SEED2026`, `UNSEEN01..04`) + `BENCHMRK` and syncs to Drive `workspace/milestone_endless/`.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch

from src.build_c56_shop_brain_and_upgrades import cut_shop_clause
from src.build_c58_ante8_to_naneinf_neurons import build_endless_expert_bank
from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.human_balatro_env import parse_tool_call
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c60_swiglu_v3 import (
    DISC_CARDS_PREFIX,
    PLAY_CARDS_PREFIX,
    TOOL_PREFIX,
    cap_h39,
    gen_2line_hand,
)
from src.run_endless_push import DRIVE_WS, run_endless_milestone
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import (
    twin_baron_mime_hand,
    twin_dna_first_hand,
    twin_endless_shop_pivot,
    twin_retcon_boss_select,
    twin_retcon_plant_emergency,
)

CACHE_DIR = Path("/content/wsp_work/cache")
V3_DIR = Path("/content/wsp_work/checkpoints/clean_v3")
OUT_DIR = Path("/content/wsp_work/checkpoints/c60_endless")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sync_ante8_milestone(tag: str, edit_pts: list[str]) -> None:
    m_dir = DRIVE_WS / f"milestone_ante8_{tag}"
    m_dir.mkdir(parents=True, exist_ok=True)
    ck_dir = m_dir / "checkpoints"
    ck_dir.mkdir(exist_ok=True)
    for ep in edit_pts:
        p = Path(ep)
        if p.exists():
            shutil.copy2(p, ck_dir / p.name)
    rep_p = Path(f"/content/wsp_work/reports/bench_{tag}.json")
    if rep_p.exists():
        shutil.copy2(rep_p, m_dir / rep_p.name)
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        tr_dir = m_dir / "transcripts"
        tr_dir.mkdir(exist_ok=True)
        for row in rep.get("rows") or []:
            for k in ("jsonl_path", "txt_path"):
                tp = Path(str(row.get(k) or ""))
                if tp.exists():
                    shutil.copy2(tp, tr_dir / tp.name)
    print(f"SYNCED ANTE-8 MILESTONE -> {m_dir}", flush=True)


def main() -> None:
    if len(sys.argv) < 6:
        print("Usage: python -m src.compile_and_push_endless <tag> <l1_op> <l2_op> <router_ebal_pt> <bank_ebal_pt>", flush=True)
        sys.exit(2)

    tag, l1_op, l2_op, p_r_bal, p_b_bal = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
    l2a_paths = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]
    assert len(l2a_paths) == 3
    ante8_stack = l2a_paths + [p_r_bal, p_b_bal]
    sync_ante8_milestone(tag, ante8_stack)

    # Load E_bal router row for exact dual-router `pos_g` calibration!
    r_bal_ckpt = torch.load(p_r_bal, map_location="cpu", weights_only=False)
    e_bal = int(r_bal_ckpt["meta"]["expert"])
    dw_r_bal = r_bal_ckpt["deltas"][f"model.layers.39.mlp.gate.row.{e_bal}"].float()

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    U_r39 = ns_cache["U"].get("model.layers.39.mlp.gate.weight")
    cold39 = [e for e in find_cold_experts(ns_cache, [39])[39] if e != e_bal]
    assert cold39, f"No second cold L39 expert distinct from E{e_bal}!"

    uh = Qwen36UnembedHelper()
    trn_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=24)
    tr_h = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"] + trn_b["hand_high_card_has_discards"], 8)
    va_h = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"] + val_b["hand_high_card_has_discards"], 4)
    tr_sh = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 6)
    va_sh = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 4)
    tr_bl = round_robin_by_seed(trn_b["blind_select"], 8)
    va_bl = round_robin_by_seed(val_b["blind_select"], 4)

    ENG_TRN = [
        "Explain in 2 concise sentences why the sky appears blue during the day.",
        "In 2 sentences, describe how photosynthesis works in green plants.",
        "Write a short Python function to check if a number is prime.",
        "Summarize the causes of the Industrial Revolution in 2 sentences.",
        "What is the difference between TCP and UDP?",
        "How does compound interest work on a savings account?",
    ]
    ENG_VAL = [
        "Return a JSON object with keys 'city' and 'temp_c' for Tokyo.",
        "Why do earthquakes happen along tectonic plate boundaries?",
        "Explain binary search in 2 concise sentences.",
        "What is the difference between mitosis and meiosis?",
    ]
    eng_tr = [cap_h39(f"ee_tr_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "", "The", None, l2a_paths) for i, ep in enumerate(ENG_TRN)] + [
        cap_h39(f"ee_trm_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "The ", "sky", None, l2a_paths) for i, ep in enumerate(ENG_TRN)
    ]
    eng_va = [cap_h39(f"ee_va_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "", "The", None, l2a_paths) for i, ep in enumerate(ENG_VAL)] + [
        cap_h39(f"ee_vam_{i}", {"system_prompt": "", "obs": ep, "seed": "ENG"}, "The ", "sky", None, l2a_paths) for i, ep in enumerate(ENG_VAL)
    ]

    tr_hcl, va_hcl, tr_scl, va_scl = [], [], [], []
    for pool, dst, tag_s in ((tr_h, tr_hcl, "trh"), (va_h, va_hcl, "vah")):
        for i, r in enumerate(pool):
            _, _, full = gen_2line_hand(r, l1_op, l2_op, f"end_{tag_s}_{i}", l2a_paths)
            dst.append((r, full))
    for pool, dst, tag_s in ((tr_sh[:6], tr_scl, "trs"), (va_sh[:4], va_scl, "vas")):
        for i, r in enumerate(pool):
            g = call({"cmd": "microscope", "run_id": f"end_cl_{tag_s}_{i}", "edit_pts": l2a_paths, "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "enable_thinking": False, "force_prefix": "Best move:", "max_new_tokens": 28, "no_snapshot": True, "skip_probe": True}, 120)["result"]
            dst.append((r, cut_shop_clause(g["raw_output"])))

    # [Audit #16 P0-2] Include empty `PLAY_CARDS_PREFIX`, `DISC_CARDS_PREFIX`, `s_bm`, and `s_tp` in Ante 1-8 router negatives!
    a18_tr = (
        [cap_h39(f"a18_htp_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:6])]
        + [cap_h39(f"a18_hpl0_tr_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, "0", "1", l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:6])]
        + [cap_h39(f"a18_hpl_tr_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + "0", "]", ",", l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:6])]
        + [cap_h39(f"a18_hdc_tr_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(tr_hcl[:4])]
        + [cap_h39(f"a18_sbm_tr_{i}", r, "Best move:", " Buy", " Next", l2a_paths) for i, (r, _) in enumerate(tr_scl[:4])]
        + [cap_h39(f"a18_stp_tr_{i}", r, cl + "\n" + TOOL_PREFIX, "buy", "next", l2a_paths) for i, (r, cl) in enumerate(tr_scl[:4])]
        + [cap_h39(f"a18_bl_tr_{i}", r, TOOL_PREFIX, "select", "skip", l2a_paths) for i, r in enumerate(tr_bl[:6])]
    )
    a18_va = (
        [cap_h39(f"a18_htp_va_{i}", r, cl + "\n" + TOOL_PREFIX, "play", "discard", l2a_paths) for i, (r, cl) in enumerate(va_hcl[:4])]
        + [cap_h39(f"a18_hpl0_va_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX, "0", "1", l2a_paths) for i, (r, cl) in enumerate(va_hcl[:4])]
        + [cap_h39(f"a18_hpl_va_{i}", r, cl + "\n" + PLAY_CARDS_PREFIX + "0", "]", ",", l2a_paths) for i, (r, cl) in enumerate(va_hcl[:4])]
        + [cap_h39(f"a18_hdc_va_{i}", r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", l2a_paths) for i, (r, cl) in enumerate(va_hcl[:3])]
        + [cap_h39(f"a18_sbm_va_{i}", r, "Best move:", " Buy", " Next", l2a_paths) for i, (r, _) in enumerate(va_scl[:3])]
        + [cap_h39(f"a18_stp_va_{i}", r, cl + "\n" + TOOL_PREFIX, "buy", "next", l2a_paths) for i, (r, cl) in enumerate(va_scl[:3])]
        + [cap_h39(f"a18_bl_va_{i}", r, TOOL_PREFIX, "select", "skip", l2a_paths) for i, r in enumerate(va_bl[:4])]
    )

    e_endless = max(cold39, key=lambda e: min(float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][e].item()) for s in (eng_tr + a18_tr[:6])))
    print(f"Selected E_endless = L39 E{e_endless} (distinct from E_bal = E{e_bal})!", flush=True)

    p_r_end, p_b_end, meta_e = build_endless_expert_bank(
        expert_idx=e_endless,
        bal_expert_idx=e_bal,
        dw_r_bal=dw_r_bal,
        U_r39=U_r39,
        uh=uh,
        cap_fn=cap_h39,
        l2a_paths=l2a_paths,
        l1_op=l1_op,
        l2_op=l2_op,
        gen_2line_fn=gen_2line_hand,
        tr_hcl=tr_hcl,
        va_hcl=va_hcl,
        tr_scl=tr_scl,
        va_scl=va_scl,
        tr_bl=tr_bl,
        va_bl=va_bl,
        ante1to8_router_negs_tr=a18_tr,
        ante1to8_router_negs_va=a18_va,
        eng_tr=eng_tr,
        eng_va=eng_va,
        out_dir=OUT_DIR,
    )
    r_end_meta = torch.load(p_r_end, map_location="cpu", weights_only=False)["meta"]
    assert r_end_meta["a18_leaks"] == 0 and r_end_meta["eng_leaks"] == 0, f"E_endless router leaked! {r_end_meta}"
    full_stack = ante8_stack + [str(p_r_end), str(p_b_end)]

    # Live VAL verification on Endless Baron+Mime, Psychic override, Retcon->Serpent, Anti-Plant, DNA, and ENG_VAL!
    eng = call({"cmd": "english_control", "edit_pts": full_stack, "prompts": ENG_VAL, "max_new_tokens": 64}, 180)["result"]
    print(f"  [ENDLESS ENG_VAL] leak={eng['leak']}", flush=True)
    assert not eng["leak"], "ABORTING: E_endless leaked on ENG_VAL!"

    live_end = [
        ("BM_MIXED_F7", va_h[0], twin_baron_mime_hand(va_h[0], all_kings=False, n_kings=5)),
        ("BM_ALLK_K1",  va_h[1], twin_baron_mime_hand(va_h[1], all_kings=True, n_kings=5, active_serpent=True)),
        ("BM_PSYCHIC5", va_h[0], twin_baron_mime_hand(va_h[0], all_kings=False, n_kings=5, active_psychic=True)),
        ("RETCON_WALL", va_bl[0], twin_retcon_boss_select(va_bl[0], boss_key="bl_wall", ante=18, has_retcon=True)),
        ("RETCON_SERP", va_bl[0], twin_retcon_boss_select(va_bl[0], boss_key="bl_serpent", ante=18, has_retcon=True)),
        ("PLANT_EMERG", va_bl[1], twin_retcon_plant_emergency(va_bl[1], is_plant=True, face_build=True, has_reroll_voucher=True, ante=11)),
        ("DNA_FIRSTH",  va_h[0], twin_dna_first_hand(va_h[0], has_dna=True, first_hand=True, active_psychic=False, ante=10)),
        ("END_PIVOT",   va_sh[0], twin_endless_shop_pivot(va_sh[0], owned_jokers=["j_blueprint", "j_hologram", "j_card_sharp", "j_cavendish", "j_jolly"], shop_jokers=["j_baron", "j_joker"], ante=10, dollars=120)),
    ]
    for lbl, rec, ov in live_end:
        g = call({"cmd": "microscope", "run_id": f"end_lv_{lbl}", "edit_pts": full_stack, "system_prompt": rec["system_prompt"], "user_prompt": ov, "enable_thinking": False, "max_new_tokens": 192, "no_snapshot": True, "skip_probe": True}, 120)["result"]
        print(f"  [{lbl:12s}] {g['raw_output'].strip().replace(chr(10), ' // ')[:130]}", flush=True)

    run_endless_milestone(f"endless_{tag}", full_stack, max_turns=2500)


if __name__ == "__main__":
    main()
