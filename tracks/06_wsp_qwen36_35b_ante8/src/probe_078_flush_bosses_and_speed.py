"""078 Fast Combo Probe (runs on Worker v7 CUDAGraph!):
  1. Dumps UNSEEN03 T50..T71 from `bench_c67_ante8_push_unseen03.txt` (exact T54/T64/T66/T68..T71 turns!).
  2. Benchmarks hybrid GPU-FP32-QR + CPU-FP64-Newton `L39SwiGLURuleBank.add_rule` speed (~0.2-0.5s/rule!).
  3. Subagent #26's 10-second `076d` VAL probe:
     (a) `Hand: -> Pairs: -> Suits:` (NO trailing space!) + conditional `Flush:`
     (b) `Hand: -> Flush/Pairs:` (NO trailing space, fixed `JH/JC` `l1`!)
     (c) Indexed `Hand: [0]KS, [1]QS...` -> `Pairs:` -> `Suits:`
     (d) Zero-shot Ante 6-8 bosses: `Cerulean Bell`, `Verdant Leaf (5/5)`, `The Eye`, `The Mouth`!
"""

from __future__ import annotations

import copy
import os
import time
from pathlib import Path

os.environ["WSP_SOLVER_GPU"] = "1"

import torch
from src.call_worker import call
from src.flush_twins import (
    RANK_CH,
    SUIT_CH,
    make_cerulean_bell_obs,
    make_suit_count_hand_obs,
    make_verdant_leaf_obs,
)
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import VAL_SEEDS
from src.run_c64_fast_core import V3_DIR
from src.state_harvester import harvest_seed_states
from src.swiglu_rule_bank import L39SwiGLURuleBank
from src.twin_factory import VAL_FLAT_JOKERS, VAL_PURE_XMULT_JOKERS


def _fmt_l1(pv: dict, indexed: bool = False) -> str:
    if indexed:
        return "Hand: " + ", ".join(f"[{i}]{RANK_CH.get(c['rank'], c['rank'])}{SUIT_CH[c['suit']]}" for i, c in enumerate(pv["hand"]))
    return "Hand: " + ", ".join(f"{RANK_CH.get(c['rank'], c['rank'])}{SUIT_CH[c['suit']]}" for c in pv["hand"])


def _has_suit_ge5(s_line: str) -> bool:
    import re
    return bool(re.search(r"[:(\s][5678]\b", s_line))


def main() -> None:
    # 1. Dump UNSEEN03 T50..T71 from 077!
    print("================ UNSEEN03 C67 TURNS T50..END ================", flush=True)
    p = Path("/content/wsp_work/results/episodes/bench_c67_ante8_push_unseen03.txt")
    if p.exists():
        blocks = p.read_text(encoding="utf-8").split("-" * 90)
        for bi, blk in enumerate(blocks[1:]):
            if bi < 50 and ("ERR=" not in blk):
                continue
            lines = [ln for ln in blk.splitlines() if ln.strip()]
            hdr = lines[0] if lines else ""
            jok = lines[1] if len(lines) > 1 else ""
            extra = [ln[:130] for ln in lines if ln.startswith(("SHOP CARDS:", "SHOP BOOSTERS:", "PACK (", "CONSUMABLES (", "LEGAL TOOLS:"))]
            raw_i = next((i for i, ln in enumerate(lines) if ln.strip() == "[RAW OUTPUT]"), -1)
            res_i = next((i for i, ln in enumerate(lines) if ln.startswith("[RESULT]")), -1)
            raw_s = " // ".join(lines[raw_i+1:res_i]) if (raw_i >= 0 and res_i > raw_i) else ""
            res_s = lines[res_i] if res_i >= 0 else ""
            print(f"  {hdr[:125]}", flush=True)
            print(f"    {jok[:120]}", flush=True)
            for ex in extra[:4]:
                print(f"    {ex}", flush=True)
            print(f"    RAW: {raw_s[:220]}", flush=True)
            print(f"    {res_s[:220]}", flush=True)

    # 2. Benchmark upgraded hybrid GPU-FP32-QR + CPU-FP64-Newton add_rule speed!
    print("\n================ HYBRID SOLVER SPEED BENCH ================", flush=True)
    torch.manual_seed(0)
    U_mock = torch.linalg.qr(torch.randn(2048, 180), mode="reduced").Q
    bank = L39SwiGLURuleBank(expert_idx=107, U_router_eng_39=U_mock, _mock_dims=(2048, 512))
    sig = torch.randn(2048)
    pos_h = [torch.randn(2048) + 0.4 * sig for _ in range(32)]
    neg_g = {"g1": [torch.randn(2048) - 0.3 * sig for _ in range(32)], "g2": [torch.randn(2048) - 0.2 * sig for _ in range(32)]}
    bg_h = [torch.randn(2048) for _ in range(64)]
    va_p = [torch.randn(2048) + 0.4 * sig for _ in range(8)]
    va_n = [torch.randn(2048) - 0.3 * sig for _ in range(24)]
    v_dir = torch.randn(2048)
    t0 = time.perf_counter()
    rep = bank.add_rule(
        name="bench_rule", pos_h=pos_h, pos_g=[0.45]*32, pos_v=[v_dir]*32, pos_shifts=[8.0]*32,
        neg_groups=neg_g, bg_neg_h=bg_h, val_pos_h=va_p, val_pos_g=[0.45]*8, val_neg_h=va_n,
    )
    dt = time.perf_counter() - t0
    print(f"  1 full 4-fold x 9-ridge rule (32p vs 64n+64bg, d=2048): {dt:.3f}s (30 rules ~= {dt*30:.1f}s!) | acc={rep['accepted']} val_r={rep['val_mean_ratio']} val_neg={rep['val_max_neg_ratio']}", flush=True)

    # 3. 10-second 076d VAL Probe: 3 Scratchpad Formats + Zero-Shot Ante 6-8 Bosses!
    print("\n================ 076d FLUSH + INDEXED + BOSS PROBE ================", flush=True)
    val_b = harvest_seed_states(VAL_SEEDS[:4], max_steps_per_seed=16)
    base_hc = val_b["hand_high_card_has_discards"][0]
    base_2p = val_b["hand_strong_not_first5"][0]
    base_1p = val_b["hand_pair_has_discards"][0]

    cases = []
    for sname in ("Spades", "Hearts", "Clubs", "Diamonds"):
        o, pv, lg, _ = make_suit_count_hand_obs(base_hc, target_suit=sname, n_target=5, seed_int=9100 + len(cases), allow_pair=False)
        cases.append((f"FL_{sname[:3]}_noP", {**base_hc, "obs": o, "pv": pv, "legal_actions": lg}))
    for sname in ("Spades", "Clubs"):
        o, pv, lg, _ = make_suit_count_hand_obs(base_hc, target_suit=sname, n_target=5, seed_int=9150 + len(cases), allow_pair=True)
        cases.append((f"FL_{sname[:3]}_wP", {**base_hc, "obs": o, "pv": pv, "legal_actions": lg}))
    for sname in ("Spades", "Clubs"):
        o, pv, lg, _ = make_suit_count_hand_obs(base_hc, target_suit=sname, n_target=4, seed_int=9200 + len(cases), allow_pair=False)
        cases.append((f"N4_{sname[:3]}_HC", {**base_hc, "obs": o, "pv": pv, "legal_actions": lg}))
    # Pairless Straight!
    pv_st = copy.deepcopy(base_hc["pv"])
    pv_st["hand"] = [
        {"rank": "King", "suit": "Spades", "key": "c_base"},
        {"rank": "10", "suit": "Hearts", "key": "c_base"},
        {"rank": "9", "suit": "Clubs", "key": "c_base"},
        {"rank": "8", "suit": "Diamonds", "key": "c_base"},
        {"rank": "7", "suit": "Spades", "key": "c_base"},
        {"rank": "6", "suit": "Hearts", "key": "c_base"},
        {"rank": "3", "suit": "Clubs", "key": "c_base"},
        {"rank": "2", "suit": "Diamonds", "key": "c_base"},
    ]
    cases.append(("STR_noP", {**base_hc, "obs": render_player_view(pv_st, list(base_hc["legal_actions"]), enable_macros=True), "pv": pv_st}))
    for tag, rec in [("REAL_HC", base_hc), ("REAL_2P", base_2p), ("REAL_1P", base_1p)]:
        cases.append((tag, rec))

    l2a_paths = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt")]
    c67_stack = l2a_paths + [
        "/content/wsp_work/checkpoints/c67_ante8_push/router_l39_ebal_c67.pt",
        "/content/wsp_work/checkpoints/c67_ante8_push/l39_c67_ante8_push.pt",
    ]

    # Mode 1: Hand: -> Pairs: -> Suits: (NO trailing space!) + conditional Flush:
    # Mode 2: Hand: [0]KS, [1]QS... -> Pairs: -> Suits: + conditional Flush:
    # Mode 3: Hand: -> Flush/Pairs: (NO trailing space, 1-2 lines)
    t0 = time.perf_counter()
    it_p1 = []
    for mode, idx_flag in (("M1_P_S", False), ("M2_IDX_P_S", True)):
        for tag, rec in cases:
            l1 = _fmt_l1(rec["pv"], indexed=idx_flag)
            it_p1.append({"id": f"{mode}|P|{tag}", "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"], "force_prefix": l1 + "\nPairs:"})
    for tag, rec in cases:
        l1 = _fmt_l1(rec["pv"], indexed=False)
        it_p1.append({"id": f"M3_FP|{tag}", "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"], "force_prefix": l1 + "\nFlush/Pairs:"})
    o_p1 = call({"cmd": "generate_batch", "edit_pts": l2a_paths, "max_new_tokens": 28, "batch_size": 12, "items": it_p1}, 240)["result"]["outputs"]

    # Stage 2: Suits: (NO space!) for M1 & M2
    it_s2, p_map = [], {}
    for mode, idx_flag in (("M1_P_S", False), ("M2_IDX_P_S", True)):
        for tag, rec in cases:
            l1 = _fmt_l1(rec["pv"], indexed=idx_flag)
            p_ln = o_p1[f"{mode}|P|{tag}"][len(l1)+1:].split("\n")[0].strip()
            p_map[(mode, tag)] = (l1, p_ln)
            it_s2.append({"id": f"{mode}|S|{tag}", "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"], "force_prefix": l1 + "\n" + p_ln + "\nSuits:"})
    o_s2 = call({"cmd": "generate_batch", "edit_pts": l2a_paths, "max_new_tokens": 22, "batch_size": 12, "items": it_s2}, 240)["result"]["outputs"]

    # Stage 3: Conditional Flush: if Suits: contains >=5, then <tool_call>!
    it_fl, s_map = [], {}
    for mode, _ in (("M1_P_S", False), ("M2_IDX_P_S", True)):
        for tag, rec in cases:
            l1, p_ln = p_map[(mode, tag)]
            s_ln = o_s2[f"{mode}|S|{tag}"][len(l1)+1+len(p_ln)+1:].split("\n")[0].strip()
            s_map[(mode, tag)] = s_ln
            if _has_suit_ge5(s_ln):
                it_fl.append({"id": f"{mode}|F|{tag}", "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"], "force_prefix": l1 + "\n" + p_ln + "\n" + s_ln + "\nFlush:"})
    o_fl = call({"cmd": "generate_batch", "edit_pts": l2a_paths, "max_new_tokens": 22, "batch_size": 12, "items": it_fl}, 240)["result"]["outputs"] if it_fl else {}

    it_tc, meta_tc = [], []
    for mode in ("M1_P_S", "M2_IDX_P_S"):
        for tag, rec in cases:
            l1, p_ln = p_map[(mode, tag)]
            s_ln = s_map[(mode, tag)]
            fid = f"{mode}|F|{tag}"
            if fid in o_fl:
                f_ln = o_fl[fid][len(l1)+1+len(p_ln)+1+len(s_ln)+1:].split("\n")[0].strip()
                pfx = f"{l1}\n{p_ln}\n{s_ln}\n{f_ln}\n<tool_call>"
                desc = f"{p_ln[:18]} | {s_ln[:22]} | {f_ln[:22]}"
            else:
                pfx = f"{l1}\n{p_ln}\n{s_ln}\n<tool_call>"
                desc = f"{p_ln[:18]} | {s_ln[:22]}"
            it_tc.append({"id": f"{mode}|{tag}", "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"], "force_prefix": pfx})
            meta_tc.append((mode, tag, rec, desc))
    for tag, rec in cases:
        l1 = _fmt_l1(rec["pv"], indexed=False)
        fp_body = o_p1[f"M3_FP|{tag}"][len(l1)+1:].strip()
        fp_2 = "\n".join(fp_body.splitlines()[:2]).strip()
        it_tc.append({"id": f"M3_FP|{tag}", "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"], "force_prefix": f"{l1}\n{fp_2}\n<tool_call>"})
        meta_tc.append(("M3_FP", tag, rec, fp_2.replace("\n", " // ")[:62]))
    o_tc = call({"cmd": "generate_batch", "edit_pts": l2a_paths, "max_new_tokens": 48, "batch_size": 12, "items": it_tc}, 240)["result"]["outputs"]
    print(f"  076d 3-mode probe finished in {time.perf_counter()-t0:.2f}s!", flush=True)

    for mode in ("M1_P_S", "M2_IDX_P_S", "M3_FP"):
        print(f"\n  === {mode} ===", flush=True)
        for m2, tag, rec, desc in meta_tc:
            if m2 != mode: continue
            pr = parse_tool_call(o_tc[f"{mode}|{tag}"], rec["pv"], rec["legal_actions"], enable_macros=True)
            hit = ""
            if pr.legal_ok and pr.tool_name == "play_hand" and isinstance(pr.arguments, dict):
                cidx = pr.arguments.get("cards") or []
                sp = [rec["pv"]["hand"][ci]["suit"][0] for ci in cidx if 0 <= ci < len(rec["pv"]["hand"])]
                rp = [RANK_CH.get(rec["pv"]["hand"][ci]["rank"], rec["pv"]["hand"][ci]["rank"]) for ci in cidx if 0 <= ci < len(rec["pv"]["hand"])]
                hit = "".join(x+y for x,y in zip(rp, sp))
                if len(sp) == 5 and len(set(sp)) == 1: hit += " [FLUSH!]"
                elif len(set(rp)) < len(rp): hit += " [PAIR+]"
            print(f"    {tag:11s} | {desc:64s} | {str(pr.tool_name):9s} {str(pr.arguments):24s} {hit}", flush=True)

    # 4. Zero-shot Ante 6-8 Boss Probe under c67 stack!
    print("\n================ ZERO-SHOT ANTE 6-8 BOSS PROBE (c67 STACK) ================", flush=True)
    jks5 = [VAL_FLAT_JOKERS[0], VAL_FLAT_JOKERS[1], VAL_FLAT_JOKERS[2], VAL_PURE_XMULT_JOKERS[0], VAL_PURE_XMULT_JOKERS[1]]
    boss_items, boss_meta = [], []
    for fi in (0, 3, 6):
        ob, pvb, lgb = make_cerulean_bell_obs(base_2p, forced_idx=fi, is_bell=True, jokers=jks5, ante=8)
        boss_items.append({"id": f"BELL_{fi}", "system_prompt": base_2p["system_prompt"], "user_prompt": ob, "force_prefix": ""})
        boss_meta.append((f"BELL(f={fi})", pvb, lgb, fi))
    ovl = make_verdant_leaf_obs(base_2p, mode="active", jokers=jks5, ante=8)
    boss_items.append({"id": "LEAF_5J", "system_prompt": base_2p["system_prompt"], "user_prompt": ovl, "force_prefix": ""})
    boss_meta.append(("LEAF(5/5)", None, None, -1))
    # The Eye & The Mouth
    for bkey, bnm in (("bl_eye", "The Eye"), ("bl_mouth", "The Mouth")):
        pve = copy.deepcopy(base_2p["pv"])
        pve.setdefault("game", {})["ante"] = 6
        pve["jokers"] = [{"key": k, "cost": 6, "sell_cost": 2, "edition": None, "ability": {}} for k in jks5]
        pve["blind"] = {"key": bkey, "name": bnm, "chips": 40000, "boss": True, "disabled": False, "mult": 2, "dollars": 5}
        pve.setdefault("blinds", {}).setdefault("Boss", {}).update({"key": bkey, "name": bnm, "state": "Current"})
        pve["last_score"] = {"hand_type": "Two Pair", "chips": 120, "mult": 18, "total": 2160}
        obe = render_player_view(pve, list(base_2p["legal_actions"]), enable_macros=True)
        boss_items.append({"id": bkey, "system_prompt": base_2p["system_prompt"], "user_prompt": obe, "force_prefix": ""})
        boss_meta.append((bnm, pve, list(base_2p["legal_actions"]), -1))
    ob_out = call({"cmd": "generate_batch", "edit_pts": c67_stack, "max_new_tokens": 128, "batch_size": 7, "items": boss_items}, 180)["result"]["outputs"]
    for it, (lbl, pvb, lgb, fi) in zip(boss_items, boss_meta):
        raw = ob_out[it["id"]]
        chk = ""
        if pvb is not None:
            pr = parse_tool_call(raw, pvb, lgb, enable_macros=True)
            chk = f"ok={int(pr.legal_ok)} {pr.tool_name} {pr.arguments}"
            if fi >= 0 and isinstance(pr.arguments, dict) and "cards" in pr.arguments:
                chk += f" has_forced={fi in pr.arguments['cards']}"
        print(f"  [{lbl:12s}] {chk:48s} | {raw.strip().replace(chr(10), ' // ')[:110]}", flush=True)


if __name__ == "__main__":
    main()
