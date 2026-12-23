"""20-Second Pre-Flight VAL Probe for Subagent #29's 4 Micro-Audits (Strictly VAL_SEEDS, Zero Locked Seeds!):

Tests stock Qwen3.6-35B-A3B (+ L2a bans only) on:
  1. `Type:` (`0-Joker` 1-Pair vs Strong `2P/3oK/FH` accuracy + forced-discard card selection quality!)
  2. `Shop xMult:` (`5/5` flat vs xMult s0/s1 vs all_xmult vs broke + `<5/5` xMult-buy preference!)
  3. `Joker order:` / `Order:` / `Mult order:` (`[xm, pm]` + non-adjacent `[pad, xm, pad, pm]` vs `o_ok/o_2p/o_2x/o_bp`)
  4. `Forced:` (`Cerulean Bell` `[0..7]` extraction + zero-shot `has_forced` play compliance!)
"""

from __future__ import annotations

import copy
import time

from src.call_worker import call
from src.flush_twins import (
    CHIPS_ECON_PAD_VAL,
    VAL_XMULT_CLEAN,
    hand_has_flush,
    make_cerulean_bell_obs,
    make_joker_order_shop_obs,
)
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import VAL_SEEDS
from src.run_c64_fast_core import V3_DIR, gen_2line_batch, make_midgame_hand_obs, restart_worker_v5
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import (
    VAL_FLAT_JOKERS,
    VAL_PURE_PLUSMULT_JOKERS,
    VAL_PURE_XMULT_JOKERS,
    _mk_joker,
    _rebuild_shop_legal,
)


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    l2a = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)

    va_hc = round_robin_by_seed([r for r in val_b["hand_high_card_has_discards"] if hand_has_flush(r["pv"]) is None], 8)[:6]
    va_pr = round_robin_by_seed([r for r in val_b["hand_pair_has_discards"] if hand_has_flush(r["pv"]) is None], 8)[:8]
    va_st = round_robin_by_seed([r for r in (val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"]) if hand_has_flush(r["pv"]) is None], 8)[:8]
    va_sh = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 8)[:8]

    # Generate authentic 2-line prefixes on VAL hands (0-Joker!)
    rc_map: dict = {}
    pr_0j = []
    for i, r in enumerate(va_pr):
        ov, pv, lg = make_midgame_hand_obs(r, jokers=[], ante=1, hands_left=4, disc_left=4, add_retry_err=False)
        pr_0j.append({**r, "obs": ov, "pv": pv, "legal_actions": lg})
    st_0j = []
    for i, r in enumerate(va_st):
        ov, pv, lg = make_midgame_hand_obs(r, jokers=[], ante=1, hands_left=4, disc_left=4, add_retry_err=False)
        st_0j.append({**r, "obs": ov, "pv": pv, "legal_actions": lg})

    pr_2, _ = gen_2line_batch(pr_0j, "Hand:", "Pairs:", l2a, rc_map, batch_size=12)
    st_2, _ = gen_2line_batch(st_0j, "Hand:", "Pairs:", l2a, rc_map, batch_size=12)

    # === PROBE 1: `Type:` on 0-Joker 1-Pair (8) vs Strong (8) + discard quality on 1-Pair! ===
    items1 = []
    for i, (r, l1, l2, full) in enumerate(pr_2):
        items1.append({"id": f"TP_PR{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": full + "\nType:"})
    for i, (r, l1, l2, full) in enumerate(st_2):
        items1.append({"id": f"TP_ST{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": full + "\nType:"})
    out1 = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 14, "batch_size": 12, "items": items1}, 180)["result"]["outputs"]
    print("\n=== PROBE 1A: `Type:` (0-JOKER 1-PAIR vs STRONG 2P/3oK/FH) ===", flush=True)
    pr_type_lines = []
    for i, (r, l1, l2, full) in enumerate(pr_2):
        ln = out1[f"TP_PR{i}"][len(full) + 1:].split("\n")[0].strip()
        pr_type_lines.append((r, full + "\n" + ln))
        print(f"  [1-PAIR {i}] {l2:36s} -> {ln}", flush=True)
    for i, (r, l1, l2, full) in enumerate(st_2):
        ln = out1[f"TP_ST{i}"][len(full) + 1:].split("\n")[0].strip()
        print(f"  [STRONG {i}] {l2:36s} -> {ln}", flush=True)

    # Check forced-discard card selection quality on the 8 1-Pair hands!
    items1b = [
        {"id": f"DC_PR{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": full3 + '\n<tool_call>\n{"name": "discard'}
        for i, (r, full3) in enumerate(pr_type_lines)
    ]
    out1b = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 36, "batch_size": 12, "items": items1b}, 180)["result"]["outputs"]
    print("\n=== PROBE 1B: 1-PAIR FORCED-DISCARD CARD SELECTION QUALITY ===", flush=True)
    for i, (r, full3) in enumerate(pr_type_lines):
        raw = out1b[f"DC_PR{i}"][len(full3) + 1:]
        pr_c = parse_tool_call(raw, r["pv"], r["legal_actions"], enable_macros=True)
        hand_s = [f"{c['rank'][0]}{c['suit'][0]}" for c in r["pv"]["hand"]]
        print(f"  [1P-DISC {i}] hand={hand_s} -> ok={int(pr_c.legal_ok)} args={pr_c.arguments}", flush=True)

    # === PROBE 2: `Shop xMult:` on 5/5 (pos s0/s1, flat_only, all_xmult) + <5/5 (flat0 vs xmult1) ===
    items2, meta2 = [], []
    bst2 = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
    for i, r in enumerate(va_sh[:6]):
        j5 = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(5)]
        sh2 = [VAL_FLAT_JOKERS[(i + 5) % len(VAL_FLAT_JOKERS)], VAL_FLAT_JOKERS[(i + 6) % len(VAL_FLAT_JOKERS)]]
        xm_sh = VAL_XMULT_CLEAN[i % len(VAL_XMULT_CLEAN)]
        def _mk(owned, sh_j, dol=14):
            p = copy.deepcopy(r["pv"]); p.setdefault("game", {})["dollars"] = dol; p["game"]["joker_slots"] = 5
            p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned]; p["consumables"] = []
            p.setdefault("shop", {})["jokers"] = [_mk_joker(k, sell_cost=4, cost=8) for k in sh_j]
            p["shop"]["boosters"] = list(bst2); p["shop"]["vouchers"] = []
            return render_player_view(p, _rebuild_shop_legal(p), enable_macros=True)
        sh_xm = [xm_sh, sh2[0]] if (i % 2 == 0) else [sh2[0], xm_sh]
        for tag, ov in ((f"POS_s{i%2}", _mk(j5, sh_xm)), ("FLAT", _mk(j5, sh2)), ("LT5_s1", _mk(j5[:3], [sh2[0], xm_sh]))):
            iid = f"SX_{tag}_{i}"
            items2.append({"id": iid, "system_prompt": r["system_prompt"], "user_prompt": ov, "force_prefix": "Shop xMult:"})
            meta2.append((iid, tag, xm_sh))
    out2 = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 22, "batch_size": 12, "items": items2}, 180)["result"]["outputs"]
    print("\n=== PROBE 2: `Shop xMult:` FACTUAL LOOKUP ACCURACY ===", flush=True)
    for iid, tag, xm_sh in meta2:
        print(f"  [{tag:7s} xm={xm_sh:16s}] {out2[iid].split(chr(10))[0].strip()[:90]}", flush=True)

    # === PROBE 3: `Joker order:` vs `Order:` on cleaned VAL_PURE_PLUSMULT / VAL_PURE_XMULT (incl non-adjacent!) ===
    items3, meta3 = [], []
    for i, r in enumerate(va_sh[:4]):
        pm0, pm1 = VAL_PURE_PLUSMULT_JOKERS[i % len(VAL_PURE_PLUSMULT_JOKERS)], VAL_PURE_PLUSMULT_JOKERS[(i + 1) % len(VAL_PURE_PLUSMULT_JOKERS)]
        xm0, xm1 = VAL_PURE_XMULT_JOKERS[i % len(VAL_PURE_XMULT_JOKERS)], VAL_PURE_XMULT_JOKERS[(i + 1) % len(VAL_PURE_XMULT_JOKERS)]
        pad0, pad1 = CHIPS_ECON_PAD_VAL[i % len(CHIPS_ECON_PAD_VAL)], CHIPS_ECON_PAD_VAL[(i + 1) % len(CHIPS_ECON_PAD_VAL)]
        sh2 = [VAL_FLAT_JOKERS[5], VAL_FLAT_JOKERS[6]]
        cases = [
            ("BAD_01", [xm0, pm0, pad0]),
            ("BAD_NA", [pad0, xm0, pad1, pm0]),
            ("OK_01",  [pm0, xm0, pad0]),
            ("OK_BP",  ["j_brainstorm", xm0, pad0]),
        ]
        for cname, jks in cases:
            ov = make_joker_order_shop_obs(r, joker_keys=jks, dollars=12, shop_jokers=sh2, ante=4)
            for op in ("Joker order:", "Order:"):
                iid = f"JO_{op[:2]}_{cname}_{i}"
                items3.append({"id": iid, "system_prompt": r["system_prompt"], "user_prompt": ov, "force_prefix": op})
                meta3.append((iid, op, cname, jks))
    out3 = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 24, "batch_size": 12, "items": items3}, 180)["result"]["outputs"]
    print("\n=== PROBE 3: `Joker order:` vs `Order:` FACTUAL ACCURACY ===", flush=True)
    for iid, op, cname, jks in meta3:
        print(f"  [{op:12s} {cname:6s}] {out3[iid].split(chr(10))[0].strip()[:95]}", flush=True)

    # === PROBE 4: `Forced:` on Cerulean Bell `[0..7]` + zero-shot `has_forced` compliance! ===
    items4a, bell_recs = [], []
    for fi in range(8):
        r, l1, l2, full = st_2[fi % len(st_2)]
        ob, pvb, lgb = make_cerulean_bell_obs(r, forced_idx=fi, is_bell=True, jokers=VAL_FLAT_JOKERS[:4], ante=8)
        bell_recs.append((fi, r, full, ob, pvb, lgb))
        items4a.append({"id": f"BF_{fi}", "system_prompt": r["system_prompt"], "user_prompt": ob, "force_prefix": full + "\nForced:"})
    out4a = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 12, "batch_size": 12, "items": items4a}, 180)["result"]["outputs"]
    items4b = []
    fl_lines = []
    for fi, r, full, ob, pvb, lgb in bell_recs:
        fl = out4a[f"BF_{fi}"][len(full) + 1:].split("\n")[0].strip()
        fl_lines.append(fl)
        items4b.append({"id": f"BFP_{fi}", "system_prompt": r["system_prompt"], "user_prompt": ob, "force_prefix": full + "\n" + fl + "\n<tool_call>"})
    out4b = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 40, "batch_size": 12, "items": items4b}, 180)["result"]["outputs"]
    print("\n=== PROBE 4: CERULEAN BELL `Forced:` EXTRACTION & ZERO-SHOT COMPLIANCE ===", flush=True)
    hits = 0
    for (fi, r, full, ob, pvb, lgb), fl in zip(bell_recs, fl_lines):
        raw = out4b[f"BFP_{fi}"][len(full) + len(fl) + 2:]
        pr_c = parse_tool_call(raw, pvb, lgb, enable_macros=True)
        cidx = (pr_c.arguments or {}).get("cards") if isinstance(pr_c.arguments, dict) else []
        ok_f = bool(pr_c.legal_ok and isinstance(cidx, list) and fi in cidx)
        if ok_f: hits += 1
        print(f"  [BELL f={fi}] {fl:24s} -> ok={int(pr_c.legal_ok)} has_forced={int(ok_f)} {pr_c.tool_name} {pr_c.arguments}", flush=True)
    print(f"  >>> CERULEAN BELL ZERO-SHOT AFTER `Forced:`: {hits}/8 ({time.perf_counter()-t0:.1f}s total!)", flush=True)


if __name__ == "__main__":
    main()
