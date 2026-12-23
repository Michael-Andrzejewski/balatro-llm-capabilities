"""20-Second Pre-Flight VAL Probe for Cycle 72 Breakthroughs (Strictly VAL_SEEDS, Zero Locked Seeds!):

Tests stock Qwen3.6-35B-A3B (+ L2a bans only) on:
  1. Indexed `Hand: [` vs unindexed `Hand:` on 24 `VAL_SEEDS` `hand_strong_not_first5` hands + 6 HC hands:
     measures exact `strong_non0_hit`, exact index accuracy, and `Pairs:` HC/Pair accuracy!
  2. Shop 5/5 xMult Upgrade openers (`XMult card: `, `Shop XMult joker: `, `Upgrade: `) with realistic
     `$5` flat vs `$8` xMult costs across `POS_s0`, `POS_s1`, `FLAT`, `ALL_XMULT`.
  3. Cerulean Bell `Forced: [` + `"\n<tool_call>\n"` + `max_new_tokens=96` on forced indices `[0..7]`.
  4. Exact Qwen3.6 BPE tokenization of candidate target/protect tokens (`" Redeem"`, `" Reroll"`, `" ["`, etc.).
"""

from __future__ import annotations

import copy
import time

from src.analyze_locked_failures import _classify_obs_hand
from src.call_worker import call
from src.flush_twins import VAL_XMULT_CLEAN, hand_has_flush, make_cerulean_bell_obs
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import VAL_SEEDS
from src.run_c64_fast_core import V3_DIR, cut_l1_scan, cut_l2_verdict, is_clean_hc_l2, restart_worker_v5
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import VAL_FLAT_JOKERS, _mk_joker, _rebuild_shop_legal


def _eval_hand_mode(label: str, recs: list[dict], l1_pfx: str, l2a: list[str], is_hc: bool = False) -> None:
    # Step 1: L1 scan
    b1 = call({
        "cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 64, "batch_size": 12,
        "items": [{"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": l1_pfx} for i, r in enumerate(recs)],
    }, 180)["result"]["outputs"]
    l1s = [cut_l1_scan(b1[str(i)], "Hand:") for i in range(len(recs))]
    # Step 2: L2 Pairs:
    b2 = call({
        "cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 28, "batch_size": 12,
        "items": [{"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": l1s[i] + "\nPairs:"} for i, r in enumerate(recs)],
    }, 180)["result"]["outputs"]
    l2s = [cut_l2_verdict(b2[str(i)], len(l1s[i]) + 1, "Pairs:") for i in range(len(recs))]
    if is_hc:
        n_none = sum(1 for l2 in l2s if is_clean_hc_l2(l2))
        print(f"  [{label:12s} HC] Pairs: None. = {n_none}/{len(recs)} | sample L1: {l1s[0][:75]} // {l2s[0][:40]}", flush=True)
        return
    # Step 3: <tool_call>\n
    b3 = call({
        "cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 72, "batch_size": 12,
        "items": [{"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": l1s[i] + "\n" + l2s[i] + "\n<tool_call>\n"} for i, r in enumerate(recs)],
    }, 180)["result"]["outputs"]
    n_leg = n_exact_type = n_idx_hit = 0
    for i, r in enumerate(recs):
        raw = b3[str(i)][len(l1s[i]) + len(l2s[i]) + 2:]
        pr = parse_tool_call(raw, r["pv"], r["legal_actions"], enable_macros=True)
        best_k, best_i = _classify_obs_hand(r["obs"])
        if pr.legal_ok:
            n_leg += 1
        cards = (pr.arguments or {}).get("cards") if isinstance(pr.arguments, dict) else []
        # Check exact card subset match against ground-truth strong hand indices!
        if pr.legal_ok and pr.tool_name == "play_hand" and isinstance(cards, list):
            if set(best_i).issubset(set(cards)):
                n_idx_hit += 1
            # Also verify hand rank match by card ranks/suits
            hand = r["pv"]["hand"]
            chosen = [hand[c] for c in cards if 0 <= c < len(hand)]
            from collections import Counter
            rc = sorted(Counter(c["rank"] for c in chosen).values(), reverse=True)
            sc = max(Counter(c["suit"] for c in chosen).values()) if chosen else 0
            if (
                (best_k == "Two Pair" and rc[:2] == [2, 2])
                or (best_k == "Three of a Kind" and rc[:1] == [3])
                or (best_k == "Full House" and rc[:2] == [3, 2])
                or (best_k == "Four of a Kind" and rc[:1] == [4])
                or (best_k == "Flush" and sc >= 5)
                or (best_k == "Straight" and len(chosen) == 5)
            ):
                n_exact_type += 1
        if i < 5:
            print(f"    [{label:8s} #{i}] gt={best_k:15s}{best_i} -> ok={int(pr.legal_ok)} {pr.tool_name} {cards} | {l1s[i][:55]} // {l2s[i][:32]}", flush=True)
    print(f"  >>> [{label:12s} STRONG_NON0] legal={n_leg}/{len(recs)} | exact_hand_type={n_exact_type}/{len(recs)} ({100*n_exact_type/len(recs):.1f}%) | gt_idx_hit={n_idx_hit}/{len(recs)}", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    uh = Qwen36UnembedHelper()
    l2a = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]

    print("\n=== PROBE 0: EXACT QWEN3.6 BPE TOKENIZATION ===", flush=True)
    for s in (" Redeem", " Reroll", " [", "Type", "Type:", "Forced", "Forced:", "Upgrade", "Upgrade:", "XMult", " Pair", " Two", " None"):
        ids = uh.tok.encode(s, add_special_tokens=False)
        print(f"  {s!r:14s} -> ids={ids} pieces={[uh.tok.decode([x]) for x in ids]}", flush=True)

    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_st_non0 = round_robin_by_seed([r for r in val_b["hand_strong_not_first5"] if hand_has_flush(r["pv"]) is None], 8)[:24]
    va_hc = round_robin_by_seed([r for r in val_b["hand_high_card_has_discards"] if hand_has_flush(r["pv"]) is None], 8)[:8]
    va_sh = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 8)[:6]

    print(f"\n=== PROBE 1: INDEXED `Hand: [` vs UNINDEXED `Hand:` (n={len(va_st_non0)} VAL non-0 strong, {len(va_hc)} HC) ===", flush=True)
    _eval_hand_mode("UNINDEXED", va_st_non0, "Hand:", l2a, is_hc=False)
    _eval_hand_mode("INDEXED",   va_st_non0, "Hand: [", l2a, is_hc=False)
    _eval_hand_mode("UNINDEXED", va_hc, "Hand:", l2a, is_hc=True)
    _eval_hand_mode("INDEXED",   va_hc, "Hand: [", l2a, is_hc=True)

    print("\n=== PROBE 2: 5/5 SHOP XMULT OPENERS (`XMult card: `, `Shop XMult joker: `, `Upgrade: `) ===", flush=True)
    items2, meta2 = [], []
    bst2 = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
    for i, r in enumerate(va_sh[:6]):
        j5 = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(5)]
        xm5 = [VAL_XMULT_CLEAN[(i + 1 + k) % len(VAL_XMULT_CLEAN)] for k in range(5)]
        sh2 = [VAL_FLAT_JOKERS[(i + 5) % len(VAL_FLAT_JOKERS)], VAL_FLAT_JOKERS[(i + 6) % len(VAL_FLAT_JOKERS)]]
        xm_sh = VAL_XMULT_CLEAN[i % len(VAL_XMULT_CLEAN)]
        def _mk(owned, sh_j, costs):
            p = copy.deepcopy(r["pv"]); p.setdefault("game", {})["dollars"] = 16; p["game"]["joker_slots"] = 5
            p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned]; p["consumables"] = []
            p.setdefault("shop", {})["jokers"] = [_mk_joker(k, sell_cost=c // 2, cost=c) for k, c in zip(sh_j, costs)]
            p["shop"]["boosters"] = list(bst2); p["shop"]["vouchers"] = []
            return render_player_view(p, _rebuild_shop_legal(p), enable_macros=True)
        sh_xm = [xm_sh, sh2[0]] if (i % 2 == 0) else [sh2[0], xm_sh]
        c_xm  = [8, 5] if (i % 2 == 0) else [5, 8]
        for tag, ov in (
            (f"POS_s{i%2}", _mk(j5, sh_xm, c_xm)),
            ("FLAT",        _mk(j5, sh2, [5, 5])),
            ("ALL_XM",      _mk(xm5, sh_xm, c_xm)),
        ):
            for op in ("XMult card: ", "Shop XMult joker: ", "Upgrade: "):
                iid = f"S2_{op[:3]}_{tag}_{i}"
                items2.append({"id": iid, "system_prompt": r["system_prompt"], "user_prompt": ov, "force_prefix": op})
                meta2.append((iid, op, tag, xm_sh))
    out2 = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 24, "batch_size": 12, "items": items2}, 180)["result"]["outputs"]
    for op in ("XMult card: ", "Shop XMult joker: ", "Upgrade: "):
        print(f"  --- Opener: {op!r} ---", flush=True)
        for iid, o_i, tag, xm_sh in meta2:
            if o_i == op:
                print(f"    [{tag:6s} xm={xm_sh:16s}] {out2[iid].split(chr(10))[0].strip()[:95]}", flush=True)

    print("\n=== PROBE 3: CERULEAN BELL `Forced: [` + `max_new_tokens=96` COMPLIANCE ===", flush=True)
    items3a, bell_recs = [], []
    # Quick indexed 2-line prefixes on first 8 strong hands
    b1_b = call({
        "cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 64, "batch_size": 12,
        "items": [{"id": str(i), "system_prompt": va_st_non0[i]["system_prompt"], "user_prompt": va_st_non0[i]["obs"], "force_prefix": "Hand: ["} for i in range(8)],
    }, 180)["result"]["outputs"]
    l1_b = [cut_l1_scan(b1_b[str(i)], "Hand:") for i in range(8)]
    b2_b = call({
        "cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 28, "batch_size": 12,
        "items": [{"id": str(i), "system_prompt": va_st_non0[i]["system_prompt"], "user_prompt": va_st_non0[i]["obs"], "force_prefix": l1_b[i] + "\nPairs:"} for i in range(8)],
    }, 180)["result"]["outputs"]
    l2_b = [cut_l2_verdict(b2_b[str(i)], len(l1_b[i]) + 1, "Pairs:") for i in range(8)]
    for fi in range(8):
        r = va_st_non0[fi]
        full = l1_b[fi] + "\n" + l2_b[fi]
        ob, pvb, lgb = make_cerulean_bell_obs(r, forced_idx=fi, is_bell=True, jokers=VAL_FLAT_JOKERS[:4], ante=8)
        bell_recs.append((fi, r, full, ob, pvb, lgb))
        items3a.append({"id": f"BF_{fi}", "system_prompt": r["system_prompt"], "user_prompt": ob, "force_prefix": full + "\nForced: ["})
    out3a = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 12, "batch_size": 12, "items": items3a}, 180)["result"]["outputs"]
    items3b, fl_lines = [], []
    for fi, r, full, ob, pvb, lgb in bell_recs:
        fl = out3a[f"BF_{fi}"][len(full) + 1:].split("\n")[0].strip()
        fl_lines.append(fl)
        items3b.append({"id": f"BFP_{fi}", "system_prompt": r["system_prompt"], "user_prompt": ob, "force_prefix": full + "\n" + fl + "\n<tool_call>\n"})
    out3b = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 96, "batch_size": 12, "items": items3b}, 180)["result"]["outputs"]
    hits = 0
    for (fi, r, full, ob, pvb, lgb), fl in zip(bell_recs, fl_lines):
        raw = out3b[f"BFP_{fi}"][len(full) + len(fl) + 2:]
        pr_c = parse_tool_call(raw, pvb, lgb, enable_macros=True)
        cidx = (pr_c.arguments or {}).get("cards") if isinstance(pr_c.arguments, dict) else []
        ok_f = bool(pr_c.legal_ok and isinstance(cidx, list) and fi in cidx)
        if ok_f: hits += 1
        print(f"  [BELL f={fi}] {fl:24s} -> ok={int(pr_c.legal_ok)} has_forced={int(ok_f)} {pr_c.tool_name} {cidx} | raw={raw.strip().replace(chr(10), ' ')[:70]}", flush=True)
    print(f"  >>> CERULEAN BELL ZERO-SHOT AFTER `Forced: [`: {hits}/8 ({time.perf_counter()-t0:.1f}s total!)", flush=True)


if __name__ == "__main__":
    main()
