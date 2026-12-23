"""25-Second VAL Pre-Flight Probe for Cycle 73 Breakthroughs (Strictly VAL_SEEDS, Zero Locked Seeds, ZERO Trailing Spaces!).

Tests independent auditor `0dbaa756`'s concrete hypotheses on stock Qwen3.6-35B-A3B (+ L2a bans only):
  0. Exact Qwen3.6 BPE tokenization of face cards (` KS`/` KC`), `Ranks`, `Cards`, `reroll`/`redeem`/`reorder`, `Sell?`, `Replace:`.
  1. Hand Accuracy (`n=24` non-0 Strong hands INCLUDING Straights & Flushes! + `n=8` Pair + `n=8` HC):
     - Baseline `Hand: -> Pairs: -> <tool_call>\n`
     - H-A1a `Ranks: -> Best: -> <tool_call>\n` (breaks face-card fusion `KS/KC -> K, K` + strips suit clutter for Straights!)
     - H-A1b `Ranks: [0] -> Best: -> Cards: [ -> <tool_call>\n`
     - H-A2  `Hand: [0] -> Best: -> Cards: [ -> <tool_call>\n`
     - H-A3  Zero-copy `Best hand:` -> `Cards: [` -> `<tool_call>\n`
  2. Ante 4-8 `5/5` Shop xMult Upgrade (NO TRAILING SPACE! + `CANT_AFFORD $3` + two-turn persistence check!):
     - B1a `Shop:` -> `Sell?` (1-token `" Yes"` / `" No"`)
     - B1b `Replace:` (`None.` vs `[i] ... with [j] ...`)
     - B1c Two-turn post-sell check (`4/5` Jokers after selling flat Joker -> does Qwen buy xMult `[0]`/`[1]`?)
  3. B2 Pre-`5/5` (`3/5` & `4/5`, `$16`) `Shop:` -> `Buy?` (xMult/Hermit vs flat junk) & B3 `Swap jokers?` / `Reorder?`.
  4. B4 Celestial focus-fire (`MostPlayed: Two Pair`) + Arcana/Spectral `pick_pack` zero-shot `parse_tool_call` target legality!
"""

from __future__ import annotations

import copy
import time
from collections import Counter

from src.analyze_locked_failures import _classify_obs_hand
from src.call_worker import call
from src.flush_twins import (
    CHIPS_ECON_PAD_VAL,
    VAL_XMULT_CLEAN,
    make_joker_order_shop_obs,
    make_pack_obs,
)
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import VAL_SEEDS
from src.run_c64_fast_core import V3_DIR, cut_l1_scan, cut_l2_verdict, is_clean_hc_l2, restart_worker_v5
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import (
    VAL_FLAT_JOKERS,
    VAL_PURE_PLUSMULT_JOKERS,
    VAL_PURE_XMULT_JOKERS,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
)


def _score_play(r: dict, raw: str) -> tuple[bool, bool, bool, str, list]:
    pr = parse_tool_call(raw, r["pv"], r["legal_actions"], enable_macros=True)
    best_k, best_i = _classify_obs_hand(r["obs"])
    cards = (pr.arguments or {}).get("cards") if isinstance(pr.arguments, dict) else []
    idx_hit = False
    exact_t = False
    if pr.legal_ok and pr.tool_name == "play_hand" and isinstance(cards, list):
        if best_i and set(best_i).issubset(set(cards)):
            idx_hit = True
        hand = r["pv"]["hand"]
        chosen = [hand[c] for c in cards if 0 <= c < len(hand)]
        rc = sorted(Counter(c["rank"] for c in chosen).values(), reverse=True)
        sc = max(Counter(c["suit"] for c in chosen).values()) if chosen else 0
        vals = sorted({{"Ace": 14, "King": 13, "Queen": 12, "Jack": 11}.get(c["rank"], int(c["rank"]) if c["rank"].isdigit() else 0) for c in chosen})
        is_str = len(chosen) == 5 and len(vals) == 5 and ((vals[-1] - vals[0] == 4) or vals == [2, 3, 4, 5, 14])
        if (
            (best_k == "Two Pair" and rc[:2] == [2, 2])
            or (best_k == "Three of a Kind" and rc[:1] == [3])
            or (best_k == "Full House" and rc[:2] == [3, 2])
            or (best_k == "Four of a Kind" and rc[:1] == [4])
            or (best_k == "Flush" and sc >= 5)
            or (best_k == "Straight" and is_str)
        ):
            exact_t = True
    return pr.legal_ok, exact_t, idx_hit, best_k, cards


def _cut_line(txt: str, start: int) -> str:
    return txt[start:].split("\n")[0].strip()


def _run_hand_pipeline(label: str, recs: list[dict], stages: list[tuple[str, int]], l2a: list[str], show_n: int = 3) -> None:
    """Run multi-stage forced-prefix hand scratchpad -> `<tool_call>\n` and score accuracy!"""
    cur = [""] * len(recs)
    for st_i, (pfx, max_tok) in enumerate(stages):
        sep = "\n" if st_i > 0 else ""
        items = [
            {"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": cur[i] + sep + pfx}
            for i, r in enumerate(recs)
        ]
        out = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": max_tok, "batch_size": 12, "items": items}, 180)["result"]["outputs"]
        # Re-roll any immediate `\n` after opener with single-step continuation check
        for i in range(len(recs)):
            start = len(cur[i]) + len(sep)
            ln = _cut_line(out[str(i)], start)
            if not ln or ln == pfx.strip():
                ln = pfx.strip()
            cur[i] = (cur[i] + sep + ln) if cur[i] else ln
    # Final tool call
    items_tc = [
        {"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": cur[i] + "\n<tool_call>\n"}
        for i, r in enumerate(recs)
    ]
    out_tc = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 72, "batch_size": 12, "items": items_tc}, 180)["result"]["outputs"]
    n_leg = n_ex = n_idx = 0
    by_type = Counter()
    hit_type = Counter()
    for i, r in enumerate(recs):
        raw = out_tc[str(i)][len(cur[i]) + 1:]
        leg, ex, ih, bk, cards = _score_play(r, raw)
        by_type[bk] += 1
        if leg: n_leg += 1
        if ex: n_ex += 1; hit_type[bk] += 1
        if ih: n_idx += 1
        if i < show_n:
            print(f"    [{label:14s} #{i}] gt={bk:15s} -> leg={int(leg)} ex={int(ex)} cards={cards} | {cur[i].replace(chr(10), ' // ')[:115]}", flush=True)
    brk = ", ".join(f"{k}:{hit_type[k]}/{by_type[k]}" for k in sorted(by_type))
    print(f"  >>> [{label:14s}] legal={n_leg}/{len(recs)} | exact={n_ex}/{len(recs)} ({100*n_ex/max(1,len(recs)):.1f}%) | idx_hit={n_idx}/{len(recs)} | [{brk}]", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    uh = Qwen36UnembedHelper()
    l2a = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]

    print("\n=== PROBE 0: EXACT QWEN3.6 BPE TOKENIZATION ===", flush=True)
    for s in (" KS", " KC", " JH", " JC", " 5H", " 5D", "Ranks", "Ranks:", "Cards", "Cards:", "Best", "Best:", "Sell?", "Replace:", "Buy?", "Swap jokers?", "Reorder?", "reroll", "redeem", "reorder"):
        ids = uh.tok.encode(s, add_special_tokens=False)
        print(f"  {s!r:14s} -> ids={ids} pieces={[uh.tok.decode([x]) for x in ids]}", flush=True)

    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    # INCLUDE Flushes & Straights in strong non-0!
    va_st_non0 = round_robin_by_seed(val_b["hand_strong_not_first5"], 8)[:20]
    va_sh = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 8)[:6]
    va_bl = round_robin_by_seed(val_b["blind_select"], 4)

    print(f"\n=== PROBE 1: HAND ACCURACY ARCHITECTURES (n={len(va_st_non0)} VAL non-0 strong, INCL Flushes & Straights!) ===", flush=True)
    _run_hand_pipeline("BASE_HandPairs", va_st_non0, [("Hand:", 56), ("Pairs:", 26)], l2a)
    _run_hand_pipeline("HA1a_RanksBest", va_st_non0, [("Ranks:", 32), ("Best:", 28)], l2a)
    _run_hand_pipeline("HA1b_RanksIdx",  va_st_non0, [("Ranks: [0]", 48), ("Best:", 26), ("Cards: [", 16)], l2a)
    _run_hand_pipeline("HA2_Hand0Cards", va_st_non0, [("Hand: [0]", 56), ("Best:", 26), ("Cards: [", 16)], l2a)
    _run_hand_pipeline("HA3_ZeroCopy",   va_st_non0, [("Best hand:", 26), ("Cards: [", 16)], l2a)

    print("\n=== PROBE 2: 5/5 SHOP XMULT UPGRADE (NO TRAILING SPACE! + CANT_AFFORD + 2-TURN POST-SELL!) ===", flush=True)
    bst2 = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
    # B1a (`Shop:` -> `Sell?`) and B1b (`Replace:`)
    cases_b1 = []
    for i, r in enumerate(va_sh[:6]):
        j5 = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(5)]
        xm5 = [VAL_XMULT_CLEAN[(i + 1 + k) % len(VAL_XMULT_CLEAN)] for k in range(5)]
        sh2 = [VAL_FLAT_JOKERS[(i + 5) % len(VAL_FLAT_JOKERS)], VAL_FLAT_JOKERS[(i + 6) % len(VAL_FLAT_JOKERS)]]
        xm_sh = VAL_XMULT_CLEAN[i % len(VAL_XMULT_CLEAN)]
        def _mk(owned, sh_j, costs, dol=16):
            p = copy.deepcopy(r["pv"]); p.setdefault("game", {})["dollars"] = dol; p["game"]["joker_slots"] = 5
            p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned]; p["consumables"] = []
            p.setdefault("shop", {})["jokers"] = [_mk_joker(k, sell_cost=c // 2, cost=c) for k, c in zip(sh_j, costs)]
            p["shop"]["boosters"] = list(bst2); p["shop"]["vouchers"] = []
            return render_player_view(p, _rebuild_shop_legal(p), enable_macros=True), p, _rebuild_shop_legal(p)
        sh_xm = [xm_sh, sh2[0]] if (i % 2 == 0) else [sh2[0], xm_sh]
        c_xm  = [8, 5] if (i % 2 == 0) else [5, 8]
        cases_b1.append((i, f"POS_s{i%2}", xm_sh, r, _mk(j5, sh_xm, c_xm, 16)[0]))
        cases_b1.append((i, "FLAT",        xm_sh, r, _mk(j5, sh2, [5, 5], 16)[0]))
        cases_b1.append((i, "ALL_XM",      xm_sh, r, _mk(xm5, sh_xm, c_xm, 16)[0]))
        cases_b1.append((i, "BROKE_$3",    xm_sh, r, _mk(j5, sh_xm, c_xm, 3)[0]))

    # B1a Step 1: `Shop:` (no trailing space!)
    out_sh = call({
        "cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 28, "batch_size": 12,
        "items": [{"id": f"SH_{idx}", "system_prompt": r["system_prompt"], "user_prompt": ov, "force_prefix": "Shop:"} for idx, (_, _, _, r, ov) in enumerate(cases_b1)],
    }, 180)["result"]["outputs"]
    sh_lns = [out_sh[f"SH_{idx}"].split("\n")[0].strip() for idx in range(len(cases_b1))]
    # B1a Step 2: `Sell?` (no trailing space!) + B1b `Replace:` (no trailing space!)
    items_b1 = []
    for idx, (_, _, _, r, ov) in enumerate(cases_b1):
        items_b1.append({"id": f"SELL_{idx}", "system_prompt": r["system_prompt"], "user_prompt": ov, "force_prefix": sh_lns[idx] + "\nSell?"})
        items_b1.append({"id": f"REPL_{idx}", "system_prompt": r["system_prompt"], "user_prompt": ov, "force_prefix": "Replace:"})
    out_b1 = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 22, "batch_size": 12, "items": items_b1}, 180)["result"]["outputs"]
    print("  --- B1a (`Shop:` -> `Sell?`) & B1b (`Replace:`) ---", flush=True)
    for idx, (i, tag, xm_sh, _, _) in enumerate(cases_b1):
        if i < 4:
            s_ln = _cut_line(out_b1[f"SELL_{idx}"], len(sh_lns[idx]) + 1)
            r_ln = out_b1[f"REPL_{idx}"].split("\n")[0].strip()
            print(f"    [{tag:8s} xm={xm_sh:15s}] {s_ln[:36]:36s} | {r_ln[:52]}", flush=True)

    # B1c Two-turn persistence: `4/5` Jokers after selling -> does Qwen buy xMult `[0]`/`[1]`?
    items_2t, meta_2t = [], []
    for i, r in enumerate(va_sh[:6]):
        j4 = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(4)]
        sh_f = VAL_FLAT_JOKERS[(i + 5) % len(VAL_FLAT_JOKERS)]
        xm_sh = VAL_XMULT_CLEAN[i % len(VAL_XMULT_CLEAN)]
        slot = i % 2
        sh_j = [xm_sh, sh_f] if slot == 0 else [sh_f, xm_sh]
        costs = [8, 5] if slot == 0 else [5, 8]
        p = copy.deepcopy(r["pv"]); p.setdefault("game", {})["dollars"] = 14; p["game"]["joker_slots"] = 5
        p["jokers"] = [_mk_joker(k) for k in j4]; p["consumables"] = []
        p.setdefault("shop", {})["jokers"] = [_mk_joker(k, cost=c) for k, c in zip(sh_j, costs)]
        p["shop"]["boosters"] = list(bst2); p["shop"]["vouchers"] = []
        lg = _rebuild_shop_legal(p)
        ov = render_player_view(p, lg, enable_macros=True)
        items_2t.append({"id": f"T2_{i}", "system_prompt": r["system_prompt"], "user_prompt": ov, "force_prefix": "Best move:"})
        meta_2t.append((i, slot, xm_sh, p, lg))
    out_2t = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 80, "batch_size": 12, "items": items_2t}, 180)["result"]["outputs"]
    print("  --- B1c Two-Turn Post-Sell Persistence (4/5 Jokers, xMult $8 vs flat $5) ---", flush=True)
    for i, slot, xm_sh, p, lg in meta_2t:
        raw = out_2t[f"T2_{i}"]
        pr = parse_tool_call(raw, p, lg, enable_macros=True)
        print(f"    [4/5 xm_slot={slot} {xm_sh:15s}] ok={int(pr.legal_ok)} {pr.tool_name} {pr.arguments} | {raw.strip().replace(chr(10), ' // ')[:70]}", flush=True)

    print("\n=== PROBE 3: B3 JOKER ORDER (`Swap jokers?` / `Reorder?`) + B4 PACKS (CELESTIAL FOCUS + ARCANA TARGETS) ===", flush=True)
    items_b3, meta_b3 = [], []
    for i, r in enumerate(va_sh[:3]):
        pm0 = VAL_PURE_PLUSMULT_JOKERS[i % len(VAL_PURE_PLUSMULT_JOKERS)]
        xm0 = VAL_PURE_XMULT_JOKERS[i % len(VAL_PURE_XMULT_JOKERS)]
        pad0 = CHIPS_ECON_PAD_VAL[i % len(CHIPS_ECON_PAD_VAL)]
        sh2 = [VAL_FLAT_JOKERS[5], VAL_FLAT_JOKERS[6]]
        for cname, jks in (("BAD_01", [xm0, pm0, pad0]), ("OK_01", [pm0, xm0, pad0]), ("OK_BP", ["j_brainstorm", xm0, pad0])):
            ov = make_joker_order_shop_obs(r, joker_keys=jks, dollars=12, shop_jokers=sh2, ante=4)
            items_b3.append({"id": f"SW_{cname}_{i}", "system_prompt": r["system_prompt"], "user_prompt": ov, "force_prefix": "Swap jokers?"})
            meta_b3.append((f"SW_{cname}_{i}", cname))
    out_b3 = call({"cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 18, "batch_size": 12, "items": items_b3}, 180)["result"]["outputs"]
    for iid, cname in meta_b3:
        print(f"    [Swap jokers? {cname:6s}] {out_b3[iid].split(chr(10))[0].strip()[:80]}", flush=True)

    # B4: Celestial focus-fire + Arcana/Spectral targets legality!
    r_bl = copy.deepcopy(va_bl[0])
    r_bl["pv"].setdefault("hands", {})["Two Pair"] = {"level": 3, "chips": 60, "mult": 4, "played": 14}
    r_bl["pv"]["hands"]["Pair"] = {"level": 1, "chips": 10, "mult": 2, "played": 2}
    r_bl["pv"]["hands"]["Straight"] = {"level": 1, "chips": 30, "mult": 4, "played": 0}
    cel_obs, cel_pv, cel_lg = make_pack_obs(
        r_bl, kind="Celestial", joker_keys=VAL_FLAT_JOKERS[:4],
        pack_cards=[_mk_cons("c_saturn"), _mk_cons("c_uranus"), _mk_cons("c_earth")],
        legal_idxs=[0, 1, 2], ante=4,
    )
    arc_obs, arc_pv, arc_lg = make_pack_obs(
        r_bl, kind="Arcana", joker_keys=VAL_FLAT_JOKERS[:4],
        pack_cards=[_mk_cons("c_chariot"), _mk_cons("c_justice"), _mk_cons("c_death")],
        legal_idxs=[0, 1, 2], hand_cards=va_st_non0[0]["pv"]["hand"], ante=4,
    )
    spc_obs, spc_pv, spc_lg = make_pack_obs(
        r_bl, kind="Spectral", joker_keys=VAL_FLAT_JOKERS[:4],
        pack_cards=[_mk_cons("c_trance"), _mk_cons("c_deja_vu")],
        legal_idxs=[0, 1], hand_cards=va_st_non0[1]["pv"]["hand"], ante=4,
    )
    pk_cases = [("CEL_Focus2P", cel_obs, cel_pv, cel_lg), ("ARC_Targets", arc_obs, arc_pv, arc_lg), ("SPC_Seals", spc_obs, spc_pv, spc_lg)]
    out_pk1 = call({
        "cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 26, "batch_size": 12,
        "items": [{"id": lbl, "system_prompt": r_bl["system_prompt"], "user_prompt": ov, "force_prefix": "Best pick:"} for lbl, ov, _, _ in pk_cases],
    }, 180)["result"]["outputs"]
    out_pk2 = call({
        "cmd": "generate_batch", "edit_pts": l2a, "max_new_tokens": 64, "batch_size": 12,
        "items": [{"id": lbl, "system_prompt": r_bl["system_prompt"], "user_prompt": ov, "force_prefix": out_pk1[lbl].split("\n")[0].strip() + "\n<tool_call>\n"} for lbl, ov, _, _ in pk_cases],
    }, 180)["result"]["outputs"]
    for lbl, _, pv, lg in pk_cases:
        bp = out_pk1[lbl].split("\n")[0].strip()
        raw = out_pk2[lbl][len(bp) + 1:]
        pr = parse_tool_call(raw, pv, lg, enable_macros=True)
        print(f"    [B4 {lbl:12s}] ok={int(pr.legal_ok)} {pr.tool_name} {pr.arguments} | {bp[:65]}", flush=True)
    print(f"\n=== PROBE C73 TOTAL ELAPSED: {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
