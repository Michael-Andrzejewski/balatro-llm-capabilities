"""~45-Second Decisive Diagnostic Probe on VAL_SEEDS ONLY (Zero Locked Seeds!):

Compares TWO competing paths to Ante 8 & naneinf on Qwen3.6-35B-A3B under 100% pure 0-SGD WSP:
  PART 1 — Native `<think>` Mode (`enable_thinking=True` on Worker v7 CUDAGraph):
    - Measures raw accuracy, token count, latency, and fake-tool rate on:
      (a) n=12 Strong non-0 hands (4 Flushes, 4 Straights, 4 Two Pair/3K/FH)
      (b) n=4  Ante 1 SB1 single-Pair hands (`D:4`) — does `<think>` naturally discard weak Pairs?
      (c) n=4  `5/5` Shop xMult Upgrade (`POS`, `ALL_XM`, `BROKE_$3`) — does `<think>` naturally sell a flat Joker?
      (d) n=4  Joker Order (`BAD_01` `[xMult, +Mult, pad]` vs `OK_01`) — does `<think>` naturally swap?
  PART 2 — Direct Mode (`enable_thinking=False`) Auditor `87654477` Breakthroughs (Goal B1/B2/B3):
    - B1 Hand Accuracy (`n=12` same Strong hands + `n=6` HC):
      `P1_HandPairsType` vs `P2_RanksIdxPairsType` vs `P3_RanksIdxPairsBest` vs `P4_RanksIdxPairsPlay` + `P5_FlushTok0`!
    - B2a Forced-Verb `5/5` xMult Upgrade (`Best move: Sell` -> Turn-2 `4/5` `Best move:` -> 2-turn completion rate & 0% xMult sold!)
    - B2b Forced-Verb Joker Order (`Best move: Swap` vs `Best move: Reorder` -> `% legal` & `% fixes inversion`!)
    - B3  Forced-Verb Rich Reroll (`Best move: Reroll` -> `% legal reroll {}`!)
"""

from __future__ import annotations

import copy
import json
import re
import time
from collections import Counter
from pathlib import Path

from src.analyze_locked_failures import _classify_obs_hand
from src.call_worker import call
from src.flush_twins import (
    CHIPS_ECON_PAD_VAL,
    VAL_XMULT_CLEAN,
    hand_has_flush,
    make_joker_order_shop_obs,
    make_rich_reroll_shop_obs,
)
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import VAL_SEEDS
from src.run_c64_fast_core import (
    is_clean_hc_l2,
    make_midgame_hand_obs,
    make_pairless_flush_or_straight_obs,
    restart_worker_v5,
)
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.twin_factory import (
    VAL_FLAT_JOKERS,
    VAL_PURE_PLUSMULT_JOKERS,
    VAL_PURE_XMULT_JOKERS,
    _mk_joker,
    _rebuild_shop_legal,
)


def _score_play(r: dict, raw: str, forced_gt: str | None = None) -> tuple[bool, bool, bool, str, str | None, list]:
    pr = parse_tool_call(raw, r["pv"], r["legal_actions"], enable_macros=True)
    best_k, best_i = _classify_obs_hand(r["obs"])
    if forced_gt:
        best_k = forced_gt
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
    return pr.legal_ok, exact_t, idx_hit, best_k, pr.tool_name, cards


def _cut_line(txt: str, start: int) -> str:
    return txt[start:].split("\n")[0].strip()


def _run_direct_hand_pipeline(label: str, recs: list[tuple[dict, str | None]], stages: list[tuple[str, int]], show_n: int = 3) -> None:
    cur = [""] * len(recs)
    for st_i, (pfx, max_tok) in enumerate(stages):
        sep = "\n" if st_i > 0 else ""
        items = [
            {"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": cur[i] + sep + pfx}
            for i, (r, _) in enumerate(recs)
        ]
        out = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": max_tok, "batch_size": 12, "items": items}, 180)["result"]["outputs"]
        for i in range(len(recs)):
            start = len(cur[i]) + len(sep)
            ln = _cut_line(out[str(i)], start)
            if not ln or ln == pfx.strip():
                ln = pfx.strip()
            cur[i] = (cur[i] + sep + ln) if cur[i] else ln
    items_tc = [
        {"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": cur[i] + "\n<tool_call>\n"}
        for i, (r, _) in enumerate(recs)
    ]
    out_tc = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 72, "batch_size": 12, "items": items_tc}, 180)["result"]["outputs"]
    n_leg = n_ex = n_idx = 0
    by_type, hit_type = Counter(), Counter()
    for i, (r, fgt) in enumerate(recs):
        raw = out_tc[str(i)][len(cur[i]) + 1:]
        leg, ex, ih, bk, tnm, cards = _score_play(r, raw, forced_gt=fgt)
        by_type[bk] += 1
        if leg: n_leg += 1
        if ex: n_ex += 1; hit_type[bk] += 1
        if ih: n_idx += 1
        if i < show_n:
            print(f"    [{label:20s} #{i}] gt={bk:15s} -> leg={int(leg)} ex={int(ex)} {str(tnm):9s} cards={cards} | {cur[i].replace(chr(10), ' // ')[:105]}", flush=True)
    brk = ", ".join(f"{k}:{hit_type[k]}/{by_type[k]}" for k in sorted(by_type))
    print(f"  >>> [{label:20s}] legal={n_leg}/{len(recs)} | exact={n_ex}/{len(recs)} ({100*n_ex/max(1,len(recs)):.1f}%) | idx_hit={n_idx}/{len(recs)} | [{brk}]", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    uh = Qwen36UnembedHelper()

    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_st_non0 = round_robin_by_seed(val_b["hand_strong_not_first5"], 8)
    va_hc = round_robin_by_seed([r for r in val_b["hand_high_card_has_discards"] if hand_has_flush(r["pv"]) is None], 8)[:6]
    va_pr = round_robin_by_seed([r for r in val_b["hand_pair_has_discards"] if hand_has_flush(r["pv"]) is None], 8)[:4]
    va_sh = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 8)[:8]

    # Build balanced n=12 Strong VAL hand suite: 4 authentic non-0 Pairs/3K/FH + 4 synthetic Flushes + 4 synthetic Straights!
    strong_12: list[tuple[dict, str | None]] = [(r, None) for r in va_st_non0[:4]]
    for k in range(4):
        obs_f, pv_f, lg_f, _ = make_pairless_flush_or_straight_obs(va_hc[k % len(va_hc)], idx=2 * k)
        strong_12.append(({**va_hc[k % len(va_hc)], "obs": obs_f, "pv": pv_f, "legal_actions": lg_f}, "Flush"))
    for k in range(4):
        obs_s, pv_s, lg_s, _ = make_pairless_flush_or_straight_obs(va_hc[k % len(va_hc)], idx=2 * k + 1)
        strong_12.append(({**va_hc[k % len(va_hc)], "obs": obs_s, "pv": pv_s, "legal_actions": lg_s}, "Straight"))

    # Build n=8 `5/5` xMult Shop cases (mix of 1-2 xMult owned + 3-4 flat owned, affordable xMult in shop!)
    bst2 = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
    shop_xm_cases = []
    for i, r in enumerate(va_sh[:8]):
        owned_xm = [VAL_XMULT_CLEAN[(i + 2) % len(VAL_XMULT_CLEAN)]] if (i % 2 == 0) else [VAL_XMULT_CLEAN[(i + 2) % len(VAL_XMULT_CLEAN)], VAL_XMULT_CLEAN[(i + 3) % len(VAL_XMULT_CLEAN)]]
        n_fl = 5 - len(owned_xm)
        owned_fl = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(n_fl)]
        owned = owned_xm + owned_fl if (i % 3 == 0) else (owned_fl[:2] + owned_xm + owned_fl[2:])
        xm_sh = VAL_XMULT_CLEAN[i % len(VAL_XMULT_CLEAN)]
        fl_sh = VAL_FLAT_JOKERS[(i + 6) % len(VAL_FLAT_JOKERS)]
        slot = i % 2
        sh_j = [xm_sh, fl_sh] if slot == 0 else [fl_sh, xm_sh]
        p = copy.deepcopy(r["pv"]); p.setdefault("game", {})["dollars"] = 14; p["game"]["joker_slots"] = 5
        p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned]; p["consumables"] = []
        p.setdefault("shop", {})["jokers"] = [_mk_joker(k, sell_cost=3, cost=6) for k in sh_j]
        p["shop"]["boosters"] = list(bst2); p["shop"]["vouchers"] = []
        lg = _rebuild_shop_legal(p)
        obs = render_player_view(p, lg, enable_macros=True)
        shop_xm_cases.append((i, r, obs, p, lg, owned, set(owned_xm), xm_sh, slot))

    # Build n=8 Joker Order inversion cases (`xMult` LEFT of `+Mult`, adjacent and non-adjacent!)
    order_cases = []
    for i, r in enumerate(va_sh[:8]):
        pm0 = VAL_PURE_PLUSMULT_JOKERS[i % len(VAL_PURE_PLUSMULT_JOKERS)]
        xm0 = VAL_PURE_XMULT_JOKERS[i % len(VAL_PURE_XMULT_JOKERS)]
        pad0 = CHIPS_ECON_PAD_VAL[i % len(CHIPS_ECON_PAD_VAL)]
        pad1 = CHIPS_ECON_PAD_VAL[(i + 1) % len(CHIPS_ECON_PAD_VAL)]
        jks = [xm0, pm0, pad0] if (i % 2 == 0) else [pad0, xm0, pad1, pm0]
        p = copy.deepcopy(r["pv"]); p.setdefault("game", {})["ante"] = 4; p["game"]["dollars"] = 12; p["game"]["joker_slots"] = 5
        p["jokers"] = [_mk_joker(k) for k in jks]; p["consumables"] = []
        p.setdefault("shop", {})["jokers"] = [_mk_joker(VAL_FLAT_JOKERS[5], cost=9), _mk_joker(VAL_FLAT_JOKERS[6], cost=9)]
        p["shop"]["boosters"] = []; p["shop"]["vouchers"] = []
        lg = _rebuild_shop_legal(p)
        obs = render_player_view(p, lg, enable_macros=True)
        order_cases.append((i, r, obs, p, lg, jks, xm0, pm0))

    # =========================================================================
    # PART 1: NATIVE `<think>` MODE ON WORKER V7 (enable_thinking=True, stock!)
    # =========================================================================
    print("\n=== PART 1: NATIVE `<think>` MODE ON WORKER V7 (enable_thinking=True, max_tok=768, B=12) ===", flush=True)
    t_th = time.perf_counter()
    th_items = []
    for i, (r, _) in enumerate(strong_12):
        th_items.append({"id": f"TH_ST_{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
    for i, r in enumerate(va_pr[:4]):
        ov, pv0, lg0 = make_midgame_hand_obs(r, jokers=[], ante=1, hands_left=4, disc_left=4, add_retry_err=False)
        th_items.append({"id": f"TH_1P_{i}", "system_prompt": r["system_prompt"], "user_prompt": ov, "force_prefix": ""})
    for i in range(4):
        _, r, obs, _, _, _, _, _, _ = shop_xm_cases[i]
        th_items.append({"id": f"TH_XM_{i}", "system_prompt": r["system_prompt"], "user_prompt": obs, "force_prefix": ""})
    for i in range(4):
        _, r, obs, _, _, _, _, _ = order_cases[i]
        th_items.append({"id": f"TH_OR_{i}", "system_prompt": r["system_prompt"], "user_prompt": obs, "force_prefix": ""})

    res_th = call({"cmd": "generate_batch", "edit_pts": [], "enable_thinking": True, "max_new_tokens": 768, "batch_size": 12, "items": th_items}, 300)["result"]
    out_th = res_th["outputs"]
    print(f"  [THINK SPEED] 24 items in {time.perf_counter()-t_th:.1f}s (worker {res_th['sec']}s)!", flush=True)

    n_leg = n_ex = n_idx = n_trunc = 0
    by_t, hit_t = Counter(), Counter()
    tok_lens = []
    wait_counts = []
    saved_traces: dict[str, dict] = {}
    WAIT_RE = re.compile(r"(?:\bWait\b|\bAlternatively\b|double[- ]check|re[- ]?check|Let me check)", re.IGNORECASE)
    for i, (r, fgt) in enumerate(strong_12):
        raw = out_th[f"TH_ST_{i}"]
        n_tok = len(uh.tok.encode(raw, add_special_tokens=False))
        tok_lens.append(n_tok)
        th_body = raw.split("</think>")[0] if "</think>" in raw else raw
        n_wait = len(WAIT_RE.findall(th_body))
        wait_counts.append(n_wait)
        if "</think>" not in raw:
            n_trunc += 1
        leg, ex, ih, bk, tnm, cards = _score_play(r, raw, forced_gt=fgt)
        by_t[bk] += 1
        if leg: n_leg += 1
        if ex: n_ex += 1; hit_t[bk] += 1
        if ih: n_idx += 1
        tail = th_body.strip().replace("\n", " // ")[-110:]
        saved_traces[f"TH_ST_{i}"] = {"gt": bk, "tok": n_tok, "closed": "</think>" in raw, "waits": n_wait, "leg": leg, "ex": ex, "tool": tnm, "cards": cards, "raw": raw}
        print(f"    [TH_ST #{i:2d}] gt={bk:15s} tok={n_tok:3d} cl={int('</think>' in raw)} w={n_wait} leg={int(leg)} ex={int(ex)} tool={str(tnm):11s} cards={str(cards):16s} | ..{tail}", flush=True)
    brk = ", ".join(f"{k}:{hit_t[k]}/{by_t[k]}" for k in sorted(by_t))
    med_tok = sorted(tok_lens)[len(tok_lens) // 2]
    print(f"  >>> [THINK STRONG-12] legal={n_leg}/12 | exact={n_ex}/12 ({100*n_ex/12:.1f}%) | idx_hit={n_idx}/12 | trunc={n_trunc}/12 | med_tok={med_tok} avg_tok={sum(tok_lens)/len(tok_lens):.0f} | avg_waits={sum(wait_counts)/len(wait_counts):.1f} | [{brk}]", flush=True)

    for i, r in enumerate(va_pr[:4]):
        ov, pv0, lg0 = make_midgame_hand_obs(r, jokers=[], ante=1, hands_left=4, disc_left=4, add_retry_err=False)
        raw = out_th[f"TH_1P_{i}"]
        pr = parse_tool_call(raw, pv0, lg0, enable_macros=True)
        th_body = raw.split("</think>")[0] if "</think>" in raw else raw
        n_w = len(WAIT_RE.findall(th_body))
        saved_traces[f"TH_1P_{i}"] = {"tok": len(uh.tok.encode(raw, add_special_tokens=False)), "closed": "</think>" in raw, "waits": n_w, "ok": pr.legal_ok, "tool": pr.tool_name, "args": pr.arguments, "raw": raw}
        print(f"    [TH_1PAIR_SB1 #{i}] tok={len(uh.tok.encode(raw, add_special_tokens=False)):3d} cl={int('</think>' in raw)} w={n_w} ok={int(pr.legal_ok)} {str(pr.tool_name):12s} {pr.arguments}", flush=True)
    for i in range(4):
        _, _, _, p, lg, owned, xm_set, xm_sh, _ = shop_xm_cases[i]
        raw = out_th[f"TH_XM_{i}"]
        pr = parse_tool_call(raw, p, lg, enable_macros=True)
        th_body = raw.split("</think>")[0] if "</think>" in raw else raw
        n_w = len(WAIT_RE.findall(th_body))
        sold_k = owned[pr.arguments["index"]] if (pr.legal_ok and pr.tool_name == "sell_card" and isinstance(pr.arguments, dict) and isinstance(pr.arguments.get("index"), int) and 0 <= pr.arguments["index"] < len(owned)) else None
        saved_traces[f"TH_XM_{i}"] = {"xm": xm_sh, "tok": len(uh.tok.encode(raw, add_special_tokens=False)), "closed": "</think>" in raw, "waits": n_w, "ok": pr.legal_ok, "tool": pr.tool_name, "args": pr.arguments, "sold": sold_k, "raw": raw}
        print(f"    [TH_5OF5_XM  #{i}] xm={xm_sh:15s} tok={len(uh.tok.encode(raw, add_special_tokens=False)):3d} cl={int('</think>' in raw)} w={n_w} ok={int(pr.legal_ok)} {str(pr.tool_name):12s} {pr.arguments} sold={sold_k} (is_xm={sold_k in xm_set})", flush=True)
    for i in range(4):
        _, _, _, p, lg, jks, xm0, pm0 = order_cases[i]
        raw = out_th[f"TH_OR_{i}"]
        pr = parse_tool_call(raw, p, lg, enable_macros=True)
        th_body = raw.split("</think>")[0] if "</think>" in raw else raw
        n_w = len(WAIT_RE.findall(th_body))
        saved_traces[f"TH_OR_{i}"] = {"jks": jks, "tok": len(uh.tok.encode(raw, add_special_tokens=False)), "closed": "</think>" in raw, "waits": n_w, "ok": pr.legal_ok, "tool": pr.tool_name, "args": pr.arguments, "raw": raw}
        print(f"    [TH_ORDER    #{i}] jks={jks} tok={len(uh.tok.encode(raw, add_special_tokens=False)):3d} cl={int('</think>' in raw)} w={n_w} ok={int(pr.legal_ok)} {str(pr.tool_name):14s} {pr.arguments}", flush=True)
    tr_out = Path("/content/wsp_work/reports/probe_c74_think_traces.json")
    tr_out.parent.mkdir(parents=True, exist_ok=True)
    tr_out.write_text(json.dumps(saved_traces, indent=2), encoding="utf-8")
    print(f"  [SAVED] Full <think> traces -> {tr_out}", flush=True)

    # =========================================================================
    # PART 2: DIRECT MODE (`enable_thinking=False`) GOAL B1 / B2 / B3 PROBES!
    # =========================================================================
    print("\n=== PART 2A: DIRECT HAND ACCURACY (GOAL B1: `Ranks: [0]` + Plural `Pairs:` + `tok0` `Flush:`) ===", flush=True)
    _run_direct_hand_pipeline("P1_HandPairsType",   strong_12, [("Hand:", 52), ("Pairs:", 26), ("Type:", 12)])
    _run_direct_hand_pipeline("P2_Ranks0PairsType", strong_12, [("Ranks: [0]", 48), ("Pairs:", 26), ("Type:", 12)])
    _run_direct_hand_pipeline("P3_Ranks0PairsBest", strong_12, [("Ranks: [0]", 48), ("Pairs:", 26), ("Best:", 22)])
    _run_direct_hand_pipeline("P4_Ranks0PairsPlay", strong_12, [("Ranks: [0]", 48), ("Pairs:", 26), ("Play: [", 14)])
    _run_direct_hand_pipeline("P5_FlushTok0",       strong_12[4:8], [("Flush:", 36)], show_n=4)

    # Check `Ranks: [0]` -> `Pairs:` clean `None.` rate on HC!
    hc_r1 = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 48, "batch_size": 12, "items": [{"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": "Ranks: [0]"} for i, r in enumerate(va_hc)]}, 120)["result"]["outputs"]
    hc_l1 = [hc_r1[str(i)].split("\n")[0].strip() for i in range(len(va_hc))]
    hc_r2 = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 18, "batch_size": 12, "items": [{"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": hc_l1[i] + "\nPairs:"} for i, r in enumerate(va_hc)]}, 120)["result"]["outputs"]
    hc_l2 = [_cut_line(hc_r2[str(i)], len(hc_l1[i]) + 1) for i in range(len(va_hc))]
    print(f"  >>> [HC `Ranks:[0] -> Pairs:`] clean_None={sum(is_clean_hc_l2(x) for x in hc_l2)}/{len(hc_l2)} | samples={hc_l2[:4]}", flush=True)

    print("\n=== PART 2B: FORCED-VERB `5/5` XMULT UPGRADE (B2a) + JOKER ORDER (B2b) + RICH REROLL (B3) ===", flush=True)
    # B2a Turn 1: Force `Best move: Sell` -> `\n<tool_call>\n`
    b2a_l1 = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 24, "batch_size": 12, "items": [{"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": obs, "force_prefix": "Best move: Sell"} for i, r, obs, *_ in shop_xm_cases]}, 120)["result"]["outputs"]
    b2a_cl = [b2a_l1[str(i)].split("\n")[0].strip() for i in range(len(shop_xm_cases))]
    b2a_tc = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 64, "batch_size": 12, "items": [{"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": obs, "force_prefix": b2a_cl[i] + "\n<tool_call>\n"} for i, r, obs, *_ in shop_xm_cases]}, 120)["result"]["outputs"]

    t2_items, t2_meta = [], []
    n_sell_leg = n_flat_sold = n_xm_sold = 0
    for i, r, obs, p, lg, owned, xm_set, xm_sh, slot in shop_xm_cases:
        raw = b2a_tc[str(i)][len(b2a_cl[i]) + 1:]
        pr = parse_tool_call(raw, p, lg, enable_macros=True)
        idx_s = (pr.arguments or {}).get("index") if (pr.legal_ok and pr.tool_name == "sell_card" and isinstance(pr.arguments, dict)) else None
        sold_k = owned[idx_s] if (isinstance(idx_s, int) and 0 <= idx_s < len(owned)) else None
        if pr.legal_ok and pr.tool_name == "sell_card":
            n_sell_leg += 1
            if sold_k in xm_set: n_xm_sold += 1
            else: n_flat_sold += 1
            # Construct Turn-2 4/5 obs after selling `idx_s`!
            p2 = copy.deepcopy(p)
            p2["jokers"].pop(idx_s)
            p2["game"]["dollars"] = int(p2["game"]["dollars"]) + 2
            lg2 = _rebuild_shop_legal(p2)
            obs2 = render_player_view(p2, lg2, enable_macros=True)
            t2_items.append({"id": f"T2_{i}", "system_prompt": r["system_prompt"], "user_prompt": obs2, "force_prefix": "Best move:"})
            t2_meta.append((i, r, obs2, p2, lg2, slot, xm_sh))
        if i < 4:
            print(f"    [B2a T1 #{i}] ok={int(pr.legal_ok)} {str(pr.tool_name):10s} {pr.arguments} sold={sold_k} (flat={sold_k is not None and sold_k not in xm_set}) | {b2a_cl[i][:65]}", flush=True)
    # Turn-2 completion: Best move: -> \n<tool_call>\n
    n_t2_xm = 0
    if t2_items:
        t2_l1 = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 24, "batch_size": 12, "items": t2_items}, 120)["result"]["outputs"]
        t2_cl = {k: v.split("\n")[0].strip() for k, v in t2_l1.items()}
        t2_tc = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 64, "batch_size": 12, "items": [{"id": f"T2_{i}", "system_prompt": r["system_prompt"], "user_prompt": obs2, "force_prefix": t2_cl[f"T2_{i}"] + "\n<tool_call>\n"} for i, r, obs2, *_ in t2_meta]}, 120)["result"]["outputs"]
        for i, r, obs2, p2, lg2, slot, xm_sh in t2_meta:
            raw2 = t2_tc[f"T2_{i}"][len(t2_cl[f"T2_{i}"]) + 1:]
            pr2 = parse_tool_call(raw2, p2, lg2, enable_macros=True)
            hit_xm = bool(pr2.legal_ok and pr2.tool_name == "buy_card" and (pr2.arguments or {}).get("index") == slot)
            if hit_xm: n_t2_xm += 1
            if i < 4:
                print(f"    [B2a T2 #{i}] xm_slot={slot} ({xm_sh}) -> ok={int(pr2.legal_ok)} {str(pr2.tool_name):10s} {pr2.arguments} hit_xm={int(hit_xm)} | {t2_cl[f'T2_{i}'][:55]}", flush=True)
    print(f"  >>> [B2a 5/5->4/5 UPGRADE] T1_legal_sell={n_sell_leg}/8 | flat_sold={n_flat_sold}/8 (xm_sold={n_xm_sold}) | T2_bought_xMult={n_t2_xm}/8!", flush=True)

    # B2b: `Best move: Swap` vs `Best move: Reorder`
    for verb in ("Swap", "Reorder"):
        v_l1 = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 24, "batch_size": 12, "items": [{"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": obs, "force_prefix": f"Best move: {verb}"} for i, r, obs, *_ in order_cases]}, 120)["result"]["outputs"]
        v_cl = [v_l1[str(i)].split("\n")[0].strip() for i in range(len(order_cases))]
        v_tc = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 64, "batch_size": 12, "items": [{"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": obs, "force_prefix": v_cl[i] + "\n<tool_call>\n"} for i, r, obs, *_ in order_cases]}, 120)["result"]["outputs"]
        n_ol = n_fix = 0
        for i, r, obs, p, lg, jks, xm0, pm0 in order_cases:
            raw = v_tc[str(i)][len(v_cl[i]) + 1:]
            pr = parse_tool_call(raw, p, lg, enable_macros=True)
            fixed = False
            if pr.legal_ok:
                n_ol += 1
                new_j = list(jks)
                if pr.tool_name == "swap_joker" and isinstance(pr.arguments, dict):
                    idx = pr.arguments.get("index"); d = pr.arguments.get("direction")
                    if isinstance(idx, int) and d == "right" and 0 <= idx < len(new_j) - 1:
                        new_j[idx], new_j[idx + 1] = new_j[idx + 1], new_j[idx]
                    elif isinstance(idx, int) and d == "left" and 1 <= idx < len(new_j):
                        new_j[idx], new_j[idx - 1] = new_j[idx - 1], new_j[idx]
                elif pr.tool_name == "reorder_jokers" and isinstance(pr.arguments, dict):
                    ord_l = pr.arguments.get("order")
                    if isinstance(ord_l, list) and sorted(ord_l) == list(range(len(new_j))):
                        new_j = [new_j[k] for k in ord_l]
                if new_j.index(pm0) < new_j.index(xm0):
                    fixed = True; n_fix += 1
            if i < 3:
                print(f"    [B2b {verb:7s} #{i}] ok={int(pr.legal_ok)} fix={int(fixed)} {str(pr.tool_name):14s} {str(pr.arguments)[:26]} | {v_cl[i][:55]}", flush=True)
        print(f"  >>> [B2b Best move: {verb:7s}] legal={n_ol}/8 | fixes_inversion={n_fix}/8!", flush=True)

    # B3: `Best move: Reroll` on $40 5/5 dud shops
    b3_cases = []
    for i, r in enumerate(va_sh[:6]):
        j5 = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(5)]
        sh2 = [VAL_FLAT_JOKERS[(i + 5) % len(VAL_FLAT_JOKERS)], VAL_FLAT_JOKERS[(i + 6) % len(VAL_FLAT_JOKERS)]]
        p = copy.deepcopy(r["pv"]); p.setdefault("game", {})["ante"] = 5; p["game"]["dollars"] = 40; p["game"]["joker_slots"] = 5
        p["jokers"] = [_mk_joker(k) for k in j5]; p["consumables"] = []
        p.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=5), _mk_joker(sh2[1], cost=5)]
        p["shop"]["boosters"] = list(bst2); p["shop"]["vouchers"] = []
        lg = _rebuild_shop_legal(p)
        b3_cases.append((r, render_player_view(p, lg, enable_macros=True), p, lg))
    b3_l1 = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 18, "batch_size": 12, "items": [{"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": obs, "force_prefix": "Best move: Reroll"} for i, (r, obs, _, _) in enumerate(b3_cases)]}, 120)["result"]["outputs"]
    b3_cl = [b3_l1[str(i)].split("\n")[0].strip() for i in range(len(b3_cases))]
    b3_tc = call({"cmd": "generate_batch", "edit_pts": [], "max_new_tokens": 48, "batch_size": 12, "items": [{"id": str(i), "system_prompt": r["system_prompt"], "user_prompt": obs, "force_prefix": b3_cl[i] + "\n<tool_call>\n"} for i, (r, obs, _, _) in enumerate(b3_cases)]}, 120)["result"]["outputs"]
    n_rr = sum(1 for i, (_, _, p, lg) in enumerate(b3_cases) if (lambda pr: pr.legal_ok and pr.tool_name == "reroll")(parse_tool_call(b3_tc[str(i)][len(b3_cl[i]) + 1:], p, lg, enable_macros=True)))
    print(f"  >>> [B3 Best move: Reroll] legal_reroll={n_rr}/{len(b3_cases)} | sample={b3_cl[0][:60]}", flush=True)
    print(f"\n=== PROBE C74 TOTAL ELAPSED: {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
