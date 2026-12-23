"""Fixes the atype 5/6/7/19/20/21 label mapping in our saved JSONs and recomputes exact
Shop, Pack, and Rule Fidelity metrics from rollout_decisions.json.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

OUT_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\exp12_analysis")

TRUE_ACTION_NAMES = [
    "PlayHand", "Discard", "SelectBlind", "SkipBlind", "CashOut",
    "Reroll", "NextRound", "SkipPack", "BuyCard", "SellJoker",
    "SellConsumable", "UseConsumable", "RedeemVoucher", "OpenBooster",
    "PickPackCard", "SwapJokersLeft", "SwapJokersRight", "SwapHandLeft",
    "SwapHandRight", "SortRank", "SortSuit", "RerollBoss", "BuyAndUse",
    "SwapBuyJoker",
]

# Old mislabeling in rollout_decisions.json:
# 5 was labeled NextRound (actually Reroll)
# 6 was labeled Reroll (actually NextRound)
# 7 was labeled SortHand (actually SkipPack)
# 19 was labeled SkipPack (actually SortRank)
# 20 was labeled "20" (actually SortSuit)
REMAP = {
    "NextRound": "Reroll",
    "Reroll": "NextRound",
    "SortHand": "SkipPack",
    "SkipPack": "SortRank",
    "20": "SortSuit",
}


def remap_name(name: str) -> str:
    return REMAP.get(name, name)


def main():
    # 1. Fix static_weights.json act_type_bias labels
    with open(OUT_DIR / "static_weights.json", "r", encoding="utf-8") as f:
        sw = json.load(f)
    old_b = sw["act_type_bias"]
    new_b = {}
    for k, v in old_b.items():
        if k == "Unused21":
            new_b["RerollBoss"] = v
        elif k == "SelectPackTarget":
            new_b["SortSuit"] = v
        else:
            new_b[remap_name(k)] = v
    sw["act_type_bias"] = new_b
    with open(OUT_DIR / "static_weights.json", "w", encoding="utf-8") as f:
        json.dump(sw, f, indent=2)

    # 2. Fix counterfactuals_corrected.json (swap p_next_round <-> p_reroll because 5=Reroll, 6=NextRound)
    with open(OUT_DIR / "counterfactuals_corrected.json", "r", encoding="utf-8") as f:
        cf = json.load(f)
    for row in cf["shop_money_sweep_corrected"]:
        row["p_next_round"], row["p_reroll"] = row["p_reroll"], row["p_next_round"]
    with open(OUT_DIR / "counterfactuals_corrected.json", "w", encoding="utf-8") as f:
        json.dump(cf, f, indent=2)

    # 3. Recompute exact Shop & SelectingHand & Rule Fidelity from rollout_decisions.json
    with open(OUT_DIR / "rollout_decisions.json", "r", encoding="utf-8") as f:
        logs = json.load(f)

    train_seeds = set(range(3_000_000, 3_000_040))
    test_seeds = set(range(3_000_040, 3_000_060))

    # Remap shop chosen_atype
    shop = logs["shop"]
    for r in shop:
        r["true_atype"] = remap_name(r["chosen_atype"])

    sp_counts = Counter(r["true_atype"] for r in shop)
    rerolls = [r for r in shop if r["true_atype"] == "Reroll"]
    next_rounds = [r for r in shop if r["true_atype"] == "NextRound"]
    rr_keep_25 = float(np.mean([(r["dollars"] - r["reroll_cost"]) >= 25 for r in rerolls])) if rerolls else 0.0
    rr_keep_20 = float(np.mean([(r["dollars"] - r["reroll_cost"]) >= 20 for r in rerolls])) if rerolls else 0.0
    rr_med_dol = float(np.median([r["dollars"] for r in rerolls])) if rerolls else 0.0
    nr_med_dol = float(np.median([r["dollars"] for r in next_rounds])) if next_rounds else 0.0
    nr_mean_dol = float(np.mean([r["dollars"] for r in next_rounds])) if next_rounds else 0.0
    rr_mean_dol = float(np.mean([r["dollars"] for r in rerolls])) if rerolls else 0.0

    # Shop action mix by dollars (TRUE labels!)
    coarse_map = {
        "NextRound": 0,
        "Reroll": 1,
        "OpenBooster": 2,
        "BuyCard": 3,
        "BuyAndUse": 3,
        "SwapBuyJoker": 3,
    }
    sp_cnames = ["NextRound", "Reroll", "OpenBooster", "Buy/SwapBuy"]
    sp_coarse = [r for r in shop if r["true_atype"] in coarse_map]

    shop_by_dollars = {}
    for label, lo, hi in [("$0-9", 0, 9), ("$10-19", 10, 19), ("$20-24", 20, 24), ("$25-29", 25, 29), ("$30-39", 30, 39), ("$40+", 40, 9999)]:
        sub = [r for r in sp_coarse if lo <= r["dollars"] <= hi]
        cnt = Counter(sp_cnames[coarse_map[r["true_atype"]]] for r in sub)
        tot = max(1, len(sub))
        shop_by_dollars[label] = {
            "n": len(sub),
            **{k: round(cnt[k] / tot, 3) for k in sp_cnames},
        }

    # Evaluate refined symbolic shop rule on test_seeds (using TRUE labels!)
    sp_test = [r for r in sp_coarse if r["seed"] in test_seeds]
    ys_te = np.array([coarse_map[r["true_atype"]] for r in sp_test], dtype=np.int64)

    # Refined symbolic rule extracted from exp12:
    # 1. If can_open_pack and dollars >= 25 (or ante <= 2 and dollars >= 8) -> OpenBooster
    # 2. Elif can_buy_xmult or (can_buy_joker and n_jokers < joker_limit and dollars >= 10) -> Buy/SwapBuy
    # 3. Elif dollars >= 30 and (dollars - reroll_cost) >= 25 -> Reroll
    # 4. Else -> NextRound
    sym_preds = []
    for r in sp_test:
        if r["can_open_pack"] == 1 and (r["dollars"] >= 22 or (r["ante"] <= 2 and r["dollars"] >= 8)):
            sym_preds.append(2)
        elif r["can_buy_xmult"] == 1 or (r["can_buy_joker"] == 1 and r["n_jokers"] < r["joker_limit"] and r["dollars"] >= 8):
            sym_preds.append(3)
        elif r["dollars"] - r["reroll_cost"] >= 25:
            sym_preds.append(1)
        else:
            sym_preds.append(0)
    sym_shop_acc = float(np.mean(np.array(sym_preds) == ys_te))

    # Also evaluate pure 2-class Shop Econ rule: Reroll vs NextRound (when both were chosen)
    rr_nr_test = [r for r in sp_test if r["true_atype"] in ("Reroll", "NextRound")]
    rr_nr_y = np.array([1 if r["true_atype"] == "Reroll" else 0 for r in rr_nr_test])
    # Rule: Reroll iff (dollars - reroll_cost >= 25)
    rr_nr_pred25 = np.array([1 if (r["dollars"] - r["reroll_cost"] >= 25) else 0 for r in rr_nr_test])
    rr_nr_pred20 = np.array([1 if (r["dollars"] - r["reroll_cost"] >= 20) else 0 for r in rr_nr_test])
    rr_nr_acc25 = float(np.mean(rr_nr_pred25 == rr_nr_y))
    rr_nr_acc20 = float(np.mean(rr_nr_pred20 == rr_nr_y))

    # Update rule_fidelity.json
    with open(OUT_DIR / "rule_fidelity.json", "r", encoding="utf-8") as f:
        rf = json.load(f)
    rf["shop_coarse_action"]["symbolic_rule_fidelity_corrected"] = round(sym_shop_acc, 4)
    rf["shop_coarse_action"]["shop_by_dollars_corrected"] = shop_by_dollars
    rf["shop_reroll_vs_nextround"] = {
        "test_n": len(rr_nr_test),
        "rule_keep_25_fidelity": round(rr_nr_acc25, 4),
        "rule_keep_20_fidelity": round(rr_nr_acc20, 4),
        "reroll_median_dollars": rr_med_dol,
        "reroll_mean_dollars": round(rr_mean_dol, 2),
        "reroll_keeps_25_rate": round(rr_keep_25, 4),
        "reroll_keeps_20_rate": round(rr_keep_20, 4),
        "next_round_median_dollars": nr_med_dol,
        "next_round_mean_dollars": round(nr_mean_dol, 2),
        "true_shop_action_counts": dict(sp_counts),
    }
    with open(OUT_DIR / "rule_fidelity.json", "w", encoding="utf-8") as f:
        json.dump(rf, f, indent=2)

    print("=== VERIFIED TRUE SHOP ECON STATS ===")
    print(f"Reroll (n={len(rerolls)}): median=${rr_med_dol:.1f}, mean=${rr_mean_dol:.1f}, keeps >=$25: {100*rr_keep_25:.1f}%, keeps >=$20: {100*rr_keep_20:.1f}%")
    print(f"NextRound (n={len(next_rounds)}): median=${nr_med_dol:.1f}, mean=${nr_mean_dol:.1f}")
    print(f"Reroll vs NextRound symbolic rule (dollars - rr_cost >= 25) test fidelity: {100*rr_nr_acc25:.1f}% (n={len(rr_nr_test)})")
    print(f"Reroll vs NextRound symbolic rule (dollars - rr_cost >= 20) test fidelity: {100*rr_nr_acc20:.1f}%")
    print(f"4-class Shop symbolic rule test fidelity: {100*sym_shop_acc:.1f}% (DT3=51.4%, DT5=54.1%, maj=29.6%)")
    print("\nTrue Shop Action Mix by Dollars:")
    for k, v in shop_by_dollars.items():
        print(f"  {k:8s} (n={v['n']:4d}): Next={v['NextRound']:.3f}  Reroll={v['Reroll']:.3f}  Pack={v['OpenBooster']:.3f}  Buy={v['Buy/SwapBuy']:.3f}")

    print("\nVerified Corrected Money Sweep:")
    for r in cf["shop_money_sweep_corrected"]:
        print(f"  ${r['dollars']:3d}: V={r['mean_v']:6.3f}  P(Next)={r['p_next_round']:.3f}  P(Reroll)={r['p_reroll']:.3f}  P(Buy)={r['p_buy_card']:.3f}  P(Pack)={r['p_open_pack']:.3f}")


if __name__ == "__main__":
    main()
