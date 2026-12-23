"""Generate 244 diverse, verified DrSpectred Dual-Track curriculum snapshots -> data/archetype_snaps_v9.json.

Includes all proven v8.3 B1-B5 & G1-G2 SELECTING_HAND snaps (156) PLUS 4 new DrSpectred v9 bridges:
  - D1 (24 snaps, Ante 2-5 SHOP): Econ + S-tier Voucher + Arcana/Standard Packs + Blue/Purple Seals
  - V1 (24 snaps, Ante 6-8 SELECTING_HAND): Killer-Boss Survival (Violet Vessel, Needle, Plant, Verdant Leaf, Crimson Heart)
  - I1 (20 snaps, Ante 8-12 SELECTING_HAND): DrSpectred Idol + Sock & Buskin + Blueprint + Golden Ticket Flush Five (e15-e40!)
  - P1 (20 snaps, Ante 7-11 SHOP): High-Bankroll Shop Pivot (Blueprint/Baron/Mime/DNA/Hologram/Photo in shop!)
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from jackdaw import _core
from jackdaw.core import Game
from jackdaw.engine.actions import CashOut, NextRound, PlayHand, SelectBlind


def _make_base_shop(seed_str: str) -> Game:
    g = Game.new("b_red", 1, seed_str)
    g.step(SelectBlind())
    g.debug_set(chips=1000)
    g.step(PlayHand(card_indices=(0,)))
    if g.phase.name == "ROUND_EVAL":
        g.step(CashOut())
    return g


def _finalize_selecting_hand(
    g: Game,
    ante: int,
    hand_levels: dict[str, tuple[int, int, int]],
    keep_non_target: int,
    target_ranks: set[str],
    *,
    won_flag: bool = False,
    boss_key: str | None = None,
    target_suits: set[str] | None = None,
) -> str:
    g.step(NextRound())
    d = json.loads(g._g.snapshot())
    d["round_resets"]["ante"] = ante
    d["round_resets"]["blind_ante"] = ante
    if boss_key is not None:
        d["game"]["blind_on_deck"] = "Boss"
        d["round_resets"]["blind_choices"]["Boss"] = boss_key
        d["round_resets"]["blind_states"] = {"Small": "Defeated", "Big": "Defeated", "Boss": "Select"}
    else:
        d["game"]["blind_on_deck"] = "Small"
        d["round_resets"]["blind_states"] = {"Small": "Select", "Big": "Upcoming", "Boss": "Upcoming"}
    if target_suits is not None and "Spades" in target_suits:
        d["current_round"]["idol_card"] = {"id": 13, "rank": "King", "suit": "Spades"}
        d["current_round"]["mail_card"] = {"id": 13, "rank": "King"}
    if won_flag:
        d["run"]["won"] = True
    for hname, (lvl, chips, mult) in hand_levels.items():
        if hname in d["hands"]:
            d["hands"][hname]["level"] = lvl
            d["hands"][hname]["chips"] = chips
            d["hands"][hname]["mult"] = mult
    deck = d["areas"]["deck"]
    tgt = [
        c
        for c in deck
        if (c["base"]["value"] in target_ranks and (target_suits is None or c["base"]["suit"] in target_suits))
        or c.get("seal")
        or c.get("center") != "c_base"
    ]
    other = [c for c in deck if c not in tgt]
    d["areas"]["deck"] = tgt + other[:keep_non_target]
    g2 = Game(_core.Game.from_snapshot(json.dumps(d)))
    g2.step(SelectBlind())
    assert g2.phase.name == "SELECTING_HAND", f"Expected SELECTING_HAND, got {g2.phase.name}"
    if boss_key is not None:
        assert g2.blind.key == boss_key, f"Expected blind {boss_key}, got {g2.blind.key}"
    return g2._g.snapshot()


_CARD_TEMPLATE_CACHE: dict[str, dict] = {}


def _make_card_dict(center_key: str) -> dict:
    if center_key not in _CARD_TEMPLATE_CACHE:
        gt = Game.new("b_red", 1, "TMPLV9")
        gt.debug_add(center_key)
        td = json.loads(gt._g.snapshot())
        _CARD_TEMPLATE_CACHE[center_key] = td["areas"]["jokers"][-1]
    return json.loads(json.dumps(_CARD_TEMPLATE_CACHE[center_key]))


def _make_shop_with_voucher(seed_prefix: str, wanted_vouchers: set[str], start_idx: int = 0) -> tuple[Game, str, int]:
    """Find a natural Shop 1 whose natively-rolled voucher is in wanted_vouchers (zero hand-edited voucher ability!)."""
    k = start_idx
    while True:
        g = _make_base_shop(f"{seed_prefix}_{k:04d}")
        vs = getattr(g, "shop_vouchers", [])
        if vs and vs[0].key in wanted_vouchers:
            return g, vs[0].key, k + 1
        k += 1


def _finalize_shop(
    g: Game,
    ante: int,
    hand_levels: dict[str, tuple[int, int, int]],
    keep_non_target: int,
    target_ranks: set[str],
    *,
    won_flag: bool = False,
) -> str:
    d = json.loads(g._g.snapshot())
    d["round_resets"]["ante"] = ante
    d["round_resets"]["blind_ante"] = ante
    if won_flag:
        d["run"]["won"] = True
    for hname, (lvl, chips, mult) in hand_levels.items():
        if hname in d["hands"]:
            d["hands"][hname]["level"] = lvl
            d["hands"][hname]["chips"] = chips
            d["hands"][hname]["mult"] = mult
    deck = d["areas"]["deck"]
    tgt = [c for c in deck if c["base"]["value"] in target_ranks or c.get("seal") or c.get("center") != "c_base"]
    other = [c for c in deck if c not in tgt]
    d["areas"]["deck"] = tgt + other[:keep_non_target]
    g2 = Game(_core.Game.from_snapshot(json.dumps(d)))
    assert g2.phase.name == "SHOP", f"Expected SHOP, got {g2.phase.name}"
    return g2._g.snapshot()


def main() -> None:
    rng = random.Random(20261209)
    base_snaps = json.loads(Path("data/archetype_snaps_v83.json").read_text())
    suits = ["S", "H", "D", "C"]
    new_snaps: list[dict[str, object]] = []

    # 1. Stage D1 (24 snaps, Ante 2-5 SHOP): Econ + Natively-Rolled S-tier Voucher + Arcana/Standard Packs + Blue/Purple Seals
    s_vouchers = {
        "v_grabber", "v_overstock_norm", "v_clearance_sale", "v_seed_money",
        "v_paint_brush", "v_directors_cut", "v_wasteful", "v_reroll_surplus",
        "v_tarot_merchant", "v_crystal_ball", "v_hieroglyph", "v_blank",
    }
    seed_cursor = 0
    for i in range(24):
        g, vk, seed_cursor = _make_shop_with_voucher("V9_D1", s_vouchers, seed_cursor)
        ante = 2 + (i % 4)  # Antes 2, 3, 4, 5
        econ = rng.choice(["j_mail", "j_trading", "j_golden", "j_ticket", "j_rocket"])
        scale = rng.choice(["j_red_card", "j_ride_the_bus", "j_supernova", "j_green_joker", "j_hologram"])
        for jk in [scale, econ, "j_hanging_chad"]:
            g.debug_add(jk)
        if i % 2 == 0:
            g.debug_add("j_photograph")
        g.debug_add("S_K", seal="Blue")
        g.debug_add("H_K", seal="Purple")
        g.debug_add("S_Q", enhancement="m_gold", seal="Red")
        g.debug_add("D_K", enhancement="m_steel")
        g.debug_set(money=38 + (i % 5) * 10)
        hl = {"Pair": (4 + ante // 2, 55 + 15 * ante, 5 + ante), "High Card": (3, 25, 3)}
        snap_s = _finalize_shop(g, ante, hl, 36, {"King", "Queen"})
        # Live-verify RedeemVoucher executes cleanly in Rust!
        g_test = Game(_core.Game.from_snapshot(snap_s))
        rv_acts = [a for a in g_test.legal_actions() if type(a).__name__ == "RedeemVoucher"]
        assert rv_acts, f"No RedeemVoucher legal in D1#{i} (v={vk}, ${g_test.dollars})"
        g_test.step(rv_acts[0])
        new_snaps.append({"stage": "D1", "ante": ante, "snap": snap_s})

    # 2. Stage V1 (24 snaps, Ante 6-8 SELECTING_HAND): Killer-Boss Survival
    killer_bosses = [
        ("bl_final_vessel", 8),
        ("bl_final_vessel", 8),
        ("bl_final_heart", 8),
        ("bl_final_leaf", 8),
        ("bl_needle", 6),
        ("bl_plant", 7),
    ]
    for i in range(24):
        boss_key, ante = killer_bosses[i % len(killer_bosses)]
        g = _make_base_shop(f"V9_V1_{i:03d}")
        if boss_key == "bl_plant":
            # Non-face scaling + Glass/Steel non-face cards to beat The Plant cleanly!
            for jk in ["j_blueprint", "j_hologram", "j_constellation", "j_supernova", "j_square"]:
                g.debug_add(jk)
            for k in range(4):
                g.debug_add(f"{suits[k%4]}_A", enhancement="m_glass", seal="Red")
                g.debug_add(f"{suits[k%4]}_9", enhancement="m_steel")
        else:
            for jk in ["j_blueprint", "j_hanging_chad", "j_photograph", "j_hologram", "j_golden"]:
                g.debug_add(jk)
            for k in range(5):
                g.debug_add(f"{suits[k%4]}_K", enhancement="m_glass", seal="Red")
            for k in range(4):
                g.debug_add(f"{suits[k%4]}_Q", enhancement="m_steel", seal="Blue")
        g.debug_set(money=45 + (i % 4) * 15)
        hl = {"Pair": (10, 145, 11), "High Card": (8, 75, 8), "Two Pair": (8, 160, 9), "Flush": (6, 125, 14)}
        new_snaps.append(
            {
                "stage": "V1",
                "ante": ante,
                "snap": _finalize_selecting_hand(g, ante, hl, 22, {"King", "Queen", "Ace"}, boss_key=boss_key),
            }
        )

    # 3. Stage I1 (20 snaps, Ante 8-12 SELECTING_HAND): DrSpectred Idol + Sock & Buskin + Blueprint + Ticket Flush Five (e15-e40!)
    for i in range(20):
        g = _make_base_shop(f"V9_I1_{i:03d}")
        ante = 8 + (i % 5)  # Antes 8..12
        fifth = "j_ticket" if i % 2 == 0 else "j_brainstorm"
        for jk in ["j_blueprint", "j_idol", "j_sock_and_buskin", "j_blueprint", fifth]:
            g.debug_add(jk)
        if i % 3 == 0:
            g.debug_add("j_mail", edition="negative")
        # 100% King of Spades (Red Seal Gold & Glass) so The Idol ALWAYS locks onto King of Spades!
        for k in range(18):
            g.debug_add("S_K", enhancement="m_glass" if k < 10 else "m_gold", seal="Red")
        for k in range(3):
            g.debug_add("S_K", enhancement="m_gold", seal="Purple")
        g.debug_set(money=150 + (i % 5) * 40)
        hl = {"Flush Five": (14, 660, 50), "Five of a Kind": (10, 390, 34), "Four of a Kind": (10, 330, 34)}
        new_snaps.append(
            {
                "stage": "I1",
                "ante": ante,
                "snap": _finalize_selecting_hand(
                    g, ante, hl, 0, {"King"}, target_suits={"Spades"}, won_flag=(ante >= 9)
                ),
            }
        )

    # 4. Stage P1 (20 snaps, Ante 7-11 SHOP): High-Bankroll Shop Pivot with S-tier Endless Jokers right in Shop!
    shop_targets = [
        ("j_blueprint", "j_baron"),
        ("j_baron", "j_mime"),
        ("j_blueprint", "j_dna"),
        ("j_hologram", "j_photograph"),
        ("j_sock_and_buskin", "j_idol"),
    ]
    p1_cursor = 0
    for i in range(20):
        g, vk, p1_cursor = _make_shop_with_voucher("V9_P1", s_vouchers, p1_cursor)
        ante = 7 + (i % 5)
        for jk in ["j_supernova", "j_hanging_chad", "j_mail", "j_raised_fist", "j_golden"]:
            g.debug_add(jk)
        for k in range(12):
            g.debug_add(f"{suits[k%4]}_K", enhancement="m_steel" if k < 6 else "m_gold", seal="Red")
        for k in range(3):
            g.debug_add(f"{suits[k%4]}_K", seal="Blue")
        g.debug_set(money=120 + (i % 5) * 25)
        hl = {"High Card": (10, 95, 10), "Pair": (10, 145, 11)}
        snap_s = _finalize_shop(g, ante, hl, 14, {"King"}, won_flag=(ante >= 9))
        # Inject target S-tier jokers into shop_jokers slots!
        d = json.loads(snap_s)
        t1, t2 = shop_targets[i % len(shop_targets)]
        sj = d["areas"].get("shop_jokers", [])
        if len(sj) >= 1:
            sid0 = sj[0].get("sort_id", 9001)
            sj[0] = _make_card_dict(t1)
            sj[0]["sort_id"] = sid0
        if len(sj) >= 2:
            sid1 = sj[1].get("sort_id", 9002)
            sj[1] = _make_card_dict(t2)
            sj[1]["sort_id"] = sid1
        final_p1 = json.dumps(d)
        g_chk = Game(_core.Game.from_snapshot(final_p1))
        assert g_chk.phase.name == "SHOP"
        # Live-verify RedeemVoucher AND SellJoker+BuyCard execute cleanly in Rust!
        rv_acts = [a for a in g_chk.legal_actions() if type(a).__name__ == "RedeemVoucher"]
        assert rv_acts, f"No RedeemVoucher legal in P1#{i}"
        g_chk.step(rv_acts[0])
        sj_acts = [a for a in g_chk.legal_actions() if "Sell" in type(a).__name__]
        if sj_acts:
            g_chk.step(sj_acts[-1])
        bc_acts = [a for a in g_chk.legal_actions() if type(a).__name__ == "BuyCard"]
        assert bc_acts, f"No BuyCard legal in P1#{i}"
        g_chk.step(bc_acts[0])
        new_snaps.append({"stage": "P1", "ante": ante, "snap": final_p1})

    all_snaps = base_snaps + new_snaps
    out_path = Path("data/archetype_snaps_v9.json")
    out_path.write_text(json.dumps(all_snaps) + "\n")
    print(f"Generated & verified {len(all_snaps)} total snapshots ({len(new_snaps)} new DrSpectred v9) -> {out_path} ({out_path.stat().st_size/1e6:.2f} MB)")

    # Quick preview check on I1 and V1
    for st in ("I1", "V1"):
        item = next(x for x in new_snaps if x["stage"] == st)
        g = Game(_core.Game.from_snapshot(item["snap"]))
        hand = list(g.hand)
        idx = list(range(min(5, len(hand))))
        sc = g.preview_play(idx).total
        l10 = math.log10(max(1.0, sc)) if math.isfinite(sc) else 308.0
        print(f"  Sanity {st} (A{item['ante']}, blind={g.blind.key}, hand={len(hand)}): jokers={[j.key for j in g.jokers]} -> 5-card score = {sc:.3e} (10^{l10:.2f})")
    p1 = next(x for x in new_snaps if x["stage"] == "P1")
    gp1 = Game(_core.Game.from_snapshot(p1["snap"]))
    print(f"  Sanity P1 (A{p1['ante']} SHOP, ${gp1.dollars}): shop_jokers={[c.key for c in gp1.shop_jokers]} voucher={[v.key for v in gp1.shop_vouchers]}")


if __name__ == "__main__":
    main()
