"""Generate 140 diverse, playable staged Endgame-Archetype curriculum snapshots (data/archetype_snaps.json).

CRITICAL FIX (v8.2): Every snapshot starts in BLIND_SELECT (right BEFORE playing a blind,
NOT in Shop!) so Ambition MUST play at least one full round holding Baron+Mime+Blueprint or
Chad+Photo+Glass and experience 1e8 -> 1e18 -> 1e35+ scoring FIRSTHAND before visiting Shop!

Stages:
  - B1 (Ante 4-5, 24 snaps): Early Baron + Hanging Chad + Econ + 8 Red-Seal/Steel/Gold Kings & Queens
  - B2 (Ante 7-8, 24 snaps): Blueprint + Baron + Mime + DNA/Chad + 14 Red-Seal/Steel Kings
  - B3 (Ante 10-12, 24 snaps): 2x Blueprint/Brainstorm + Baron + Mime + Mime/DNA + 24 Red-Seal Steel Kings
  - B4 (Ante 13-15, 20 snaps): Mega-Endless (3x Blueprint/Brainstorm + Baron + Mime + Negative Troubadour/DNA + 28 Red-Seal Steel Kings, e25-e50+ potential!)
  - G1 (Ante 4-5, 24 snaps): Hanging Chad + Photograph + Econ + 6 Red-Seal Glass/Steel Faces
  - G2 (Ante 7-11, 24 snaps): Blueprint + Hanging Chad + Photograph + Sock & Buskin + Dusk/Triboulet + 18 Red-Seal Glass/Steel Faces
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


def _finalize_blind_select_snapshot(
    g: Game,
    ante: int,
    hand_levels: dict[str, tuple[int, int, int]],
    keep_non_target: int,
    target_ranks: set[str],
    won_flag: bool = False,
    extra_hand_size: int = 0,
) -> str:
    # Step NextRound FIRST so we land cleanly in BLIND_SELECT (no Shop before playing!)
    g.step(NextRound())
    d = json.loads(g._g.snapshot())
    d["round_resets"]["ante"] = ante
    d["round_resets"]["blind_ante"] = ante
    d["round_resets"]["blind_states"] = {"Small": "Current", "Big": "Upcoming", "Boss": "Upcoming"}
    if won_flag:
        d["run"]["won"] = True
    if extra_hand_size > 0:
        d["starting_params"]["hand_size"] = int(d["starting_params"].get("hand_size", 8)) + extra_hand_size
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
    g2.step(SelectBlind())
    assert g2.phase.name == "SELECTING_HAND", f"Expected SELECTING_HAND, got {g2.phase.name}"
    return g2._g.snapshot()


def main() -> None:
    rng = random.Random(20261208)
    snaps: list[dict[str, object]] = []
    suits = ["S", "H", "D", "C"]

    # Stage B1: Ante 4-5 Baron-Mime setup (24 snaps)
    for i in range(24):
        g = _make_base_shop(f"ARCH2_B1_{i:03d}")
        ante = 4 if i < 12 else 5
        econ = rng.choice(["j_mail", "j_golden", "j_egg", "j_ticket"])
        for jk in ["j_hanging_chad", "j_baron", econ]:
            g.debug_add(jk)
        if i % 2 == 0:
            g.debug_add("j_duo")
        for k in range(4):
            g.debug_add(f"{suits[k%4]}_K", enhancement="m_steel", seal="Red")
        for k in range(3):
            g.debug_add(f"{suits[k%4]}_Q", seal="Red")
        for k in range(2):
            g.debug_add(f"{suits[k%4]}_K", enhancement="m_gold")
        g.debug_set(money=45 + (i % 5) * 10)
        hl = {"High Card": (4, 35, 4), "Pair": (5, 70, 6)}
        snaps.append({"stage": "B1", "ante": ante, "snap": _finalize_blind_select_snapshot(g, ante, hl, 30, {"King", "Queen"})})

    # Stage B2: Ante 7-8 Baron + Mime + Blueprint Ignition (24 snaps)
    for i in range(24):
        g = _make_base_shop(f"ARCH2_B2_{i:03d}")
        ante = 7 if i < 12 else 8
        fourth = rng.choice(["j_dna", "j_hanging_chad", "j_mail", "j_brainstorm"])
        for jk in ["j_blueprint", "j_baron", "j_mime", fourth]:
            g.debug_add(jk)
        for k in range(12):
            g.debug_add(f"{suits[k%4]}_K", enhancement="m_steel", seal="Red")
        for k in range(4):
            g.debug_add(f"{suits[k%4]}_K", enhancement="m_gold", seal="Red")
        g.debug_set(money=75 + (i % 5) * 15)
        hl = {"High Card": (8, 75, 8), "Pair": (6, 85, 7)}
        snaps.append({"stage": "B2", "ante": ante, "snap": _finalize_blind_select_snapshot(g, ante, hl, 16, {"King"})})

    # Stage B3: Ante 10-12 Deep Endless Baron + Mime + 2x Blueprint/Brainstorm (24 snaps)
    for i in range(24):
        g = _make_base_shop(f"ARCH2_B3_{i:03d}")
        ante = 10 + (i % 3)  # Antes 10, 11, 12
        copy2 = "j_blueprint" if i % 2 == 0 else "j_brainstorm"
        fifth = rng.choice(["j_dna", "j_troubadour", "j_mime", "j_blueprint"])
        for jk in ["j_blueprint", "j_baron", "j_mime", copy2, fifth]:
            g.debug_add(jk)
        for k in range(22):
            g.debug_add(f"{suits[k%4]}_K", enhancement="m_steel", seal="Red")
        for k in range(4):
            g.debug_add(f"{suits[k%4]}_K", enhancement="m_gold", seal="Red")
        g.debug_set(money=140 + (i % 6) * 25)
        hl = {"High Card": (14, 135, 14)}
        snaps.append({"stage": "B3", "ante": ante, "snap": _finalize_blind_select_snapshot(g, ante, hl, 6, {"King"}, won_flag=True)})

    # Stage B4: Ante 13-16 Mega-Endless Baron-Mime-Blueprints + Negative Troubadour/DNA (20 snaps — e25-e55+!)
    for i in range(20):
        g = _make_base_shop(f"ARCH2_B4_{i:03d}")
        ante = 13 + (i % 4)  # Antes 13, 14, 15, 16
        # Classic BENCHMRK e51 board: Blueprint, Blueprint, Baron, Blueprint, Mime + Negative Troubadour/DNA!
        for jk in ["j_blueprint", "j_blueprint", "j_baron", "j_blueprint", "j_mime"]:
            g.debug_add(jk)
        g.debug_add("j_troubadour", edition="negative")
        if i % 2 == 0:
            g.debug_add("j_dna", edition="negative")
        for k in range(28):
            g.debug_add(f"{suits[k%4]}_K", enhancement="m_steel", seal="Red")
        g.debug_set(money=220 + (i % 5) * 40)
        hl = {"High Card": (20, 195, 20)}
        snaps.append({"stage": "B4", "ante": ante, "snap": _finalize_blind_select_snapshot(g, ante, hl, 3, {"King"}, won_flag=True)})

    # Stage G1: Ante 4-5 Hanging Chad + Photograph + Glass/Red-Seal Setup (24 snaps)
    for i in range(24):
        g = _make_base_shop(f"ARCH2_G1_{i:03d}")
        ante = 4 if i < 12 else 5
        econ = rng.choice(["j_mail", "j_golden", "j_ticket", "j_egg"])
        for jk in ["j_hanging_chad", "j_photograph", econ]:
            g.debug_add(jk)
        if i % 2 == 0:
            g.debug_add("j_sock_and_buskin")
        for k in range(5):
            g.debug_add(f"{suits[k%4]}_Q", enhancement="m_glass", seal="Red")
        for k in range(2):
            g.debug_add(f"{suits[k%4]}_K", enhancement="m_steel", seal="Red")
        g.debug_set(money=40 + (i % 5) * 10)
        hl = {"Pair": (6, 85, 7), "Two Pair": (5, 100, 6), "Flush": (4, 80, 10)}
        snaps.append({"stage": "G1", "ante": ante, "snap": _finalize_blind_select_snapshot(g, ante, hl, 30, {"Queen", "King"})})

    # Stage G2: Ante 7-11 Explosive Glass-Retrigger Engine (24 snaps)
    for i in range(24):
        g = _make_base_shop(f"ARCH2_G2_{i:03d}")
        ante = 7 + (i % 5)  # Antes 7, 8, 9, 10, 11
        fifth = rng.choice(["j_dusk", "j_brainstorm", "j_triboulet", "j_blueprint"])
        for jk in ["j_blueprint", "j_hanging_chad", "j_photograph", "j_sock_and_buskin", fifth]:
            g.debug_add(jk)
        for k in range(14):
            g.debug_add(f"{suits[k%4]}_Q", enhancement="m_glass", seal="Red")
        for k in range(6):
            g.debug_add(f"{suits[k%4]}_K", enhancement="m_steel", seal="Red")
        g.debug_set(money=90 + (i % 5) * 20)
        hl = {"Flush Five": (8, 360, 32), "Five of a Kind": (8, 300, 28), "Full House": (10, 265, 22), "Pair": (10, 145, 11)}
        snaps.append({"stage": "G2", "ante": ante, "snap": _finalize_blind_select_snapshot(g, ante, hl, 12, {"Queen", "King"}, won_flag=(ante >= 9))})

    out_path = Path("data/archetype_snaps.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(snaps) + "\n")
    print(f"Generated & verified {len(snaps)} SELECTING_HAND archetype snapshots -> {out_path} ({out_path.stat().st_size/1e6:.2f} MB)")

    for stage_tag in ("B3", "B4", "G2"):
        item = next(x for x in snaps if x["stage"] == stage_tag)
        g = Game(_core.Game.from_snapshot(item["snap"]))
        hand = list(g.hand)
        if stage_tag in ("B3", "B4"):
            idx = [min(range(len(hand)), key=lambda j: (1 if hand[j].rank == "King" else 0))]
        else:
            faces = [j for j, c in enumerate(hand) if c.rank in ("Queen", "King")][:5]
            idx = faces if faces else [0]
        sc = g.preview_play(idx).total
        l10 = math.log10(max(1.0, sc))
        print(f"  Sanity check {stage_tag} (A{item['ante']}, hand={len(hand)}): jokers={[j.key for j in g.jokers]} -> 1-hand score = {sc:.3e} (10^{l10:.2f})")


if __name__ == "__main__":
    main()
