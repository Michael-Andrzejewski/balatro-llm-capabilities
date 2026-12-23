"""Generate 156 diverse, playable SELECTING_HAND Endgame-Archetype curriculum snapshots (data/archetype_snaps_v83.json).

Adds Stage B5 (Ante 16-18, 1e40-1e55+ [AUTHOR] BENCHMRK e51 regime!) on top of B1-B4 & G1-G2.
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
    won_flag: bool = False,
    extra_hand_size: int = 0,
) -> str:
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
    # Reuse existing verified B1..B4 + G1..G2 from data/archetype_snaps.json and append B5!
    base_snaps = json.loads(Path("data/archetype_snaps.json").read_text())
    suits = ["S", "H", "D", "C"]
    b5_snaps = []

    # Stage B5: Ante 16-18 Ultra-Endless (1e40-1e60+! 3x Blueprint + Baron + Mime + Negative Brainstorm + Troubadour + DNA + 34 Red-Seal Steel Kings + Paint Brush/Palette hand size!)
    for i in range(16):
        g = _make_base_shop(f"ARCH3_B5_{i:03d}")
        ante = 16 + (i % 3)  # Antes 16, 17, 18
        for jk in ["j_blueprint", "j_blueprint", "j_baron", "j_blueprint", "j_mime"]:
            g.debug_add(jk)
        g.debug_add("j_brainstorm", edition="negative")
        g.debug_add("j_troubadour", edition="negative")
        g.debug_add("j_juggler", edition="negative")
        if i % 2 == 0:
            g.debug_add("j_blueprint", edition="negative")
            g.debug_add("j_dna", edition="negative")
        else:
            g.debug_add("j_mime", edition="negative")
        for k in range(34):
            g.debug_add(f"{suits[k % 4]}_K", enhancement="m_steel", seal="Red")
        g.debug_set(money=300 + (i % 4) * 50)
        hl = {"High Card": (25, 245, 25)}
        b5_snaps.append(
            {
                "stage": "B5",
                "ante": ante,
                "snap": _finalize_selecting_hand(
                    g, ante, hl, 2, {"King"}, won_flag=True, extra_hand_size=2 + (i % 3)
                ),
            }
        )

    all_snaps = base_snaps + b5_snaps
    out_path = Path("data/archetype_snaps_v83.json")
    out_path.write_text(json.dumps(all_snaps) + "\n")
    print(f"Generated {len(all_snaps)} snapshots ({len(b5_snaps)} new B5) -> {out_path} ({out_path.stat().st_size/1e6:.2f} MB)")

    for idx_b in (0, 1, 2):
        item = b5_snaps[idx_b]
        g = Game(_core.Game.from_snapshot(item["snap"]))
        hand = list(g.hand)
        play_i = [min(range(len(hand)), key=lambda j: (1 if hand[j].rank == "King" else 0))]
        sc = g.preview_play(play_i).total
        l10 = math.log10(max(1.0, sc)) if math.isfinite(sc) else 308.0
        print(f"  B5#{idx_b} (A{item['ante']}, hand={len(hand)}): jokers={[j.key for j in g.jokers]} -> 1-hand = {sc:.3e} (10^{l10:.2f})")


if __name__ == "__main__":
    main()
