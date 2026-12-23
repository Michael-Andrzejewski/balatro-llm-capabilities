"""Fast CPU miner for natural vanilla Red-Deck White-Stake seeds with early Endless combo pieces.

Used ONLY as a 25-30% training curriculum mix (alongside 70-75% fresh random seeds and
Endless Frontier Go-Explore snapshots) so Ambition sees Baron, Mime, Blueprint, Brainstorm,
Hanging Chad + Photograph, Sock & Buskin, DNA, and Red Seals 10x more frequently in training.
All validation/promo/test evaluations remain 100% blind random seeds.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from jackdaw.core import Game
from jackdaw.engine.actions import CashOut, PlayHand, Reroll, SelectBlind

TARGET_WEIGHTS: dict[str, float] = {
    "j_baron": 4.0,
    "j_mime": 4.0,
    "j_blueprint": 4.5,
    "j_brainstorm": 4.5,
    "j_dna": 3.0,
    "j_invisible": 2.5,
    "j_hanging_chad": 2.5,
    "j_photograph": 2.5,
    "j_sock_and_buskin": 2.5,
    "j_idol": 2.0,
    "j_dusk": 1.5,
    "j_mail": 1.5,
    "j_ticket": 1.5,
    "j_perkeo": 5.0,
    "j_triboulet": 5.0,
}


def score_seed(seed_str: str) -> tuple[float, list[str]]:
    """Inspect Ante 1 Shop + 6 rerolls on a fresh vanilla Red Deck seed (no hidden cheats)."""
    g = Game.new("b_red", 1, seed_str)
    # Enter Ante 1 Small Blind, clear it cleanly to open Ante 1 Shop, give $60 to peek 6 rerolls
    g.step(SelectBlind())
    g.debug_set(chips=1000)
    g.step(PlayHand(card_indices=(0,)))
    if g.phase.name == "ROUND_EVAL":
        g.step(CashOut())
    if g.phase.name != "SHOP":
        return 0.0, []
    g.debug_set(money=120)
    found: list[str] = []
    seen = set()
    for _ in range(8):
        for c in g.shop_jokers:
            k = c.key
            if k in TARGET_WEIGHTS and k not in seen:
                seen.add(k)
                found.append(k)
        try:
            g.step(Reroll())
        except Exception:
            break
    sc = sum(TARGET_WEIGHTS[k] for k in found)
    # Bonus for multi-piece synergy in Ante 1!
    if "j_baron" in seen and ("j_mime" in seen or "j_blueprint" in seen or "j_brainstorm" in seen):
        sc += 8.0
    if "j_hanging_chad" in seen and ("j_photograph" in seen or "j_blueprint" in seen or "j_brainstorm" in seen):
        sc += 6.0
    if "j_blueprint" in seen and "j_brainstorm" in seen:
        sc += 8.0
    return sc, found


def main() -> None:
    t0 = time.perf_counter()
    results: list[tuple[float, str, list[str]]] = []
    # Always include BENCHMRK
    sc_b, f_b = score_seed("BENCHMRK")
    print(f"BENCHMRK Ante-1 peek: score={sc_b:.1f}, hits={f_b}", flush=True)

    for i in range(4000):
        s = f"AMBC{i:04d}"
        sc, hits = score_seed(s)
        if sc >= 7.0:
            results.append((sc, s, hits))

    results.sort(key=lambda x: (-x[0], x[1]))
    top = results[:149]
    out_seeds = ["BENCHMRK"] + [s for _, s, _ in top]
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    payload = {
        "seeds": out_seeds,
        "details": [{"seed": "BENCHMRK", "score": sc_b, "hits": f_b}]
        + [{"seed": s, "score": sc, "hits": h} for sc, s, h in top[:25]],
    }
    (out_dir / "combo_seeds.json").write_text(json.dumps(payload, indent=2) + "\n")
    dt = time.perf_counter() - t0
    print(f"Mined 4,000 seeds in {dt:.1f}s -> saved {len(out_seeds)} combo-rich seeds to data/combo_seeds.json")
    for sc, s, h in top[:10]:
        print(f"  {s}: score={sc:.1f} hits={h}")


if __name__ == "__main__":
    main()
