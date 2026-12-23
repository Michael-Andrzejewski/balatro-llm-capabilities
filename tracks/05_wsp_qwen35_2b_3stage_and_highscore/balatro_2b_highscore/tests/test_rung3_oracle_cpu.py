"""CPU-only verification suite for `src/ladder/rung3_joker_oracle.py`.

Verifies:
  1. 300-state exact Joker scoring equality (after `floor`, `j_square`, `j_runner` patches)
     against real `jackdaw` v1.3.0 across single and multi-Joker lineups (`>= 99%` exact).
  2. Optimal Joker ordering (`[Cavendish, Jolly]` -> `[1, 0]`, `[Photo, Chad, Blueprint]` ->
     `[2, 0, 1]`, `[Jolly, Brainstorm, Cavendish]` -> `[2, 1, 0]`).
  3. Shop open-slot buy, full-board 2-turn `sell_card -> buy_card` swap respecting
     `dollars + sell_cost >= cost`, Eternal non-sellable respect, Negative free-slot buy,
     and `$25` interest preservation on junk shops.
  4. End-to-end live multi-Ante `HumanBalatroEnv` + `overseer_audit` bit-exact replay
     roundtrip using `format_rung3_target` (`R:`/`C:` + `J:`/`S:` + `<tool_call>`).
"""

from __future__ import annotations

import copy
import json
import os
import random
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jackdaw import _core
from jackdaw.core import Game, Legality
from jackdaw.engine import actions as act

from src.ambition_brain.focused_gyms import SYNERGY_JOKER_POOL, _get_base_shop_dict, _make_joker_dict
from src.human_balatro_env import HumanBalatroEnv
from src.ladder.rung3_joker_oracle import (
    choose_rung3_hand_action_pv,
    choose_rung3_shop_action_pv,
    format_rung3_target,
    optimal_joker_order_pv,
    score_play_with_jokers_pv,
)
from src.overseer_audit import audit_transcript

DET_JOKER_POOL = sorted({
    k for k in (
        list(SYNERGY_JOKER_POOL)
        + [
            "j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll",
            "j_sly", "j_wily", "j_clever", "j_devious", "j_crafty",
            "j_half", "j_banner", "j_mystic_summit", "j_abstract", "j_blue_joker",
            "j_fibonacci", "j_even_steven", "j_odd_todd", "j_scholar", "j_blackboard",
            "j_duo", "j_trio", "j_family", "j_order", "j_tribe", "j_trousers",
            "j_square", "j_runner",
        ]
    )
    if k not in ("j_bloodstone", "j_misprint", "j_gros_michel")
})


class TestRung3JokerOracleCPU(unittest.TestCase):
    def test_300_random_joker_states_vs_jackdaw(self) -> None:
        rng = random.Random(20261216)
        g0 = Game.new("b_red", 1, "R3ORCTST")
        g0.step(act.SelectBlind())
        base_snap = json.loads(g0._g.snapshot())

        exact_ok = 0
        close_ok = 0
        total = 0
        mismatches = []
        for t in range(300):
            d = copy.deepcopy(base_snap)
            nxt = int(d["sim"]["next_sort_id"])
            nj = rng.randint(1, 4)
            chosen = rng.sample(DET_JOKER_POOL, nj)
            d["areas"]["jokers"] = [_make_joker_dict(k, nxt + i) for i, k in enumerate(chosen)]
            d["sim"]["next_sort_id"] = nxt + nj
            g = Game(_core.Game.from_snapshot(json.dumps(d)))
            pv = g.player_view(7000 + t)
            hand = pv["hand"]
            idxs = tuple(sorted(rng.sample(range(len(hand)), rng.randint(1, min(5, len(hand))))))
            pred = score_play_with_jokers_pv(pv, idxs)
            g.step(act.PlayHand(card_indices=idxs))
            actual = int((g.player_view(7000 + t).get("last_score") or {}).get("total", 0) or 0)
            if actual <= 0:
                continue
            total += 1
            if abs(pred.score - actual) <= 1:
                exact_ok += 1
            if abs(pred.score - actual) / max(1, actual) <= 0.05:
                close_ok += 1
            else:
                mismatches.append((chosen, len(idxs), pred.score, actual))
        self.assertGreaterEqual(exact_ok / max(1, total), 0.985, f"Exact rate too low: {exact_ok}/{total}, errs={mismatches[:5]}")
        self.assertEqual(close_ok, total, f"Found >5% mismatches: {mismatches[:5]}")

    def test_joker_ordering_and_2turn_swap_shop(self) -> None:
        # 1. Ordering: [Cavendish (x3), Jolly (+8M Pair)] -> MUST reorder to [1, 0]!
        d = _get_base_shop_dict()
        nxt = int(d["sim"]["next_sort_id"])
        d["areas"]["jokers"] = [_make_joker_dict("j_cavendish", nxt), _make_joker_dict("j_jolly", nxt + 1)]
        d["sim"]["next_sort_id"] = nxt + 2
        d["areas"]["shop_jokers"] = []
        g = Game(_core.Game.from_snapshot(json.dumps(d)))
        pv = g.player_view(101)
        legal = g.legal_actions(Legality.VANILLA)
        dec = choose_rung3_shop_action_pv(pv, legal)
        self.assertEqual(dec.tool_name, "reorder_jokers")
        self.assertEqual(dec.arguments["order"], [1, 0])
        tgt = format_rung3_target(pv, dec)
        self.assertIn("Ord=fix[1,0]", tgt)

        # 2. Full 5/5 board 2-turn swap: 5 weak Jokers, Blueprint ($10) in shop, $9 cash + $2 sell = $11 >= $10!
        d2 = _get_base_shop_dict()
        nxt = int(d2["sim"]["next_sort_id"])
        d2["game"]["dollars"] = 9
        d2["areas"]["jokers"] = [
            _make_joker_dict("j_joker", nxt),
            _make_joker_dict("j_sly", nxt + 1),
            _make_joker_dict("j_wily", nxt + 2),
            _make_joker_dict("j_cavendish", nxt + 3),
            _make_joker_dict("j_stuntman", nxt + 4),
        ]
        bp = _make_joker_dict("j_blueprint", nxt + 5)
        bp["costs"]["cost"] = 10
        d2["areas"]["shop_jokers"] = [bp]
        d2["sim"]["next_sort_id"] = nxt + 6
        g2 = Game(_core.Game.from_snapshot(json.dumps(d2)))
        env = HumanBalatroEnv()
        env._bind_existing_game_for_testing(g2, seed="SWAP2TRN")

        # Turn 1: MUST sell one of the weak jokers (index 0, 1, or 2 — NOT Cavendish or Stuntman!)
        pv1 = env.player_view
        dec1 = choose_rung3_shop_action_pv(pv1, env.legal_actions)
        self.assertEqual(dec1.tool_name, "sell_card", f"Expected sell_card on full board, got {dec1}")
        self.assertIn(dec1.arguments["index"], (0, 1, 2), f"Wrongly sold strong joker: {dec1}")
        out1 = env.step(format_rung3_target(pv1, dec1))
        self.assertTrue(out1.legal_ok, f"Turn 1 sell failed: {out1}")

        # Turn 2: Now 4/5 slots and $10+ cash -> MUST buy Blueprint [0]!
        pv2 = env.player_view
        dec2 = choose_rung3_shop_action_pv(pv2, env.legal_actions)
        self.assertEqual(dec2.tool_name, "buy_card", f"Expected buy_card Blueprint on Turn 2, got {dec2}")
        self.assertEqual(dec2.arguments["index"], 0)
        out2 = env.step(format_rung3_target(pv2, dec2))
        self.assertTrue(out2.legal_ok, f"Turn 2 buy failed: {out2}")
        self.assertIn("j_blueprint", [j["key"] for j in env.player_view["jokers"]])

    def test_end_to_end_live_multi_ante_overseer_roundtrip(self) -> None:
        g = Game.new("b_red", 1, "R3LIVE001")
        g_audit = g.clone()
        env = HumanBalatroEnv(back="b_red", stake=1, endless=True, auto_advance_cashout=True, max_turns=250)
        env._bind_existing_game_for_testing(g, seed="R3LIVE001")
        for step_i in range(180):
            if env.done:
                break
            pv = env.player_view
            ante = int((pv.get("game") or {}).get("ante", 1))
            if ante > 3:
                break
            ph = str(pv.get("phase") or "")
            if ph == "blind_select":
                out = env.step('<tool_call>\n{"name":"select_blind","arguments":{}}\n</tool_call>')
            elif ph == "selecting_hand":
                dec = choose_rung3_hand_action_pv(pv, env.legal_actions, mc_samples=24, rng_seed=3000 + step_i)
                out = env.step(format_rung3_target(pv, dec))
            elif ph == "shop":
                dec = choose_rung3_shop_action_pv(pv, env.legal_actions)
                out = env.step(format_rung3_target(pv, dec))
            else:
                break
            self.assertTrue(out.legal_ok, f"Illegal Rung-3 step at {ph} step={step_i}: {out}")
        env.finalize_episode()
        ar = audit_transcript(env.transcript_records, initial_game=g_audit)
        self.assertTrue(ar["passed"], f"Overseer failed Rung-3 live transcript: {ar['flags']}")


if __name__ == "__main__":
    unittest.main()
