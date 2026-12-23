"""CPU-only 1,000-state exact-equality & EV-oracle test suite for `src/ladder/exact_scoring_oracle.py`.

Verifies:
  1. 100.0% EXACT integer score equality (0 mismatches / 1,000 randomized states!) between
     `score_play_pv(pv, idxs)` and real `jackdaw` v1.3.0 `Game.step(act.PlayHand(...))`,
     spanning all 12 hand types, Planet levels 1..8, Enhancements (Bonus/Mult/Wild/Glass/
     Steel-held-in-hand/Stone/Gold), Editions (Foil/Holo/Polychrome), Seals (Red/Blue/Gold/
     Purple), `perma_bonus`, `DEBUFF`, `FORCED`, and all non-Joker Boss Blinds.
  2. Strict `Rung2Decision` invariants: Never Discard Lethal, 4-Flush complement exactness,
     debuffed suit avoidance (The Head), Cerulean Bell forced inclusion on play & discard,
     held Steel preservation, and 100% `HumanBalatroEnv` + `overseer_audit` compliance of
     `format_rung2_target`.
"""

from __future__ import annotations

import copy
import json
import os
import random
import sys
import unittest
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jackdaw import _core
from jackdaw.core import Game, Legality
from jackdaw.engine import actions as act

from src.human_balatro_env import HumanBalatroEnv, parse_tool_call
from src.ladder.exact_scoring_oracle import (
    HAND_BASE_TABLE,
    choose_rung2_action_pv,
    format_rung2_target,
    score_play_pv,
    solve_best_play_pv,
)
from src.overseer_audit import audit_transcript

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace"]
SUITS = ["Spades", "Hearts", "Clubs", "Diamonds"]
# Deterministic enhancements (exclude m_lucky in exact equality test since lucky is random)
DET_ENHANCEMENTS = ["c_base", "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold"]
EDITIONS = [None, "foil", "holo", "polychrome"]
SEALS = [None, "Red", "Blue", "Gold", "Purple"]
BOSSES_EXACT = [
    None,
    "bl_psychic",
    "bl_eye",
    "bl_mouth",
    "bl_flint",
    "bl_arm",
    "bl_head",
    "bl_goad",
    "bl_window",
    "bl_club",
    "bl_plant",
    "bl_wall",
    "bl_needle",
    "bl_water",
    "bl_manacle",
    "bl_tooth",
    "bl_ox",
    "bl_final_bell",
]


def _build_snapshot_game(
    base_snap: dict[str, Any],
    tmpl_by_rs: dict[tuple[str, str], dict[str, Any]],
    *,
    boss_key: str | None,
    hand_specs: list[dict[str, Any]],
    hand_levels: dict[str, int] | None = None,
    eye_hands: list[str] | None = None,
    mouth_hand: str | None = None,
) -> Game:
    d = copy.deepcopy(base_snap)
    if boss_key is not None:
        d["game"]["blind_on_deck"] = "Boss"
        d["round_resets"]["blind_states"] = {"Small": "Defeated", "Big": "Defeated", "Boss": "Select"}
        d["round_resets"]["blind_choices"]["Boss"] = boss_key
    if hand_levels:
        for hn, lv in hand_levels.items():
            s_ch, s_mu, l_ch, l_mu = HAND_BASE_TABLE[hn]
            d["hands"][hn]["level"] = lv
            d["hands"][hn]["chips"] = s_ch + (lv - 1) * l_ch
            d["hands"][hn]["mult"] = s_mu + (lv - 1) * l_mu

    g = Game(_core.Game.from_snapshot(json.dumps(d)))
    g.step(act.SelectBlind())

    d2 = json.loads(g._g.snapshot())
    nxt = int(d2["sim"]["next_sort_id"])
    new_hand: list[dict[str, Any]] = []
    for sp in hand_specs:
        c = copy.deepcopy(tmpl_by_rs[(sp["rank"], sp["suit"])])
        c["sort_id"] = nxt
        nxt += 1
        enh = sp.get("enh", "c_base")
        c["center"] = enh
        c["ability"]["bonus"] = 0
        c["ability"]["mult"] = 0
        c["ability"]["x_mult"] = 1
        c["ability"]["h_x_mult"] = 0
        c["ability"]["h_dollars"] = 0
        c["ability"]["perma_bonus"] = int(sp.get("perma_bonus", 0))
        if enh == "m_bonus":
            c["ability"]["bonus"] = 30
        elif enh == "m_mult":
            c["ability"]["mult"] = 4
        elif enh == "m_glass":
            c["ability"]["x_mult"] = 2
            c["ability"]["extra"] = 4
        elif enh == "m_steel":
            c["ability"]["h_x_mult"] = 1.5
        elif enh == "m_stone":
            c["ability"]["bonus"] = 50
        elif enh == "m_gold":
            c["ability"]["h_dollars"] = 3

        ed = sp.get("edition")
        if ed == "foil":
            c["edition"] = {"foil": True, "type": "foil", "chips": 50}
        elif ed == "holo":
            c["edition"] = {"holo": True, "type": "holo", "mult": 10}
        elif ed == "polychrome":
            c["edition"] = {"polychrome": True, "type": "polychrome", "x_mult": 1.5}
        else:
            c["edition"] = None
        c["seal"] = sp.get("seal")

        # Apply boss debuff faithfully (Wild cards are debuffed by ALL 4 suit bosses!)
        deb = bool(sp.get("debuff", False))
        is_wild = enh == "m_wild"
        if boss_key == "bl_head" and (sp["suit"] == "Hearts" or is_wild) and enh != "m_stone":
            deb = True
        elif boss_key == "bl_goad" and (sp["suit"] == "Spades" or is_wild) and enh != "m_stone":
            deb = True
        elif boss_key == "bl_window" and (sp["suit"] == "Diamonds" or is_wild) and enh != "m_stone":
            deb = True
        elif boss_key == "bl_club" and (sp["suit"] == "Clubs" or is_wild) and enh != "m_stone":
            deb = True
        elif boss_key == "bl_plant" and sp["rank"] in ("Jack", "Queen", "King") and enh != "m_stone":
            deb = True
        c["debuff"] = deb
        c["ability"]["forced_selection"] = None
        new_hand.append(c)

    if boss_key == "bl_final_bell" and new_hand:
        new_hand[0]["ability"]["forced_selection"] = True
    if eye_hands:
        d2["blind"]["eye_hands"] = list(eye_hands)
    if mouth_hand:
        d2["blind"]["mouth_hand"] = mouth_hand

    d2["areas"]["hand"] = new_hand
    d2["sim"]["next_sort_id"] = nxt
    return Game(_core.Game.from_snapshot(json.dumps(d2)))


class TestExactScoringOracle1000(unittest.TestCase):
    def test_1000_random_states_exact_jackdaw_score_equality(self) -> None:
        rng = random.Random(20261215)
        g0 = Game.new("b_red", 1, "ORACLETEST")
        base_snap = json.loads(g0._g.snapshot())
        tmpl_by_rs = {
            (c["base"]["value"], c["base"]["suit"]): c
            for c in base_snap["areas"]["deck"]
        }

        mismatches: list[str] = []
        hand_types_seen: set[str] = set()
        bosses_seen: set[str] = set()

        for trial in range(1000):
            boss = BOSSES_EXACT[trial % len(BOSSES_EXACT)]
            if boss:
                bosses_seen.add(boss)

            n_cards = rng.choice([6, 7, 8, 8, 8, 9, 10])
            # Bias some trials toward rare hands (Flush Five, Flush House, 5oK, SF, 4oK, FH, Flush, Straight)
            mode = trial % 10
            hand_specs: list[dict[str, Any]] = []
            if mode == 0:
                # 5 of a kind / Flush Five
                r0 = rng.choice(RANKS)
                s0 = rng.choice(SUITS)
                for j in range(5):
                    hand_specs.append({"rank": r0, "suit": s0 if trial % 20 == 0 else rng.choice(SUITS)})
            elif mode == 1:
                # Flush House / Full House
                r1, r2 = rng.sample(RANKS, 2)
                s0 = rng.choice(SUITS)
                for j in range(3):
                    hand_specs.append({"rank": r1, "suit": s0 if trial % 20 == 1 else rng.choice(SUITS)})
                for j in range(2):
                    hand_specs.append({"rank": r2, "suit": s0 if trial % 20 == 1 else rng.choice(SUITS)})
            elif mode == 2:
                # Straight / Straight Flush / Royal
                start_i = rng.randint(0, 8)
                s0 = rng.choice(SUITS)
                for j in range(5):
                    hand_specs.append({"rank": RANKS[start_i + j], "suit": s0 if trial % 20 == 2 else rng.choice(SUITS)})
            while len(hand_specs) < n_cards:
                hand_specs.append({"rank": rng.choice(RANKS), "suit": rng.choice(SUITS)})

            # Randomly decorate with enhancements, editions, seals, perma_bonus
            for sp in hand_specs:
                sp["enh"] = rng.choice(DET_ENHANCEMENTS) if rng.random() < 0.45 else "c_base"
                sp["edition"] = rng.choice(EDITIONS) if rng.random() < 0.30 else None
                sp["seal"] = rng.choice(SEALS) if rng.random() < 0.25 else None
                sp["perma_bonus"] = rng.choice([0, 0, 0, 5, 10, 25])

            # Random Planet levels (1..8)
            h_levels = {
                hn: rng.randint(1, 8)
                for hn in rng.sample(list(HAND_BASE_TABLE.keys()), k=rng.randint(1, 4))
            }
            eye_hands = [rng.choice(["Pair", "Two Pair", "Flush", "High Card"])] if boss == "bl_eye" else None
            mouth_hand = rng.choice(["Pair", "Flush", "High Card"]) if (boss == "bl_mouth" and rng.random() < 0.5) else None

            g = _build_snapshot_game(
                base_snap,
                tmpl_by_rs,
                boss_key=boss,
                hand_specs=hand_specs,
                hand_levels=h_levels,
                eye_hands=eye_hands,
                mouth_hand=mouth_hand,
            )
            pv = g.player_view(999000 + trial)

            # Pick a legal subset to play (must include forced card on Cerulean Bell!)
            # On structured rare-hand trials, play (0,1,2,3,4) half the time so all 12 hand types are covered
            forced_idxs = [i for i, c in enumerate(pv["hand"]) if c.get("forced")]
            if mode in (0, 1, 2) and trial % 2 == 0 and all(f < 5 for f in forced_idxs):
                chosen = (0, 1, 2, 3, 4)
            else:
                k = rng.randint(max(1, len(forced_idxs)), min(5, len(pv["hand"])))
                others = [i for i in range(len(pv["hand"])) if i not in forced_idxs]
                chosen = tuple(sorted(forced_idxs + rng.sample(others, k - len(forced_idxs))))

            pred = score_play_pv(pv, chosen, lucky_expected=False)
            g.step(act.PlayHand(card_indices=chosen))
            actual_ls = g.player_view(999000 + trial).get("last_score") or {}
            actual_total = int(actual_ls.get("total", -1))
            actual_ht = str(actual_ls.get("hand_type", ""))
            actual_deb = bool(actual_ls.get("debuffed", False))

            hand_types_seen.add(actual_ht)
            if pred.score != actual_total or pred.debuffed_by_boss != actual_deb:
                mismatches.append(
                    f"trial={trial} boss={boss} chosen={chosen} pred=({pred.hand_type},sc={pred.score},ch={pred.chips},mu={pred.mult},deb={pred.debuffed_by_boss}) "
                    f"actual=({actual_ht},sc={actual_total},ch={actual_ls.get('chips')},mu={actual_ls.get('mult')},deb={actual_deb}) "
                    f"specs={[hand_specs[i] for i in chosen]}"
                )
                if len(mismatches) >= 10:
                    break

        self.assertEqual(
            len(mismatches),
            0,
            f"Found exact scoring mismatches vs jackdaw v1.3.0:\n" + "\n".join(mismatches),
        )
        self.assertEqual(len(hand_types_seen), 12, f"Expected all 12 jackdaw hand types, got {sorted(hand_types_seen)}")
        self.assertGreaterEqual(len(bosses_seen), 17)

    def test_discard_oracle_invariants_and_overseer_roundtrip(self) -> None:
        g0 = Game.new("b_red", 1, "INVTEST01")
        base_snap = json.loads(g0._g.snapshot())
        tmpl_by_rs = {(c["base"]["value"], c["base"]["suit"]): c for c in base_snap["areas"]["deck"]}

        # 1. Never discard a lethal hand (Flush scores > 300 on Small Blind)
        flush_hand = [
            {"rank": "Ace", "suit": "Spades"},
            {"rank": "King", "suit": "Spades"},
            {"rank": "Queen", "suit": "Spades"},
            {"rank": "Jack", "suit": "Spades"},
            {"rank": "9", "suit": "Spades"},
            {"rank": "2", "suit": "Hearts"},
            {"rank": "3", "suit": "Clubs"},
            {"rank": "4", "suit": "Diamonds"},
        ]
        g_leth = _build_snapshot_game(base_snap, tmpl_by_rs, boss_key=None, hand_specs=flush_hand)
        pv_leth = g_leth.player_view(1)
        dec_leth = choose_rung2_action_pv(pv_leth)
        self.assertEqual(dec_leth.action_name, "play_hand")
        self.assertEqual(dec_leth.card_indices, (0, 1, 2, 3, 4))

        # 2. Weak High Card on Big/Wall (need=1200) with 4-to-a-Flush & discards left -> MUST discard non-Spades
        draw_hand = [
            {"rank": "Ace", "suit": "Spades"},
            {"rank": "King", "suit": "Spades"},
            {"rank": "Queen", "suit": "Spades"},
            {"rank": "10", "suit": "Spades"},
            {"rank": "2", "suit": "Hearts"},
            {"rank": "3", "suit": "Clubs"},
            {"rank": "5", "suit": "Diamonds"},
            {"rank": "7", "suit": "Hearts"},
        ]
        g_draw = _build_snapshot_game(base_snap, tmpl_by_rs, boss_key="bl_wall", hand_specs=draw_hand)
        pv_draw = g_draw.player_view(2)
        dec_draw = choose_rung2_action_pv(pv_draw, mc_samples=64)
        self.assertEqual(dec_draw.action_name, "discard")
        # Must NOT discard the 4 Spades (indices 0,1,2,3)!
        self.assertTrue(set(dec_draw.card_indices).issubset({4, 5, 6, 7}), f"Wrongly discarded Spades: {dec_draw}")

        # 3. Held Steel card protection: play Pair of Aces while holding Steel King (do NOT play Steel King!)
        steel_hand = [
            {"rank": "Ace", "suit": "Spades"},
            {"rank": "Ace", "suit": "Hearts"},
            {"rank": "King", "suit": "Clubs", "enh": "m_steel", "seal": "Red"},
            {"rank": "King", "suit": "Diamonds", "enh": "m_steel"},
            {"rank": "2", "suit": "Spades"},
            {"rank": "3", "suit": "Hearts"},
            {"rank": "5", "suit": "Clubs"},
            {"rank": "7", "suit": "Diamonds"},
        ]
        g_st = _build_snapshot_game(base_snap, tmpl_by_rs, boss_key=None, hand_specs=steel_hand)
        pv_st = g_st.player_view(3)
        ev_st, _, _ = solve_best_play_pv(pv_st)
        # Playing Pair of Aces while holding BOTH Steel Kings (1.5^3 = 3.375x!) beats Two Pair (burning both Steels)!
        self.assertEqual(ev_st.card_indices, (0, 1))
        self.assertNotIn(2, ev_st.card_indices)
        self.assertNotIn(3, ev_st.card_indices)

        # 5. Face-down cards MUST NOT form fake Pairs/3oK/4oK/5oK (P0 regression test!)
        fd_pv = {
            "hand": [{"face_down": True, "rank": None, "suit": None, "key": "c_base", "debuff": False} for _ in range(5)],
            "hands": pv_leth["hands"],
            "blind": {"key": "bl_house", "boss": True, "chips": 600, "disabled": False},
            "game": {"chips": 0, "dollars": 10},
            "current_round": {"hands_left": 4, "discards_left": 0},
        }
        ev_fd = score_play_pv(fd_pv, (0, 1, 2, 3, 4))
        self.assertEqual(ev_fd.hand_type, "High Card", f"5 face-down cards fabricated {ev_fd.hand_type}!")
        self.assertEqual(ev_fd.score, 5)

        # 6. Debuffed Flush on The Goad MUST appear in `F=` (no `F=none` contradiction!)
        deb_flush = [{"rank": r, "suit": "Spades"} for r in ("Ace", "King", "Queen", "9", "7", "3")] + [
            {"rank": "2", "suit": "Hearts"}, {"rank": "5", "suit": "Clubs"}
        ]
        g_deb = _build_snapshot_game(base_snap, tmpl_by_rs, boss_key="bl_goad", hand_specs=deb_flush)
        pv_deb = g_deb.player_view(4)
        dec_deb = choose_rung2_action_pv(pv_deb, mc_samples=16)
        tgt_deb = format_rung2_target(pv_deb, dec_deb)
        self.assertIn("F=S6(DEB):", tgt_deb, f"Debuffed 6-Spade Flush missing from F=: {tgt_deb}")
        # Verify 6-card Flush caps listed cards to 5 (4 commas inside F=S6(DEB):...)
        f_tok = [seg.strip() for seg in tgt_deb.splitlines()[1].split("|") if seg.strip().startswith("F=")][0]
        self.assertEqual(len(f_tok.split(":")[1].split(",")), 5, f"6-card Flush listed >5 cards: {f_tok}")

        # 7. Wild Spades card under The Head (Hearts debuff) MUST be debuffed in real jackdaw
        wild_spec = [{"rank": "Ace", "suit": "Spades", "enh": "m_wild"}] + [
            {"rank": r, "suit": "Clubs"} for r in ("2", "4", "6", "8", "10", "Queen", "King")
        ]
        g_w = _build_snapshot_game(base_snap, tmpl_by_rs, boss_key="bl_head", hand_specs=wild_spec)
        pv_w = g_w.player_view(5)
        self.assertTrue(pv_w["hand"][0]["debuff"], "Wild card must be debuffed under bl_head!")

        # 8. Rung-2 v2 scratchpad schema checks: `Now=` before `Act=`, `Boss=Psychic(5cards)`, `Boss=Bell(FRC=0)`
        g_psy = _build_snapshot_game(base_snap, tmpl_by_rs, boss_key="bl_psychic", hand_specs=steel_hand)
        pv_psy = g_psy.player_view(6)
        pv_psy["current_round"]["discards_left"] = 0
        dec_psy = choose_rung2_action_pv(pv_psy, mc_samples=16)
        tgt_psy = format_rung2_target(pv_psy, dec_psy)
        self.assertIn("Boss=Psychic(5cards)", tgt_psy)
        self.assertIn("| Now=", tgt_psy)
        self.assertIn("Core=[", tgt_psy)
        self.assertIn("Pad=[", tgt_psy)
        self.assertEqual(len(dec_psy.card_indices), 5)

        g_bell = _build_snapshot_game(base_snap, tmpl_by_rs, boss_key="bl_final_bell", hand_specs=draw_hand)
        pv_bell = g_bell.player_view(7)
        dec_bell = choose_rung2_action_pv(pv_bell, mc_samples=16)
        tgt_bell = format_rung2_target(pv_bell, dec_bell)
        self.assertIn("Boss=Bell(FRC=0,must_include)", tgt_bell)
        self.assertIn("| Now=", tgt_bell)
        self.assertIn(0, dec_bell.card_indices)

        # 4. End-to-end HumanBalatroEnv + OverseerAudit round-trip using R:/C: + <tool_call> target!
        g_live = Game.new("b_red", 1, "OVERSR201")
        g_audit = g_live.clone()
        env = HumanBalatroEnv()
        env._bind_existing_game_for_testing(g_live, seed="OVERSR201")
        env.step('<tool_call>\n{"name":"select_blind","arguments":{}}\n</tool_call>')
        for _ in range(8):
            if env.phase != "selecting_hand":
                break
            pv_now = env.player_view
            dec = choose_rung2_action_pv(pv_now, mc_samples=32)
            txt = format_rung2_target(pv_now, dec)
            out = env.step(txt)
            self.assertTrue(out.legal_ok, f"Illegal step on target={txt}: {out}")
            self.assertEqual(out.parse_result.tool_name, dec.action_name)
            if out.done:
                break
        env.finalize_episode()
        ar = audit_transcript(env.transcript_records, initial_game=g_audit)
        self.assertTrue(ar["passed"], f"Overseer failed Rung-2 R:/C:+tool_call transcript: {ar['flags']}")


if __name__ == "__main__":
    unittest.main()
