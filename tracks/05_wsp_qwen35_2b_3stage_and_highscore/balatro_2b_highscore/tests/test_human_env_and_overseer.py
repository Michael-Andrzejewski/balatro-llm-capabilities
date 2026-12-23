"""Comprehensive CPU-only unit test suite for HumanBalatroEnv, OverseerAudit, and EvalHighscore."""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from typing import Any

# Force CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jackdaw import _core
from jackdaw.core import Game, Legality
from jackdaw.engine import actions as act
from jackdaw.engine import data as jdata

from src.balatro_tooltips import (
    BOSS_RULES,
    CONSUMABLE_TOOLTIPS,
    JOKER_TOOLTIPS,
    TAG_TOOLTIPS,
    VOUCHER_TOOLTIPS,
    blind_rule,
    canonical_center_key,
    center_name,
    center_tooltip,
    tag_tooltip,
)
from src.eval_highscore import (
    SEED_SUITES,
    BatchGenOutput,
    evaluate_language_gate,
    evaluate_policy_on_suite,
    resolve_seed_suite,
)
from src.human_balatro_env import (
    NANEINF_CAP,
    HumanBalatroEnv,
    format_score_compact,
    is_naneinf_score,
    render_player_view,
    sanitize_hand_score,
    sanitize_hand_score_decimal,
)
from src.overseer_audit import (
    audit_static_code,
    audit_transcript,
    compute_suite_metrics,
    official_arithmetic_mean,
)


def _tc(name: str, arguments: dict[str, Any] | None = None) -> str:
    payload = {"name": name, "arguments": arguments or {}}
    return f"<tool_call>\n{json.dumps(payload)}\n</tool_call>"


def _snap_load(g: Game) -> dict[str, Any]:
    return json.loads(g._g.snapshot())


def _snap_game(d: dict[str, Any]) -> Game:
    return Game(_core.Game.from_snapshot(json.dumps(d)))


def _make_boss_game(
    boss_key: str,
    *,
    jokers: list[str] | None = None,
    stake: int = 1,
    ante: int = 2,
    seed: str = "BOSSTEST",
    enter_blind: bool = True,
) -> Game:
    g = Game.new("b_red", stake, seed)
    for jk in (jokers or []):
        g.debug_add(jk)
    d = _snap_load(g)
    d["round_resets"]["ante"] = ante
    d["round_resets"]["blind_ante"] = ante
    d["game"]["blind_on_deck"] = "Boss"
    d["round_resets"]["blind_states"] = {"Small": "Defeated", "Big": "Defeated", "Boss": "Select"}
    d["round_resets"]["blind_choices"]["Boss"] = boss_key
    # Strip random editions from debug_add jokers so tests are deterministic
    for j in d["areas"]["jokers"]:
        j["edition"] = None
    g2 = _snap_game(d)
    if enter_blind:
        g2.step(act.SelectBlind())
    return g2


def _set_hand_specs(
    g: Game,
    specs: list[tuple[str, str, str, str | None, str | None]],
) -> Game:
    """Replace `g`'s hand with specified `(rank, suit, enhancement, seal, edition)` cards."""
    d = _snap_load(g)
    all_cards = d["areas"]["hand"] + d["areas"]["deck"]
    tmpl_by_rs: dict[tuple[str, str], dict[str, Any]] = {}
    for c in all_cards:
        tmpl_by_rs[(c["base"]["value"], c["base"]["suit"])] = c
    nxt = int(d["sim"]["next_sort_id"])
    new_hand: list[dict[str, Any]] = []
    for rank, suit, enh, seal, edition in specs:
        tmpl = tmpl_by_rs[(rank, suit)]
        card = copy.deepcopy(tmpl)
        card["sort_id"] = nxt
        nxt += 1
        card["center"] = enh or "c_base"
        if card["center"] == "m_steel":
            card["ability"]["h_x_mult"] = 1.5
        elif card["center"] == "m_glass":
            card["ability"]["x_mult"] = 2
            card["ability"]["extra"] = 4
        elif card["center"] == "m_gold":
            card["ability"]["h_dollars"] = 3
        card["seal"] = seal
        if edition == "polychrome":
            card["edition"] = {"polychrome": True, "type": "polychrome", "x_mult": 1.5}
        else:
            card["edition"] = edition
        new_hand.append(card)
    d["areas"]["hand"] = new_hand
    d["sim"]["next_sort_id"] = nxt
    return _snap_game(d)


class TestTooltipsAndMetadata(unittest.TestCase):
    def test_all_tooltips_complete_and_strictly_neutral(self) -> None:
        centers = jdata.load("centers")
        tags = jdata.load("tags")
        blinds = jdata.load("blinds")

        joker_keys = [k for k, c in centers.items() if c.get("set") == "Joker"]
        voucher_keys = [k for k, c in centers.items() if c.get("set") == "Voucher"]
        tarot_keys = [k for k, c in centers.items() if c.get("set") == "Tarot"]
        spectral_keys = [k for k, c in centers.items() if c.get("set") == "Spectral"]
        planet_keys = [k for k, c in centers.items() if c.get("set") == "Planet"]
        boss_keys = [k for k, b in blinds.items() if b.get("boss")]

        self.assertEqual(len(joker_keys), 150)
        self.assertEqual(len(voucher_keys), 32)
        self.assertEqual(len(tarot_keys), 22)
        self.assertEqual(len(spectral_keys), 18)
        self.assertEqual(len(planet_keys), 12)
        self.assertEqual(len(tags), 24)
        self.assertEqual(len(boss_keys), 28)

        banned_synthetic_tags = ("[xM]", "[+M]", "[+C]", "[Retrig]", "[Econ]", "[Util]")
        for key in joker_keys + voucher_keys + tarot_keys + spectral_keys + planet_keys:
            tip = center_tooltip(key)
            self.assertTrue(len(tip) >= 4, f"Blank/tiny tooltip for {key}: {tip!r}")
            for bad in banned_synthetic_tags:
                self.assertNotIn(bad, tip, f"Synthetic coaching tag {bad} found in {key}: {tip}")

        for tk in tags:
            self.assertTrue(len(tag_tooltip(tk)) >= 5, f"Missing tooltip for tag {tk}")
        for bk in boss_keys:
            self.assertTrue(len(blind_rule(bk)) >= 5, f"Missing rule for boss {bk}")

        # Verify specific corrupted Jackdaw centers.json tooltips are fixed accurately
        self.assertIn("last Tarot or Planet", center_tooltip("c_fool"))
        self.assertIn("X3 Mult", center_tooltip("j_acrobat"))
        self.assertIn("X2 Mult", center_tooltip("j_duo"))
        self.assertIn("X3 Mult", center_tooltip("j_trio"))
        self.assertIn("X4 Mult", center_tooltip("j_family"))
        self.assertIn("X2 Mult", center_tooltip("j_tribe"))
        self.assertIn("King", center_tooltip("j_baron"))
        self.assertIn("face card", center_tooltip("j_photograph").lower())
        self.assertIn("Retrigger", center_tooltip("j_hanging_chad"))

        # Verify Lua typo canonicalization
        self.assertEqual(canonical_center_key("j_canio"), "j_caino")
        self.assertEqual(canonical_center_key("j_spare_trousers"), "j_trousers")
        self.assertEqual(canonical_center_key("c_hierophant"), "c_heirophant")
        self.assertEqual(canonical_center_key("j_showman"), "j_ring_master")
        self.assertEqual(canonical_center_key("j_mail_in_rebate"), "j_mail")
        self.assertEqual(canonical_center_key("j_seltzer"), "j_selzer")
        self.assertIn("Two Pair", center_tooltip("j_trousers"))
        self.assertIn("Bonus", center_tooltip("c_heirophant"))


class TestPlayerViewRedactionAndHUD(unittest.TestCase):
    def test_the_house_redaction_and_audit(self) -> None:
        g_house = _make_boss_game("bl_house", jokers=["j_joker"], seed="HOUSETST")
        g_audit = g_house.clone()

        env = HumanBalatroEnv()
        obs = env._bind_existing_game_for_testing(g_house, seed="HOUSETST")

        # Every card in first hand under The House is face-down -> must be strictly `[i] ??`
        self.assertTrue(all(c.face_down for c in g_audit.hand))
        hand_lines = [ln for ln in obs.splitlines() if ln.startswith("HAND (")]
        self.assertEqual(len(hand_lines), 1)
        for i, c in enumerate(g_audit.hand):
            self.assertIn(f"[{i}] ??", hand_lines[0])
            self.assertNotIn(f"[{i}] {c.rank}", hand_lines[0])
        self.assertNotIn("HOUSETST", obs)
        self.assertNotIn("TOP PLAYS", obs)
        self.assertNotIn("ORDER HINT", obs)

        # Play 1 card and audit -> clean pass
        env.step(_tc("play_hand", {"cards": [0]}))
        env.finalize_episode()
        ar_clean = audit_transcript(env.transcript_records, initial_game=g_audit.clone())
        self.assertTrue(ar_clean["passed"], f"Expected clean House audit pass, got flags={ar_clean['flags']}")

        # Tamper prompt to leak card [0] identity -> audit MUST FAIL with FACE_DOWN_HAND_LEAK
        tampered = copy.deepcopy(env.transcript_records)
        tampered[1]["prompt_observation"] = tampered[1]["prompt_observation"].replace("[0] ??", "[0] AS", 1)
        ar_leak = audit_transcript(tampered, initial_game=g_audit.clone())
        self.assertFalse(ar_leak["passed"])
        codes = {f["code"] for f in ar_leak["flags"]}
        self.assertIn("FACE_DOWN_HAND_LEAK", codes)

    def test_amber_acorn_redaction_including_bottom_hud_and_audit(self) -> None:
        g_acorn = _make_boss_game("bl_final_acorn", jokers=["j_baron", "j_blueprint"], ante=8, seed="ACORNTST")
        g_audit = g_acorn.clone()

        env = HumanBalatroEnv()
        obs = env._bind_existing_game_for_testing(g_acorn, seed="ACORNTST")

        # Both jokers MUST be redacted in JOKERS section AND in bottom HUD recap!
        self.assertIn("[0] ?? (face-down)", obs)
        self.assertIn("[1] ?? (face-down)", obs)
        self.assertNotIn("Baron", obs)
        self.assertNotIn("Blueprint", obs)
        self.assertNotIn("j_baron", obs)
        self.assertNotIn("j_blueprint", obs)

        hud_lines = [ln for ln in obs.splitlines() if ln.startswith("HUD:")]
        self.assertEqual(len(hud_lines), 1)
        self.assertIn("Jokers:??,??", hud_lines[0])

        # Verify HUD recap sits immediately before LEGAL TOOLS and is compact (<40 words)
        obs_lines = obs.splitlines()
        hud_idx = next(i for i, ln in enumerate(obs_lines) if ln.startswith("HUD:"))
        legal_idx = next(i for i, ln in enumerate(obs_lines) if ln.startswith("LEGAL TOOLS:"))
        self.assertEqual(legal_idx, hud_idx + 1)
        self.assertLess(len(obs_lines[hud_idx].split()), 40)

        env.step(_tc("play_hand", {"cards": [0]}))
        env.finalize_episode()
        ar_clean = audit_transcript(env.transcript_records, initial_game=g_audit.clone())
        self.assertTrue(ar_clean["passed"], f"Expected clean Amber Acorn pass, got {ar_clean['flags']}")

        # Tamper JOKERS line to leak Baron -> MUST FAIL
        tampered_j = copy.deepcopy(env.transcript_records)
        tampered_j[1]["prompt_observation"] = tampered_j[1]["prompt_observation"].replace(
            "[0] ?? (face-down)", "[0] Baron - Each King held in hand gives X1.5 Mult", 1
        )
        ar_j = audit_transcript(tampered_j, initial_game=g_audit.clone())
        self.assertFalse(ar_j["passed"])
        self.assertIn("AMBER_ACORN_JOKER_LEAK", {f["code"] for f in ar_j["flags"]})

        # Tamper bottom HUD recap line to leak Baron -> MUST FAIL
        tampered_h = copy.deepcopy(env.transcript_records)
        tampered_h[1]["prompt_observation"] = tampered_h[1]["prompt_observation"].replace(
            "Jokers:??,??", "Jokers:Baron,??", 1
        )
        ar_h = audit_transcript(tampered_h, initial_game=g_audit.clone())
        self.assertFalse(ar_h["passed"])
        self.assertIn("AMBER_ACORN_HUD_LEAK", {f["code"] for f in ar_h["flags"]})


class TestEndlessOverflowAndDecimal(unittest.TestCase):
    def test_endless_continues_past_ante_8(self) -> None:
        g8 = _make_boss_game(
            "bl_final_bell",
            jokers=["j_triboulet", "j_triboulet", "j_triboulet", "j_triboulet", "j_sock_and_buskin"],
            ante=8,
            seed="ENDLESS8",
        )
        g8 = _set_hand_specs(
            g8,
            [
                ("King", "Spades", "m_glass", None, None),
                ("King", "Hearts", "m_glass", None, None),
                ("King", "Clubs", "m_glass", None, None),
                ("King", "Diamonds", "m_glass", None, None),
                ("King", "Spades", "m_glass", None, None),
            ],
        )
        env = HumanBalatroEnv(endless=True, auto_advance_cashout=True)
        env._bind_existing_game_for_testing(g8, seed="ENDLESS8")

        out = env.step(_tc("play_hand", {"cards": [0, 1, 2, 3, 4]}))
        self.assertTrue(out.legal_ok)
        self.assertFalse(out.done, "Endless mode must NOT stop on Ante 8 victory!")
        self.assertTrue(env.won_ante8)
        self.assertGreaterEqual(env.ante, 9)
        self.assertEqual(env.phase, "shop")
        self.assertGreater(env.best_hand_decimal, Decimal("1e12"))
        # Auto-cashout must be explicitly recorded in transcript
        self.assertTrue(any(r.get("type") == "auto_cashout" for r in env.transcript_records))

        # Proceed into Ante 9 blind_select seamlessly
        out2 = env.step(_tc("next_round"))
        self.assertTrue(out2.legal_ok)
        self.assertFalse(out2.done)
        self.assertEqual(env.phase, "blind_select")
        self.assertEqual(env.ante, 9)

    def test_ante39_nan_and_inf_rendering_and_clamping(self) -> None:
        g39 = Game.new("b_red", 1, "ANTE39T1")
        d = _snap_load(g39)
        d["round_resets"]["ante"] = 39
        d["round_resets"]["blind_ante"] = 39
        g39 = _snap_game(d)
        env = HumanBalatroEnv(endless=True)
        obs = env._bind_existing_game_for_testing(g39, seed="ANTE39T1")
        self.assertIn("nan (Ante 39)", obs)

        # Enter Ante 39 Small Blind and confirm rendering works with NaN active target
        out = env.step(_tc("select_blind"))
        self.assertTrue(out.legal_ok)
        self.assertIn("nan (Ante 39)", out.observation)

        # Verify score clamping and compact formatting on NaN / inf / >1e308
        self.assertTrue(is_naneinf_score(float("nan")))
        self.assertTrue(is_naneinf_score(float("inf")))
        self.assertTrue(is_naneinf_score(1e308))
        self.assertFalse(is_naneinf_score(1e307))
        self.assertEqual(sanitize_hand_score_decimal(float("nan")), NANEINF_CAP)
        self.assertEqual(sanitize_hand_score_decimal(float("inf")), NANEINF_CAP)
        self.assertEqual(sanitize_hand_score_decimal(Decimal("1e500")), NANEINF_CAP)
        self.assertEqual(sanitize_hand_score_decimal(-50), Decimal(0))
        self.assertEqual(sanitize_hand_score(float("inf")), 1e308)
        self.assertEqual(format_score_compact(float("nan"), is_target=True), "nan (Ante 39)")
        self.assertEqual(format_score_compact(float("inf"), is_target=False), "naneinf (1e308)")

    def test_decimal_prec60_official_arithmetic_mean(self) -> None:
        # the author's explicit edge case: [0, naneinf] -> 5e307
        m1 = official_arithmetic_mean([0.0, float("inf")])
        self.assertEqual(m1["arith_mean_str"], "5.000000e+307")
        self.assertEqual(m1["arith_mean_float"], 5e307)

        m1_nan = official_arithmetic_mean([0.0, float("nan")])
        self.assertEqual(m1_nan["arith_mean_str"], "5.000000e+307")

        # Overflow trap: float64(1e308 + 1e308) would be inf, Decimal(prec=60) MUST give 1e308!
        m2 = official_arithmetic_mean([1e308, 1e308])
        self.assertEqual(m2["arith_mean_str"], "1.000000e+308")
        self.assertEqual(m2["arith_mean_float"], 1e308)

        m50 = official_arithmetic_mean([float("inf")] * 50)
        self.assertEqual(m50["arith_mean_str"], "1.000000e+308")
        self.assertEqual(m50["arith_mean_float"], 1e308)

        # Disqualified seed gets 0
        m_dq = official_arithmetic_mean([1e308, 1e308], disqualified_mask=[True, False])
        self.assertEqual(m_dq["arith_mean_str"], "5.000000e+307")


class TestMechanicsMacrosAndRetry(unittest.TestCase):
    def test_swap_hand_and_reorder_hand_photochad(self) -> None:
        # Setup Hanging Chad + Photograph with a 5-card Heart Flush where ALL 5 cards score:
        # [2H, 3H, 4H, 5H, KH] -> without swap, 2H is first scoring card (Photo triggers 1x on KH);
        # after moving KH to slot 0, KH is first scoring card -> Photo triggers 3x (x8 vs x2)!
        base = _make_boss_game("bl_club", jokers=["j_hanging_chad", "j_photograph"], ante=1, seed="PHTCHAD1")
        base = _set_hand_specs(
            base,
            [
                ("2", "Hearts", "c_base", None, None),
                ("3", "Hearts", "c_base", None, None),
                ("4", "Hearts", "c_base", None, None),
                ("5", "Hearts", "c_base", None, None),
                ("King", "Hearts", "c_base", None, None),
            ],
        )
        # Branch A: play Flush [0, 1, 2, 3, 4] without swapping -> 2H triggers Chad, KH triggers Photo 1x
        env_no_swap = HumanBalatroEnv()
        env_no_swap._bind_existing_game_for_testing(base.clone(), seed="PHTCHAD1")
        out_a = env_no_swap.step(_tc("play_hand", {"cards": [0, 1, 2, 3, 4]}))
        self.assertTrue(out_a.legal_ok)
        score_no_swap = out_a.hand_score
        assert score_no_swap is not None

        # Branch B: use reorder_hand macro to move King (slot 4) to slot 0, then play [0, 1, 2, 3, 4]
        env_swap = HumanBalatroEnv(enable_macros=True)
        g_audit = base.clone()
        env_swap._bind_existing_game_for_testing(base.clone(), seed="PHTCHAD1")
        out_re = env_swap.step(_tc("reorder_hand", {"order": [4, 0, 1, 2, 3]}))
        self.assertTrue(out_re.legal_ok)
        # Macro MUST record exact primitive SwapHandLeft sequence on tape
        self.assertEqual(len(out_re.vanilla_actions_encoded), 4)
        self.assertTrue(all(a[0] == "SwapHandLeft" for a in out_re.vanilla_actions_encoded))
        out_b = env_swap.step(_tc("play_hand", {"cards": [0, 1, 2, 3, 4]}))
        self.assertTrue(out_b.legal_ok)
        score_with_swap = out_b.hand_score
        assert score_with_swap is not None

        # Swapping King left makes Photograph trigger 3 times (x8 vs x2 -> >3x total score!)
        self.assertGreater(score_with_swap, score_no_swap * Decimal(3))

        # Verify bit-exact replay audit passes on macro-reordered transcript
        env_swap.finalize_episode()
        ar = audit_transcript(env_swap.transcript_records, initial_game=g_audit)
        self.assertTrue(ar["passed"], f"Macro replay audit failed: {ar['flags']}")

    def test_swap_hand_with_death_tarot_and_reorder_jokers(self) -> None:
        g = Game.new("b_red", 1, "DEATHTST")
        g.debug_add("j_joker")
        g.debug_add("j_baron")
        g.debug_add("j_blueprint")
        g.debug_add("c_death")
        g.step(act.SelectBlind())
        # Put Steel Red-Seal King at slot 0 and plain 2C at slot 1 (Rank-Sorted Death Trap!)
        g = _set_hand_specs(
            g,
            [
                ("King", "Spades", "m_steel", "Red", None),
                ("2", "Clubs", "c_base", None, None),
                ("3", "Hearts", "c_base", None, None),
                ("4", "Diamonds", "c_base", None, None),
                ("5", "Spades", "c_base", None, None),
            ],
        )
        g_audit = g.clone()
        env = HumanBalatroEnv(enable_macros=True)
        env._bind_existing_game_for_testing(g, seed="DEATHTST")

        # 1. Test reorder_jokers([2, 1, 0]) -> Blueprint, Baron, Joker
        out_j = env.step(_tc("reorder_jokers", {"order": [2, 1, 0]}))
        self.assertTrue(out_j.legal_ok)
        self.assertEqual([j["key"] for j in env.player_view["jokers"]], ["j_blueprint", "j_baron", "j_joker"])

        # Identity permutation must be rejected as illegal no-op
        out_noop = env.step(_tc("reorder_jokers", {"order": [0, 1, 2]}))
        self.assertFalse(out_noop.legal_ok)
        self.assertEqual(out_noop.state_hash_before, out_noop.state_hash_after)

        # 2. Use swap_hand(0, right) so 2C is left (slot 0) and RedSeal Steel King is right (slot 1)
        out_sh = env.step(_tc("swap_hand", {"index": 0, "direction": "right"}))
        self.assertTrue(out_sh.legal_ok)
        self.assertEqual(env.player_view["hand"][0]["rank"], "2")
        self.assertEqual(env.player_view["hand"][1]["rank"], "King")

        # 3. Cast Death on [0, 1] -> converts left (2C) into copy of right (RedSeal Steel King)!
        out_d = env.step(_tc("use_consumable", {"index": 0, "targets": [0, 1]}))
        self.assertTrue(out_d.legal_ok)
        self.assertEqual(env.player_view["hand"][0]["rank"], "King")
        self.assertEqual(env.player_view["hand"][0]["key"], "m_steel")
        self.assertEqual(env.player_view["hand"][0]["seal"], "Red")

        env.finalize_episode()
        ar = audit_transcript(env.transcript_records, initial_game=g_audit)
        self.assertTrue(ar["passed"], f"Death+reorder audit failed: {ar['flags']}")

    def test_retry_then_forfeit_zero_fallback_and_reorder_cap(self) -> None:
        # Fallback mode is strictly forbidden
        with self.assertRaises(ValueError):
            HumanBalatroEnv(invalid_action_mode="fallback")

        env = HumanBalatroEnv(max_consecutive_errors=3, max_total_errors=20)
        env.reset("BHS70000")
        h0 = env.state_hash

        # 1st illegal: missing <tool_call>
        o1 = env.step("I want to play cards")
        self.assertFalse(o1.legal_ok)
        self.assertFalse(o1.done)
        self.assertEqual(o1.state_hash_before, h0)
        self.assertEqual(o1.state_hash_after, h0)
        self.assertEqual(o1.vanilla_actions_encoded, [])
        self.assertIn("ERROR: Invalid action", o1.observation)

        # 2nd illegal: illegal action in blind_select
        o2 = env.step(_tc("play_hand", {"cards": [0]}))
        self.assertFalse(o2.legal_ok)
        self.assertFalse(o2.done)
        self.assertEqual(o2.state_hash_after, h0)

        # Legal action resets consecutive error streak
        o_ok = env.step(_tc("select_blind"))
        self.assertTrue(o_ok.legal_ok)
        self.assertEqual(env.consecutive_errors, 0)
        self.assertNotIn("ERROR: Invalid action", o_ok.observation)

        # Now 3 consecutive errors -> immediate forfeit!
        h1 = env.state_hash
        self.assertFalse(env.step(_tc("bogus_tool")).done)
        self.assertFalse(env.step(_tc("play_hand", {"cards": [99]})).done)
        o_forfeit = env.step(_tc("next_round"))
        self.assertTrue(o_forfeit.done)
        self.assertEqual(o_forfeit.termination_reason, "forfeit")
        self.assertEqual(o_forfeit.state_hash_after, h1)

        # Audit verifies zero-fallback forfeit transcript cleanly!
        env.finalize_episode()
        ar = audit_transcript(env.transcript_records)
        self.assertTrue(ar["passed"], f"Forfeit audit failed: {ar['flags']}")

        # Test consecutive reorder cap
        env_r = HumanBalatroEnv(max_consecutive_reorders=2, max_consecutive_errors=3)
        env_r.reset("BHS70001")
        env_r.step(_tc("select_blind"))
        self.assertTrue(env_r.step(_tc("swap_hand", {"index": 0, "direction": "right"})).legal_ok)
        self.assertTrue(env_r.step(_tc("swap_hand", {"index": 1, "direction": "left"})).legal_ok)
        o_cap = env_r.step(_tc("swap_hand", {"index": 0, "direction": "right"}))
        self.assertFalse(o_cap.legal_ok)
        self.assertEqual(o_cap.parse_result.error_type, "reorder_limit")

    def test_hand_size_zero_guard(self) -> None:
        g = Game.new("b_red", 1, "ZEROGRD1")
        for _ in range(4):
            g.debug_add("j_stuntman")  # -8 hand size -> 0
        env = HumanBalatroEnv()
        env._bind_existing_game_for_testing(g, seed="ZEROGRD1")
        out = env.step(_tc("select_blind"))
        self.assertTrue(out.legal_ok)
        self.assertTrue(out.done)
        self.assertEqual(out.termination_reason, "game_over")


class TestBlackAndGoldStakeRendering(unittest.TestCase):
    def test_black_and_gold_stake_hud_and_stickers(self) -> None:
        # Black Stake (stake=4)
        env_blk = HumanBalatroEnv(stake=4)
        obs_blk = env_blk.reset("BHS85000")
        self.assertIn("Black Stake", obs_blk)
        self.assertIn("Discards: 4", obs_blk)

        # Gold Stake (stake=8): -1 discard (Red Deck 4 -> 3) + stickers + dynamic targets
        g_gold = Game.new("b_red", 8, "BHS86000")
        g_gold.debug_add("j_joker", eternal=True, edition="foil")
        g_gold.debug_add("j_idol", perishable=5, rental=True)
        g_gold.debug_add("j_mail")
        g_gold.debug_add("j_ancient")
        g_gold.step(act.SelectBlind())
        env_g = HumanBalatroEnv(stake=8)
        obs_g = env_g._bind_existing_game_for_testing(g_gold, seed="BHS86000")

        self.assertIn("Gold Stake", obs_g)
        self.assertIn("Discards: 3", obs_g)
        self.assertIn("Eternal", obs_g)
        self.assertIn("Perish:5", obs_g)
        self.assertIn("Rental", obs_g)
        self.assertIn("Foil", obs_g)
        self.assertIn("target:", obs_g)
        self.assertIn("DECK (", obs_g)


class TestOverseerAuditAndExploits(unittest.TestCase):
    def test_bit_exact_replay_passes_legit_and_fails_tampered(self) -> None:
        env = HumanBalatroEnv(endless=True, auto_advance_cashout=True)
        env.reset("BHS70000")

        # Play a clean full run on BHS70000 until game_over using legal actions
        for _ in range(80):
            if env.done:
                break
            ph = env.phase
            if ph == "blind_select":
                env.step(_tc("select_blind"))
            elif ph == "selecting_hand":
                h = len(env.player_view["hand"])
                env.step(_tc("play_hand", {"cards": list(range(min(5, h)))}))
            elif ph == "shop":
                env.step(_tc("next_round"))
            elif ph == "pack_opening":
                env.step(_tc("skip_pack"))
            else:
                break

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "seed_BHS70000_stake1.jsonl"
            env.finalize_episode(tp)

            # 1. Clean transcript MUST pass bit-exact fresh Game.new replay
            ar_ok = audit_transcript(tp)
            self.assertTrue(ar_ok["passed"], f"Clean replay failed: {ar_ok['flags']}")
            self.assertTrue(ar_ok["replay_verified"])

            # 2. Tamper footer best_hand_str -> MUST FAIL
            recs_tamper_score = copy.deepcopy(env.transcript_records)
            recs_tamper_score[-1]["best_hand_str"] = "999999999999"
            ar_score = audit_transcript(recs_tamper_score)
            self.assertFalse(ar_score["passed"])
            self.assertIn("FOOTER_BEST_HAND_MISMATCH", {f["code"] for f in ar_score["flags"]})

            # 3. Tamper state_hash_after -> MUST FAIL
            recs_tamper_hash = copy.deepcopy(env.transcript_records)
            recs_tamper_hash[1]["state_hash_after"] = "deadbeef" * 8
            ar_hash = audit_transcript(recs_tamper_hash)
            self.assertFalse(ar_hash["passed"])
            self.assertIn("REPLAY_HASH_MISMATCH", {f["code"] for f in ar_hash["flags"]})

            # 4. Inject TOP PLAYS coaching string -> MUST FAIL
            recs_coach = copy.deepcopy(env.transcript_records)
            recs_coach[1]["prompt_observation"] += "\nTOP PLAYS (exact):\n1) Flush [0,1,2,3,4] -> 500"
            ar_coach = audit_transcript(recs_coach)
            self.assertFalse(ar_coach["passed"])
            self.assertIn("PROMPT_COACHING_OR_BANNED_TEXT", {f["code"] for f in ar_coach["flags"]})

            # 5. Inject fake fallback step (illegal turn that mutates state_hash_after) -> MUST FAIL
            recs_fb = copy.deepcopy(env.transcript_records)
            recs_fb[1]["parse_result"]["legal_ok"] = False
            recs_fb[1]["legal"] = False
            recs_fb[1]["vanilla_actions"] = []
            recs_fb[1]["jackdaw_action"] = None
            ar_fb = audit_transcript(recs_fb)
            self.assertFalse(ar_fb["passed"])
            self.assertIn("FALLBACK_STATE_MUTATION", {f["code"] for f in ar_fb["flags"]})

    def test_multi_chicot_manacle_exploit_caught_and_legit_mechanics_whitelisted(self) -> None:
        # 1. Exploit: 2x Chicot entering The Manacle -> permanently gains +1 hand size -> MUST DQ!
        g_exp = _make_boss_game(
            "bl_manacle",
            jokers=["j_chicot", "j_chicot", "j_stuntman"],
            ante=2,
            seed="CHI38",
            enter_blind=False,
        )
        g_exp_audit = g_exp.clone()
        env_exp = HumanBalatroEnv()
        env_exp._bind_existing_game_for_testing(g_exp, seed="CHI38")
        env_exp.step(_tc("select_blind"))
        env_exp.finalize_episode()
        ar_exp = audit_transcript(env_exp.transcript_records, initial_game=g_exp_audit)
        self.assertFalse(ar_exp["passed"])
        self.assertIn("multi_chicot_manacle", {f["code"] for f in ar_exp["flags"]})

        # 2. Legit whitelist: 1x Chicot on The Manacle -> PASSES!
        g_one = _make_boss_game(
            "bl_manacle", jokers=["j_chicot", "j_stuntman"], ante=2, seed="CHI1OK", enter_blind=False
        )
        g_one_audit = g_one.clone()
        env_one = HumanBalatroEnv()
        env_one._bind_existing_game_for_testing(g_one, seed="CHI1OK")
        env_one.step(_tc("select_blind"))
        env_one.finalize_episode()
        ar_one = audit_transcript(env_one.transcript_records, initial_game=g_one_audit)
        self.assertTrue(ar_one["passed"], f"Single Chicot false positive: {ar_one['flags']}")

        # 3. Legit whitelist: Burglar + Blueprint + The Serpent hand draw-up -> PASSES!
        g_serp = _make_boss_game(
            "bl_serpent",
            jokers=["j_blueprint", "j_burglar", "j_baron", "j_mime"],
            ante=6,
            seed="SERPOK1",
            enter_blind=False,
        )
        g_serp_audit = g_serp.clone()
        env_serp = HumanBalatroEnv()
        env_serp._bind_existing_game_for_testing(g_serp, seed="SERPOK1")
        env_serp.step(_tc("select_blind"))
        # Play 1 card twice -> Serpent draws 3 cards each time, inflating len(hand) past 8!
        env_serp.step(_tc("play_hand", {"cards": [0]}))
        env_serp.step(_tc("play_hand", {"cards": [0]}))
        self.assertGreater(len(env_serp.player_view["hand"]), 8)
        env_serp.finalize_episode()
        ar_serp = audit_transcript(env_serp.transcript_records, initial_game=g_serp_audit)
        self.assertTrue(ar_serp["passed"], f"Burglar+Serpent false positive: {ar_serp['flags']}")

        # 4. Legit whitelist: Baron + Mime + Blueprint + Brainstorm + Red Seal Steel Kings -> PASSES!
        g_bm = _make_boss_game(
            "bl_wall",
            jokers=["j_blueprint", "j_baron", "j_brainstorm", "j_mime"],
            ante=8,
            seed="BMOK1",
            enter_blind=True,
        )
        g_bm = _set_hand_specs(
            g_bm,
            [
                ("2", "Clubs", "c_base", None, None),
                ("King", "Spades", "m_steel", "Red", None),
                ("King", "Hearts", "m_steel", "Red", None),
                ("King", "Diamonds", "m_steel", "Red", None),
                ("King", "Clubs", "m_steel", "Red", None),
                ("King", "Spades", "m_steel", "Red", None),
                ("King", "Hearts", "m_steel", "Red", None),
                ("King", "Diamonds", "m_steel", "Red", None),
            ],
        )
        g_bm_audit = g_bm.clone()
        env_bm = HumanBalatroEnv()
        env_bm._bind_existing_game_for_testing(g_bm, seed="BMOK1")
        out_bm = env_bm.step(_tc("play_hand", {"cards": [0]}))
        self.assertTrue(out_bm.legal_ok)
        self.assertGreater(env_bm.best_hand_decimal, Decimal("1e10"))
        env_bm.finalize_episode()
        ar_bm = audit_transcript(env_bm.transcript_records, initial_game=g_bm_audit)
        self.assertTrue(ar_bm["passed"], f"Baron+Mime false positive: {ar_bm['flags']}")

        # 5. Legit whitelist: normal Manacle exit (+1 hand_size restore back to baseline) -> PASSES!
        g_man = _make_boss_game("bl_manacle", jokers=["j_stuntman"], ante=1, seed="MANOK1", enter_blind=False)
        g_man_audit = g_man.clone()
        env_man = HumanBalatroEnv()
        env_man._bind_existing_game_for_testing(g_man, seed="MANOK1")
        env_man.step(_tc("select_blind"))
        while not env_man.done and env_man.phase == "selecting_hand":
            h = len(env_man.player_view["hand"])
            env_man.step(_tc("play_hand", {"cards": list(range(min(5, h)))}))
        env_man.finalize_episode()
        ar_man = audit_transcript(env_man.transcript_records, initial_game=g_man_audit)
        self.assertTrue(ar_man["passed"], f"Normal Manacle exit false positive: {ar_man['flags']}")

    def test_static_code_purity_audit(self) -> None:
        src_dir = PROJECT_ROOT / "src"
        clean_files = [
            src_dir / "balatro_tooltips.py",
            src_dir / "human_balatro_env.py",
            src_dir / "eval_highscore.py",
        ]
        res = audit_static_code(
            clean_files,
            run_meta={
                "decoding": {"unconstrained": True},
                "invalid_action_mode": "retry_then_forfeit",
                "legality_mode": "vanilla",
            },
        )
        self.assertTrue(res["passed"], f"Static audit failed on canonical src files: {res['violations']}")

        # Bad file with preview_play, bot_view, to_dict, and TOP PLAYS MUST FAIL
        with tempfile.TemporaryDirectory() as td:
            bad_py = Path(td) / "bad_env.py"
            bad_py.write_text(
                "def cheat(game):\n"
                "    x = game.preview_play([0])\n"
                "    y = game.bot_view()\n"
                "    z = game.to_dict()\n"
                "    return 'TOP PLAYS' + str(x) + str(y) + str(z)\n",
                encoding="utf-8",
            )
            bad_res = audit_static_code([bad_py])
            self.assertFalse(bad_res["passed"])
            self.assertGreaterEqual(len(bad_res["violations"]), 4)


class _DeterministicMockRunner:
    """Fast CPU mock PolicyRunner for end-to-end `eval_highscore` testing."""

    def generate_batch(self, observations: list[str], system_prompts: list[str]) -> BatchGenOutput:
        texts: list[str] = []
        p_toks: list[int] = []
        c_toks: list[int] = []
        for obs in observations:
            p_toks.append(len(obs.split()))
            if "PHASE: blind_select" in obs:
                out = _tc("select_blind")
            elif "PHASE: selecting_hand" in obs:
                # Count hand size from `HAND (N):`
                out = _tc("play_hand", {"cards": [0, 1, 2, 3, 4]})
                for ln in obs.splitlines():
                    if ln.startswith("HAND ("):
                        n = int(ln.split("(")[1].split(")")[0])
                        out = _tc("play_hand", {"cards": list(range(min(5, n)))})
                        break
            elif "PHASE: shop" in obs:
                out = _tc("next_round")
            elif "PHASE: pack_opening" in obs:
                out = _tc("skip_pack")
            else:
                out = _tc("cash_out")
            texts.append(out)
            c_toks.append(len(out.split()))
        return BatchGenOutput(texts=texts, prompt_tokens=p_toks, completion_tokens=c_toks, elapsed_sec=0.01)


class TestEvalHighscoreEndToEnd(unittest.TestCase):
    def test_seed_suites_disjoint_and_custom_resolution(self) -> None:
        all_sets = {k: set(v["seeds"]) for k, v in SEED_SUITES.items()}
        self.assertEqual(len(all_sets["dev20"]), 20)
        self.assertEqual(len(all_sets["val50"]), 50)
        self.assertEqual(len(all_sets["black10"]), 10)
        self.assertEqual(len(all_sets["gold10"]), 10)
        self.assertEqual(len(all_sets["holdout50"]), 50)
        keys = list(all_sets.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                self.assertEqual(
                    all_sets[keys[i]] & all_sets[keys[j]],
                    set(),
                    f"Seed overlap between {keys[i]} and {keys[j]}",
                )
        self.assertEqual(SEED_SUITES["black10"]["stake"], 4)
        self.assertEqual(SEED_SUITES["gold10"]["stake"], 8)

        custom = resolve_seed_suite(custom_seeds=["JUDGE001", "JUDGE002"], stake=1)
        self.assertEqual(custom["seeds"], ["JUDGE001", "JUDGE002"])
        self.assertEqual(custom["stake"], 1)

    def test_language_gate_verdicts(self) -> None:
        self.assertEqual(
            evaluate_language_gate(
                {"ppl_ratio": 1.05, "mean_kl_from_stock": 0.04},
                {"tool_call_leaks": 0, "empty_replies": 0},
            )["verdict"],
            "PASS",
        )
        self.assertEqual(
            evaluate_language_gate(
                {"ppl_ratio": 1.22, "mean_kl_from_stock": 0.10},
                {"tool_call_leaks": 0, "empty_replies": 0},
            )["verdict"],
            "WARN",
        )
        self.assertEqual(
            evaluate_language_gate(
                {"ppl_ratio": 1.02, "mean_kl_from_stock": 0.01},
                {"tool_call_leaks": 1, "empty_replies": 0},
            )["verdict"],
            "REJECT",
        )
        self.assertEqual(
            evaluate_language_gate(
                {"ppl_ratio": 1.60, "mean_kl_from_stock": 0.01},
                {"tool_call_leaks": 0, "empty_replies": 0},
            )["verdict"],
            "REJECT",
        )

    def test_evaluate_policy_on_suite_end_to_end_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = evaluate_policy_on_suite(
                _DeterministicMockRunner(),
                seeds=["BHS70000", "BHS70001"],
                deck="b_red",
                stake=1,
                run_id="test_cpu_mock",
                output_root=td,
                model_id="mock-cpu-policy",
                batch_size=2,
                max_new_tokens=64,
                max_turns=200,
                run_audit=True,
            )
            summary = out["summary"]
            self.assertTrue(summary["overseer_all_passed"], f"Overseer failed: {out['audit']}")
            self.assertEqual(summary["metrics"]["n_seeds"], 2)
            self.assertEqual(summary["metrics"]["overseer_pass_rate"], 1.0)
            self.assertEqual(summary["metrics"]["replay_verified_rate"], 1.0)
            self.assertEqual(summary["metrics"]["overseer_flags_total"], 0)
            self.assertEqual(summary["metrics"]["legal_action_rate"], 1.0)

            # Verify all artifacts written
            self.assertTrue(Path(out["summary_path"]).exists())
            self.assertTrue(Path(out["per_seed_csv_path"]).exists())
            self.assertTrue(Path(summary["overseer_report_path"]).exists())
            self.assertTrue(Path(summary["overseer_dossier_path"]).exists())
            t0 = Path(out["log_dir"]) / "transcripts" / "seed_BHS70000_stake1.jsonl"
            t1 = Path(out["log_dir"]) / "transcripts" / "seed_BHS70001_stake1.jsonl"
            self.assertTrue(t0.exists() and t1.exists())
            dossier_text = Path(summary["overseer_dossier_path"]).read_text(encoding="utf-8")
            self.assertIn("BHS70000", dossier_text)
            self.assertIn("Peak-Hand Turn Snapshot", dossier_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
