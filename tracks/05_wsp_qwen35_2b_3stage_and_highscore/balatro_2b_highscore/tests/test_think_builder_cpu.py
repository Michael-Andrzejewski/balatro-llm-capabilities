"""Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) unit tests for `src/think_dataset_builder.py`
and `enable_thinking=True` compatibility across the entire Qwen3.5-2B Balatro pipeline.

Verifies:
  1. Exact Qwen3.5-2B `apply_chat_template(..., enable_thinking=True)` tail (`<think>\\n`),
     exact BPE concatenation boundary, `skip_special_tokens=True` preservation of `</think>`,
     and bit-exact train-vs-eval tokenization roundtrip (`train_lora_local._tokenize_record`,
     `train_cfdpo_local.load_preference_pairs`, and `eval_highscore.InMemoryQwenRunner.format_prompt`).
  2. `human_balatro_env.parse_tool_call` & `strip_thinking_segments` on:
       - implicit leading `...</think>\\n\\n<tool_call>...` (Qwen3.5 `enable_thinking=True` format),
       - explicit `<think>...</think>\\n\\n<tool_call>...`,
       - Audit L2: draft `<tool_call>` inside closed OR unclosed thinking NEVER executes,
       - accurate `truncated_in_think=True, format_ok=False` for BOTH explicit and implicit unclosed thinking.
  3. Exact vanilla Balatro poker-hand classification across all 12 hand types + `Wild`, `Stone`,
     `Four Fingers`, `Shortcut`, `Smeared Joker`, and `facedown`.
  4. Real `data/sft_highscore_v2.jsonl` token-length discipline on 200 real turns:
       `p99(think_tokens) <= 45`, `max(total_comp_tokens) <= 85`, and 100% clean `parse_tool_call`.
  5. Zero face-down (`??`) identity leakage on real `jackdaw` Amber Acorn, The House, and The Mark states.
  6. CF-DPO pairs augmentation + `train_cfdpo_local.load_preference_pairs(..., enable_thinking=True)`.
  7. End-to-end `eval_highscore.evaluate_policy_on_suite(..., enable_thinking=True)` and
     `selfplay_rest_em.run_selfplay_rest_em(..., enable_thinking=True)` thinking preservation + Overseer PASS.
  8. Static purity: `think_dataset_builder.py` never imports `jackdaw` and passes `audit_static_code`.
"""

from __future__ import annotations

import ast
import json
import os
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

# Strictly enforce CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jackdaw import _core
from jackdaw.core import Game, Legality
from jackdaw.engine import actions as act
from transformers import AutoTokenizer

from src import eval_highscore as eh
from src import overseer_audit as oa
from src import selfplay_rest_em as sp
from src import think_dataset_builder as tdb
from src import train_cfdpo_local as cfdpo
from src import train_lora_local as tll
from src.human_balatro_env import (
    HumanBalatroEnv,
    parse_tool_call,
    strip_thinking_segments,
)

SFT_V2_PATH = PROJECT_ROOT / "data" / "sft_highscore_v2.jsonl"


def _make_boss_game(
    boss_key: str,
    *,
    jokers: list[str] | None = None,
    ante: int = 8,
    seed: str = "THINKBOSS",
) -> Game:
    g = Game.new("b_red", 1, seed)
    for jk in (jokers or []):
        g.debug_add(jk)
    d = json.loads(g._g.snapshot())
    d["round_resets"]["ante"] = ante
    d["round_resets"]["blind_ante"] = ante
    d["game"]["blind_on_deck"] = "Boss"
    d["round_resets"]["blind_states"] = {"Small": "Defeated", "Big": "Defeated", "Boss": "Select"}
    d["round_resets"]["blind_choices"]["Boss"] = boss_key
    for j in d["areas"]["jokers"]:
        j["edition"] = None
    g2 = Game(_core.Game.from_snapshot(json.dumps(d)))
    g2.step(act.SelectBlind())
    return g2


class _ThinkingMockRunner:
    """Fast CPU mock PolicyRunner emitting Qwen3.5 `enable_thinking=True` completions."""

    def __init__(self, *, truncate_turn: int | None = None) -> None:
        self.truncate_turn = truncate_turn
        self.calls = 0

    def generate_batch(self, observations: list[str], system_prompts: list[str]) -> eh.BatchGenOutput:
        texts: list[str] = []
        p_toks: list[int] = []
        c_toks: list[int] = []
        for obs in observations:
            self.calls += 1
            p_toks.append(len(obs.split()))
            if self.truncate_turn is not None and self.calls == self.truncate_turn:
                # Simulate truncated unclosed thinking with a draft tool call inside!
                out = (
                    'Need 300 H:4 D:4. Checking maybe '
                    '<tool_call>\n{"name":"select_blind","arguments":{}}\n</tool_call> wait no...'
                )
            elif "PHASE: blind_select" in obs:
                tc = '<tool_call>\n{"name":"select_blind","arguments":{}}\n</tool_call>'
                out, _, _ = tdb.augment_completion_text(obs, tc)
            elif "PHASE: selecting_hand" in obs:
                st = tdb.parse_visible_prompt(obs)
                cards = list(range(min(5, max(1, len(st.hand)))))
                tc = f'<tool_call>\n{json.dumps({"name": "play_hand", "arguments": {"cards": cards}}, separators=(",", ":"))}\n</tool_call>'
                out, _, _ = tdb.augment_completion_text(obs, tc)
            elif "PHASE: shop" in obs:
                tc = '<tool_call>\n{"name":"next_round","arguments":{}}\n</tool_call>'
                out, _, _ = tdb.augment_completion_text(obs, tc)
            elif "PHASE: pack_opening" in obs:
                tc = '<tool_call>\n{"name":"skip_pack","arguments":{}}\n</tool_call>'
                out, _, _ = tdb.augment_completion_text(obs, tc)
            else:
                tc = '<tool_call>\n{"name":"cash_out","arguments":{}}\n</tool_call>'
                out, _, _ = tdb.augment_completion_text(obs, tc)
            texts.append(out)
            c_toks.append(len(out.split()))
        return eh.BatchGenOutput(texts=texts, prompt_tokens=p_toks, completion_tokens=c_toks, elapsed_sec=0.002)


class TestThinkDatasetBuilderAndCompatCPU(unittest.TestCase):
    _tok: Any = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
        if cls._tok.pad_token_id is None:
            cls._tok.pad_token = cls._tok.eos_token

    # 1. Compilation & Static Purity (Zero jackdaw imports!)
    def test_py_compile_and_strict_no_jackdaw_import(self) -> None:
        tb_path = PROJECT_ROOT / "src" / "think_dataset_builder.py"
        py_compile.compile(str(tb_path), doraise=True)

        source = tb_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(tb_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("jackdaw", alias.name.lower())
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn("jackdaw", (node.module or "").lower())

        # Canonical env/eval files must still pass Overseer static purity audit
        res = oa.audit_static_code(
            [
                PROJECT_ROOT / "src" / "human_balatro_env.py",
                PROJECT_ROOT / "src" / "eval_highscore.py",
                PROJECT_ROOT / "src" / "run_judge_50.py",
                tb_path,
            ],
            run_meta={
                "decoding": {"unconstrained": True},
                "invalid_action_mode": "retry_then_forfeit",
                "legality_mode": "vanilla",
            },
        )
        self.assertTrue(res["passed"], f"Static purity audit failed: {res['violations']}")

    # 2. Exact Qwen3.5-2B Chat Template & Train-vs-Eval Tokenization Roundtrip
    def test_qwen35_chat_template_and_train_eval_tokenization_roundtrip(self) -> None:
        tok = self._tok
        sys_p = "You are playing Balatro."
        obs = (
            "BALATRO | Red Deck | White Stake | Ante 1 R1 | PHASE: selecting_hand\n"
            "Money: $4 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | Score: 0/300 | BestHand: 0\n"
            "ACTIVE BLIND: Small Blind (300)\n"
            "JOKERS (0/5): none\n"
            "CONSUMABLES (0/2): none\n"
            "HAND (8): [0] KD | [1] QD | [2] 10D | [3] 9C | [4] 7D | [5] 5S | [6] 4H | [7] 3D\n"
            "HUD: selecting_hand | A1 | $4 | H:4 D:4 | 0/300 | Boss:The Club | Jokers:none\n"
            "LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7)"
        )
        raw_tc = '<tool_call>\n{"name":"play_hand","arguments":{"cards":[0,1,2,4,7]}}\n</tool_call>'
        rec = {"system": sys_p, "prompt": obs, "completion": raw_tc, "weight": 1.0}
        aug_rec, info = tdb.augment_record(rec)
        self.assertTrue(info["augmented"])
        comp = aug_rec["completion"]

        # Exact Qwen3.5 enable_thinking=True format: NO leading <think>, closes with \n</think>\n\n
        self.assertFalse(comp.startswith("<think>"))
        self.assertIn("\n</think>\n\n<tool_call>\n", comp)

        # Eval runner prompt formatting MUST end with `<|im_start|>assistant\n<think>\n`
        runner = eh.InMemoryQwenRunner(model=None, tokenizer=tok, device="cpu", enable_thinking=True)
        eval_prompt_str = runner.format_prompt(obs, sys_p)
        self.assertTrue(eval_prompt_str.endswith("<|im_start|>assistant\n<think>\n"))

        # Compare train_lora_local._tokenize_record(..., enable_thinking=True) vs eval prompt IDs bit-for-bit!
        eval_prompt_ids = tok(
            [eval_prompt_str],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2560,
        )["input_ids"][0].tolist()
        turn = tll._tokenize_record(aug_rec, tok, max_seq_len=1792, enable_thinking=True)
        assert turn is not None
        train_prompt_ids = turn.input_ids[: turn.prompt_len]
        train_comp_ids = turn.input_ids[turn.prompt_len :]

        self.assertEqual(train_prompt_ids, eval_prompt_ids, "Train vs Eval prompt token IDs diverged!")
        self.assertTrue(all(x == -100 for x in turn.labels[: turn.prompt_len]))
        self.assertEqual(turn.labels[turn.prompt_len :], train_comp_ids)
        self.assertEqual(train_comp_ids[-1], tok.eos_token_id)

        # Verify ZERO BPE boundary merge across prompt + completion
        full_encoded = tok.encode(eval_prompt_str + comp, add_special_tokens=False) + [tok.eos_token_id]
        self.assertEqual(turn.input_ids, full_encoded)

        # Verify InMemoryQwenRunner decode(skip_special_tokens=True) roundtrips `</think>` cleanly
        decoded = tok.decode(train_comp_ids, skip_special_tokens=True)
        self.assertEqual(decoded, comp)

        # Verify redundant `<think>\n` prefix guard in train_lora_local prevents `<think>\n<think>\n`
        rec_explicit = dict(aug_rec)
        rec_explicit["completion"] = "<think>\n" + comp
        turn_explicit = tll._tokenize_record(rec_explicit, tok, max_seq_len=1792, enable_thinking=True)
        assert turn_explicit is not None
        self.assertEqual(turn_explicit.input_ids, turn.input_ids)

    # 3. parse_tool_call & Audit L2 Thinking-Boundary Tests
    def test_parse_tool_call_thinking_variants_and_audit_l2(self) -> None:
        env = HumanBalatroEnv()
        env.reset("BHT90001")
        pv_bs = env.player_view
        legal_bs = env.legal_actions

        # (a) Implicit leading `...</think>\n\n<tool_call>...` parses cleanly in BOTH modes
        implicit_ok = (
            'A1 Small (300) -> select_blind\n</think>\n\n'
            '<tool_call>\n{"name":"select_blind","arguments":{}}\n</tool_call>'
        )
        for exp in (False, True):
            pr = parse_tool_call(implicit_ok, pv_bs, legal_bs, expect_thinking=exp)
            self.assertTrue(pr.format_ok)
            self.assertTrue(pr.legal_ok)
            self.assertEqual(pr.tool_name, "select_blind")
            self.assertFalse(pr.truncated_in_think)

        # (b) Explicit `<think>...</think>\n\n<tool_call>...` parses cleanly in BOTH modes
        explicit_ok = "<think>\n" + implicit_ok
        for exp in (False, True):
            pr = parse_tool_call(explicit_ok, pv_bs, legal_bs, expect_thinking=exp)
            self.assertTrue(pr.format_ok)
            self.assertTrue(pr.legal_ok)
            self.assertEqual(pr.tool_name, "select_blind")
            self.assertFalse(pr.truncated_in_think)

        # (c) Draft `<tool_call>` inside leading implicit think is ignored in favor of post-</think> call
        draft_then_real = (
            'Maybe <tool_call>\n{"name":"skip_blind","arguments":{}}\n</tool_call> no, play it.\n</think>\n\n'
            '<tool_call>\n{"name":"select_blind","arguments":{}}\n</tool_call>'
        )
        for exp in (False, True):
            pr = parse_tool_call(draft_then_real, pv_bs, legal_bs, expect_thinking=exp)
            self.assertTrue(pr.format_ok and pr.legal_ok)
            self.assertEqual(pr.tool_name, "select_blind")
            self.assertFalse(pr.truncated_in_think)

        # (d) Draft `<tool_call>` inside closed leading think with NO post-</think> call MUST NOT execute!
        draft_only_closed = (
            'Maybe <tool_call>\n{"name":"select_blind","arguments":{}}\n</tool_call> hmm\n</think>\n\nNo call.'
        )
        for exp in (False, True):
            pr = parse_tool_call(draft_only_closed, pv_bs, legal_bs, expect_thinking=exp)
            self.assertFalse(pr.format_ok)
            self.assertFalse(pr.legal_ok)
            self.assertFalse(pr.truncated_in_think)

        # (e) Audit L2: Unclosed EXPLICIT `<think>` containing draft `<tool_call>` MUST flag truncated_in_think & NEVER execute!
        unclosed_explicit = (
            '<think>\nConsidering <tool_call>\n{"name":"select_blind","arguments":{}}\n</tool_call> wait...'
        )
        for exp in (False, True):
            pr = parse_tool_call(unclosed_explicit, pv_bs, legal_bs, expect_thinking=exp)
            self.assertTrue(pr.truncated_in_think)
            self.assertFalse(pr.format_ok)
            self.assertFalse(pr.legal_ok)
            self.assertEqual(pr.vanilla_actions, [])
            self.assertEqual(pr.error_type, "truncated_in_think")

        # (f) Audit L2: Unclosed IMPLICIT thinking under `expect_thinking=True` (no `<think>`, no `</think>`)
        # WITH a draft `<tool_call>` MUST flag `truncated_in_think=True, format_ok=False` & NEVER execute!
        unclosed_implicit = (
            'Need 300 H:4. Trying <tool_call>\n{"name":"select_blind","arguments":{}}\n</tool_call> actually...'
        )
        pr_imp = parse_tool_call(unclosed_implicit, pv_bs, legal_bs, expect_thinking=True)
        self.assertTrue(pr_imp.truncated_in_think)
        self.assertFalse(pr_imp.format_ok)
        self.assertFalse(pr_imp.legal_ok)
        self.assertEqual(pr_imp.vanilla_actions, [])
        self.assertEqual(pr_imp.error_type, "truncated_in_think")

        # (g) Plain truncated thought (no `<tool_call>`, no `</think>`) under `expect_thinking=True`
        pr_plain_trunc = parse_tool_call("Need 300 H:4 D:4. Checking Flush vs Full House...", pv_bs, legal_bs, expect_thinking=True)
        self.assertTrue(pr_plain_trunc.truncated_in_think)
        self.assertFalse(pr_plain_trunc.format_ok)

        # (h) Backward compatibility: `expect_thinking=False` action-only output works identically
        bare_tc = '<tool_call>\n{"name":"select_blind","arguments":{}}\n</tool_call>'
        pr_bare = parse_tool_call(bare_tc, pv_bs, legal_bs, expect_thinking=False)
        self.assertTrue(pr_bare.format_ok and pr_bare.legal_ok)
        self.assertFalse(pr_bare.truncated_in_think)

    # 4. Exact Vanilla Balatro Poker-Hand Classifier Tests
    def test_poker_hand_classifier_all_12_types_and_specials(self) -> None:
        def _mk(tokens: list[str]) -> list[tdb.ParsedCard]:
            return [tdb._parse_playing_card_token(i, t) for i, t in enumerate(tokens)]

        cases = [
            (["KS", "KS", "KS", "KS", "KS"], "Flush Five"),
            (["KH", "KH", "KH", "QH", "QH"], "Flush House"),
            (["AS", "AH", "AC", "AD", "AS"], "Five of a Kind"),
            (["AS", "KS", "QS", "JS", "10S"], "Straight Flush"),
            (["5D", "4D", "3D", "2D", "AD"], "Straight Flush"),
            (["9S", "9H", "9C", "9D", "2S"], "Four of a Kind"),
            (["3S", "3H", "3C", "5D", "5S"], "Full House"),
            (["KD", "QD", "10D", "7D", "3D"], "Flush"),
            (["KS", "QH", "JC", "10D", "9S"], "Straight"),
            (["5S", "4H", "3C", "2D", "AS"], "Straight"),
            (["7S", "7H", "7D", "KC", "2S"], "Three of a Kind"),
            (["QS", "QD", "8H", "8C", "2S"], "Two Pair"),
            (["AS", "AD", "9H", "4C", "2S"], "Pair"),
            (["AS", "KD", "9H", "4C", "2S"], "High Card"),
            (["Stone", "Stone", "Stone"], "High Card"),
            (["KS", "KH", "Stone"], "Pair"),
            (["KD", "QD", "10D", "7D", "3S(Wild)"], "Flush"),
            (["KS", "??", "QS", "JS", "10S"], "facedown"),
        ]
        for toks, expected in cases:
            ht, _ = tdb.classify_played_hand(_mk(toks))
            self.assertEqual(ht, expected, f"Failed on {toks}: got {ht}, expected {expected}")

        # Four Fingers + Smeared + Shortcut special rules
        self.assertEqual(tdb.classify_played_hand(_mk(["KH", "QH", "9H", "2H"]), four_fingers=True)[0], "Flush")
        self.assertEqual(tdb.classify_played_hand(_mk(["KS", "QC", "9S", "5C", "2S"]), smeared=True)[0], "Flush")
        self.assertEqual(tdb.classify_played_hand(_mk(["KS", "JH", "9C", "7D", "5S"]), shortcut=True)[0], "Straight")

    # 5. Real `data/sft_highscore_v2.jsonl` 200-Turn Length & Parser Verification
    def test_real_sft_v2_200_turns_token_lengths_and_parse_ok(self) -> None:
        self.assertTrue(SFT_V2_PATH.exists(), f"Missing {SFT_V2_PATH}")
        tok = self._tok
        recs: list[dict[str, Any]] = []
        with SFT_V2_PATH.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                recs.append(json.loads(s))
                if len(recs) >= 200:
                    break
        self.assertEqual(len(recs), 200)

        think_toks: list[int] = []
        comp_toks: list[int] = []

        for idx, rec in enumerate(recs):
            orig_parsed = tdb.parse_tool_call_json(rec["completion"])
            assert orig_parsed is not None
            orig_name, orig_args, _ = orig_parsed

            aug_rec, info = tdb.augment_record(rec)
            self.assertTrue(info["augmented"], f"Record {idx} failed augmentation")
            rat = str(info["rationale"])
            comp = str(aug_rec["completion"])

            # Verify no forbidden tags inside rationale and exact Qwen3.5 layout
            self.assertNotIn("<think>", comp)
            self.assertIn("\n</think>\n\n<tool_call>\n", comp)
            self.assertNotIn("<tool_call>", rat)

            # Verify strip_thinking_segments + parse_tool_call_json roundtrips exact tool & args!
            cleaned, trunc = strip_thinking_segments(comp, expect_thinking=True)
            self.assertFalse(trunc, f"Record {idx} falsely flagged truncated_in_think")
            roundtrip = tdb.parse_tool_call_json(cleaned)
            assert roundtrip is not None
            self.assertEqual(roundtrip[0], orig_name)
            self.assertEqual(roundtrip[1], orig_args)

            # Verify token lengths
            tt = len(tok.encode(rat, add_special_tokens=False))
            ct = len(tok.encode(comp, add_special_tokens=False)) + 1  # +EOS
            think_toks.append(tt)
            comp_toks.append(ct)

            # Verify _tokenize_record(..., enable_thinking=True) succeeds cleanly
            turn = tll._tokenize_record(aug_rec, tok, max_seq_len=1792, enable_thinking=True)
            self.assertIsNotNone(turn)
            assert turn is not None
            self.assertEqual(turn.comp_len, ct)

        think_toks.sort()
        comp_toks.sort()
        p99_think = tdb._percentile(think_toks, 0.99)
        max_comp = comp_toks[-1]
        self.assertLessEqual(p99_think, 45.0, f"p99 think_tokens too high: {p99_think}")
        self.assertLessEqual(max_comp, 85, f"max total_comp_tokens too high: {max_comp}")

    # 6. Zero Face-Down (`??`) Leakage on Real Jackdaw Amber Acorn / The House / The Mark
    def test_zero_facedown_leakage_amber_acorn_house_and_mark(self) -> None:
        # (a) Amber Acorn: 5 hidden famous Jokers flipped face-down -> MUST NOT leak ANY name!
        hidden_jokers = ["j_baron", "j_blueprint", "j_mime", "j_photograph", "j_hanging_chad"]
        forbidden_names = ["Baron", "Blueprint", "Mime", "Photograph", "Photo", "Hanging Chad", "Chad"]
        g_acorn = _make_boss_game("bl_final_acorn", jokers=hidden_jokers, ante=8, seed="ACORNTHK")
        env_a = HumanBalatroEnv(enable_thinking=True)
        obs_a = env_a._bind_existing_game_for_testing(g_acorn, seed="ACORNTHK")

        for tool_name, args in [
            ("play_hand", {"cards": [0, 1, 2, 3, 4]}),
            ("discard", {"cards": [0, 1]}),
            ("reorder_jokers", {"order": [1, 0, 2, 3, 4]}),
            ("swap_joker", {"index": 0, "direction": "right"}),
            ("sell_card", {"area": "jokers", "index": 0}),
        ]:
            rat = tdb.build_rationale(obs_a, tool_name, args)
            for bad in forbidden_names:
                self.assertNotIn(bad, rat, f"Amber Acorn leaked hidden joker {bad!r} in {rat!r}")
            # Also verify parse_tool_call works on augmented completion
            tc = f'<tool_call>\n{json.dumps({"name": tool_name, "arguments": args}, separators=(",", ":"))}\n</tool_call>'
            comp = tdb.format_thinking_completion(rat, tc)
            pr = parse_tool_call(comp, env_a.player_view, env_a.legal_actions, expect_thinking=True)
            self.assertTrue(pr.format_ok and pr.legal_ok and not pr.truncated_in_think)

        # (b) The House: ALL 8 cards face-down -> MUST classify play as Facedown and NEVER leak any rank/suit!
        g_house = _make_boss_game("bl_house", jokers=["j_joker"], ante=2, seed="HOUSETHK")
        env_h = HumanBalatroEnv(enable_thinking=True)
        obs_h = env_h._bind_existing_game_for_testing(g_house, seed="HOUSETHK")
        self.assertIn("[0] ??", obs_h)
        rat_hp = tdb.build_rationale(obs_h, "play_hand", {"cards": [0, 1, 2, 3, 4]})
        rat_hd = tdb.build_rationale(obs_h, "discard", {"cards": [0, 1, 2]})
        self.assertIn("Facedown", rat_hp)
        self.assertIn("Facedown", rat_hd)
        for hand_name in ("Flush", "Straight", "Full House", "Pair", "3oK", "Three of a Kind"):
            self.assertNotIn(hand_name, rat_hp)
            self.assertNotIn(hand_name, rat_hd)

        # (c) The Mark: face cards drawn face-down -> playing a face-down card MUST say Facedown
        g_mark = _make_boss_game("bl_mark", jokers=["j_photograph", "j_hanging_chad"], ante=3, seed="MARKTHK")
        env_m = HumanBalatroEnv(enable_thinking=True)
        obs_m = env_m._bind_existing_game_for_testing(g_mark, seed="MARKTHK")
        fd_idxs = [i for i, c in enumerate(env_m.player_view["hand"]) if c.get("face_down")]
        if fd_idxs:
            rat_m = tdb.build_rationale(obs_m, "play_hand", {"cards": [fd_idxs[0]]})
            self.assertIn("Facedown", rat_m)
            # Must NOT claim Photo/Chad on a face-down card!
            self.assertNotIn("Photo", rat_m)

    # 7. CF-DPO Augmentation, CLI Single/Batch Modes, and train_cfdpo_local Compatibility
    def test_cfdpo_augmentation_cli_and_loader_compat(self) -> None:
        tok = self._tok
        obs_shop = (
            "BALATRO | Red Deck | White Stake | Ante 5 R13 | PHASE: shop\n"
            "Money: $42 (cap:$25) | Hands: 4 Discards: 4 HandSize: 8 | BestHand: 50,000 | Reroll: $5\n"
            "UPCOMING BOSS: The Plant (22,000): All face cards are debuffed\n"
            "JOKERS (4/5):\n"
            "  [0] Baron - Each King held in hand gives X1.5 Mult [sell:$4]\n"
            "  [1] Mime - Retrigger all card held in hand abilities [sell:$2]\n"
            "  [2] Hanging Chad - Retrigger first played scoring card 2 additional times [sell:$2]\n"
            "  [3] Golden Joker - Earn $4 at end of round [sell:$3]\n"
            "CONSUMABLES (0/2): none\n"
            "SHOP CARDS:\n"
            "  [0] Blueprint $10 - Copies ability of Joker to the right\n"
            "SHOP VOUCHERS:\n"
            "  [0] Retcon $10 - Reroll Boss Blind unlimited times ($10 per roll)\n"
            "HUD: shop | A5 | $42 | H:4 D:4 | - | Boss:The Plant | Jokers:Baron,Mime,Hanging Chad,Golden Joker\n"
            "LEGAL TOOLS: buy_card[0], redeem_voucher[0], reroll{}, next_round{}"
        )
        pair_rec = {
            "system": "You are playing Balatro.",
            "prompt": obs_shop,
            "chosen_action": '<tool_call>\n{"name":"buy_card","arguments":{"index":0}}\n</tool_call>',
            "rejected_action": '<tool_call>\n{"name":"next_round","arguments":{}}\n</tool_call>',
            "weight": 3.5,
            "category": "pivot_shop",
        }

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_p = root / "pairs.jsonl"
            out_p = root / "pairs_think.jsonl"
            in_p.write_text(json.dumps(pair_rec) + "\n", encoding="utf-8")

            rc = tdb.main(["--input", str(in_p), "--output", str(out_p)])
            self.assertEqual(rc, 0)

            out_recs = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(out_recs), 1)
            r0 = out_recs[0]
            self.assertIn("Blueprint", r0["chosen_action"])
            self.assertIn("\n</think>\n\n<tool_call>\n", r0["chosen_action"])
            self.assertIn("\n</think>\n\n<tool_call>\n", r0["rejected_action"])
            self.assertFalse(r0["chosen_action"].startswith("<think>"))

            # Verify train_cfdpo_local loads it cleanly with enable_thinking=True
            tok_pairs = cfdpo.load_preference_pairs([out_p], tok, max_seq_len=1792, enable_thinking=True)
            self.assertEqual(len(tok_pairs), 1)
            p0 = tok_pairs[0]
            self.assertEqual(p0.chosen_ids[-1], tok.eos_token_id)
            self.assertEqual(p0.rejected_ids[-1], tok.eos_token_id)
            # Verify prompt ends with `<think>\n` and chosen does NOT duplicate `<think>`
            prompt_tail = tok.decode(p0.prompt_ids[-3:])
            self.assertIn("<think>", prompt_tail)
            chosen_head = tok.decode(p0.chosen_ids[:4])
            self.assertNotIn("<think>", chosen_head)

            # Also verify batch CLI mode (`--inputs ... --out-dir ...`)
            batch_out = root / "batch_out"
            rc_b = tdb.main(["--inputs", str(in_p), "--out-dir", str(batch_out), "--suffix", "_t"])
            self.assertEqual(rc_b, 0)
            self.assertTrue((batch_out / "pairs_t.jsonl").exists())

    # 8. End-to-End `eval_highscore` + `selfplay_rest_em` with `enable_thinking=True`
    def test_eval_highscore_and_selfplay_enable_thinking_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. eval_highscore with enable_thinking=True and 1 deliberately truncated turn!
            runner_eval = _ThinkingMockRunner(truncate_turn=2)
            ev_out = eh.evaluate_policy_on_suite(
                runner_eval,
                seeds=["BHT77001"],
                deck="b_red",
                stake=1,
                run_id="think_eval_cpu_test",
                output_root=root,
                enable_thinking=True,
                max_new_tokens=144,
                max_turns=25,
                run_audit=True,
            )
            self.assertTrue(ev_out["summary"]["overseer_all_passed"], ev_out["audit"]["report"])
            # Turn 2 was truncated inside implicit thinking -> truncated_in_think_rate MUST be > 0!
            self.assertGreater(ev_out["summary"]["metrics"]["truncated_in_think_rate"], 0.0)
            self.assertEqual(ev_out["summary"]["metrics"]["error_breakdown"].get("truncated_in_think"), 1)

            # 2. selfplay_rest_em with enable_thinking=True MUST preserve thinking traces in rest_em_turns.jsonl!
            sp_dir = root / "sp_think"
            runner_sp = _ThinkingMockRunner(truncate_turn=None)
            sp_sum = sp.run_selfplay_rest_em(
                runner=runner_sp,
                seeds=["BHR88001"],
                out_dir=sp_dir,
                k_per_seed=1,
                batch_size=1,
                max_new_tokens=144,
                enable_thinking=True,
                max_turns=20,
                run_audit=True,
                min_blinds_beaten=0,
                min_best_hand=0.0,
            )
            self.assertTrue(sp_sum["overseer_all_passed"])
            self.assertGreater(sp_sum["selfplay_turns_exported"], 0)
            exported = [
                json.loads(ln)
                for ln in (sp_dir / "rest_em_turns.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertGreater(len(exported), 0)
            for r in exported:
                self.assertIn("\n</think>\n\n<tool_call>\n", r["completion"])
                self.assertFalse(r["completion"].startswith("<think>"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
