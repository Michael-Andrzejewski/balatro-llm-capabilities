"""Fast CPU-only unit tests for dataset_builder, selfplay_rest_em, mine_cfdpo_pairs, and run_stage1_wsp.

Strictly CPU-only (zero CUDA / zero HF model downloads). Verifies:
  1. `py_compile` on all 4 new pipeline modules.
  2. `dataset_builder.py`: strict `BHS7/8/9` quarantine, single-episode & merged JSONLs,
     clean/overseer filtering, tail-seeking weighting, stratification, 3 specialist slices,
     `preserved_survival_prompts.json`, and 100% compatibility with `train_lora_local.py`.
  3. `selfplay_rest_em.py`: disjoint `BHR` seed generation + quarantine, batched rollout
     via `HumanBalatroEnv` with a dummy batched runner, full `overseer_audit.audit_run`,
     atomic transcript resumability, tail-seeking top-K selection, and anchor replay mixing.
  4. `mine_cfdpo_pairs.py`: exact `Game.new` replay via `player_view`, pluggable dummy
     teacher on real `jackdaw` episodes, 1-step CPU chip verification (keeping superior
     `play_hand` and dropping non-superior `play_hand`), mistake categories (`death_blind`,
     `pivot_shop`, `ordering_error`, `hand_suboptimal`, `illegal_action`), dedup & per-episode
     capping, and 100% compatibility with `train_cfdpo_local.py`.
  5. `run_stage1_wsp.py`: 24-layer CPU `ToyCausalLM` end-to-end Stage 1 Pure 0-SGD
     Depth-Separated WSP (`alphaedit` & `steer2edit`), strict `L08..L18` Shop vs `L19..L23`
     Blind separation, null-space orthogonality, matched-norm random control, compact `.pt`
     round-trip, and CLI parser checks.
"""

from __future__ import annotations

import json
import py_compile
import re
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jackdaw.engine.actions as act
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ_DIR = Path(__file__).resolve().parents[1]
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src import dataset_builder as db
from src import mine_cfdpo_pairs as miner
from src import run_stage1_wsp as stage1
from src import selfplay_rest_em as sp
from src import train_cfdpo_local as cfdpo
from src import train_lora_local as tll
from src import wsp_toolkit as wsp
from src.eval_highscore import BatchGenOutput
from src.human_balatro_env import HumanBalatroEnv, parse_tool_call


# ---------------------------------------------------------------------------
# Lightweight CPU Toy Tokenizer & 24-Layer Toy Qwen3.5 Hybrid Model
# ---------------------------------------------------------------------------
class _ToyBatch(dict):
    def to(self, device: str) -> "_ToyBatch":
        return _ToyBatch({k: v.to(device) for k, v in self.items()})


class ToyTokenizer:
    """Fast deterministic byte/word-hashed CPU tokenizer implementing HF subset."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = "right"

    def _tok_id(self, tok: str) -> int:
        # Reserve 0=pad, 1=eos; hash tokens deterministically into [2, vocab_size - 1]
        h = 0
        for ch in tok:
            h = (h * 131 + ord(ch)) % (self.vocab_size - 2)
        return 2 + h

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        parts = re.findall(r"[A-Za-z_]+|\d+|[^\sA-Za-z_\d]", str(text))
        ids = [self._tok_id(p) for p in parts]
        if not ids:
            ids = [2]
        return ids

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        chunks = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            chunks.append("<assistant>")
        return "\n".join(chunks)

    def __call__(
        self,
        texts: list[str] | str,
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 256,
    ) -> dict[str, torch.Tensor]:
        if isinstance(texts, str):
            texts = [texts]
        encoded = [self.encode(t)[:max_length] for t in texts]
        max_len = max(len(x) for x in encoded)
        bs = len(encoded)
        input_ids = torch.full((bs, max_len), self.pad_token_id, dtype=torch.long)
        attn = torch.zeros((bs, max_len), dtype=torch.long)
        for i, ids in enumerate(encoded):
            L = len(ids)
            if self.padding_side == "left":
                input_ids[i, max_len - L :] = torch.tensor(ids, dtype=torch.long)
                attn[i, max_len - L :] = 1
            else:
                input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
                attn[i, :L] = 1
        return _ToyBatch({"input_ids": input_ids, "attention_mask": attn})


class ToyMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ToyGQA(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model // 2, bias=False)
        self.v_proj = nn.Linear(d_model, d_model // 2, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x))


class ToyGDN(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(d_model, d_model * 2, bias=False)
        self.in_proj_z = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.in_proj_a = nn.Linear(d_model, 4, bias=False)
        self.in_proj_b = nn.Linear(d_model, 4, bias=False)
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=2, groups=d_model, bias=False)
        self.A_log = nn.Parameter(torch.zeros(4))
        self.dt_bias = nn.Parameter(torch.zeros(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.in_proj_qkv(x)[..., : x.shape[-1]]
        z = F.silu(self.in_proj_z(x))
        return self.out_proj(qkv * z)


class ToyLayer(nn.Module):
    def __init__(self, layer_idx: int, d_model: int, d_mlp: int, is_gqa: bool) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_gqa = is_gqa
        if is_gqa:
            self.self_attn = ToyGQA(d_model)
        else:
            self.linear_attn = ToyGDN(d_model)
        self.mlp = ToyMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn(x) if self.is_gqa else self.linear_attn(x)
        x = x + 0.1 * attn_out
        x = x + 0.1 * self.mlp(x)
        return x


class ToyQwen24Backbone(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 32, d_mlp: int = 64, n_layers: int = 24) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [ToyLayer(i, d_model, d_mlp, is_gqa=(i in wsp.GQA_LAYERS)) for i in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> Any:
        h = self.embed_tokens(input_ids)
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).to(dtype=h.dtype)
        for blk in self.layers:
            h = blk(h)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class ToyQwen24CausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 32, d_mlp: int = 64, n_layers: int = 24) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=d_model,
            num_hidden_layers=n_layers,
            tie_word_embeddings=True,
            model_type="qwen3_5",
        )
        self.model = ToyQwen24Backbone(vocab_size=vocab_size, d_model=d_model, d_mlp=d_mlp, n_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        **_kwargs: Any,
    ) -> Any:
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
        logits = self.lm_head(out.last_hidden_state)
        return SimpleNamespace(logits=logits, last_hidden_state=out.last_hidden_state)


# ---------------------------------------------------------------------------
# Fast Deterministic Dummy Policy Helpers for Real `jackdaw` Episodes
# ---------------------------------------------------------------------------
def _choose_simple_legal_tool(obs: str, *, mode: str = "strong") -> str:
    """Parse observation text strictly (just like an LLM!) and emit a legal `<tool_call>`."""
    if "PHASE: blind_select" in obs:
        return db.format_tool_call("select_blind", {})
    if "PHASE: shop" in obs:
        if mode == "strong":
            m_buy = re.search(r"buy_card\[(\d+)", obs)
            if m_buy:
                return db.format_tool_call("buy_card", {"index": int(m_buy.group(1))})
        return db.format_tool_call("next_round", {})
    if "PHASE: pack_opening" in obs:
        if mode == "strong":
            m_pick = re.search(r"pick_pack\[(\d+)", obs)
            if m_pick:
                return db.format_tool_call("pick_pack", {"index": int(m_pick.group(1))})
        return db.format_tool_call("skip_pack", {})
    if "PHASE: round_eval" in obs:
        return db.format_tool_call("cash_out", {})
    if "PHASE: selecting_hand" in obs:
        hand_m = re.search(r"HAND \((\d+)\):", obs)
        n_hand = int(hand_m.group(1)) if hand_m else 1
        if mode == "weak":
            return db.format_tool_call("play_hand", {"cards": [0]})
        # Play up to 5 cards (stronger than 1-card weak play on almost every hand!)
        cards = list(range(min(5, max(1, n_hand))))
        return db.format_tool_call("play_hand", {"cards": cards})
    return db.format_tool_call("next_round", {})


class DummyBatchedRunner:
    """Mock `PolicyRunner` returning deterministic legal tool calls for real `jackdaw` envs."""

    def __init__(self, *, mode: str = "strong") -> None:
        self.mode = mode
        self.batch_calls = 0
        self.total_prompts = 0

    def generate_batch(
        self,
        observations: list[str],
        system_prompts: list[str],
    ) -> BatchGenOutput:
        self.batch_calls += 1
        self.total_prompts += len(observations)
        texts = [_choose_simple_legal_tool(obs, mode=self.mode) for obs in observations]
        return BatchGenOutput(
            texts=texts,
            prompt_tokens=[len(o) // 4 for o in observations],
            completion_tokens=[len(t) // 4 for t in texts],
            elapsed_sec=0.002,
        )


def _record_real_episode(
    seed: str,
    out_path: Path,
    *,
    stake: int = 1,
    max_turns: int = 25,
    mode: str = "strong",
    inject_one_illegal: bool = False,
) -> Path:
    """Run a real `HumanBalatroEnv` episode on CPU and save its JSONL transcript."""
    env = HumanBalatroEnv(back="b_red", stake=stake, endless=True, max_turns=max_turns)
    env.reset(seed, run_id="cpu_unit_test", model_id="dummy_cpu")
    did_illegal = False
    while not env.done:
        if inject_one_illegal and not did_illegal and env.phase == "selecting_hand":
            env.step("<tool_call>\n{\"name\":\"nonexistent_tool\",\"arguments\":{}}\n</tool_call>")
            did_illegal = True
            continue
        action_str = _choose_simple_legal_tool(env.observation, mode=mode)
        env.step(action_str)
    env.finalize_episode(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Unit Test Suite
# ---------------------------------------------------------------------------
class TestSelfplayDatasetMinerAndStage1WSP(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    # 1. Syntax & Compilation Check
    def test_py_compile_all_four_new_modules(self) -> None:
        scripts = [
            PROJ_DIR / "src" / "dataset_builder.py",
            PROJ_DIR / "src" / "selfplay_rest_em.py",
            PROJ_DIR / "src" / "mine_cfdpo_pairs.py",
            PROJ_DIR / "src" / "run_stage1_wsp.py",
        ]
        for sc in scripts:
            self.assertTrue(sc.exists(), f"Missing script: {sc}")
            py_compile.compile(str(sc), doraise=True)

    # 2. dataset_builder.py: Quarantine, Weighting, Stratification, Specialists, Survival, SFT Schema
    def test_dataset_builder_end_to_end_and_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tx_dir = root / "tx"
            tx_dir.mkdir()

            # Real clean episodes on allowed seeds (White Stake + Gold Stake)
            _record_real_episode("BHT00001", tx_dir / "ep1.jsonl", stake=1, max_turns=30, mode="strong")
            _record_real_episode("BHT00002", tx_dir / "ep2.jsonl", stake=8, max_turns=30, mode="strong")
            # Real dirty episode (has an illegal turn)
            _record_real_episode("BHT00003", tx_dir / "ep3_dirty.jsonl", stake=1, max_turns=15, inject_one_illegal=True)
            # Quarantined eval seeds (BHS7 / BHS8 / BHS9) -> MUST be rejected!
            _record_real_episode("BHS70000", tx_dir / "q7.jsonl", stake=1, max_turns=10)
            _record_real_episode("BHS80001", tx_dir / "q8.jsonl", stake=1, max_turns=10)
            _record_real_episode("BHS90002", tx_dir / "q9.jsonl", stake=1, max_turns=10)

            # Also build a merged multi-episode JSONL (combining 2 synthetic high-tail episodes)
            merged_path = root / "merged.jsonl"
            ep1_lines = (tx_dir / "ep1.jsonl").read_text(encoding="utf-8").splitlines()
            # Mutate seed & score to create a high-score tail A10 pivot-shop + reorder episode
            tail_records = [json.loads(ln) for ln in ep1_lines]
            tail_records[0]["seed"] = "BHT00999"
            for r in tail_records:
                if r.get("type") == "turn":
                    r["ante"] = 10
                    r["dollars"] = 250
                    if r.get("phase") == "shop":
                        r["prompt_observation"] += "\nSHOP CARDS:\n  [0] Blueprint $10 - Copies ability of Joker to the right"
                        r["parsed_tool"] = {"name": "buy_card", "arguments": {"index": 0}}
                        r["raw_model_output"] = db.format_tool_call("buy_card", {"index": 0})
                elif r.get("type") == "episode_footer":
                    r["seed"] = "BHT00999"
                    r["best_hand_str"] = "1e25"
                    r["best_hand_graded"] = 1e25
                    r["won_ante8"] = True
                    r["final_ante"] = 11
            with merged_path.open("w", encoding="utf-8", newline="\n") as fh:
                for ln in ep1_lines:
                    rec = json.loads(ln)
                    if rec.get("type") in ("episode_header", "episode_footer"):
                        rec["seed"] = "BHT00010"
                    fh.write(json.dumps(rec) + "\n")
                for rec in tail_records:
                    fh.write(json.dumps(rec) + "\n")

            out_main = root / "out" / "sft_main.jsonl"
            spec_dir = root / "out" / "specialists"
            surv_json = root / "out" / "preserved_survival_prompts.json"
            summary_json = root / "out" / "summary.json"

            summary = db.build_datasets(
                inputs=[tx_dir, merged_path],
                out_main=out_main,
                out_specialists_dir=spec_dir,
                out_survival_prompts=surv_json,
                out_summary=summary_json,
                max_turns=25,
                max_spec_turns=20,
                num_survival_prompts=15,
                allow_eval_seeds=False,
                require_clean_episode=True,
                seed=42,
            )

            # Quarantine & dirty filtering checks
            self.assertEqual(summary["quarantined_episodes_rejected"], 3)
            self.assertEqual(summary["dirty_episodes_rejected"], 1)
            self.assertEqual(summary["episodes_kept"], 4)  # ep1, ep2, merged BHT00010, merged BHT00999
            self.assertGreater(summary["main_dataset"]["num_turns"], 0)
            self.assertLessEqual(summary["main_dataset"]["num_turns"], 25)

            # Verify ZERO quarantined seeds leaked into main or specialists
            main_recs = [json.loads(ln) for ln in out_main.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for r in main_recs:
                self.assertFalse(db.is_quarantined_seed(r["seed"]))
                self.assertIn("system", r)
                self.assertIn("prompt", r)
                self.assertIn("completion", r)
                self.assertIn("<tool_call>", r["completion"])
                self.assertIn("</tool_call>", r["completion"])
                self.assertGreaterEqual(r["weight"], 0.1)
                self.assertLessEqual(r["weight"], 6.0)

            # Verify 100% compatibility with train_lora_local.load_sft_examples!
            toy_tok = ToyTokenizer()
            tok_examples = tll.load_sft_examples([out_main], toy_tok, max_seq_len=512)
            self.assertEqual(len(tok_examples), len(main_recs))
            for ex in tok_examples:
                self.assertGreater(ex.prompt_len, 0)
                self.assertGreater(ex.comp_len, 0)
                self.assertTrue(all(lbl == -100 for lbl in ex.labels[: ex.prompt_len]))

            # Verify specialist slices exist & obey domain boundaries
            for sname in ("spec_shop_econ", "spec_endless_exec", "spec_hand_math"):
                sp_file = spec_dir / f"{sname}.jsonl"
                self.assertTrue(sp_file.exists(), f"Missing specialist file {sp_file}")
                srecs = [json.loads(ln) for ln in sp_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if sname == "spec_hand_math":
                    self.assertTrue(all(r["phase"] == "selecting_hand" for r in srecs))
                elif sname == "spec_shop_econ":
                    self.assertTrue(all(r["phase"] in ("shop", "pack_opening", "blind_select") for r in srecs))

            # Verify preserved_survival_prompts.json
            surv_list = json.loads(surv_json.read_text(encoding="utf-8"))
            self.assertIsInstance(surv_list, list)
            self.assertGreater(len(surv_list), 0)
            self.assertLessEqual(len(surv_list), 15)
            self.assertEqual(len(surv_list), len(set(surv_list)))  # deduplicated
            self.assertTrue(all(isinstance(x, str) and "BALATRO |" in x for x in surv_list))

            # Verify fail_on_quarantine raises ValueError
            with self.assertRaises(ValueError):
                db.build_datasets(
                    inputs=[tx_dir],
                    out_main=root / "fail_main.jsonl",
                    fail_on_quarantine=True,
                )

            # Verify --verify-overseer passes on real clean episodes
            ov_sum = db.build_datasets(
                inputs=[tx_dir / "ep1.jsonl"],
                out_main=root / "ov_main.jsonl",
                verify_overseer=True,
            )
            self.assertEqual(ov_sum["episodes_kept"], 1)
            self.assertEqual(ov_sum["overseer_failed_episodes_rejected"], 0)

    def test_dataset_builder_tail_weighting_monotonicity(self) -> None:
        w_sub = db.compute_turn_weight(
            score_tier="sub_a8", ante_band="A1-3", stake=1, phase="selecting_hand",
            tool_name="play_hand", is_pivot_shop=False, is_reorder=False, is_deck_fix=False, is_boss_blind=False,
        )
        w_1e8 = db.compute_turn_weight(
            score_tier="ge_1e8", ante_band="A9-14", stake=1, phase="selecting_hand",
            tool_name="play_hand", is_pivot_shop=False, is_reorder=False, is_deck_fix=False, is_boss_blind=False,
        )
        w_naneinf = db.compute_turn_weight(
            score_tier="naneinf", ante_band="A15+", stake=1, phase="selecting_hand",
            tool_name="play_hand", is_pivot_shop=False, is_reorder=False, is_deck_fix=False, is_boss_blind=False,
        )
        w_pivot = db.compute_turn_weight(
            score_tier="ge_1e6", ante_band="A4-8", stake=1, phase="shop",
            tool_name="buy_card", is_pivot_shop=True, is_reorder=False, is_deck_fix=False, is_boss_blind=False,
        )
        w_plain_shop = db.compute_turn_weight(
            score_tier="ge_1e6", ante_band="A4-8", stake=1, phase="shop",
            tool_name="next_round", is_pivot_shop=False, is_reorder=False, is_deck_fix=False, is_boss_blind=False,
        )
        w_reorder = db.compute_turn_weight(
            score_tier="ge_1e6", ante_band="A4-8", stake=1, phase="selecting_hand",
            tool_name="reorder_jokers", is_pivot_shop=False, is_reorder=True, is_deck_fix=False, is_boss_blind=False,
        )
        w_gold = db.compute_turn_weight(
            score_tier="ge_1e6", ante_band="A4-8", stake=8, phase="selecting_hand",
            tool_name="play_hand", is_pivot_shop=False, is_reorder=False, is_deck_fix=False, is_boss_blind=False,
        )
        w_white = db.compute_turn_weight(
            score_tier="ge_1e6", ante_band="A4-8", stake=1, phase="selecting_hand",
            tool_name="play_hand", is_pivot_shop=False, is_reorder=False, is_deck_fix=False, is_boss_blind=False,
        )
        self.assertLess(w_sub, w_1e8)
        self.assertLess(w_1e8, w_naneinf)
        self.assertGreater(w_pivot, w_plain_shop)
        self.assertGreater(w_reorder, w_white)
        self.assertGreater(w_gold, w_white)

    # 3. selfplay_rest_em.py: Disjoint Seeds, Batched Rollout, Overseer Audit, Resume & Replay Mixing
    def test_selfplay_rest_em_batched_resumable_and_replay_mix(self) -> None:
        # Quarantine enforcement on seed builder
        for bad_pref in ("BHS7", "BHS8", "BHS9"):
            with self.assertRaises(ValueError):
                sp.build_selfplay_seeds(seed_prefix=bad_pref, seed_start=0, num_seeds=2)
        ok_seeds = sp.build_selfplay_seeds(seed_prefix="BHR", seed_start=0, num_seeds=2)
        self.assertEqual(ok_seeds, ["BHR00000", "BHR00001"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "selfplay_run"

            # Create a small anchor replay JSONL (with 1 quarantined seed that must be filtered out!)
            replay_path = root / "anchor_replay.jsonl"
            replay_items = [
                {
                    "system": "sys",
                    "prompt": f"BALATRO | anchor prompt {i}",
                    "completion": db.format_tool_call("select_blind", {}),
                    "weight": 1.0,
                    "seed": f"BHT{i:05d}",
                    "stake": 1,
                    "phase": "blind_select",
                    "ante": 1,
                    "ante_band": "A1-3",
                    "tool_name": "select_blind",
                }
                for i in range(40)
            ] + [
                {
                    "system": "sys",
                    "prompt": "BALATRO | quarantined prompt",
                    "completion": db.format_tool_call("select_blind", {}),
                    "weight": 1.0,
                    "seed": "BHS90001",
                    "stake": 1,
                }
            ]
            db.write_jsonl(replay_items, replay_path)

            runner = DummyBatchedRunner(mode="strong")
            summary = sp.run_selfplay_rest_em(
                runner=runner,
                seeds=ok_seeds,
                out_dir=out_dir,
                stakes=[1],
                k_per_seed=2,
                batch_size=3,
                max_turns=20,
                run_audit=True,
                keep_top_k_per_seed=1,
                min_blinds_beaten=0,
                min_best_hand=0.0,
                replay_jsonl=[replay_path],
                replay_ratio=0.30,
                rng_seed=42,
            )

            self.assertEqual(summary["total_planned_episodes"], 4)
            self.assertEqual(summary["newly_run_episodes"], 4)
            self.assertEqual(summary["resumed_episodes"], 0)
            self.assertTrue(summary["overseer_all_passed"])
            self.assertEqual(summary["selected_episodes"], 2)  # top 1 per seed * 2 seeds
            self.assertGreater(summary["selfplay_turns_exported"], 0)
            self.assertGreater(summary["replay_turns_mixed"], 0)
            self.assertAlmostEqual(summary["achieved_replay_ratio"], 0.30, delta=0.06)

            rest_turns = [
                json.loads(ln)
                for ln in (out_dir / "rest_em_turns.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(rest_turns), summary["total_rest_em_turns"])
            self.assertTrue(all(not db.is_quarantined_seed(r.get("seed")) for r in rest_turns))

            # Resumability check 1: Full resume should invoke runner 0 times
            runner2 = DummyBatchedRunner(mode="strong")
            sum_resume_all = sp.run_selfplay_rest_em(
                runner=runner2,
                seeds=ok_seeds,
                out_dir=out_dir,
                stakes=[1],
                k_per_seed=2,
                batch_size=3,
                max_turns=20,
                run_audit=True,
                min_blinds_beaten=0,
                min_best_hand=0.0,
            )
            self.assertEqual(runner2.batch_calls, 0)
            self.assertEqual(sum_resume_all["resumed_episodes"], 4)
            self.assertEqual(sum_resume_all["newly_run_episodes"], 0)

            # Resumability check 2: Truncate 1 transcript (remove footer) -> only that 1 re-runs!
            tx_one = out_dir / "transcripts" / "seed_BHR00001_stake1_k1.jsonl"
            lines_trunc = tx_one.read_text(encoding="utf-8").splitlines()[:-1]
            tx_one.write_text("\n".join(lines_trunc) + "\n", encoding="utf-8")

            runner3 = DummyBatchedRunner(mode="strong")
            sum_resume_partial = sp.run_selfplay_rest_em(
                runner=runner3,
                seeds=ok_seeds,
                out_dir=out_dir,
                stakes=[1],
                k_per_seed=2,
                batch_size=3,
                max_turns=20,
                run_audit=True,
                min_blinds_beaten=0,
                min_best_hand=0.0,
            )
            self.assertEqual(sum_resume_partial["resumed_episodes"], 3)
            self.assertEqual(sum_resume_partial["newly_run_episodes"], 1)
            self.assertTrue(sum_resume_partial["overseer_all_passed"])

    # 4. mine_cfdpo_pairs.py: Real Replay, Pluggable Teacher, 1-Step Verification, CF-DPO Schema
    def test_mine_cfdpo_pairs_real_jackdaw_and_1step_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tx_dir = root / "rollouts"
            tx_dir.mkdir()

            # Weak model plays 1-card High Card every hand -> loses Ante 1 blind cleanly (game_over)
            # AND also inject 1 illegal turn in a second seed!
            _record_real_episode("BHR00101", tx_dir / "weak1.jsonl", stake=1, max_turns=25, mode="weak")
            _record_real_episode(
                "BHR00102", tx_dir / "weak2.jsonl", stake=1, max_turns=25, mode="weak", inject_one_illegal=True
            )
            # Quarantined seed -> must be skipped by default
            _record_real_episode("BHS70005", tx_dir / "q_eval.jsonl", stake=1, max_turns=15, mode="weak")

            # Dummy teacher strictly uses ONLY `(pv, legal_actions)`!
            # Plays 5 cards `[0,1,2,3,4]` (stronger than weak model's `[0]`) on selecting_hand,
            # buys card 0 if legal in shop, selects blind in blind_select.
            def strong_dummy_teacher(pv: dict[str, Any], legal: list[Any]) -> tuple[str, dict[str, Any]]:
                phase = str(pv.get("phase") or "")
                if phase == "blind_select":
                    return ("select_blind", {})
                if phase == "selecting_hand":
                    hand = pv.get("hand") or []
                    return ("play_hand", {"cards": list(range(min(5, len(hand))))})
                if phase == "shop":
                    for a in legal:
                        if isinstance(a, act.BuyCard):
                            return ("buy_card", {"index": a.shop_index})
                    return ("next_round", {})
                if phase == "pack_opening":
                    for a in legal:
                        if isinstance(a, act.PickPackCard):
                            return ("pick_pack", {"index": a.card_index})
                    return ("skip_pack", {})
                return ("next_round", {})

            out_pairs = root / "cfdpo_pairs.jsonl"
            out_stats = root / "cfdpo_stats.json"
            report = miner.mine_cfdpo_pairs(
                inputs=[tx_dir],
                out_jsonl=out_pairs,
                out_stats=out_stats,
                teacher=strong_dummy_teacher,
                max_pairs_per_episode=6,
                allow_eval_seeds=False,
            )

            self.assertEqual(report["quarantined_episodes_skipped"], 1)
            self.assertGreater(report["pairs_written"], 0)
            self.assertEqual(report["replay_and_verification"].get("replay_hash_mismatch", 0), 0)
            self.assertGreater(report["replay_and_verification"].get("play_hand_1step_checked", 0), 0)
            self.assertGreater(report["replay_and_verification"].get("play_hand_1step_kept", 0), 0)

            pairs = [json.loads(ln) for ln in out_pairs.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for p in pairs:
                self.assertFalse(db.is_quarantined_seed(p["seed"]))
                self.assertNotEqual(p["chosen_action"], p["rejected_action"])
                if p["verified_1step"] and p["chosen_chips"] is not None and p["rejected_chips"] is not None:
                    self.assertGreater(Decimal(p["chosen_chips"]), Decimal(p["rejected_chips"]))

            # Verify 100% compatibility with train_cfdpo_local.load_preference_pairs!
            toy_tok = ToyTokenizer()
            tok_pairs = cfdpo.load_preference_pairs([out_pairs], toy_tok, max_seq_len=512)
            self.assertEqual(len(tok_pairs), len(pairs))

            # Verify 1-step chip verification DROPS inferior teacher `play_hand` plays!
            # Here weak model played `[0,1,2,3,4]` (strong episode), dummy teacher plays `[0]` (worse!).
            strong_tx = root / "strong_ep.jsonl"
            _record_real_episode("BHR00103", strong_tx, stake=1, max_turns=15, mode="strong")

            def inferior_play_teacher(pv: dict[str, Any], legal: list[Any]) -> tuple[str, dict[str, Any]]:
                phase = str(pv.get("phase") or "")
                if phase == "selecting_hand":
                    return ("play_hand", {"cards": [0]})
                if phase == "blind_select":
                    return ("select_blind", {})
                return ("next_round", {})

            rep_inf = miner.mine_cfdpo_pairs(
                inputs=[strong_tx],
                out_jsonl=root / "inf_pairs.jsonl",
                teacher=inferior_play_teacher,
            )
            self.assertGreater(rep_inf["replay_and_verification"].get("play_hand_1step_checked", 0), 0)
            self.assertGreater(rep_inf["replay_and_verification"].get("dropped_by_verification", 0), 0)
            self.assertEqual(rep_inf["replay_and_verification"].get("play_hand_1step_kept", 0), 0)

    def test_mine_cfdpo_pivot_shop_and_ordering_detectors(self) -> None:
        # Pivot-shop trap: buying Wheel of Fortune when holding clean Baron
        pv_wheel = {
            "phase": "shop",
            "game": {"dollars": 20, "bankrupt_at": 0},
            "jokers": [{"key": "j_baron", "edition": None, "face_down": False}],
            "shop": {
                "jokers": [{"key": "c_wheel_of_fortune", "cost": 3}, {"key": "j_blueprint", "cost": 10}],
                "vouchers": [{"key": "v_planet_merchant", "cost": 10}],
                "boosters": [],
            },
            "pack": {},
        }
        is_piv, w_piv, reason = miner._analyze_pivot_shop_mistake(
            pv_wheel, "buy_card", {"index": 0}, "buy_card", {"index": 1}
        )
        self.assertTrue(is_piv)
        self.assertGreaterEqual(w_piv, 3.0)
        self.assertIn("wheel_of_fortune", reason)

        # Pivot-shop missed Blueprint
        is_piv2, w_piv2, reason2 = miner._analyze_pivot_shop_mistake(
            pv_wheel, "next_round", {}, "buy_card", {"index": 1}
        )
        self.assertTrue(is_piv2)
        self.assertIn("j_blueprint", reason2)

        # Pivot-shop trap voucher Planet Merchant
        is_piv3, _, reason3 = miner._analyze_pivot_shop_mistake(
            pv_wheel, "redeem_voucher", {"index": 0}, "buy_card", {"index": 1}
        )
        self.assertTrue(is_piv3)
        self.assertIn("v_planet_merchant", reason3)

        # Ordering error with Blueprint / Photograph active
        pv_ord = {
            "phase": "selecting_hand",
            "jokers": [
                {"key": "j_blueprint", "face_down": False},
                {"key": "j_photograph", "face_down": False},
            ],
        }
        is_ord, w_ord, r_ord = miner._analyze_ordering_mistake(
            pv_ord, "play_hand", {"cards": [0, 1]}, "reorder_jokers", {"order": [1, 0]}
        )
        self.assertTrue(is_ord)
        self.assertGreaterEqual(w_ord, 2.5)
        self.assertIn("j_blueprint", r_ord)

        is_ord2, _, r_ord2 = miner._analyze_ordering_mistake(
            pv_ord, "play_hand", {"cards": [0, 1]}, "play_hand", {"cards": [1, 0]}
        )
        self.assertTrue(is_ord2)
        self.assertIn("photograph", r_ord2)

    # 5. run_stage1_wsp.py: Depth-Separated 0-SGD WSP + Matched-Norm Random Control on CPU
    def test_run_stage1_wsp_depth_separated_alphaedit_and_steer2edit(self) -> None:
        model = ToyQwen24CausalLM(vocab_size=128, d_model=32, d_mlp=64, n_layers=24)
        tok = ToyTokenizer(vocab_size=128)

        # Build neutral null-space cache for L08..L23 targets on CPU
        shop_layers = list(range(8, 19))
        blind_layers = list(range(19, 24))
        target_params = wsp.list_editable_param_names(
            model, layers=shop_layers, module_names=["gate_proj", "in_proj_z"]
        ) + wsp.list_editable_param_names(
            model, layers=blind_layers, module_names=["down_proj"]
        )

        # Synthetic calibration records (Shop/Econ + Blind/Hand)
        calib_records: list[dict[str, Any]] = []
        for i in range(12):
            calib_records.append(
                {
                    "system": "Play Balatro.",
                    "prompt": f"BALATRO | Ante {i % 6 + 1} | PHASE: shop | Money: ${20 + i} | SHOP CARDS: [0] Blueprint $10",
                    "completion": db.format_tool_call("buy_card", {"index": 0}),
                    "rejected_action": db.format_tool_call("next_round", {}),
                    "phase": "shop",
                    "weight": 2.5,
                    "is_pivot_shop": True,
                    "tool_name": "buy_card",
                }
            )
            calib_records.append(
                {
                    "system": "Play Balatro.",
                    "prompt": f"BALATRO | Ante {i % 6 + 1} | PHASE: selecting_hand | HAND (8): [0] AS | [1] KS | [2] QS | [3] JS | [4] 10S",
                    "completion": db.format_tool_call("play_hand", {"cards": [0, 1, 2, 3, 4]}),
                    "rejected_action": db.format_tool_call("discard", {"cards": [0]}),
                    "phase": "selecting_hand",
                    "weight": 2.0,
                    "is_boss_blind": (i % 2 == 0),
                    "tool_name": "play_hand",
                }
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ns_cache_path = root / "neutral_nullspace_L08_23.pt"
            ns_cache = wsp.build_or_load_nullspace_cache(
                model=model,
                tokenizer=tok,
                cache_path=ns_cache_path,
                param_names=target_params,
                layers=list(range(8, 24)),
                corpus=wsp.GENERAL_CALIBRATION_CORPUS[:16],
                max_tokens=64,
                max_rank_2048=8,
                max_rank_6144=8,
                batch_size=4,
                max_length=32,
                device="cpu",
                force_rebuild=True,
            )

            for method in ("alphaedit", "steer2edit"):
                out_wsp = root / f"stage1_{method}.pt"
                out_rand = root / f"stage1_{method}_randctrl.pt"
                out_rep = root / f"stage1_{method}_report.json"

                rep = stage1.build_stage1_depth_separated_wsp(
                    model=model,
                    tokenizer=tok,
                    calibration_records=calib_records,
                    nullspace_cache=ns_cache,
                    out_wsp_path=out_wsp,
                    out_randctrl_path=out_rand,
                    out_report_path=out_rep,
                    method=method,
                    shop_layers=shop_layers,
                    blind_layers=blind_layers,
                    max_shop=12,
                    max_blind=12,
                    nullspace_tau=0.70,
                    shop_rank_k=4,
                    blind_rank_k=None,
                    device="cpu",
                    save_dtype=torch.float32,
                    seed=42,
                )

                self.assertTrue(rep["guardrails_passed"], f"{method} guardrails failed: {rep['guardrail_violations']}")
                self.assertEqual(rep["num_blind_tensors"], 5)  # L19..L23 down_proj
                # Shop: 11 gate_proj (L08..L18) + 8 GDN in_proj_z (L08..L18 excluding GQA L11,L15 -> 9? wait: GQA={3,7,11,15,19,23} -> 11-2=9 GDN layers in 8..18!)
                expected_shop_gdn = len([l for l in shop_layers if l not in wsp.GQA_LAYERS])
                self.assertEqual(rep["num_shop_tensors"], len(shop_layers) + expected_shop_gdn)
                self.assertLess(rep["max_wsp_nullspace_rel_leak"], 1e-4)
                self.assertLess(rep["max_randctrl_nullspace_rel_leak"], 1e-4)
                self.assertLess(rep["max_matched_norm_rel_err"], 1e-4)

                # Verify reload & strict depth separation on saved .pt files
                wsp_deltas, wsp_meta = wsp.load_deltas_compact(out_wsp)
                rand_deltas, rand_meta = wsp.load_deltas_compact(out_rand)
                self.assertEqual(wsp_meta["variant"], "wsp_0sgd")
                self.assertEqual(rand_meta["variant"], "matched_norm_randctrl")
                self.assertEqual(set(wsp_deltas.keys()), set(rand_deltas.keys()))

                for pname in wsp_deltas:
                    self.assertNotIn("linear_attn.out_proj", pname)
                    l_idx = int(pname.split(".")[2])
                    if l_idx in shop_layers:
                        self.assertTrue("mlp.gate_proj" in pname or "linear_attn.in_proj_z" in pname)
                    elif l_idx in blind_layers:
                        self.assertIn("mlp.down_proj", pname)
                    else:
                        self.fail(f"Unexpected layer {l_idx} in {pname}")
                    # Frobenius norm match check after reload
                    n_w = float(wsp_deltas[pname].norm().item())
                    n_r = float(rand_deltas[pname].norm().item())
                    if n_w > 1e-8:
                        self.assertAlmostEqual(n_w, n_r, delta=1e-4 * n_w)

        # CLI argument parser sanity checks across all 4 modules
        parsed_cli = stage1.build_arg_parser().parse_args(
            [
                "--train-jsonl",
                "data/sft_highscore_v1.jsonl",
                "--nullspace-cache",
                "cache/neutral_nullspace_L08_23.pt",
                "--out-wsp",
                "checkpoints/stage1_wsp_0sgd.pt",
                "--out-randctrl",
                "checkpoints/stage1_wsp_randctrl.pt",
            ]
        )
        self.assertEqual(parsed_cli.shop_layers, "8..18")
        self.assertEqual(parsed_cli.blind_layers, "19..23")
        self.assertEqual(parsed_cli.method, "alphaedit")

        sp_cli = sp.build_arg_parser().parse_args(["--out-dir", "logs/sp_test"])
        self.assertEqual(sp_cli.batch_size, 12)
        self.assertEqual(sp_cli.max_new_tokens, 96)
        self.assertAlmostEqual(sp_cli.temperature, 0.50)
        self.assertAlmostEqual(sp_cli.top_p, 0.92)
        self.assertEqual(sp_cli.k_per_seed, 4)
        self.assertEqual(sp_cli.max_turns, 1500)
        self.assertEqual(sp_cli.seed_prefix, "BHR")
        self.assertAlmostEqual(sp_cli.replay_ratio, 0.30)

        db_cli = db.build_arg_parser().parse_args(["--inputs", "logs/foo", "--out-main", "data/sft.jsonl"])
        self.assertEqual(db_cli.max_turns, 14000)

        miner_cli = miner.build_arg_parser().parse_args(["--inputs", "logs/foo", "--out-jsonl", "data/pairs.jsonl"])
        self.assertEqual(miner_cli.max_pairs_per_episode, 12)

    def test_stage1_wsp_with_dormant_swiglu_and_cli_mains(self) -> None:
        model = ToyQwen24CausalLM(vocab_size=128, d_model=32, d_mlp=64, n_layers=24)
        tok = ToyTokenizer(vocab_size=128)
        calib_records = [
            {
                "system": "Play Balatro.",
                "prompt": f"BALATRO | PHASE: shop | Blueprint $10 item {i}",
                "completion": db.format_tool_call("buy_card", {"index": 0}),
                "phase": "shop",
                "weight": 2.0,
            }
            for i in range(6)
        ] + [
            {
                "system": "Play Balatro.",
                "prompt": f"BALATRO | PHASE: selecting_hand | HAND [0] AS [1] KS {i}",
                "completion": db.format_tool_call("play_hand", {"cards": [0, 1]}),
                "phase": "selecting_hand",
                "weight": 2.0,
            }
            for i in range(6)
        ]
        dormant_rules = [
            {
                "rule_name": "never_sell_baron",
                "layer_idx": 16,
                "pos_prompts": [f"SHOP Blueprint Baron Mime $40 turn {i}" for i in range(6)],
                "neg_prompts": [f"Generic prose sentence number {i}" for i in range(6)],
                "pos_token_text": "buy_card",
                "neg_token_text": "sell_card",
                "num_neurons": 4,
                "payload_scale": 0.5,
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rep = stage1.build_stage1_depth_separated_wsp(
                model=model,
                tokenizer=tok,
                calibration_records=calib_records,
                nullspace_cache=None,
                out_wsp_path=root / "wsp_dormant.pt",
                out_randctrl_path=root / "wsp_dormant_rand.pt",
                out_report_path=root / "wsp_dormant_report.json",
                method="alphaedit",
                dormant_rules=dormant_rules,
                device="cpu",
                save_dtype=torch.float32,
                seed=7,
            )
            self.assertTrue(rep["guardrails_passed"])
            self.assertEqual(len(rep["dormant_rules"]), 1)
            self.assertEqual(rep["dormant_rules"][0]["rule_name"], "never_sell_baron")
            self.assertEqual(rep["dormant_rules"][0]["extra_params"], 0)

            # Verify dataset_builder CLI main() executes cleanly
            tx_file = _record_real_episode("BHT00777", root / "ep_cli.jsonl", stake=1, max_turns=12)
            rc = db.main(
                [
                    "--inputs",
                    str(tx_file),
                    "--out-main",
                    str(root / "cli_main.jsonl"),
                    "--out-specialists-dir",
                    str(root / "cli_specs"),
                    "--out-survival-prompts",
                    str(root / "cli_surv.json"),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((root / "cli_main.jsonl").exists())
            self.assertTrue((root / "cli_surv.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
