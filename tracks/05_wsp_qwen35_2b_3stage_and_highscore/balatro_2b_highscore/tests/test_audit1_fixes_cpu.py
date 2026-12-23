"""Strict CPU-only (`CUDA_VISIBLE_DEVICES=""`) regression unit tests for Audit #1 fixes.

Covers every Critical, High, Medium, and Low fix from `audits/independent_audit_1.md`:
  - C1: Default `--max-seq-len 1792` across `train_lora_local`, `train_cfdpo_local`, `run_stage1_wsp`, `neuron_audit_2b`.
  - C2: `knots_ties_soup.merge_disjoint_direct_sum` anchor semantics in BOTH `"incremental"` & `"absolute"` modes
        (`anchor=2.0, s1=0.1, s2=0.2` -> `2.10` disjoint, `2.15` overlap).
  - C3: Merged init + incremental LoRA -> `final_composed_delta.pt` exact FP32 equivalence + `dt_bias_state.pt`
        preserved in both adapter dir and parent dir + `eval_highscore` sibling `dt_bias_state.pt` auto-load.
  - C4: Independent neutral + Balatro survival token budgets in `build_or_load_nullspace_cache` (`n_extra_tokens > 0`)
        + `_extract_texts_for_nullspace` supporting `.json` array and `.jsonl` with `build_system_prompt()` + chat template.
  - C5: Legal `j_luchador` sell on `bl_manacle` passes `overseer_audit` with 0 DQ flags (no `multi_chicot_manacle`).
  - H1: `_pullback_gdn_z_target` with `RMSNorm(core_attn_out) * norm.weight` aligns exact finite-difference Jacobian.
  - H2 & M3: First diverging token avoids `'re'` / `'buy'` BPE collisions; Dormant-SwiGLU uses chat template,
             exact `HumanBalatroEnv` headers (`SHOP CARDS:`, `JOKERS (...):`), neutral English `X_neg`, and calibrated payload.
  - H3: `overseer_audit` validates `system_prompt_sha256`, requires non-missing state hashes, and audits `run_judge_50.py`.
  - H4: `mine_cfdpo_pairs` exempts DNA Hand-1, The Serpent, Sixth Sense, Ride the Bus, and Steel-holding plays from
        the 1-step chip filter while still dropping non-strategic inferior plays; defaults to `drspectred_teacher_v2`.
  - H5: Default `--max-new-tokens 96` in `eval_highscore`, `run_judge_50`, and `selfplay_rest_em`.
  - H6: Pinned joker `reorder_jokers` fails atomically with zero partial state mutation and no `AssertionError`.
  - M1: `knots_ties_soup` preserves / weighted-averages `dt_bias_state.pt` into exported PEFT & PT dirs.
  - M2: TIES `disjoint_mode="mean"` with convex weights `[0.6, 0.4]` does not under-scale by `1/K`, and single-branch
        `merge_knots_ties_deltas` bypasses magnitude trimming at `density=0.6`.
  - M4: `overseer_audit.compute_suite_metrics` keys `k_per_seed > 1` rollouts by resolved transcript path;
        `selfplay_rest_em` quality-floor + positive-advantage filtering rescues `won_ante8` and `>= 1e5` runs.
  - M5: `dataset_builder` parses ONLY owned sections (shop `Photograph` never tags `PHOTOCHAD`; deck/shop `Steel`
        never tags `has_endless_markers`), plus `--filter-white-winners`, `--min-high-stake-ante`, `--max-select-blind-share`.
  - M6: Combined `lora_sha + wsp_sha + wsp_scale` hash and `normalize_output_root` guard against `results/results/`.
  - L1: `v_blank` tooltip is literally `"Does nothing?"`.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# Strictly enforce CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import jackdaw.engine.actions as act
import torch
import torch.nn as nn
import torch.nn.functional as F
from jackdaw import _core
from jackdaw.core import Game, Legality
from peft import LoraConfig, get_peft_model

PROJ_DIR = Path(__file__).resolve().parents[1]
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src import balatro_tooltips as bt
from src import dataset_builder as db
from src import eval_highscore as eh
from src import knots_ties_soup as kts
from src import mine_cfdpo_pairs as miner
from src import neuron_audit_2b as na
from src import overseer_audit as oa
from src import run_judge_50 as rj
from src import run_stage1_wsp as stage1
from src import selfplay_rest_em as sp
from src import train_cfdpo_local as cfdpo
from src import train_lora_local as tll
from src import wsp_toolkit as wsp
from src.human_balatro_env import HumanBalatroEnv


def _tc(name: str, arguments: dict[str, Any] | None = None) -> str:
    payload = {"name": name, "arguments": arguments or {}}
    return f"<tool_call>\n{json.dumps(payload, separators=(',', ':'))}\n</tool_call>"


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
    seed: str = "AUDITBOSS",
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
        card["edition"] = edition
        new_hand.append(card)
    d["areas"]["hand"] = new_hand
    d["sim"]["next_sort_id"] = nxt
    return _snap_game(d)


# ---------------------------------------------------------------------------
# Minimal Toy Model & Subword-Splitting Tokenizer for CPU WSP/LoRA Tests
# ---------------------------------------------------------------------------
class _MiniRMSNormGated(nn.Module):
    def __init__(self, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(head_dim))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x = hidden_states.float()
        var = x.pow(2).mean(-1, keepdim=True)
        normed = x * torch.rsqrt(var + self.variance_epsilon)
        return (self.weight * normed * F.silu(gate.float())).to(hidden_states.dtype)


class _MiniMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniGDN(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.head_v_dim = d_model // n_heads
        self.in_proj_qkv = nn.Linear(d_model, d_model * 2, bias=False)
        self.in_proj_z = nn.Linear(d_model, d_model, bias=False)
        self.norm = _MiniRMSNormGated(self.head_v_dim)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(n_heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs, seq_len, d = x.shape
        core = self.in_proj_qkv(x)[..., :d].reshape(-1, self.head_v_dim)
        z = self.in_proj_z(x).reshape(-1, self.head_v_dim)
        gated = self.norm(core, z).reshape(bs, seq_len, d)
        return self.out_proj(gated)


class _MiniLayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.linear_attn = _MiniGDN(d_model)
        self.mlp = _MiniMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.1 * self.linear_attn(x)
        x = x + 0.1 * self.mlp(x)
        return x


class _MiniBackbone(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 16, d_mlp: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_MiniLayer(d_model, d_mlp) for _ in range(n_layers)])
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


class _MiniConfig(dict):
    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def to_dict(self) -> dict[str, Any]:
        return dict(self)


class _MiniCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 16, d_mlp: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.config = _MiniConfig(
            vocab_size=vocab_size,
            hidden_size=d_model,
            num_hidden_layers=n_layers,
            tie_word_embeddings=True,
            model_type="qwen3_5",
            _name_or_path="mini-qwen35-cpu",
        )
        self.model = _MiniBackbone(vocab_size=vocab_size, d_model=d_model, d_mlp=d_mlp, n_layers=n_layers)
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

    def prepare_inputs_for_generation(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}


class _SubwordBPEToyTokenizer:
    """Toy tokenizer simulating Qwen3.5 BPE prefix collisions (`re` + `order`/`roll`/`deem`, `buy` + `_card`/`_and`)."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = "right"
        self.truncation_side = "right"
        self._pieces: dict[str, int] = {
            "re": 10,
            "order": 11,
            "roll": 12,
            "deem": 13,
            "buy": 14,
            "_card": 15,
            "_and": 16,
            "_use": 17,
            "_jokers": 18,
            "_hand": 19,
            "_boss": 20,
            "_voucher": 21,
            "swap": 22,
            "_joker": 23,
            "next": 24,
            "_round": 25,
            "play": 26,
        }

    def _id_for(self, tok: str) -> int:
        if tok in self._pieces:
            return self._pieces[tok]
        h = 0
        for ch in tok:
            h = (h * 131 + ord(ch)) % (self.vocab_size - 30)
        return 30 + h

    def _split_subwords(self, word: str) -> list[str]:
        if word.startswith("re") and len(word) > 2:
            rest = word[2:]
            for stem in ("order", "roll", "deem"):
                if rest.startswith(stem):
                    tail = rest[len(stem) :]
                    return ["re", stem] + ([tail] if tail else [])
        if word.startswith("buy") and len(word) > 3:
            rest = word[3:]
            if rest == "_and_use":
                return ["buy", "_and", "_use"]
            return ["buy", rest]
        if word.startswith("swap") and len(word) > 4:
            return ["swap", word[4:]]
        return [word]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        import re

        raw_parts = re.findall(r"[A-Za-z_]+|\d+|[^\sA-Za-z_\d]", str(text))
        ids: list[int] = []
        for p in raw_parts:
            for sub in self._split_subwords(p):
                ids.append(self._id_for(sub))
        return ids or [30]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        chunks = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages]
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n")
        return "\n".join(chunks)

    def __call__(
        self,
        texts: list[str] | str,
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 256,
    ) -> Any:
        if isinstance(texts, str):
            texts = [texts]
        encoded: list[list[int]] = []
        for t in texts:
            ids = self.encode(t)
            if truncation and len(ids) > max_length:
                ids = ids[-max_length:] if self.truncation_side == "left" else ids[:max_length]
            encoded.append(ids)
        max_len = max(len(x) for x in encoded)
        bs = len(encoded)
        input_ids = torch.full((bs, max_len), self.pad_token_id, dtype=torch.long)
        attn = torch.zeros((bs, max_len), dtype=torch.long)
        for i, seq in enumerate(encoded):
            L = len(seq)
            input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
            attn[i, :L] = 1

        class _Batch(dict):
            def to(self, _dev: Any) -> "_Batch":
                return self

        return _Batch({"input_ids": input_ids, "attention_mask": attn})


# ---------------------------------------------------------------------------
# Regression Tests
# ---------------------------------------------------------------------------
class TestAudit1FixesCPU(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    # C1 & H5: Sequence Length & Max New Tokens Defaults
    def test_c1_and_h5_cli_defaults(self) -> None:
        # C1: --max-seq-len == 1792
        orig_argv = sys.argv
        try:
            sys.argv = ["train_lora_local.py", "--train-jsonl", "a.jsonl", "--output-dir", "out"]
            tll_args = tll.parse_args()
            self.assertEqual(tll_args.max_seq_len, 1792)

            sys.argv = ["train_cfdpo_local.py", "--pairs-jsonl", "p.jsonl", "--output-dir", "out"]
            cfdpo_args = cfdpo.parse_args()
            self.assertEqual(cfdpo_args.max_seq_len, 1792)
        finally:
            sys.argv = orig_argv

        s1_args = stage1.build_arg_parser().parse_args(["--train-jsonl", "a.jsonl"])
        self.assertEqual(s1_args.max_seq_len, 1792)

        na_args = na.build_arg_parser().parse_args(["surgical-patch", "--mode", "alphaedit_patch"])
        self.assertEqual(na_args.max_seq_len, 1792)

        # H5: --max-new-tokens == 96
        eh_args = eh.build_arg_parser().parse_args([])
        self.assertEqual(eh_args.max_new_tokens, 96)
        rj_args = rj.build_arg_parser().parse_args(["--seeds", "S1", "--allow-any-count"])
        self.assertEqual(rj_args.max_new_tokens, 96)
        sp_args = sp.build_arg_parser().parse_args(["--out-dir", "out"])
        self.assertEqual(sp_args.max_new_tokens, 96)

    # C2 + M1 + M2: KnOTS-TIES Anchor Semantics, Convex Mean, Single-Branch No-Trim, dt_bias Preservation
    def test_c2_m1_m2_knots_ties_soup_fixes(self) -> None:
        k8 = "model.layers.8.mlp.gate_proj.weight"
        k14 = "model.layers.14.mlp.gate_proj.weight"
        anc = {k8: torch.full((4, 4), 2.0), k14: torch.full((4, 4), 2.0)}

        # C2A: incremental convention (default) -> anchor=2.0, s1=0.1 on L08/L14, s2=0.2 on L14 -> 2.10, 2.15
        s1_inc = {k8: torch.full((4, 4), 0.1), k14: torch.full((4, 4), 0.1)}
        s2_inc = {k14: torch.full((4, 4), 0.2)}
        out_inc, st_inc = kts.merge_disjoint_direct_sum(
            [s1_inc, s2_inc],
            weights=[1.0, 1.0],
            anchor=anc,
            strict_disjoint=False,
            overlap_method="knots_ties",
            delta_convention="incremental",
            density=1.0,
        )
        self.assertEqual(st_inc["delta_convention"], "incremental")
        self.assertAlmostEqual(float(out_inc[k8].mean().item()), 2.10, places=5)
        self.assertAlmostEqual(float(out_inc[k14].mean().item()), 2.15, places=5)

        # C2B: absolute convention -> anchor=2.0, a1=2.1 on L08/L14, a2=2.2 on L14 -> 2.10, 2.15
        a1_abs = {k8: torch.full((4, 4), 2.1), k14: torch.full((4, 4), 2.1)}
        a2_abs = {k14: torch.full((4, 4), 2.2)}
        out_abs, st_abs = kts.merge_disjoint_direct_sum(
            [a1_abs, a2_abs],
            weights=[1.0, 1.0],
            anchor=anc,
            strict_disjoint=False,
            overlap_method="knots_ties",
            delta_convention="absolute",
            density=1.0,
        )
        self.assertEqual(st_abs["delta_convention"], "absolute")
        self.assertAlmostEqual(float(out_abs[k8].mean().item()), 2.10, places=5)
        self.assertAlmostEqual(float(out_abs[k14].mean().item()), 2.15, places=5)

        # M2A: disjoint_mode="mean" with convex weights [0.6, 0.4] MUST NOT under-scale by 1/K!
        t1 = torch.full((4, 4), 10.0)
        t2 = torch.full((4, 4), 20.0)
        m_convex = kts._ties_combine_aligned_tensors(
            [t1, t2], weights=[0.6, 0.4], density=1.0, disjoint_mode="mean"
        )
        self.assertAlmostEqual(float(m_convex.mean().item()), 14.0, places=5)
        m_ident = kts._ties_combine_aligned_tensors(
            [t1, t1.clone()], weights=[0.6, 0.4], density=1.0, disjoint_mode="mean"
        )
        self.assertAlmostEqual(float(m_ident.mean().item()), 10.0, places=5)

        # M2B: single non-colliding specialist in merge_knots_ties_deltas bypasses TIES trimming even at density=0.6
        d_single = torch.arange(1, 17, dtype=torch.float32).reshape(4, 4)
        kt_single, kt_st = kts.merge_knots_ties_deltas(
            [{k8: d_single}, {k14: torch.ones((4, 4))}],
            weights=[1.0, 1.0],
            density=0.6,
        )
        self.assertEqual(kt_st["single_branch_params"], 2)
        self.assertLess(float((kt_single[k8] - d_single).abs().max().item()), 1e-6)

        # M1: dt_bias_state.pt preservation and weighted averaging via CLI
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            anc_dir = root / "anchor"
            s1_dir = root / "spec1"
            s2_dir = root / "spec2"
            kts.export_deltas_to_peft_lora(anc, anc_dir, r=2, lora_alpha=4, dtype=torch.float32)
            kts.export_deltas_to_peft_lora(s1_inc, s1_dir, r=2, lora_alpha=4, dtype=torch.float32)
            kts.export_deltas_to_peft_lora(s2_inc, s2_dir, r=2, lora_alpha=4, dtype=torch.float32)

            dt_k = "model.layers.8.linear_attn.dt_bias"
            torch.save({dt_k: torch.tensor([1.0, 2.0, 3.0, 4.0])}, anc_dir / "dt_bias_state.pt")
            torch.save({dt_k: torch.tensor([1.0, 1.0, 1.0, 1.0])}, s1_dir / "dt_bias_state.pt")
            torch.save({dt_k: torch.tensor([3.0, 3.0, 3.0, 3.0])}, s2_dir / "dt_bias_state.pt")

            out_peft = root / "souped_peft"
            out_pt = root / "souped_pt" / "soup.pt"
            kts.main(
                [
                    "--method",
                    "direct_sum_hybrid",
                    "--anchor",
                    str(anc_dir),
                    "--inputs",
                    str(s1_dir),
                    str(s2_dir),
                    "--weights",
                    "0.25",
                    "0.75",
                    "--delta-convention",
                    "incremental",
                    "--density",
                    "1.0",
                    "--export-peft",
                    str(out_peft),
                    "--export-pt",
                    str(out_pt),
                    "--export-r",
                    "4",
                    "--export-alpha",
                    "8",
                ]
            )
            self.assertTrue((out_peft / "dt_bias_state.pt").exists())
            self.assertTrue((out_pt.parent / "dt_bias_state.pt").exists())
            dt_out = torch.load(out_peft / "dt_bias_state.pt", map_location="cpu", weights_only=True)
            # Weighted average: 0.25 * 1.0 + 0.75 * 3.0 = 2.5
            self.assertTrue(torch.allclose(dt_out[dt_k], torch.full((4,), 2.5), atol=1e-5))

    # C3 & M6: Composed Standalone Delta Equivalence + dt_bias Preservation + eval_highscore Provenance/Output Guard
    def test_c3_and_m6_composed_delta_dt_bias_and_eval_provenance(self) -> None:
        base_stock = _MiniCausalLM(vocab_size=64, d_model=16, d_mlp=32, n_layers=4)
        base_sd = copy.deepcopy(base_stock.state_dict())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Create an anchor PEFT adapter with dt_bias_state.pt + a WSP delta
            k_g0 = "model.layers.0.mlp.gate_proj.weight"
            k_g1 = "model.layers.1.mlp.gate_proj.weight"
            d_anc = {k_g0: torch.randn(32, 2) @ torch.randn(2, 16) * 0.05}
            d_wsp = {k_g0: torch.randn(32, 16) * 0.01}
            anc_dir = root / "anchor_lora"
            kts.export_deltas_to_peft_lora(d_anc, anc_dir, r=2, lora_alpha=4, dtype=torch.float32)
            dt_key = "model.layers.0.linear_attn.dt_bias"
            dt_saved = {dt_key: torch.tensor([0.25, -0.5, 0.75, -0.1], dtype=torch.float32)}
            torch.save(dt_saved, anc_dir / "dt_bias_state.pt")
            wsp_pt = root / "init_wsp.pt"
            wsp.save_deltas_compact(d_wsp, wsp_pt, dtype=torch.float32)

            # Simulate merged init + new incremental LoRA training on L0..L1
            model_train = _MiniCausalLM(vocab_size=64, d_model=16, d_mlp=32, n_layers=4)
            model_train.load_state_dict(base_sd)
            restored_dt = tll.load_optional_dt_bias_state_dict(model_train, anc_dir)
            self.assertIsNotNone(restored_dt)
            store = wsp.BaseWeightStore(model_train, param_names=[k_g0])
            store.apply_deltas(model_train, tll.compose_delta_dicts_fp32(d_wsp, d_anc), restore_first=False)

            lora_cfg = LoraConfig(
                r=2,
                lora_alpha=4,
                target_modules=["gate_proj"],
                layers_to_transform=[0, 1],
                layers_pattern="layers",
            )
            pm = get_peft_model(model_train, lora_cfg)
            with torch.no_grad():
                for n, p in pm.named_parameters():
                    if "lora_B" in n:
                        p.normal_(0.0, 0.05)

            out_dir = root / "spec_out"
            final_dir = out_dir / "final_lora"
            tll.save_checkpoint_bundle(
                pm,
                tokenizer=None,
                out_dir=final_dir,
                meta={"incremental_only": True, "init_adapter": str(anc_dir), "init_wsp_delta": str(wsp_pt)},
                restored_dt_bias_state=restored_dt,
                mirror_dt_bias_dir=out_dir,
            )
            composed_pt = tll.export_standalone_composed_delta(
                final_dir,
                out_dir / "final_composed_delta.pt",
                init_adapter_merged=anc_dir,
                init_wsp_delta=wsp_pt,
                dtype=torch.float32,
            )

            # Both final_lora/dt_bias_state.pt and out_dir/dt_bias_state.pt must exist
            self.assertTrue((final_dir / "dt_bias_state.pt").exists())
            self.assertTrue((out_dir / "dt_bias_state.pt").exists())
            self.assertTrue(composed_pt.exists())

            # Evaluate composed_pt + sibling dt_bias_state.pt onto fresh stock model and check EXACT logit equivalence!
            model_eval = _MiniCausalLM(vocab_size=64, d_model=16, d_mlp=32, n_layers=4)
            model_eval.load_state_dict(base_sd)
            loaded_deltas, _ = wsp.load_deltas_compact(composed_pt)
            eh.apply_wsp_deltas_in_memory(model_eval, loaded_deltas, scale=1.0)
            n_dt = eh._apply_dt_bias_file_in_memory(model_eval, composed_pt.parent / "dt_bias_state.pt")
            self.assertEqual(n_dt, 1)

            x = torch.randint(0, 64, (2, 8))
            pm.eval()
            model_eval.eval()
            with torch.no_grad():
                logits_train = pm(x).logits
                logits_eval = model_eval(x).logits
            self.assertLess(float((logits_train - logits_eval).abs().max().item()), 1e-4)

        # M6: Combined hash & normalize_output_root
        h1 = eh.compute_combined_checkpoint_sha256("aaa", "bbb", wsp_scale=1.0)
        h2 = eh.compute_combined_checkpoint_sha256("aaa", "bbb", wsp_scale=0.5)
        h3 = eh.compute_combined_checkpoint_sha256("aaa", "ccc", wsp_scale=1.0)
        self.assertNotEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertEqual(eh.normalize_output_root(Path("foo/bar/results")), Path("foo/bar"))
        self.assertEqual(eh.normalize_output_root(Path("results")), Path("."))
        self.assertEqual(eh.normalize_output_root(Path("foo/bar")), Path("foo/bar"))

    # C4: Separate Neutral + Survival Token Budgets in build_or_load_nullspace_cache & _extract_texts_for_nullspace
    def test_c4_nullspace_separate_budgets_and_json_prompt_extraction(self) -> None:
        model = _MiniCausalLM(vocab_size=128, d_model=16, d_mlp=32, n_layers=4)
        tok = _SubwordBPEToyTokenizer(vocab_size=128)

        # Deliberately make neutral corpus > max_tokens (e.g. 20 sentences -> ~300 tokens > max_tokens=48)
        neutral_corpus = [
            f"Photosynthesis and thermodynamics govern energy flow across physical systems sentence number {i} extra words here."
            for i in range(20)
        ]
        # Long survival prompts (> 20 tokens each) stored in BOTH .json array and .jsonl
        raw_surv = [
            f"BALATRO | Red Deck | White Stake | Ante {i + 1} R{i + 2} | PHASE: selecting_hand\n"
            f"Money: $25 | HAND (8): [0] KS | [1] KH | [2] QS | [3] JS | [4] 10S | LEGAL TOOLS: play_hand, discard"
            for i in range(6)
        ]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            json_p = root / "preserved_survival_prompts.json"
            json_p.write_text(json.dumps(raw_surv, indent=2), encoding="utf-8")
            jsonl_p = root / "surv.jsonl"
            jsonl_p.write_text(
                "\n".join(json.dumps({"prompt": s}) for s in raw_surv) + "\n", encoding="utf-8"
            )

            ext_json = tll._extract_texts_for_nullspace(json_p, max_items=10, tokenizer=tok)
            ext_jsonl = tll._extract_texts_for_nullspace(jsonl_p, max_items=10, tokenizer=tok)
            self.assertEqual(len(ext_json), len(raw_surv))
            self.assertEqual(len(ext_jsonl), len(raw_surv))
            # Must be formatted with system prompt + chat template!
            self.assertIn("<|im_start|>system", ext_json[0])
            self.assertIn("<|im_start|>user", ext_json[0])
            self.assertIn("BALATRO |", ext_json[0])

            ns_path = root / "ns_cache.pt"
            ns = wsp.build_or_load_nullspace_cache(
                model=model,
                tokenizer=tok,
                cache_path=ns_path,
                layers=[1, 2],
                module_names=["gate_proj"],
                corpus=neutral_corpus,
                extra_texts=ext_json,
                max_tokens=48,
                max_extra_tokens=64,
                extra_max_length=1536,
                extra_tail_tokens=16,
                batch_size=4,
                max_length=64,
                device="cpu",
                force_rebuild=True,
            )
            meta = ns["metadata"]
            self.assertEqual(meta["n_neutral_tokens"], 48)
            self.assertGreater(meta["n_extra_tokens"], 0)
            self.assertEqual(meta["n_extra_tokens"], 64)
            self.assertEqual(ns["n_tokens"], meta["n_neutral_tokens"] + meta["n_extra_tokens"])

    # C5 & H3: Luchador Sell on The Manacle (0 DQ Flags) + Overseer system_prompt_sha256 & Static Audit
    def test_c5_and_h3_luchador_manacle_and_overseer_hardening(self) -> None:
        # C5: Enter bl_manacle with j_luchador -> hand_size 8->7 -> sell j_luchador -> hand_size 7->8 -> 0 DQ flags!
        g_luch = _make_boss_game(
            "bl_manacle",
            jokers=["j_luchador", "j_joker"],
            ante=2,
            seed="LUCHOK1",
            enter_blind=False,
        )
        g_audit = g_luch.clone()
        env = HumanBalatroEnv(endless=True)
        env._bind_existing_game_for_testing(g_luch, seed="LUCHOK1")
        hs_before = env.player_view["game"]["hand_size"]

        o_sel = env.step(_tc("select_blind"))
        self.assertTrue(o_sel.legal_ok)
        hs_debuffed = env.player_view["game"]["hand_size"]
        self.assertEqual(hs_debuffed, hs_before - 1)

        o_sell = env.step(_tc("sell_card", {"area": "jokers", "index": 0}))
        self.assertTrue(o_sell.legal_ok)
        hs_restored = env.player_view["game"]["hand_size"]
        self.assertEqual(hs_restored, hs_before)

        env.step(_tc("play_hand", {"cards": [0]}))
        env.finalize_episode()
        ar = oa.audit_transcript(env.transcript_records, initial_game=g_audit)
        self.assertTrue(ar["passed"], f"Legal Luchador sell on Manacle falsely flagged: {ar['flags']}")
        self.assertEqual(ar["flags"], [])

        # H3A: Tampered system_prompt_sha256 MUST fail with SYSTEM_PROMPT_SHA256_MISMATCH
        tampered_sp = copy.deepcopy(env.transcript_records)
        tampered_sp[0]["system_prompt_sha256"] = "0" * 64
        ar_sp = oa.audit_transcript(tampered_sp, initial_game=g_luch.clone())
        self.assertFalse(ar_sp["passed"])
        self.assertIn("SYSTEM_PROMPT_SHA256_MISMATCH", {f["code"] for f in ar_sp["flags"]})

        # H3B: Missing state_hash_before MUST fail with MISSING_STATE_HASH
        tampered_h = copy.deepcopy(env.transcript_records)
        tampered_h[1]["state_hash_before"] = ""
        ar_mh = oa.audit_transcript(tampered_h, initial_game=g_luch.clone())
        self.assertFalse(ar_mh["passed"])
        self.assertIn("MISSING_STATE_HASH", {f["code"] for f in ar_mh["flags"]})

        # H3C: audit_run default static check includes src/run_judge_50.py and passes cleanly!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "transcripts").mkdir()
            (root / "run_meta.json").write_text(
                json.dumps(
                    {
                        "decoding": {"unconstrained": True},
                        "invalid_action_mode": "retry_then_forfeit",
                        "legality_mode": "vanilla",
                    }
                ),
                encoding="utf-8",
            )
            res = oa.audit_run(root, root / "audit_out")
            self.assertTrue(res["report"]["static_audit"]["passed"], res["report"]["static_audit"]["violations"])
            checked = res["report"]["static_audit"]["checked_files"]
            self.assertTrue(any(Path(f).name == "run_judge_50.py" for f in checked))

    # H1: _pullback_gdn_z_target Exact Jacobian Alignment with Signed RMSNorm(core_attn_out) * norm.weight
    def test_h1_pullback_gdn_z_target_jacobian_sign_and_alignment(self) -> None:
        torch.manual_seed(123)
        d = 16
        W_z = torch.randn(d, d) * 0.3
        W_out = torch.randn(d, d) * 0.3
        k_in = torch.randn(d)
        v_layer = torch.randn(d)
        # Signed RMSNorm(core_attn_out) * norm.weight (half negative, half positive!)
        normed_core = torch.randn(d)
        normed_core[: d // 2] = -normed_core[: d // 2].abs() - 0.5
        normed_core[d // 2 :] = normed_core[d // 2 :].abs() + 0.5

        r_z = stage1._pullback_gdn_z_target(
            k_in, v_layer, W_z, W_out, normed_core_out=normed_core, max_rel_step=10.0
        )
        assert r_z is not None
        # Verify exact finite-difference change in true GDN output positively aligns with v_layer!
        eps = 1e-3
        z0 = W_z @ k_in
        out0 = W_out @ (normed_core * F.silu(z0))
        out1 = W_out @ (normed_core * F.silu(z0 + eps * r_z))
        actual_delta = (out1 - out0) / eps
        cos_sim = float(F.cosine_similarity(actual_delta.unsqueeze(0), v_layer.unsqueeze(0)).item())
        self.assertGreater(cos_sim, 0.5, f"GDN z pullback misaligned with true Jacobian (cos={cos_sim})")

    # H2 & M3: Diverging Token Finder (No 're'/'buy' Collisions) & Dormant-SwiGLU Prompt/Neutral Checks
    def test_h2_and_m3_diverging_tokens_and_dormant_swiglu(self) -> None:
        tok = _SubwordBPEToyTokenizer(vocab_size=128)
        # H2: Shared BPE prefix 're' and 'buy' must diverge AFTER the shared prefix!
        pref_re, p_re, n_re = stage1.resolve_diverging_action_prefix_and_tokens(tok, "reorder_jokers", "reroll")
        self.assertIn(tok._pieces["re"], pref_re)
        self.assertEqual(p_re, tok._pieces["order"])
        self.assertEqual(n_re, tok._pieces["roll"])

        pref_buy, p_buy, n_buy = stage1.resolve_diverging_action_prefix_and_tokens(tok, "buy_card", "buy_and_use")
        self.assertIn(tok._pieces["buy"], pref_buy)
        self.assertEqual(p_buy, tok._pieces["_card"])
        self.assertEqual(n_buy, tok._pieces["_and"])

        # SFT-only locate_decision_tokens on reorder_jokers skips BOTH shared 're' (vs reroll)
        # AND shared 'order' (vs reorder_hand) to target the uniquely disambiguating '_jokers' token!
        loc_sft = stage1.locate_decision_tokens(
            tok,
            prompt_str="BALATRO | PHASE: shop",
            chosen_text=_tc("reorder_jokers", {"order": [1, 0]}),
            rejected_text=None,
        )
        assert loc_sft is not None
        _, pos_sft, neg_sft = loc_sft
        self.assertIsNone(neg_sft)
        self.assertNotEqual(pos_sft, tok._pieces["re"])
        self.assertNotEqual(pos_sft, tok._pieces["order"])
        self.assertEqual(pos_sft, tok._pieces["_jokers"])

        # M3: Built-in Dormant-SwiGLU fallback prompts match exact HumanBalatroEnv headers & run with neutral X_neg
        for rule_spec in na.BUILTIN_SURGICAL_RULES.values():
            for p_txt in rule_spec["fallback_pos_prompts"]:
                self.assertNotIn("SHOP JOKERS:", p_txt)
                self.assertNotIn("(no edition)", p_txt)
                if "PHASE: shop" in p_txt:
                    self.assertIn("JOKERS (", p_txt)

        mini = _MiniCausalLM(vocab_size=128, d_model=16, d_mlp=32, n_layers=4)
        rules = na.build_dormant_rules_from_presets_and_pairs(["buy_core_s_tier_joker"], num_layers=4, neurons_per_rule=2)
        rules[0]["layer_idx"] = 2
        with tempfile.TemporaryDirectory() as td:
            rep = na.run_dormant_swiglu_patch(
                model=mini,
                tokenizer=tok,
                rules=rules,
                out_delta_path=Path(td) / "d.pt",
                out_randctrl_path=Path(td) / "r.pt",
                top_m_dormant=8,
                batch_size=2,
                device="cpu",
                save_dtype=torch.float32,
            )
            self.assertTrue(rep["guardrails_passed"])
            r0 = rep["rules"][0]
            self.assertGreater(r0["n_neutral_neg_tokens"], 0)
            self.assertIn("neutral_max_abs_fire", r0)
            self.assertGreater(r0["payload_norm"], 0.0)

    # H4: CF-DPO Strategic Low-Chip Play Exemptions (DNA Hand-1 & The Serpent)
    def test_h4_cfdpo_strategic_exemptions_dna_and_serpent(self) -> None:
        # 1. DNA Hand-1: Teacher plays 1 King (`[0]`), model plays 5 cards (`[0,1,2,3,4]`) scoring MORE chips -> MUST KEEP!
        g_dna = _make_boss_game("bl_wall", jokers=["j_dna"], ante=2, seed="DNATEST1", enter_blind=True)
        g_dna = _set_hand_specs(
            g_dna,
            [
                ("King", "Spades", "m_steel", "Red", None),
                ("King", "Hearts", "c_base", None, None),
                ("Queen", "Hearts", "c_base", None, None),
                ("Jack", "Hearts", "c_base", None, None),
                ("10", "Hearts", "c_base", None, None),
            ],
        )
        pv_dna = g_dna.player_view(999)
        legal_dna = g_dna.legal_actions(Legality.VANILLA)
        ver_dna = miner.verify_chosen_vs_rejected_one_step(
            game=g_dna,
            pv=pv_dna,
            legal_actions=legal_dna,
            chosen_str=_tc("play_hand", {"cards": [0]}),
            rejected_str=_tc("play_hand", {"cards": [0, 1, 2, 3, 4]}),
            chosen_tool="play_hand",
            rejected_tool="play_hand",
            rejected_was_legal=True,
            enable_macros=True,
            episode_key=999,
        )
        self.assertTrue(ver_dna["keep"], f"DNA Hand-1 1-card play was wrongly discarded: {ver_dna}")
        self.assertEqual(ver_dna.get("strategic_exemption"), "strategic_exempt:dna_hand1_copy")
        self.assertLess(ver_dna["chosen_chips"], ver_dna["rejected_chips"])

        # 2. The Serpent dig: Teacher plays 1 card (`[0]`) to dig +3 cards instead of greedy 5-card play -> MUST KEEP!
        g_serp = _make_boss_game("bl_serpent", jokers=["j_baron", "j_mime"], ante=6, seed="SERPTST1", enter_blind=True)
        g_serp = _set_hand_specs(
            g_serp,
            [
                ("2", "Clubs", "c_base", None, None),
                ("Ace", "Spades", "c_base", None, None),
                ("Ace", "Hearts", "c_base", None, None),
                ("Ace", "Diamonds", "c_base", None, None),
                ("Ace", "Clubs", "c_base", None, None),
            ],
        )
        pv_serp = g_serp.player_view(999)
        legal_serp = g_serp.legal_actions(Legality.VANILLA)
        ver_serp = miner.verify_chosen_vs_rejected_one_step(
            game=g_serp,
            pv=pv_serp,
            legal_actions=legal_serp,
            chosen_str=_tc("play_hand", {"cards": [0]}),
            rejected_str=_tc("play_hand", {"cards": [1, 2, 3, 4]}),
            chosen_tool="play_hand",
            rejected_tool="play_hand",
            rejected_was_legal=True,
            enable_macros=True,
            episode_key=999,
        )
        self.assertTrue(ver_serp["keep"], f"The Serpent dig play was wrongly discarded: {ver_serp}")
        self.assertEqual(ver_serp.get("strategic_exemption"), "strategic_exempt:serpent_dig")

        # 3. Default teacher candidates prefer v2 first
        self.assertEqual(miner.DEFAULT_TEACHER_CANDIDATES[0], "src.drspectred_teacher_v2:DrSpectredTeacher")

        # 4. Sixth Sense single-6, Ride the Bus face-preservation, and Steel-holding exemptions
        pv_sixth = {
            "current_round": {"hands_played": 0, "hands_left": 4},
            "blind": {"key": "bl_small", "disabled": False},
            "jokers": [{"key": "j_sixth_sense", "debuff": False, "face_down": False}],
            "hand": [{"rank": "6", "key": "c_base", "seal": None}, {"rank": "Ace", "key": "c_base", "seal": None}],
        }
        self.assertEqual(
            miner._detect_strategic_low_chip_play_exemption(
                pv_sixth, [0], [0, 1], chosen_beat_blind=False, rejected_beat_blind=False
            ),
            "strategic_exempt:sixth_sense_6",
        )

        pv_bus = {
            "current_round": {"hands_played": 1, "hands_left": 3},
            "blind": {"key": "bl_small", "disabled": False},
            "jokers": [{"key": "j_ride_the_bus", "debuff": False, "face_down": False}],
            "hand": [{"rank": "7", "key": "c_base", "seal": None}, {"rank": "King", "key": "c_base", "seal": None}],
        }
        self.assertEqual(
            miner._detect_strategic_low_chip_play_exemption(
                pv_bus, [0], [1], chosen_beat_blind=False, rejected_beat_blind=False
            ),
            "strategic_exempt:ride_the_bus_preserve",
        )

        pv_steel = {
            "current_round": {"hands_played": 1, "hands_left": 3},
            "blind": {"key": "bl_small", "disabled": False},
            "jokers": [],
            "hand": [
                {"rank": "2", "key": "c_base", "seal": None},
                {"rank": "King", "key": "m_steel", "seal": "Red"},
            ],
        }
        self.assertEqual(
            miner._detect_strategic_low_chip_play_exemption(
                pv_steel, [0], [0, 1], chosen_beat_blind=False, rejected_beat_blind=False
            ),
            "strategic_exempt:steel_hand_preserve",
        )

    # H6 & L1: Pinned Joker Atomic Macro Rejection & Literal Vanilla v_blank Tooltip
    def test_h6_and_l1_pinned_joker_atomic_rejection_and_v_blank(self) -> None:
        # L1
        self.assertEqual(bt.VOUCHER_TOOLTIPS["v_blank"], "Does nothing?")
        self.assertEqual(bt.center_tooltip("v_blank"), "Does nothing?")

        # H6: [Pinned Joker, Baron, Mime]
        g = Game.new("b_red", 1, "PINATOM1")
        g.debug_add("j_joker")
        g.debug_add("j_baron")
        g.debug_add("j_mime")
        d = _snap_load(g)
        d["areas"]["jokers"][0]["stickers"]["pinned"] = True
        g_pin = _snap_game(d)

        env = HumanBalatroEnv(enable_macros=True)
        env._bind_existing_game_for_testing(g_pin, seed="PINATOM1")
        h_before = env.state_hash
        jokers_before = [j["key"] for j in env.player_view["jokers"]]

        # Invalid reorder moving pinned slot 0 -> MUST fail atomically with ZERO state mutation & no AssertionError!
        out_bad = env.step(_tc("reorder_jokers", {"order": [2, 1, 0]}))
        self.assertFalse(out_bad.legal_ok)
        self.assertEqual(out_bad.state_hash_before, h_before)
        self.assertEqual(out_bad.state_hash_after, h_before)
        self.assertEqual([j["key"] for j in env.player_view["jokers"]], jokers_before)

        # Valid reorder keeping pinned slot 0 fixed and swapping [1, 2] -> MUST succeed cleanly!
        out_ok = env.step(_tc("reorder_jokers", {"order": [0, 2, 1]}))
        self.assertTrue(out_ok.legal_ok)
        self.assertEqual([j["key"] for j in env.player_view["jokers"]], ["j_joker", "j_mime", "j_baron"])

    # M4: k_per_seed > 1 Distinct Audit Keys & Self-Play Advantage/Quality Filtering
    def test_m4_distinct_audit_keys_and_selfplay_advantage_filter(self) -> None:
        # Two rollouts of the SAME (seed, stake) where k0 PASSED (score 1e6) and k1 FAILED (DQ -> 0)
        with tempfile.TemporaryDirectory() as td:
            p0 = str((Path(td) / "seed_BHR00000_stake1_k0.jsonl").resolve())
            p1 = str((Path(td) / "seed_BHR00000_stake1_k1.jsonl").resolve())
            eps = [
                {"seed": "BHR00000", "stake": 1, "transcript_path": p0, "best_hand_str": "1000000", "final_ante": 8, "won_ante8": True},
                {"seed": "BHR00000", "stake": 1, "transcript_path": p1, "best_hand_str": "5000000", "final_ante": 9, "won_ante8": True},
            ]
            audits = [
                {"source": p0, "seed": "BHR00000", "stake": 1, "passed": True, "replay_verified": True, "flags": []},
                {"source": p1, "seed": "BHR00000", "stake": 1, "passed": False, "replay_verified": False, "flags": [{"code": "DQ"}]},
            ]
            m = oa.compute_suite_metrics(eps, audits)
            self.assertEqual(m["disqualified_count"], 1)
            self.assertAlmostEqual(m["overseer_pass_rate"], 0.5)
            # Only p0 (1,000,000) counts; p1 is DQ'd to 0 -> arith mean = 500,000!
            self.assertAlmostEqual(m["arith_mean_float"], 500000.0, places=2)

        # Verify selfplay_rest_em quality-floor + positive-advantage defaults & CLI flags
        sp_args = sp.build_arg_parser().parse_args(["--out-dir", "tmp_sp", "--require-positive-advantage"])
        self.assertEqual(sp_args.min_best_hand, 10000.0)
        self.assertEqual(sp_args.min_blinds_beaten, 10)
        self.assertTrue(sp_args.require_positive_advantage)

        # End-to-end check: positive-advantage + quality-floor rejects weak low-blind rollouts,
        # while rescuing a clean won_ante8 / >= 1e5 rollout!
        class _DummyRunner:
            def generate_batch(self, observations: list[str], system_prompts: list[str]) -> eh.BatchGenOutput:
                outs = []
                for obs in observations:
                    if "PHASE: blind_select" in obs:
                        outs.append(_tc("select_blind"))
                    elif "PHASE: selecting_hand" in obs:
                        outs.append(_tc("play_hand", {"cards": [0]}))
                    elif "PHASE: shop" in obs:
                        outs.append(_tc("next_round"))
                    else:
                        outs.append(_tc("skip_pack"))
                return eh.BatchGenOutput(outs, [10] * len(outs), [5] * len(outs), 0.001)

        with tempfile.TemporaryDirectory() as td:
            out_d = Path(td) / "sp_filt"
            # Run with strict defaults (min_blinds_beaten=10, min_best_hand=10000, require_positive_advantage=True):
            # Weak Ante-1 rollouts must be rejected (0 selected)!
            sum_strict = sp.run_selfplay_rest_em(
                runner=_DummyRunner(),
                seeds=["BHR99001"],
                out_dir=out_d,
                k_per_seed=2,
                batch_size=2,
                max_turns=15,
                run_audit=False,
                min_blinds_beaten=10,
                min_best_hand=10000.0,
                require_positive_advantage=True,
            )
            self.assertEqual(sum_strict["selected_episodes"], 0)
            self.assertGreater(sum_strict["rejected_episode_counts"].get("below_min_blinds", 0), 0)

            # Now patch k0's footer to simulate a clean >= 1e5 run and resume -> MUST be rescued!
            t0 = out_d / "transcripts" / "seed_BHR99001_stake1_k0.jsonl"
            lines = [json.loads(ln) for ln in t0.read_text(encoding="utf-8").splitlines() if ln.strip()]
            lines[-1]["best_hand_str"] = "150000"
            lines[-1]["best_hand_graded"] = 150000.0
            t0.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

            sum_rescued = sp.run_selfplay_rest_em(
                runner=_DummyRunner(),
                seeds=["BHR99001"],
                out_dir=out_d,
                k_per_seed=2,
                batch_size=2,
                max_turns=15,
                run_audit=False,
                min_blinds_beaten=10,
                min_best_hand=10000.0,
                require_positive_advantage=True,
            )
            self.assertEqual(sum_rescued["selected_episodes"], 1)
            self.assertEqual(sum_rescued["selected_episode_manifest"][0]["rollout_idx"], 0)

    # M5: Owned-Section-Only Archetype & Endless Markers + Filter-White-Winners & Select-Blind Share Cap
    def test_m5_owned_section_archetype_and_dataset_quality_flags(self) -> None:
        # Prompt with Photograph & Steel in SHOP CARDS / DECK MODS, but NOT owned in JOKERS!
        shop_prompt = (
            "BALATRO | Red Deck | White Stake | Ante 3 R8 | PHASE: shop\n"
            "Money: $25 | Hands: 4 Discards: 4 HandSize: 8 | BestHand: 1.2k\n"
            "JOKERS (2/5):\n"
            "  [0] Hanging Chad (sell:$2) - Retrigger first played card used in scoring 2 additional times\n"
            "  [1] Blueprint (sell:$5) - Copies ability of Joker to the right\n"
            "CONSUMABLES (0/2): none\n"
            "SHOP CARDS:\n"
            "  [0] Photograph ($5) - First played face card gives X2 Mult when scored\n"
            "  [1] Baron ($8) - Each King held in hand gives X1.5 Mult\n"
            "DECK MODS: Steel:1, Glass:1\n"
            "LEGAL TOOLS: buy_card[0,1], reroll($5), next_round\n"
        )
        arch = db.infer_archetype_from_turns([{"prompt_observation": shop_prompt}])
        self.assertNotEqual(arch, "PHOTOCHAD")
        self.assertNotEqual(arch, "BARON_MIME")
        self.assertEqual(arch, "RETRIGGER_SCALING")

        # Prompt with NO endless jokers owned, only Photograph in SHOP CARDS and Steel in DECK MODS -> has_endless_markers=False!
        plain_shop_prompt = (
            "BALATRO | Red Deck | White Stake | Ante 3 R8 | PHASE: shop\n"
            "JOKERS (1/5):\n"
            "  [0] Joker (sell:$1) - +4 Mult\n"
            "SHOP CARDS:\n"
            "  [0] Photograph ($5) - First played face card gives X2 Mult when scored\n"
            "DECK MODS: Steel:1\n"
            "LEGAL TOOLS: next_round\n"
        )
        feats_plain = db.classify_turn_features(plain_shop_prompt, "shop", "next_round", {}, None)
        self.assertFalse(feats_plain["has_endless_markers"])

        # Prompt with owned Baron in JOKERS -> has_endless_markers=True!
        owned_baron_prompt = (
            "BALATRO | Red Deck | White Stake | Ante 8 R22 | PHASE: selecting_hand\n"
            "ACTIVE BLIND: The Wall (100k)\n"
            "JOKERS (2/5):\n"
            "  [0] Baron (sell:$4) - Each King held in hand gives X1.5 Mult\n"
            "  [1] Mime (sell:$3) - Retrigger all card held in hand abilities\n"
            "LEGAL TOOLS: play_hand\n"
        )
        feats_owned = db.classify_turn_features(owned_baron_prompt, "selecting_hand", "play_hand", {"cards": [0]}, "bl_wall")
        self.assertTrue(feats_owned["has_endless_markers"])
        self.assertEqual(db.infer_archetype_from_turns([{"prompt_observation": owned_baron_prompt}]), "BARON_MIME")

        # Verify --filter-white-winners, --min-high-stake-ante, and --max-select-blind-share
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tx_path = root / "synth.jsonl"

            def _make_ep_lines(seed: str, stake: int, final_ante: int, won: bool, best_str: str, n_sb: int, n_play: int) -> list[dict[str, Any]]:
                lines: list[dict[str, Any]] = [
                    {"type": "episode_header", "seed": seed, "deck": "b_red", "stake": stake, "enable_macros": True}
                ]
                t_i = 0
                for _ in range(n_sb):
                    lines.append(
                        {
                            "type": "turn",
                            "turn_idx": t_i,
                            "retry_idx": 0,
                            "legal": True,
                            "parse_ok": True,
                            "phase": "blind_select",
                            "ante": min(final_ante, 2),
                            "prompt_observation": f"BALATRO | Ante 2 | PHASE: blind_select | seed_idx {t_i}",
                            "parsed_tool": {"name": "select_blind", "arguments": {}},
                            "raw_model_output": _tc("select_blind"),
                        }
                    )
                    t_i += 1
                for _ in range(n_play):
                    lines.append(
                        {
                            "type": "turn",
                            "turn_idx": t_i,
                            "retry_idx": 0,
                            "legal": True,
                            "parse_ok": True,
                            "phase": "selecting_hand",
                            "ante": final_ante,
                            "prompt_observation": f"BALATRO | Ante {final_ante} | PHASE: selecting_hand | turn {t_i}",
                            "parsed_tool": {"name": "play_hand", "arguments": {"cards": [0, 1]}},
                            "raw_model_output": _tc("play_hand", {"cards": [0, 1]}),
                        }
                    )
                    t_i += 1
                lines.append(
                    {
                        "type": "episode_footer",
                        "seed": seed,
                        "deck": "b_red",
                        "stake": stake,
                        "final_ante": final_ante,
                        "won_ante8": won,
                        "best_hand_str": best_str,
                        "clean_episode": True,
                        "invalid_turns": 0,
                        "termination_reason": "game_over",
                    }
                )
                return lines

            all_lines = (
                _make_ep_lines("BHT10001", stake=1, final_ante=3, won=False, best_str="2000", n_sb=5, n_play=5)  # drop (weak white)
                + _make_ep_lines("BHT10002", stake=1, final_ante=9, won=True, best_str="500000", n_sb=10, n_play=40)  # keep (won white)
                + _make_ep_lines("BHT10003", stake=8, final_ante=2, won=False, best_str="1000", n_sb=2, n_play=4)  # drop (gold < ante 4)
                + _make_ep_lines("BHT10004", stake=8, final_ante=5, won=False, best_str="8000", n_sb=5, n_play=20)  # keep (gold >= ante 4)
            )
            tx_path.write_text("\n".join(json.dumps(x) for x in all_lines) + "\n", encoding="utf-8")

            out_main = root / "filtered_main.jsonl"
            summary = db.build_datasets(
                inputs=[tx_path],
                out_main=out_main,
                max_turns=100,
                filter_white_winners=True,
                min_high_stake_ante=4,
                max_select_blind_share=0.05,
                seed=42,
            )
            self.assertEqual(summary["episodes_kept"], 2)
            self.assertEqual(summary["low_quality_episodes_rejected"], 2)
            by_act = summary["main_dataset"]["by_action"]
            total_n = summary["main_dataset"]["num_turns"]
            sb_share = by_act.get("select_blind", 0) / max(1, total_n)
            self.assertLessEqual(sb_share, 0.05 + 1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
