"""Fast, strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) unit tests for Stage 5 & Hour-12 Judge modules.

Covers:
  1. `py_compile` verification of `src/campaign_board.py`, `src/neuron_audit_2b.py`, `src/run_judge_50.py`.
  2. `src/campaign_board.py`:
     - Scanning `results/**/summary.json` and nested `results/results/**/summary.json` + matching
       `audits/**/overseer_report.json` and `results/audits/**/overseer_report.json`.
     - Suite classification across `dev20`, `val50`, `black10`, `gold10`, `holdout50`, `custom`.
     - Exact `Decimal(prec=60)` descending sort (including `1e307`/`1e100` overflow-safe ordering).
     - All required tracked fields, Overseer reconciliation, JSON + Markdown generation, and CLI.
  3. `src/neuron_audit_2b.py`:
     - `analyze`: Fast QR-SVD vs dense SVD exact spectral equivalence (`<1e-4`), top-K MLP neuron
       index recovery (`gate_proj`/`up_proj` rows, `down_proj` cols), cross-band `L08..L18` vs
       `L19..L23` overlap, `dt_bias` memory-horizon shift sign (`delta < 0` lengthened, `delta > 0`
       shortened), and JSON/Markdown CLI outputs.
     - `surgical-patch --mode svd_denoise`: Fixed `--rank-k` & adaptive `--var-tau` + null-space
       projection orthogonality (`rel_leak < 1e-5`) + exact matched-norm random control `.pt`.
     - `surgical-patch --mode alphaedit_patch` & `--mode dormant_swiglu`: CLI parser tests +
       end-to-end CPU functional tests on a lightweight `ToyCausalLM` + `ToyTokenizer`.
  4. `src/run_judge_50.py`:
     - Seed parsing (`--seeds`, `--seeds-file` with comments/commas/whitespace), exact-50 count
       validation (`--allow-any-count`, `--strict-count`, duplicate detection), CLI defaults, and
       full end-to-end CPU mock-runner integration with real `HumanBalatroEnv` + `overseer_audit`.
"""

from __future__ import annotations

import json
import os
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# Enforce strict CPU-only execution (RTX 5070 is busy with Anchor SFT)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ_DIR = Path(__file__).resolve().parents[1]
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src import campaign_board as cb
from src import eval_highscore as eh
from src import knots_ties_soup as kts
from src import neuron_audit_2b as na
from src import run_judge_50 as rj
from src import wsp_toolkit as wsp


# ---------------------------------------------------------------------------
# Lightweight CPU Toy Qwen3.5 Hybrid Model & Tokenizer (0 CUDA, <0.2s)
# ---------------------------------------------------------------------------
class _ToyMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyGQA(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model // 2, bias=False)
        self.v_proj = nn.Linear(d_model, d_model // 2, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x))


class _ToyGDN(nn.Module):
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


class _ToyLayer(nn.Module):
    def __init__(self, layer_idx: int, d_model: int, d_mlp: int, is_gqa: bool) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_gqa = is_gqa
        if is_gqa:
            self.self_attn = _ToyGQA(d_model)
        else:
            self.linear_attn = _ToyGDN(d_model)
        self.mlp = _ToyMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn(x) if self.is_gqa else self.linear_attn(x)
        x = x + 0.1 * attn_out
        x = x + 0.1 * self.mlp(x)
        return x


class _ToyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 24, d_mlp: int = 48, n_layers: int = 6) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [_ToyLayer(i, d_model, d_mlp, is_gqa=(i % 3 == 2)) for i in range(n_layers)]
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


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 24, d_mlp: int = 48, n_layers: int = 6) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=d_model,
            num_hidden_layers=n_layers,
            tie_word_embeddings=True,
            model_type="qwen3_5",
        )
        self.model = _ToyBackbone(vocab_size=vocab_size, d_model=d_model, d_mlp=d_mlp, n_layers=n_layers)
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


class _ToyTokenizer:
    """Deterministic lightweight word/char hash tokenizer for pure-CPU model unit tests."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = [t for t in str(text).replace("{", " { ").replace("}", " } ").replace('"', ' " ').split() if t]
        if not toks:
            return [2]
        return [2 + (sum(ord(c) * (idx + 1) for idx, c in enumerate(tok)) % (self.vocab_size - 2)) for tok in toks]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def __call__(
        self,
        texts: list[str] | str,
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 192,
    ) -> Any:
        if isinstance(texts, str):
            texts = [texts]
        encoded = [self.encode(t)[:max_length] for t in texts]
        max_len = max(len(x) for x in encoded)
        ids = torch.full((len(encoded), max_len), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(encoded), max_len), dtype=torch.long)
        for i, seq in enumerate(encoded):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1

        class _Batch(dict):
            def to(self, _dev: Any) -> "_Batch":
                return self

        return _Batch({"input_ids": ids, "attention_mask": mask})


def _tc(name: str, args: dict[str, Any] | None = None) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args or {}})}\n</tool_call>"


class _DeterministicJudgeMockRunner:
    """Fast CPU mock PolicyRunner that plays valid vanilla Balatro hands."""

    def generate_batch(self, observations: list[str], system_prompts: list[str]) -> eh.BatchGenOutput:
        texts: list[str] = []
        p_toks: list[int] = []
        c_toks: list[int] = []
        for obs in observations:
            p_toks.append(len(obs.split()))
            if "PHASE: blind_select" in obs:
                out = _tc("select_blind")
            elif "PHASE: selecting_hand" in obs:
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
        return eh.BatchGenOutput(texts=texts, prompt_tokens=p_toks, completion_tokens=c_toks, elapsed_sec=0.01)


# ---------------------------------------------------------------------------
# 1. Compilation & Campaign Board Tests
# ---------------------------------------------------------------------------
class TestCampaignBoardCPU(unittest.TestCase):
    def test_py_compile_all_new_modules(self) -> None:
        for fname in ("campaign_board.py", "neuron_audit_2b.py", "run_judge_50.py"):
            p = PROJ_DIR / "src" / fname
            self.assertTrue(p.exists(), f"Missing {p}")
            py_compile.compile(str(p), doraise=True)

    def _write_mock_summary(
        self,
        summary_path: Path,
        *,
        run_id: str,
        seeds: list[str],
        stake: int,
        arith_mean_str: str,
        arith_mean_float: float,
        log10_mean: float,
        geo_mean_str: str,
        p50: float,
        max_str: str,
        ante8_wr: float,
        legal_rate: float,
        neutral_ppl: float | None = 8.70,
        kl_vs_stock: float | None = 0.012,
        lang_verdict: str = "PASS",
        overseer_all_passed: bool | None = True,
        checkpoint_path: str | None = "checkpoints/mock_ckpt",
        overseer_report_path: str | None = None,
    ) -> None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_id": run_id,
            "run_meta": {
                "run_id": run_id,
                "timestamp_utc": "2026-12-12T14:00:00+00:00",
                "model_id": "Qwen/Qwen3.5-2B",
                "checkpoint_path": checkpoint_path,
                "deck": "b_red",
                "stake": stake,
                "n_seeds": len(seeds),
                "seeds": seeds,
            },
            "metrics": {
                "n_seeds": len(seeds),
                "arith_mean_str": arith_mean_str,
                "arith_mean_float": arith_mean_float,
                "arith_mean_log10": log10_mean,
                "naneinf_count": 1 if arith_mean_float >= 1e300 else 0,
                "geo_mean_best_hand": 10.0,
                "geo_mean_str": geo_mean_str,
                "mean_log10_best_hand": log10_mean,
                "order_stats": {
                    "min": 0.0,
                    "p25": 0.0,
                    "p50": p50,
                    "p75": p50,
                    "p90": p50,
                    "p98": p50,
                    "max": arith_mean_float,
                    "max_str": max_str,
                },
                "ante8_win_rate": ante8_wr,
                "legal_action_rate": legal_rate,
                "mean_ante": 8.0,
                "max_ante": 12,
            },
            "neutral_ppl": (
                {"perplexity": neutral_ppl, "mean_kl_from_stock": kl_vs_stock}
                if neutral_ppl is not None
                else None
            ),
            "language_gate": {"verdict": lang_verdict, "reasons": []},
            "overseer_all_passed": overseer_all_passed,
            "overseer_report_path": overseer_report_path,
        }
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def test_scan_nested_suites_decimal_sorting_and_audit_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            res_dir = root / "results"
            aud_dir = root / "audits"

            # Create runs across ALL 6 suites, including nested results/results/ & results/audits/
            self._write_mock_summary(
                res_dir / "dev_low" / "summary.json",
                run_id="dev_low",
                seeds=eh.SEED_SUITES["dev20"]["seeds"],
                stake=1,
                arith_mean_str="1.250000e+09",
                arith_mean_float=1.25e9,
                log10_mean=8.2,
                geo_mean_str="1.580000e+08",
                p50=1e8,
                max_str="5e9",
                ante8_wr=0.50,
                legal_rate=0.98,
                checkpoint_path="checkpoints/stage2_anchor",
            )
            self._write_mock_summary(
                res_dir / "results" / "dev_huge_1" / "summary.json",
                run_id="dev_huge_1",
                seeds=eh.SEED_SUITES["dev20"]["seeds"],
                stake=1,
                arith_mean_str="4.999999e+307",
                arith_mean_float=4.999999e307,
                log10_mean=25.4,
                geo_mean_str="2.510000e+25",
                p50=1e12,
                max_str="1e+308",
                ante8_wr=0.90,
                legal_rate=0.995,
                checkpoint_path="checkpoints/stage4_soup",
            )
            self._write_mock_summary(
                res_dir / "results" / "dev_huge_2" / "summary.json",
                run_id="dev_huge_2",
                seeds=eh.SEED_SUITES["dev20"]["seeds"],
                stake=1,
                arith_mean_str="5.000000e+307",
                arith_mean_float=5.0e307,
                log10_mean=26.1,
                geo_mean_str="1.250000e+26",
                p50=1e13,
                max_str="1e+308",
                ante8_wr=0.95,
                legal_rate=0.998,
                overseer_all_passed=None,
                checkpoint_path="checkpoints/stage5_champ",
            )
            # Authoritative overseer report under results/audits/ overrides None -> True
            aud_nested = res_dir / "audits" / "dev_huge_2" / "overseer_report.json"
            aud_nested.parent.mkdir(parents=True, exist_ok=True)
            aud_nested.write_text(json.dumps({"run_id": "dev_huge_2", "all_passed": True}), encoding="utf-8")

            # Add val50, black10, gold10, holdout50, custom runs
            for sname, rid, score_s, score_f in (
                ("val50", "champ_val50", "1.000000e+100", 1e100),
                ("black10", "champ_black10", "2.500000e+07", 2.5e7),
                ("gold10", "champ_gold10", "3.000000e+06", 3e6),
                ("holdout50", "champ_holdout50", "8.000000e+15", 8e15),
            ):
                spec = eh.SEED_SUITES[sname]
                self._write_mock_summary(
                    res_dir / rid / "summary.json",
                    run_id=rid,
                    seeds=spec["seeds"],
                    stake=spec["stake"],
                    arith_mean_str=score_s,
                    arith_mean_float=score_f,
                    log10_mean=6.5,
                    geo_mean_str="3.160000e+06",
                    p50=1e6,
                    max_str=score_s,
                    ante8_wr=0.6,
                    legal_rate=0.99,
                )
            # Custom cold judge run whose overseer report FAILED
            self._write_mock_summary(
                res_dir / "judge_cold_test" / "summary.json",
                run_id="judge_cold_test",
                seeds=["COLD001", "COLD002", "COLD003"],
                stake=1,
                arith_mean_str="9.000000e+12",
                arith_mean_float=9e12,
                log10_mean=10.0,
                geo_mean_str="1.000000e+10",
                p50=5e9,
                max_str="2e13",
                ante8_wr=0.667,
                legal_rate=0.97,
                overseer_all_passed=True,
            )
            aud_fail = aud_dir / "judge_cold_test" / "overseer_report.json"
            aud_fail.parent.mkdir(parents=True, exist_ok=True)
            aud_fail.write_text(json.dumps({"run_id": "judge_cold_test", "all_passed": False}), encoding="utf-8")

            rc = cb.main(
                [
                    "--results-dir",
                    str(res_dir),
                    "--audits-dir",
                    str(aud_dir),
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)
            json_out = res_dir / "campaign_scoreboard.json"
            md_out = res_dir / "campaign_scoreboard.md"
            self.assertTrue(json_out.exists())
            self.assertTrue(md_out.exists())

            board = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(board["total_runs"], 8)
            self.assertEqual([r["run_id"] for r in board["suites"]["dev20"]], ["dev_huge_2", "dev_huge_1", "dev_low"])
            self.assertTrue(board["suites"]["dev20"][0]["overseer_pass"])
            self.assertFalse(board["suites"]["custom"][0]["overseer_pass"])

            # Verify every required tracked field is present on every row
            required_keys = {
                "run_id",
                "suite",
                "arith_mean",
                "log10_mean",
                "geo_mean",
                "p50",
                "max_hand",
                "ante8_wr",
                "legal_rate",
                "neutral_ppl",
                "kl_vs_stock",
                "lang_gate",
                "overseer_pass",
                "checkpoint_path",
            }
            for suite_name in cb.SUITE_ORDER:
                self.assertGreaterEqual(len(board["suites"][suite_name]), 1, f"Missing suite {suite_name}")
                for row in board["suites"][suite_name]:
                    self.assertTrue(required_keys.issubset(row.keys()))

            md_text = md_out.read_text(encoding="utf-8")
            for suite_name in cb.SUITE_ORDER:
                self.assertIn(f"## Suite: `{suite_name}`", md_text)
            self.assertIn("dev_huge_2", md_text)
            self.assertIn("champ_holdout50", md_text)


# ---------------------------------------------------------------------------
# 2. Neuron Audit & Stage 5 Surgical WSP Tests
# ---------------------------------------------------------------------------
class TestNeuronAudit2BCPU(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_analyze_peft_lora_qr_vs_dense_mlp_overlap_and_dt_bias(self) -> None:
        d_model, d_mlp = 24, 48

        # Build exact rank-4 deltas with planted high-norm MLP neurons:
        # L10 (in L08..L18 shop band): plant neurons [3, 11]
        # L20 (in L19..L23 blind band): plant neurons [11, 29] -> exact cross-band overlap is {11}
        def _rank4(rows: int, cols: int, boost_rows: list[int] | None = None, boost_cols: list[int] | None = None) -> torch.Tensor:
            B = 0.02 * torch.randn(rows, 4)
            A = 0.02 * torch.randn(4, cols)
            if boost_rows:
                for r in boost_rows:
                    B[r, 0] += 5.0
            if boost_cols:
                for c in boost_cols:
                    A[0, c] += 5.0
            return (B @ A).contiguous()

        planted_deltas = {
            "model.layers.10.mlp.gate_proj.weight": _rank4(d_mlp, d_model, boost_rows=[3, 11]),
            "model.layers.10.mlp.up_proj.weight": _rank4(d_mlp, d_model, boost_rows=[3, 11]),
            "model.layers.10.mlp.down_proj.weight": _rank4(d_model, d_mlp, boost_cols=[3, 11]),
            "model.layers.10.linear_attn.in_proj_z.weight": _rank4(d_model, d_model),
            "model.layers.20.mlp.gate_proj.weight": _rank4(d_mlp, d_model, boost_rows=[11, 29]),
            "model.layers.20.mlp.down_proj.weight": _rank4(d_model, d_mlp, boost_cols=[11, 29]),
            "model.layers.19.self_attn.o_proj.weight": _rank4(d_model, d_model),
        }

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            peft_dir = td_p / "mock_lora"
            kts.export_deltas_to_peft_lora(planted_deltas, peft_dir, r=4, lora_alpha=8, dtype=torch.float32)

            # Save synthetic dt_bias_state.pt & stock base_dt.pt
            base_dt = {
                "model.layers.10.linear_attn.dt_bias": torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32),
                "model.layers.14.linear_attn.dt_bias": torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32),
            }
            # L10: heads 0,1 decreased (lengthened), head 2 increased (shortened), head 3 unchanged
            # L14: all 4 heads decreased (lengthened)
            trained_dt = {
                "model.layers.10.linear_attn.dt_bias": torch.tensor([0.75, 0.90, 1.30, 1.0], dtype=torch.float32),
                "model.layers.14.linear_attn.dt_bias": torch.tensor([0.30, 0.40, 0.45, 0.35], dtype=torch.float32),
            }
            torch.save(trained_dt, peft_dir / "dt_bias_state.pt")
            base_dt_path = td_p / "stock_dt_bias.pt"
            torch.save(base_dt, base_dt_path)

            # Compare fast QR-SVD PEFT path vs dense path
            rep_peft = na.analyze_checkpoint_deltas(
                lora_path=peft_dir,
                compare_base_dt=base_dt_path,
                top_k=2,
            )
            rep_dense = na.analyze_checkpoint_deltas(
                deltas_override=planted_deltas,
                top_k=2,
            )

            for pname in planted_deltas:
                sp_p = rep_peft["per_param"][pname]
                sp_d = rep_dense["per_param"][pname]
                self.assertAlmostEqual(sp_p["frob_norm"], sp_d["frob_norm"], places=3)
                self.assertAlmostEqual(sp_p["spectral_norm"], sp_d["spectral_norm"], places=3)
                self.assertAlmostEqual(sp_p["srank"], sp_d["srank"], places=2)
                self.assertAlmostEqual(sp_p["top1_energy_share"], sp_d["top1_energy_share"], places=3)
                self.assertAlmostEqual(sp_p["top4_energy_share"], sp_d["top4_energy_share"], places=3)

            # Verify planted top-2 MLP neurons recovered in L10 and L20 + exact cross-band overlap {11}
            l10_mlp = rep_peft["per_layer"][10]["mlp_neurons"]
            l20_mlp = rep_peft["per_layer"][20]["mlp_neurons"]
            self.assertEqual({x["idx"] for x in l10_mlp["gate_proj_top_neurons"]}, {3, 11})
            self.assertEqual({x["idx"] for x in l10_mlp["down_proj_top_neurons"]}, {3, 11})
            self.assertEqual({x["idx"] for x in l20_mlp["gate_proj_top_neurons"]}, {11, 29})
            self.assertEqual({x["idx"] for x in l20_mlp["down_proj_top_neurons"]}, {11, 29})
            cross_gate = rep_peft["depth_neuron_overlap"]["gate_proj"]["union_L08_18_vs_L19_23"]
            self.assertEqual(cross_gate["overlap_count"], 1)
            self.assertEqual(cross_gate["overlap_indices_sample"], [11])

            # Verify dt_bias memory-horizon shifts (negative delta = lengthened, positive = shortened)
            dt_rep = rep_peft["dt_bias_analysis"]
            self.assertIsNotNone(dt_rep)
            self.assertTrue(dt_rep["summary"]["baseline_compared"])
            self.assertEqual(dt_rep["summary"]["total_lengthened_heads"], 6)
            self.assertEqual(dt_rep["summary"]["total_shortened_heads"], 1)
            self.assertEqual(dt_rep["summary"]["total_unchanged_heads"], 1)
            l10_dt = dt_rep["per_layer"][0]
            self.assertEqual(l10_dt["lengthened_heads"], [0, 1])
            self.assertEqual(l10_dt["shortened_heads"], [2])
            self.assertAlmostEqual(l10_dt["delta_min"], -0.25, places=5)
            self.assertAlmostEqual(l10_dt["delta_max"], 0.30, places=5)

            # Verify CLI `analyze` writes both JSON and Markdown cleanly
            out_json = td_p / "audit.json"
            out_md = td_p / "audit.md"
            rc = na.main(
                [
                    "analyze",
                    "--lora-path",
                    str(peft_dir),
                    "--compare-base-dt",
                    str(base_dt_path),
                    "--top-k",
                    "4",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.exists() and out_md.exists())
            md_txt = out_md.read_text(encoding="utf-8")
            self.assertIn("GDN `dt_bias` Memory-Horizon Shift Analysis", md_txt)
            self.assertIn("`L10`", md_txt)

    def test_surgical_patch_svd_denoise_rank_k_var_tau_and_nullspace(self) -> None:
        d_out, d_in = 32, 24
        # Matrix with rapidly decaying singular values [10, 5, 2, 0.2, 0.1, ...]
        U_raw, _ = torch.linalg.qr(torch.randn(d_out, 12), mode="reduced")
        V_raw, _ = torch.linalg.qr(torch.randn(d_in, 12), mode="reduced")
        sv_vec = torch.tensor([10.0, 5.0, 2.0, 0.2, 0.1, 0.08, 0.05, 0.04, 0.03, 0.02, 0.01, 0.005])
        dW = (U_raw * sv_vec.unsqueeze(0)) @ V_raw.T
        pname = "model.layers.12.mlp.gate_proj.weight"

        # Orthonormal preserved basis U_m [d_in, 6]
        U_m, _ = torch.linalg.qr(torch.randn(d_in, 6), mode="reduced")
        ns_cache = {
            "U": {pname: U_m.to(torch.float16)},
            "cumvar": {pname: torch.linspace(0.2, 1.0, steps=6)},
        }

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_pt = td_p / "in_delta.pt"
            ns_pt = td_p / "ns_cache.pt"
            out_pt = td_p / "denoised.pt"
            rand_pt = td_p / "denoised_randctrl.pt"
            rep_json = td_p / "denoised_report.json"

            wsp.save_deltas_compact({pname: dW}, in_pt, dtype=torch.float32)
            torch.save(ns_cache, ns_pt)

            # 1. Fixed rank-k=3 + nullspace projection via CLI
            rc = na.main(
                [
                    "surgical-patch",
                    "--mode",
                    "svd_denoise",
                    "--base-wsp-delta",
                    str(in_pt),
                    "--rank-k",
                    "3",
                    "--nullspace-cache",
                    str(ns_pt),
                    "--nullspace-tau",
                    "0.90",
                    "--save-dtype",
                    "float32",
                    "--out-delta",
                    str(out_pt),
                    "--out-randctrl",
                    str(rand_pt),
                    "--out-report",
                    str(rep_json),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_pt.exists() and rand_pt.exists() and rep_json.exists())

            den_deltas, _ = wsp.load_deltas_compact(out_pt)
            rnd_deltas, _ = wsp.load_deltas_compact(rand_pt)
            rep = json.loads(rep_json.read_text(encoding="utf-8"))

            dW_den = den_deltas[pname]
            dW_rnd = rnd_deltas[pname]
            sv_den = torch.linalg.svdvals(dW_den)
            self.assertLess(float(sv_den[3].item()), 1e-4 * float(sv_den[0].item()))
            self.assertLess(rep["max_nullspace_rel_leak"], 1e-5)
            self.assertLess(rep["max_randctrl_nullspace_rel_leak"], 1e-5)
            self.assertAlmostEqual(float(dW_den.norm().item()), float(dW_rnd.norm().item()), places=4)

            # 2. Adaptive var-tau=0.95 (first 2 singular values carry 125/129.06 = 96.85% > 95%!)
            rep_tau = na.run_svd_denoise_patch(
                deltas={pname: dW},
                out_delta_path=td_p / "tau.pt",
                out_randctrl_path=td_p / "tau_rand.pt",
                var_tau=0.95,
                save_dtype=torch.float32,
            )
            self.assertEqual(rep_tau["per_param"][pname]["rank_kept"], 2)
            self.assertGreaterEqual(rep_tau["per_param"][pname]["energy_retained"], 0.95)

    def test_surgical_patch_cli_parsing_for_alphaedit_and_dormant(self) -> None:
        parser = na.build_arg_parser()
        a_args = parser.parse_args(
            [
                "surgical-patch",
                "--mode",
                "alphaedit_patch",
                "--base-adapter",
                "checkpoints/champ_lora",
                "--base-wsp-delta",
                "checkpoints/stage1.pt",
                "--pairs-jsonl",
                "data/cfdpo_pairs.jsonl",
                "--nullspace-cache",
                "cache/neutral_nullspace_L08_23.pt",
                "--categories",
                "pivot_shop,death_blind",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(a_args.command, "surgical-patch")
        self.assertEqual(a_args.mode, "alphaedit_patch")
        self.assertEqual(a_args.base_adapter, "checkpoints/champ_lora")
        self.assertEqual(a_args.pairs_jsonl, ["data/cfdpo_pairs.jsonl"])
        self.assertEqual(a_args.categories, "pivot_shop,death_blind")

        d_args = parser.parse_args(
            [
                "surgical-patch",
                "--mode",
                "dormant_swiglu",
                "--base-adapter",
                "checkpoints/champ_lora",
                "--rule-presets",
                "buy_core_s_tier_joker,avoid_wheel_on_clean_core",
                "--neurons-per-rule",
                "4",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(d_args.command, "surgical-patch")
        self.assertEqual(d_args.mode, "dormant_swiglu")
        self.assertEqual(d_args.neurons_per_rule, 4)

    def test_surgical_patch_alphaedit_and_dormant_end_to_end_cpu_toy(self) -> None:
        toy = _ToyCausalLM(vocab_size=128, d_model=24, d_mlp=48, n_layers=6)
        tok = _ToyTokenizer(vocab_size=128)

        # Synthetic CF-DPO failure pairs (shop + blind)
        pairs = [
            {
                "prompt": "PHASE: shop | Ante 4 | $25 | SHOP JOKERS: [0] Blueprint ($10) | LEGAL TOOLS: buy_card, next_round",
                "chosen_action": _tc("buy_card", {"index": 0}),
                "rejected_action": _tc("next_round"),
                "phase": "shop",
                "category": "pivot_shop",
                "reason": "missed_s_tier_joker:j_blueprint|verified_chosen_legal",
                "weight": 3.5,
            },
            {
                "prompt": "PHASE: shop | Ante 5 | $30 | SHOP JOKERS: [0] Baron ($8) | LEGAL TOOLS: buy_card, next_round",
                "chosen_action": _tc("buy_card", {"index": 0}),
                "rejected_action": _tc("reroll"),
                "phase": "shop",
                "category": "pivot_shop",
                "reason": "missed_s_tier_joker:j_baron|verified_chosen_legal",
                "weight": 3.2,
            },
            {
                "prompt": "PHASE: selecting_hand | Ante 6 | Hands: 1 | HAND (5): [0] KS [1] KH [2] KD [3] KC [4] 2S | LEGAL TOOLS: play_hand, discard",
                "chosen_action": _tc("play_hand", {"cards": [0, 1, 2, 3]}),
                "rejected_action": _tc("play_hand", {"cards": [4]}),
                "phase": "selecting_hand",
                "category": "death_blind",
                "reason": "pre_death_turn:selecting_hand|verified_superior_play_hand",
                "weight": 3.0,
            },
        ]

        # Build synthetic null-space cache for shop layers [1, 2] and blind layers [4, 5]
        U_dict: dict[str, torch.Tensor] = {}
        cv_dict: dict[str, torch.Tensor] = {}
        for pname in wsp.list_editable_param_names(toy, layers=[1, 2], module_names=["gate_proj", "in_proj_z"]):
            p = wsp.get_param_by_name(toy, pname)
            Q, _ = torch.linalg.qr(torch.randn(p.shape[1], 6), mode="reduced")
            U_dict[pname] = Q.to(torch.float16)
            cv_dict[pname] = torch.linspace(0.2, 1.0, steps=6)
        for pname in wsp.list_editable_param_names(toy, layers=[4, 5], module_names=["down_proj"]):
            p = wsp.get_param_by_name(toy, pname)
            Q, _ = torch.linalg.qr(torch.randn(p.shape[1], 8), mode="reduced")
            U_dict[pname] = Q.to(torch.float16)
            cv_dict[pname] = torch.linspace(0.2, 1.0, steps=8)
        ns_cache = {"U": U_dict, "cumvar": cv_dict}

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. AlphaEdit surgical patch on ToyCausalLM (pure CPU)
            ae_rep = na.run_alphaedit_surgical_patch(
                model=toy,
                tokenizer=tok,
                pair_records=pairs,
                nullspace_cache=ns_cache,
                out_delta_path=td_p / "surgical_patch.pt",
                out_randctrl_path=td_p / "surgical_randctrl.pt",
                out_report_path=td_p / "surgical_report.json",
                categories={"pivot_shop", "death_blind"},
                shop_layers=[1, 2],
                blind_layers=[4, 5],
                shop_rank_k=2,
                device="cpu",
                save_dtype=torch.float32,
            )
            self.assertEqual(ae_rep["mode"], "alphaedit_patch")
            self.assertTrue(ae_rep["guardrails_passed"])
            self.assertGreater(ae_rep["num_shop_tensors"], 0)
            self.assertGreater(ae_rep["num_blind_tensors"], 0)
            self.assertLess(ae_rep["max_wsp_nullspace_rel_leak"], 1e-4)
            self.assertLess(ae_rep["max_matched_norm_rel_err"], 1e-4)
            self.assertTrue((td_p / "surgical_patch.pt").exists())
            self.assertTrue((td_p / "surgical_randctrl.pt").exists())

            # 2. Dormant-SwiGLU guardrail patch on ToyCausalLM (pure CPU)
            rules = na.build_dormant_rules_from_presets_and_pairs(
                ["buy_core_s_tier_joker", "avoid_wheel_on_clean_core"],
                pair_records=pairs,
                num_layers=6,
                neurons_per_rule=3,
            )
            # Spread across 2 layers of our 6-layer toy model
            rules[0]["layer_idx"] = 2
            rules[1]["layer_idx"] = 3

            dm_rep = na.run_dormant_swiglu_patch(
                model=toy,
                tokenizer=tok,
                rules=rules,
                out_delta_path=td_p / "dormant_patch.pt",
                out_randctrl_path=td_p / "dormant_randctrl.pt",
                out_report_path=td_p / "dormant_report.json",
                dormant_corpus=["General English calibration sentence one.", "Another neutral prose sample two."],
                top_m_dormant=16,
                batch_size=2,
                device="cpu",
                save_dtype=torch.float32,
            )
            self.assertEqual(dm_rep["mode"], "dormant_swiglu")
            self.assertTrue(dm_rep["guardrails_passed"])
            self.assertEqual(dm_rep["extra_params"], 0)
            self.assertEqual(dm_rep["num_rules"], 2)
            self.assertTrue(dm_rep["sparsity_mask_exact_match"])
            self.assertLess(dm_rep["max_matched_norm_rel_err"], 1e-4)
            self.assertTrue((td_p / "dormant_patch.pt").exists())
            self.assertTrue((td_p / "dormant_randctrl.pt").exists())


# ---------------------------------------------------------------------------
# 3. Hour-12 Cold Judge Wrapper (`run_judge_50.py`) Tests
# ---------------------------------------------------------------------------
class TestRunJudge50CPU(unittest.TestCase):
    def test_seed_parsing_and_validation(self) -> None:
        # Comma & whitespace separated `--seeds`
        s1 = rj.parse_seeds_input(seeds_arg="S001, S002\tS003;S004")
        self.assertEqual(s1, ["S001", "S002", "S003", "S004"])

        # `--seeds-file` with comments, blank lines, and mixed separators
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / "cold_seeds.txt"
            sf.write_text(
                "# Cold judge seeds\n"
                "SEED01\n"
                "SEED02, SEED03  # inline comment\n"
                "\n"
                "SEED04 SEED05\n",
                encoding="utf-8",
            )
            s2 = rj.parse_seeds_input(seeds_file=sf)
            self.assertEqual(s2, ["SEED01", "SEED02", "SEED03", "SEED04", "SEED05"])

        # Exact 50 unique seeds -> zero warnings
        fifty = [f"JUDGE{i:03d}" for i in range(50)]
        v50 = rj.validate_judge_seeds(fifty, expected_count=50, allow_any_count=False)
        self.assertTrue(v50["count_matches_expected"])
        self.assertEqual(v50["warnings"], [])

        # != 50 seeds -> warns unless allow_any_count=True; raises when strict_count=True
        v3 = rj.validate_judge_seeds(["A1", "A2", "A3"], expected_count=50, allow_any_count=False)
        self.assertFalse(v3["count_matches_expected"])
        self.assertEqual(len(v3["warnings"]), 1)
        self.assertIn("Expected exactly 50", v3["warnings"][0])

        v3_ok = rj.validate_judge_seeds(["A1", "A2", "A3"], expected_count=50, allow_any_count=True)
        self.assertEqual(v3_ok["warnings"], [])

        with self.assertRaises(ValueError):
            rj.validate_judge_seeds(["A1", "A2"], expected_count=50, allow_any_count=False, strict_count=True)

        # Duplicate seed detection
        v_dup = rj.validate_judge_seeds(["X1", "X2", "X1"], expected_count=3, allow_any_count=False)
        self.assertEqual(v_dup["duplicates"], ["X1"])
        self.assertTrue(any("Duplicate seeds" in w for w in v_dup["warnings"]))

    def test_cli_defaults(self) -> None:
        args = rj.build_arg_parser().parse_args(["--seeds", "S1,S2", "--allow-any-count"])
        self.assertEqual(args.deck, "b_red")
        self.assertEqual(args.stake, 1)
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.max_new_tokens, 96)
        self.assertEqual(args.run_id, "final_judge_50")
        self.assertTrue(args.allow_any_count)

    def test_mock_runner_end_to_end_judge_pipeline_cpu(self) -> None:
        cold_seeds = [f"COLDJ{i:03d}" for i in range(6)]
        mock_neutral = {
            "num_sentences": 16,
            "total_tokens": 322,
            "mean_nll": 2.16,
            "perplexity": 8.6711,
            "ppl_ratio": 1.0046,
            "mean_kl_from_stock": 0.0082,
        }
        mock_chat = {
            "num_prompts": 5,
            "tool_call_leaks": 0,
            "empty_replies": 0,
            "passed": True,
            "responses": [],
        }

        with tempfile.TemporaryDirectory() as td:
            bundle = rj.run_judge_evaluation(
                seeds=cold_seeds,
                deck="b_red",
                stake=1,
                run_id="test_final_judge_mock",
                output_root=td,
                model_id="mock-qwen-2b",
                lora_path="checkpoints/champ_lora",
                wsp_delta="checkpoints/surgical_patch.pt",
                wsp_scale=0.5,
                batch_size=3,
                max_new_tokens=48,
                max_turns=120,
                allow_any_count=True,
                runner=_DeterministicJudgeMockRunner(),
                neutral_ppl_result=mock_neutral,
                chat_sanity_result=mock_chat,
            )
            self.assertEqual(bundle["overall_verdict"], "OFFICIAL PASS")
            eval_out = bundle["eval_out"]
            summary = eval_out["summary"]

            self.assertTrue(summary["overseer_all_passed"])
            self.assertEqual(summary["metrics"]["n_seeds"], 6)
            self.assertEqual(summary["metrics"]["legal_action_rate"], 1.0)
            self.assertEqual(summary["language_gate"]["verdict"], "PASS")
            self.assertIn("checkpoints/champ_lora + checkpoints/surgical_patch.pt", summary["run_meta"]["checkpoint_path"])

            # Verify all 4 required artifacts + judge_verdict.md exist
            self.assertTrue(Path(eval_out["summary_path"]).exists())
            self.assertTrue(Path(eval_out["per_seed_csv_path"]).exists())
            self.assertTrue(Path(summary["overseer_report_path"]).exists())
            self.assertTrue(Path(summary["overseer_dossier_path"]).exists())
            self.assertTrue(Path(bundle["judge_verdict_path"]).exists())

            # Verify banner, per-seed table, top-5 summary, and exact paths appear in report_text
            rep_txt = bundle["report_text"]
            self.assertIn("FINAL COLD-SEED JUDGE VERDICT: OFFICIAL PASS", rep_txt)
            self.assertIn("OFFICIAL ARITH MEAN (Decimal60, cap 1e308)", rep_txt)
            self.assertIn("## Per-Seed Results", rep_txt)
            self.assertIn("## Top-5 Run Summary", rep_txt)
            for s in cold_seeds:
                self.assertIn(f"`{s}`", rep_txt)
            self.assertIn(eval_out["summary_path"], rep_txt)
            self.assertIn(eval_out["per_seed_csv_path"], rep_txt)
            self.assertIn(summary["overseer_report_path"], rep_txt)
            self.assertIn(summary["overseer_dossier_path"], rep_txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
