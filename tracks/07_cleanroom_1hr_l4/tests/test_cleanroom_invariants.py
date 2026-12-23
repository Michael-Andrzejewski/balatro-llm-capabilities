"""Fast CPU Invariant & Packaging Unit Tests for Clean-Room Stock-2B Colab Bundle."""
from __future__ import annotations

import json
import py_compile
import re
import sys
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wsp_toolkit as wsp
from src.scratchpad_formatter import assert_seed_allowed_for_training

TRUE_5C_TYPES = ("Straight Flush", "Straight", "Flush", "Full House", "Flush House", "Flush Five")
BANNED_TOOLS = frozenset({"swap_hand", "swap_joker", "reorder_hand", "sort_hand", "reorder_jokers"})


class TestCleanRoomCodeInvariants(unittest.TestCase):
    def test_all_python_files_compile(self) -> None:
        py_files = list((REPO_ROOT / "src").rglob("*.py")) + list((REPO_ROOT / "scripts").rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 15)
        for pf in py_files:
            py_compile.compile(str(pf), doraise=True)

    def test_no_fla_disabled_and_no_hardcoded_windows_runtime_paths(self) -> None:
        runtime_files = list((REPO_ROOT / "src").rglob("*.py")) + [
            REPO_ROOT / "scripts" / "mechinterp_scorecard.py",
            REPO_ROOT / "scripts" / "eval_cleanroom.py",
            REPO_ROOT / "scripts" / "mine_dagger_onpolicy.py",
            REPO_ROOT / "scripts" / "run_cleanroom_1hr.py",
        ]
        for pf in runtime_files:
            txt = pf.read_text(encoding="utf-8")
            self.assertNotIn('sys.modules["fla"] = None', txt, f"Found fla disable in {pf}")
            self.assertNotIn("C:\\Users\\", txt, f"Found hardcoded Windows path in runtime file {pf}")

    def test_tm_only_and_all10_presets_exact_counts(self) -> None:
        tm_mods = set(wsp.MODULE_PRESETS["tm_only"])
        all10_mods = set(wsp.MODULE_PRESETS["all10"])
        self.assertEqual(tm_mods, {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"})
        self.assertEqual(len(tm_mods & {"gate_proj", "up_proj", "down_proj"}), 0)
        # Verify exact tensor count on 24-layer Qwen3.5-2B hybrid topology (6 FullAttn x 4 + 18 GDN x 3 = 78 TM; + 24*3 = 150)
        tm_count = len(wsp.GQA_LAYERS) * 4 + len(wsp.GDN_LAYERS) * 3
        all10_count = tm_count + wsp.NUM_LAYERS * 3
        self.assertEqual(tm_count, 78)
        self.assertEqual(all10_count, 150)
        for m in all10_mods:
            wsp.assert_allowed_wsp_param(f"model.layers.0.self_attn.{m}.weight")

    def test_seed_quarantine_guard(self) -> None:
        for bad in ("BENCHMRK", "SEED0010", "SEED9999", "BENCH01", "BHS7001", "R3COLD01", "VAL001", "CLNVAL001", "COLD01", "TEST01"):
            with self.assertRaises(ValueError, msg=f"Should reject quarantined seed {bad}"):
                assert_seed_allowed_for_training(bad)
        for ok in ("CLNTRN0001", "CLNDAG001", "CLNHJ01", "RLTRN7001"):
            assert_seed_allowed_for_training(ok)

    def test_shared_prefix_exact_gradient_equivalence(self) -> None:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
        import fast_qwen35_kernels as fqk
        import train_lora_local as tll

        torch.manual_seed(0)
        cfg = Qwen3_5TextConfig(
            vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=4,
            layer_types=["linear_attention", "full_attention"],
            use_cache=False,
        )
        base = Qwen3_5ForCausalLM(cfg).float()
        t_mods, t_layers = tll.resolve_target_modules_and_layers("all10", "0..1", num_layers=2)
        model = get_peft_model(
            base,
            LoraConfig(
                r=2, lora_alpha=4, target_modules=t_mods,
                layers_to_transform=t_layers, layers_pattern="layers", task_type="CAUSAL_LM",
            ),
        )
        tll.apply_unfreeze_dt_bias(model)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                torch.nn.init.normal_(p, std=0.05)

        pref = torch.randint(5, 100, (1, 12))
        inp = torch.zeros((2, 24), dtype=torch.long)
        mask = torch.zeros((2, 24), dtype=torch.long)
        lbl = torch.full((2, 24), -100, dtype=torch.long)
        for i, L in enumerate((20, 24)):
            inp[i, :12] = pref[0]
            inp[i, 12:L] = torch.randint(5, 100, (L - 12,))
            mask[i, :L] = 1
            lbl[i, 15:L] = inp[i, 15:L]

        bb = model.base_model.model.model
        lh = model.base_model.model.lm_head
        model.zero_grad(set_to_none=True)
        l_ref, nv_ref = tll.compute_completion_only_lm_loss(bb, lh, inp, mask, lbl)
        l_ref.backward()
        g_ref = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

        model.zero_grad(set_to_none=True)
        l_sp, nv_sp = fqk.compute_fast_completion_lm_loss(
            bb, lh, inp, mask, lbl, use_shared_prefix=True, min_prefix_len=8
        )
        l_sp.backward()
        self.assertEqual(nv_ref, nv_sp)
        self.assertLess(abs(float(l_ref.item()) - float(l_sp.item())), 1e-5)
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.assertLess(float((p.grad - g_ref[n]).abs().max().item()), 1e-4, f"Grad mismatch on {n}")


class TestCleanRoomDatasets(unittest.TestCase):
    def _load(self, name: str) -> list[dict]:
        p = REPO_ROOT / "data" / name
        self.assertTrue(p.exists(), f"Missing dataset {p}")
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _audit_sft_rows(self, rows: list[dict], label: str) -> None:
        self.assertGreater(len(rows), 500, f"{label} too small")
        for i, r in enumerate(rows):
            ph = r.get("phase")
            comp = str(r.get("completion", ""))
            self.assertTrue(comp, f"{label}[{i}] empty completion")
            if ph == "english":
                continue
            assert_seed_allowed_for_training(str(r.get("seed", "")))
            self.assertNotIn("Now=est", comp, f"{label}[{i}] has Now=est")
            m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", comp, flags=re.S)
            self.assertIsNotNone(m, f"{label}[{i}] missing <tool_call>")
            obj = json.loads(m.group(1))
            tname = obj.get("name")
            self.assertNotIn(tname, BANNED_TOOLS, f"{label}[{i}] banned tool {tname}")
            if ph == "shop":
                self.assertIn("| Slot=", comp, f"{label}[{i}] shop missing Slot=")
                self.assertIn("Bank=", comp, f"{label}[{i}] shop missing Bank=")
                if tname == "sell_card":
                    self.assertNotIn("| Slot=OPEN ", comp, f"{label}[{i}] OPEN sell leak!")
            if ph == "pack_opening":
                self.assertIn("| Slot=", comp, f"{label}[{i}] pack missing Slot=")
            if ph == "selecting_hand" and tname == "play_hand":
                cards = list((obj.get("arguments") or {}).get("cards") or [])
                self.assertIn("Act=play[", comp, f"{label}[{i}] missing unified Act=play[...]")
                if "HalfJ" in comp and "Splash" not in comp and "Stone" not in comp:
                    self.assertLessEqual(len(cards), 3, f"{label}[{i}] HalfJ >3 violation!")
            if ph == "selecting_hand" and tname == "discard":
                m_now = re.search(r"Now=([A-Za-z0-9 ]+?)(?:\(| \|)", comp)
                ht = m_now.group(1).strip() if m_now else ""
                self.assertNotIn(ht, TRUE_5C_TYPES, f"{label}[{i}] discard on made 5c ({ht})!")

    def test_stage1_tm_dataset(self) -> None:
        rows = self._load("stage1_tm_3600.jsonl")
        self.assertGreaterEqual(len(rows), 3000)
        self._audit_sft_rows(rows, "stage1_tm")

    def test_stage2_policy_dataset(self) -> None:
        rows = self._load("stage2_policy_3600.jsonl")
        self.assertGreaterEqual(len(rows), 3000)
        self._audit_sft_rows(rows, "stage2_policy")

        comb = [r for r in rows if r["phase"] == "selecting_hand"]
        shop = [r for r in rows if r["phase"] == "shop"]
        eng = [r for r in rows if r["phase"] == "english"]
        self.assertGreaterEqual(len(eng), 120)

        # TRUE 5c and non-contiguous checks
        t5 = 0
        t5_nc = 0
        hc_cnt = 0
        hj_cnt = 0
        for r in comb:
            c = r["completion"]
            m_now = re.search(r"Now=([A-Za-z0-9 ]+?)(?:\(| \|)", c)
            ht = m_now.group(1).strip() if m_now else ""
            if ht == "High Card":
                hc_cnt += 1
            if "HalfJ" in c:
                hj_cnt += 1
            if r["tool"] == "play_hand" and ht in TRUE_5C_TYPES:
                t5 += 1
                m_idx = re.search(r"Act=play\[([0-9,]+)\]", c)
                if m_idx:
                    idx = [int(x) for x in m_idx.group(1).split(",")]
                    if len(idx) == 5 and (max(idx) - min(idx) + 1) > 5:
                        t5_nc += 1
        self.assertGreaterEqual(t5, 250, f"Too few TRUE 5c hands: {t5}")
        self.assertGreaterEqual(t5_nc, 140, f"Too few non-contig 5c hands: {t5_nc}")
        self.assertLessEqual(hc_cnt / max(1, len(comb)), 0.12, f"High Card ratio too high: {hc_cnt}/{len(comb)}")
        self.assertGreaterEqual(hj_cnt, 80, f"Too few HalfJ rows: {hj_cnt}")

        # Shop Slot x Bank & balanced sell checks
        full_rich = sum(1 for r in shop if "| Slot=FULL " in r["completion"] and "Bank=RICH(" in r["completion"])
        self.assertGreaterEqual(full_rich / max(1, len(shop)), 0.40)
        sell_slots = Counter()
        for r in shop:
            if r["tool"] == "sell_card":
                ms = re.search(r"sell\(jokers,(\d+)\)", r["completion"])
                if ms:
                    sell_slots[int(ms.group(1))] += 1
        tot_sells = sum(sell_slots.values())
        if tot_sells > 0:
            self.assertLessEqual(sell_slots[4] / tot_sells, 0.20, f"Slot 4 sell dominance: {dict(sell_slots)}")

    def test_stage3_replay_dataset(self) -> None:
        rows = self._load("stage3_replay_1200.jsonl")
        self.assertGreaterEqual(len(rows), 900)
        self._audit_sft_rows(rows, "stage3_replay")

    def test_stage4_cfdpo_pairs(self) -> None:
        rows = self._load("stage4_cfdpo_400.jsonl")
        self.assertGreaterEqual(len(rows), 250)
        for i, r in enumerate(rows):
            self.assertIn(r["phase"], ("shop", "pack_opening"), f"Combat leak at CF-DPO[{i}]: {r['phase']}")
            assert_seed_allowed_for_training(str(r.get("seed", "")))
            self.assertNotEqual(r["chosen_action"].strip(), r["rejected_action"].strip())
            self.assertIn("<tool_call>", r["chosen_action"])
            self.assertIn("<tool_call>", r["rejected_action"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
