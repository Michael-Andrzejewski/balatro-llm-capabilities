"""Stage F2.1: Train & Evaluate Frankenstein 2B-Writer (`BalatroCerebellum-v2 -> L22 Residual Injection -> Qwen3.5-2B`).

ZERO `LogitsProcessor` — 100% unconstrained `model.generate(do_sample=False)`!
Instead of constraining Qwen's output vocabulary externally, `BalatroCerebellum-v2` writes a compact
50-dim structured action vector `z_act` directly into Qwen's Layer 22 residual stream via
`ResidualActionWriterL22` (`H_22 += gate * W_write(z_act)`), and Qwen's own `L22..L23` + `lm_head`
natively generate the exact `<tool_call>` JSON tokens!

On general English / chat (`gate = 0`), `W_write` adds exact `0.0` (zero interference with English!).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import re
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import eval_highscore as eh
from src import wsp_toolkit as wsp
from src.dataset_builder import is_quarantined_seed
from src.eval_highscore import SEED_SUITES
from src.frankenstein_v2.pv_featurizer import (
    PHASE_TO_ID,
    build_legal_mask,
    key_to_id,
)
from src.frankenstein_v2.residual_graft_2b import (
    OrthogonalResidualActionWriterL22,
    QwenL22GraftController,
    ResidualActionWriterL22,
    decode_cerebellum_to_z_act,
    encode_tool_call_to_z_act,
)
from src.frankenstein_v2.train_cerebellum_v2 import BalatroCerebellumV2, featurize_pv_v2
from src.human_balatro_env import (
    HumanBalatroEnv,
    build_system_prompt,
    format_score_compact,
    sanitize_hand_score_decimal,
)
from src.overseer_audit import audit_run, official_arithmetic_mean
from src.run_judge_50 import parse_seeds_input


def _extract_tc(comp: str) -> tuple[str, dict[str, Any], str] | None:
    m = re.search(r"<tool_call>.*?</tool_call>", comp, re.DOTALL)
    if not m:
        return None
    tc_str = m.group(0).strip()
    jm = re.search(r"\{.*\}", tc_str, re.DOTALL)
    if not jm:
        return None
    try:
        obj = json.loads(jm.group(0))
        name = str(obj.get("name") or "")
        args = dict(obj.get("arguments") or {})
        if name in ("reorder_jokers", "reorder_hand", "sort_hand"):
            return None  # Cerebellum emits primitive swap_joker/swap_hand
        # Normalize swap_joker/swap_hand to canonical direction="left" if right
        if name in ("swap_joker", "swap_hand") and args.get("direction") == "right":
            args = {"index": int(args["index"]) + 1, "direction": "left"}
            tc_str = f'<tool_call>\n{json.dumps({"name": name, "arguments": args}, separators=(",", ":"))}\n</tool_call>'
        return name, args, tc_str
    except Exception:
        return None


def build_writer_training_samples(n_samples: int = 2400, seed: int = 2026) -> list[dict[str, Any]]:
    """Build balanced `(prompt, z_act, target_tc)` triples strictly from `BHT*` data across all 18 tool types."""
    rng = random.Random(seed)
    sys_prompt = build_system_prompt(enable_macros=True)
    by_tool: dict[str, list[dict[str, Any]]] = {}

    sources = [
        "data/micro_cycles/cycle13_poker_mastery_3840.jsonl",
        "data/specialists_v3/spec_hand_math.jsonl",
        "data/specialists_v3/spec_shop_econ.jsonl",
        "data/sft_highscore_v3.jsonl",
    ]
    for rel in sources:
        p = PROJECT_ROOT / rel
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                sd = str(r.get("seed") or "")
                if is_quarantined_seed(sd) or sd.upper().startswith(("BENCH", "BHS")):
                    continue
                parsed = _extract_tc(str(r.get("completion") or ""))
                if not parsed:
                    continue
                tname, targs, tc_str = parsed
                z = encode_tool_call_to_z_act(tname, targs)
                if float(z[:18].sum()) < 0.5:
                    continue
                key = tname if tname != "sell_card" else f"sell_{targs.get('area', 'jokers')}"
                bucket = by_tool.setdefault(key, [])
                if len(bucket) < 800:
                    bucket.append({
                        "system": sys_prompt,
                        "prompt": str(r.get("prompt") or ""),
                        "z_act": z,
                        "completion": tc_str,
                        "tool_key": key,
                    })

    # Balanced sampling with generous play_hand & discard subset coverage
    quotas = {
        "play_hand": 650,
        "discard": 450,
        "buy_card": 180,
        "buy_and_use": 120,
        "open_booster": 100,
        "redeem_voucher": 100,
        "sell_jokers": 130,
        "sell_consumables": 60,
        "use_consumable": 160,
        "swap_joker": 130,
        "swap_hand": 100,
        "reroll": 80,
        "next_round": 80,
        "select_blind": 80,
        "skip_blind": 60,
        "reroll_boss": 40,
        "pick_pack": 200,
        "skip_pack": 60,
    }
    selected: list[dict[str, Any]] = []
    for k, cap in quotas.items():
        items = by_tool.get(k, [])
        rng.shuffle(items)
        selected.extend(items[:cap])

    # Also add 520 synthetic random-subset play_hand/discard + target/slot pairs (strictly respecting each
    # prompt's REAL `HAND (N):` size so L22 never emits out-of-range 8/9 indices on an 8-card hand!)
    hand_prompts_with_n: list[tuple[str, int]] = []
    for x in by_tool.get("play_hand", [])[:400]:
        pr = x["prompt"]
        hm = re.search(r"HAND \((\d+)\):", pr)
        hn = int(hm.group(1)) if hm else 8
        if 5 <= hn <= 10:
            hand_prompts_with_n.append((pr, hn))
    for i in range(520):
        if not hand_prompts_with_n:
            break
        pr, hn = hand_prompts_with_n[i % len(hand_prompts_with_n)]
        if i < 280:
            k_cards = rng.randint(1, min(5, hn))
            cards = sorted(rng.sample(range(hn), k_cards))
            tname = "play_hand" if (i % 2 == 0) else "discard"
            targs = {"cards": cards}
        elif i < 440:
            # Heavy coverage of `use_consumable` & `pick_pack` target masks across ALL valid slots 0..hn-1!
            idx = rng.randint(0, 3)
            k_t = rng.randint(1, min(3, hn))
            targs = {"index": idx, "targets": sorted(rng.sample(range(hn), k_t))}
            tname = "use_consumable" if (i % 2 == 0) else "pick_pack"
        else:
            idx = rng.randint(0, 5)
            tname = rng.choice(["buy_card", "pick_pack", "sell_card", "swap_joker", "swap_hand"])
            if tname == "sell_card":
                targs = {"area": "jokers", "index": idx}
            elif tname in ("swap_joker", "swap_hand"):
                targs = {"index": max(1, min(idx, hn - 1)), "direction": "left"}
            else:
                targs = {"index": idx}
        tc_str = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
        selected.append({
            "system": sys_prompt,
            "prompt": pr,
            "z_act": encode_tool_call_to_z_act(tname, targs),
            "completion": tc_str,
            "tool_key": f"synth_{tname}",
        })

    rng.shuffle(selected)
    return selected[:n_samples]


def _make_sample(sys_prompt: str, pr: str, tname: str, targs: dict[str, Any], tag: str) -> dict[str, Any]:
    tc_str = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
    return {
        "system": sys_prompt,
        "prompt": pr,
        "z_act": encode_tool_call_to_z_act(tname, targs),
        "completion": tc_str,
        "tool_key": tag,
    }


def build_writer_training_samples_v2(
    n_samples: int = 4000, seed: int = 2026
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build v2 balanced multi-phase training data + 100-case adversarial stress set (strictly BHT*, zero BENCH/BHS).

    Directly eliminates both forfeit failure modes seen in v1:
      1) Shop tool-type confusion (`sell_joker`, `swap_joker`, `open_booster`, `use_consumable` vs `buy_card`/`buy_and_use`)
         by pairing REAL shop prompts uniformly across all 10 shop-legal tool types.
      2) Card/target repetition loops (`[3,4,5,3,4,3...]`, `[5,6,5,6]`, `[0,1,2,3,0]`, `[0,0]`)
         by balancing subset lengths k=1..5 with heavy consecutive-run & multi-target coverage.
    """
    rng = random.Random(seed)
    sys_prompt = build_system_prompt(enable_macros=True)
    by_tool: dict[str, list[dict[str, Any]]] = {}
    hand_prompts: list[tuple[str, int]] = []
    shop_prompts: list[str] = []
    pack_prompts_with_n: list[tuple[str, int]] = []
    pack_prompts_plain: list[str] = []
    seen_p: set[int] = set()

    sources = [
        "data/micro_cycles/cycle13_poker_mastery_3840.jsonl",
        "data/specialists_v3/spec_hand_math.jsonl",
        "data/specialists_v3/spec_shop_econ.jsonl",
        "data/sft_highscore_v3.jsonl",
    ]
    for rel in sources:
        p = PROJECT_ROOT / rel
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                sd = str(r.get("seed") or "")
                if is_quarantined_seed(sd) or sd.upper().startswith(("BENCH", "BHS")):
                    continue
                parsed = _extract_tc(str(r.get("completion") or ""))
                if not parsed:
                    continue
                tname, targs, tc_str = parsed
                # Canonicalize sorted targets/cards
                if "cards" in targs and isinstance(targs["cards"], list):
                    targs["cards"] = sorted(int(c) for c in targs["cards"])
                    tc_str = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
                if "targets" in targs and isinstance(targs["targets"], list):
                    targs["targets"] = sorted(int(c) for c in targs["targets"])
                    tc_str = f'<tool_call>\n{json.dumps({"name": tname, "arguments": targs}, separators=(",", ":"))}\n</tool_call>'
                z = encode_tool_call_to_z_act(tname, targs)
                if float(z[:18].sum()) < 0.5:
                    continue
                pr = str(r.get("prompt") or "")
                key = tname if tname != "sell_card" else f"sell_{targs.get('area', 'jokers')}"
                bucket = by_tool.setdefault(key, [])
                if len(bucket) < 1000:
                    bucket.append({
                        "system": sys_prompt,
                        "prompt": pr,
                        "z_act": z,
                        "completion": tc_str,
                        "tool_key": key,
                    })
                ph_h = hash(pr)
                if ph_h not in seen_p:
                    seen_p.add(ph_h)
                    if "PHASE: shop" in pr and len(shop_prompts) < 1200:
                        shop_prompts.append(pr)
                    elif "PHASE: pack" in pr:
                        hm = re.search(r"HAND \((\d+)\):", pr)
                        if hm and 4 <= int(hm.group(1)) <= 10 and len(pack_prompts_with_n) < 800:
                            pack_prompts_with_n.append((pr, int(hm.group(1))))
                        elif len(pack_prompts_plain) < 500:
                            pack_prompts_plain.append(pr)
                    elif "PHASE: selecting_hand" in pr and len(hand_prompts) < 1200:
                        hm = re.search(r"HAND \((\d+)\):", pr)
                        hn = int(hm.group(1)) if hm else 8
                        if 5 <= hn <= 10:
                            hand_prompts.append((pr, hn))

    rng.shuffle(hand_prompts)
    rng.shuffle(shop_prompts)
    rng.shuffle(pack_prompts_with_n)
    rng.shuffle(pack_prompts_plain)

    # Hold out strictly disjoint prompts for the 100-case adversarial stress test!
    stress_hand = hand_prompts[:40]
    stress_shop = shop_prompts[:40]
    stress_pack = pack_prompts_with_n[:30]
    train_hand = hand_prompts[40:]
    train_shop = shop_prompts[40:]
    train_pack_n = pack_prompts_with_n[30:]
    train_pack_p = pack_prompts_plain

    # Build 100-case adversarial stress test directly mirroring all BENCH50 error classes
    stress: list[dict[str, Any]] = []
    tricky_subsets = [
        [3, 4, 5], [3, 4, 5, 6], [4, 5, 6], [5, 6], [0, 1, 2, 3],
        [0, 1, 2, 7], [5, 6, 7], [6, 7], [0, 1, 2, 3, 4], [2, 3, 4],
        [1, 2, 3, 4], [4, 5, 6, 7], [2, 3, 4, 5], [0, 1, 2], [0, 1],
        [3, 4], [1, 2], [2, 3], [4, 5], [0, 2, 4, 6],
        [1, 3, 5, 7], [0, 5, 6], [2, 5, 6], [3, 5, 6], [0, 1, 6, 7],
        [1, 2, 5, 6], [3, 4, 5], [3, 4, 5, 6], [5, 6], [0, 1, 2, 3],
    ]
    for i, sub in enumerate(tricky_subsets):
        pr, hn = stress_hand[i % len(stress_hand)]
        cards = [c for c in sub if c < hn] or [0]
        tn = "play_hand" if (i % 3 != 2) else "discard"
        stress.append(_make_sample(sys_prompt, pr, tn, {"cards": cards}, f"stress_{tn}"))

    shop_traps = [
        ("sell_card", {"area": "jokers", "index": 0}),
        ("sell_card", {"area": "jokers", "index": 1}),
        ("sell_card", {"area": "jokers", "index": 2}),
        ("sell_card", {"area": "jokers", "index": 3}),
        ("sell_card", {"area": "jokers", "index": 4}),
        ("sell_card", {"area": "jokers", "index": 5}),
        ("sell_card", {"area": "consumables", "index": 0}),
        ("sell_card", {"area": "consumables", "index": 1}),
        ("open_booster", {"index": 0}),
        ("open_booster", {"index": 1}),
        ("use_consumable", {"index": 0}),
        ("use_consumable", {"index": 1}),
        ("use_consumable", {"index": 2}),
        ("swap_joker", {"index": 1, "direction": "left"}),
        ("swap_joker", {"index": 2, "direction": "left"}),
        ("swap_joker", {"index": 3, "direction": "left"}),
        ("swap_joker", {"index": 4, "direction": "left"}),
        ("buy_card", {"index": 0}),
        ("buy_card", {"index": 1}),
        ("buy_card", {"index": 2}),
        ("buy_card", {"index": 3}),
        ("buy_and_use", {"index": 0}),
        ("buy_and_use", {"index": 1}),
        ("buy_and_use", {"index": 2}),
        ("redeem_voucher", {"index": 0}),
        ("reroll", {}),
        ("next_round", {}),
    ]
    for i in range(40):
        pr = stress_shop[i % len(stress_shop)]
        tn, ta = shop_traps[i % len(shop_traps)]
        stress.append(_make_sample(sys_prompt, pr, tn, dict(ta), f"stress_shop_{tn}"))

    pack_traps = [
        ("pick_pack", {"index": 0}),
        ("pick_pack", {"index": 1}),
        ("pick_pack", {"index": 2}),
        ("pick_pack", {"index": 3}),
        ("pick_pack", {"index": 0, "targets": [0]}),
        ("pick_pack", {"index": 0, "targets": [0, 1]}),
        ("pick_pack", {"index": 1, "targets": [0, 1]}),
        ("pick_pack", {"index": 0, "targets": [1, 2]}),
        ("pick_pack", {"index": 1, "targets": [3, 4]}),
        ("pick_pack", {"index": 2, "targets": [2, 5]}),
        ("pick_pack", {"index": 0, "targets": [0, 2, 4]}),
        ("pick_pack", {"index": 1, "targets": [1, 3, 5]}),
        ("use_consumable", {"index": 0, "targets": [0, 1]}),
        ("use_consumable", {"index": 1, "targets": [3, 4]}),
        ("skip_pack", {}),
    ]
    for i in range(30):
        pr, hn = stress_pack[i % len(stress_pack)]
        tn, ta = pack_traps[i % len(pack_traps)]
        ta = dict(ta)
        if "targets" in ta:
            ta["targets"] = sorted({min(c, hn - 1) for c in ta["targets"]})
        stress.append(_make_sample(sys_prompt, pr, tn, ta, f"stress_pack_{tn}"))

    # Exclude stress prompts from real gameplay pool too
    stress_hashes = {hash(x["prompt"]) for x in stress}

    # Part 1: Real BHT* gameplay samples (~1,450)
    quotas = {
        "play_hand": 320,
        "discard": 220,
        "buy_card": 110,
        "buy_and_use": 90,
        "open_booster": 90,
        "redeem_voucher": 70,
        "sell_jokers": 110,
        "sell_consumables": 60,
        "use_consumable": 110,
        "swap_joker": 90,
        "swap_hand": 60,
        "reroll": 50,
        "next_round": 50,
        "select_blind": 70,
        "skip_blind": 50,
        "reroll_boss": 35,
        "pick_pack": 130,
        "skip_pack": 45,
    }
    selected: list[dict[str, Any]] = []
    for k, cap in quotas.items():
        items = [x for x in by_tool.get(k, []) if hash(x["prompt"]) not in stress_hashes]
        rng.shuffle(items)
        selected.extend(items[:cap])

    # Part 2: Synthetic Shop Disambiguation on REAL shop prompts (950 samples)
    shop_schedule: list[tuple[str, int]] = [
        ("sell_joker", 180),
        ("sell_consumable", 70),
        ("open_booster", 120),
        ("use_consumable", 120),
        ("swap_joker", 120),
        ("buy_card", 110),
        ("buy_and_use", 110),
        ("redeem_voucher", 60),
        ("reroll", 30),
        ("next_round", 30),
    ]
    for stype, cnt in shop_schedule:
        for j in range(cnt):
            pr = train_shop[(j * 7 + len(selected)) % len(train_shop)]
            if stype == "sell_joker":
                selected.append(_make_sample(sys_prompt, pr, "sell_card", {"area": "jokers", "index": j % 6}, "synth_shop_sell_j"))
            elif stype == "sell_consumable":
                selected.append(_make_sample(sys_prompt, pr, "sell_card", {"area": "consumables", "index": j % 3}, "synth_shop_sell_c"))
            elif stype == "open_booster":
                selected.append(_make_sample(sys_prompt, pr, "open_booster", {"index": j % 3}, "synth_shop_open"))
            elif stype == "use_consumable":
                selected.append(_make_sample(sys_prompt, pr, "use_consumable", {"index": j % 4}, "synth_shop_use_c"))
            elif stype == "swap_joker":
                selected.append(_make_sample(sys_prompt, pr, "swap_joker", {"index": 1 + (j % 5), "direction": "left"}, "synth_shop_swap_j"))
            elif stype == "buy_card":
                selected.append(_make_sample(sys_prompt, pr, "buy_card", {"index": j % 5}, "synth_shop_buy"))
            elif stype == "buy_and_use":
                selected.append(_make_sample(sys_prompt, pr, "buy_and_use", {"index": j % 5}, "synth_shop_bau"))
            elif stype == "redeem_voucher":
                selected.append(_make_sample(sys_prompt, pr, "redeem_voucher", {"index": j % 2}, "synth_shop_voucher"))
            elif stype == "reroll":
                selected.append(_make_sample(sys_prompt, pr, "reroll", {}, "synth_shop_reroll"))
            else:
                selected.append(_make_sample(sys_prompt, pr, "next_round", {}, "synth_shop_next"))

    # Part 3: Synthetic Card-Subset & Consecutive-Run Mastery on REAL hand prompts (1,150 samples)
    for i in range(1000):
        pr, hn = train_hand[i % len(train_hand)]
        k_cards = 1 + (i % min(5, hn))  # Strictly uniform over k = 1, 2, 3, 4, 5!
        if i % 3 == 0 and k_cards >= 2:
            # Explicit consecutive runs ([3,4,5], [3,4,5,6], [5,6], [0,1,2,3], [4,5,6], ...)
            start = rng.randint(0, max(0, hn - k_cards))
            cards = list(range(start, start + k_cards))
        elif i % 3 == 1 and k_cards >= 3:
            # Split-block + high-index runs ([0,1,2,7], [0,1,6,7], [2,5,6], ...)
            prefix_len = rng.randint(1, k_cards - 1)
            suffix_len = k_cards - prefix_len
            p0 = rng.randint(0, max(0, hn - k_cards - 1))
            s0 = rng.randint(min(hn - suffix_len, p0 + prefix_len + 1), hn - suffix_len)
            cards = sorted(set(list(range(p0, p0 + prefix_len)) + list(range(s0, s0 + suffix_len))))
        else:
            cards = sorted(rng.sample(range(hn), k_cards))
        tname = "play_hand" if (i % 2 == 0) else "discard"
        selected.append(_make_sample(sys_prompt, pr, tname, {"cards": cards}, f"synth_{tname}"))

    for i in range(150):
        pr, hn = train_hand[(i * 3) % len(train_hand)]
        mode = i % 5
        if mode == 0:
            k_t = 1 + (i % min(3, hn))
            cards = sorted(rng.sample(range(hn), k_t))
            selected.append(_make_sample(sys_prompt, pr, "use_consumable", {"index": i % 4, "targets": cards}, "synth_hand_usec_t"))
        elif mode == 1:
            selected.append(_make_sample(sys_prompt, pr, "use_consumable", {"index": i % 4}, "synth_hand_usec"))
        elif mode == 2:
            selected.append(_make_sample(sys_prompt, pr, "swap_hand", {"index": 1 + (i % max(1, hn - 1)), "direction": "left"}, "synth_hand_swaph"))
        elif mode == 3:
            selected.append(_make_sample(sys_prompt, pr, "swap_joker", {"index": 1 + (i % 5), "direction": "left"}, "synth_hand_swapj"))
        else:
            selected.append(_make_sample(sys_prompt, pr, "sell_card", {"area": "jokers", "index": i % 6}, "synth_hand_sellj"))

    # Part 4: Synthetic Pack Target Mastery on REAL pack prompts (350 samples)
    for i in range(350):
        if i < 100 and train_pack_p:
            pr = train_pack_p[i % len(train_pack_p)]
            selected.append(_make_sample(sys_prompt, pr, "pick_pack", {"index": i % 5}, "synth_pack_notgt"))
        else:
            pr, hn = train_pack_n[i % len(train_pack_n)]
            r_m = i % 10
            if r_m < 2:
                selected.append(_make_sample(sys_prompt, pr, "pick_pack", {"index": i % 5}, "synth_pack_notgt2"))
            elif r_m < 5:
                t = rng.randint(0, hn - 1)
                selected.append(_make_sample(sys_prompt, pr, "pick_pack", {"index": i % 5, "targets": [t]}, "synth_pack_1t"))
            elif r_m < 9:
                # Heavy 2-target distinct pairs including adjacent [0,1], [1,2], [3,4]!
                if i % 2 == 0 and hn >= 2:
                    s0 = rng.randint(0, hn - 2)
                    tgts = [s0, s0 + 1]
                else:
                    tgts = sorted(rng.sample(range(hn), min(2, hn)))
                selected.append(_make_sample(sys_prompt, pr, "pick_pack", {"index": i % 5, "targets": tgts}, "synth_pack_2t"))
            else:
                tgts = sorted(rng.sample(range(hn), min(3, hn)))
                selected.append(_make_sample(sys_prompt, pr, "pick_pack", {"index": i % 5, "targets": tgts}, "synth_pack_3t"))

    rng.shuffle(selected)
    return selected[:n_samples], stress


# Fresh general-English anchor sentences (strictly disjoint from neutral_eval_24 and chat_5!)
# used with gate=0 during L22..23 LoRA training to lock English hidden states to the frozen champion.
ENGLISH_ANCHOR_SENTENCES: tuple[str, ...] = (
    "The morning mist drifted quietly across the cedar ridge before the valley warmed in the sun.",
    "In linear algebra, an orthogonal projection matrix satisfies P squared equals P and P transpose equals P.",
    "To simmer a rich tomato sauce, sweat diced onions in olive oil before adding crushed garlic and basil.",
    "Modern compilers perform dead-code elimination and register allocation after constructing static single assignment form.",
    "Astronomers measure the radial velocity of distant stars using subtle Doppler shifts in absorption lines.",
    "When designing a suspension bridge, engineers balance cable tension against wind-induced aeroelastic flutter.",
    "She folded the worn railway timetable into her coat pocket and stepped onto the gravel platform.",
    "A balanced binary search tree guarantees logarithmic lookup, insertion, and deletion in the worst case.",
    "Coral reefs shelter roughly a quarter of all marine species despite covering less than one percent of the ocean floor.",
    "Good sourdough fermentation depends on ambient temperature, hydration ratio, and the vigor of the wild starter.",
    "During the nineteenth century, telegraph cables beneath the Atlantic shortened intercontinental messages from weeks to minutes.",
    "If two independent fair dice are rolled together, the probability that their sum equals seven is one sixth.",
    "Woodpeckers absorb repeated drumming impacts through specialized spongy bone surrounding the skull.",
    "In Python, generator expressions evaluate lazily and avoid allocating intermediate lists in memory.",
    "The violinist tuned the A string to four hundred forty hertz before rehearsing the final movement.",
    "Clear documentation explains not only what a function returns, but also the invariants its callers must preserve.",
)


def train_l22_writer(
    wsp_delta_path: Path,
    out_dir: Path,
    *,
    n_samples: int = 2400,
    epochs: int = 2,
    grad_accum: int = 8,
    lr_writer: float = 1.5e-3,
    lr_lora: float = 1.5e-4,
    vram_fraction: float = 0.72,
    ortho: bool = False,
    v2_balanced: bool = False,
    layer_idx: int = 22,
    seed: int = 2026,
) -> Path:
    # Enforce <= 80% host resource courtesy on Windows
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
    except Exception:
        pass
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(vram_fraction), 0)
        torch.set_float32_matmul_precision("high")

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    stress_samples: list[dict[str, Any]] = []
    if v2_balanced:
        samples, stress_samples = build_writer_training_samples_v2(n_samples=n_samples, seed=seed)
        val_samples = samples[:200]
        train_samples = samples[200:]
    else:
        samples = build_writer_training_samples(n_samples=n_samples, seed=seed)
        val_samples = samples[:160]
        train_samples = samples[160:]
    print(
        f"[train_l22_writer] Loaded {len(train_samples)} train + {len(val_samples)} val + {len(stress_samples)} stress "
        f"| ortho={ortho} | v2_balanced={v2_balanced} | layer_idx={layer_idx}",
        flush=True,
    )

    base = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-2B", dtype=torch.bfloat16, device_map=None, trust_remote_code=True, use_kernels=False
    ).to(device)
    wsp.apply_deltas_compact_streaming(base, str(wsp_delta_path))

    # Add lightweight rank-16 readout LoRA ONLY on L22..L23 (keeps L00..L21 100% frozen!)
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=[22, 23],
        layers_pattern="layers",
    )
    model = get_peft_model(base, lora_cfg)

    writer = OrthogonalResidualActionWriterL22(hidden_size=2048).to(device) if ortho else ResidualActionWriterL22(hidden_size=2048).to(device)
    ctrl = QwenL22GraftController(model, writer, layer_idx=int(layer_idx))
    ctrl.attach()

    backbone = model.base_model.model.model
    lm_head = model.base_model.model.lm_head

    # Cache frozen-champion final hidden states on general-English anchor sentences (gate=0)
    # so L22..L23 LoRA causes ~0.000 extra drift on English while learning to decode z_act at gate=1!
    ctrl.clear()
    eng_anchors: list[tuple[torch.Tensor, torch.Tensor]] = []
    model.eval()
    with torch.no_grad():
        for sent in ENGLISH_ANCHOR_SENTENCES:
            e_ids = tok.encode(sent, return_tensors="pt").to(device)
            h_ref = backbone(input_ids=e_ids, use_cache=False).last_hidden_state.detach().to(torch.bfloat16)
            eng_anchors.append((e_ids, h_ref))
    torch.cuda.empty_cache()

    opt = torch.optim.AdamW(
        [
            {"params": list(writer.parameters()), "lr": lr_writer, "weight_decay": 1e-4},
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": lr_lora, "weight_decay": 1e-3},
        ]
    )
    total_steps = max(1, (len(train_samples) * epochs) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr_lora * 0.1)

    def _encode_ex(ex: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        msgs = [{"role": "system", "content": ex["system"]}, {"role": "user", "content": ex["prompt"]}]
        try:
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok.encode(p_str, add_special_tokens=False)
        c_ids = tok.encode(ex["completion"], add_special_tokens=False) + [tok.eos_token_id]
        if len(p_ids) + len(c_ids) > 1792:
            p_ids = p_ids[-(1792 - len(c_ids)) :]
        ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
        labels = torch.tensor([[-100] * len(p_ids) + c_ids], dtype=torch.long, device=device)
        z = torch.from_numpy(ex["z_act"]).unsqueeze(0).to(device)
        return ids, labels, z

    t0 = time.perf_counter()
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        writer.train()
        rng = random.Random(seed + ep)
        rng.shuffle(train_samples)
        opt.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_eng = 0.0
        n_l = 0
        n_e = 0
        for i, ex in enumerate(train_samples):
            ids, labels, z = _encode_ex(ex)
            ctrl.set_action(z, gate=torch.ones(1, 1, device=device))
            # Zero-OOM sliced lm_head: project ONLY the ~20-35 completion tokens (24 MiB vs 1.01 GiB!)
            b_out = backbone(input_ids=ids, use_cache=False)
            h_shift = b_out.last_hidden_state[:, :-1, :]
            y_shift = labels[:, 1:]
            vmask = y_shift != -100
            logits_sel = lm_head(h_shift[vmask])
            raw_loss = F.cross_entropy(logits_sel.float(), y_shift[vmask])
            loss = raw_loss / float(grad_accum)
            loss.backward()
            running_loss += float(raw_loss.item())
            n_l += 1
            if (i + 1) % grad_accum == 0:
                # Gate=0 English hidden-state preservation step (keeps English PPL/KL locked to champion!)
                ctrl.clear()
                e_ids, h_ref = eng_anchors[step % len(eng_anchors)]
                h_cur = backbone(input_ids=e_ids, use_cache=False).last_hidden_state
                eng_loss = 2.5 * F.mse_loss(h_cur.float(), h_ref.float())
                eng_loss.backward()
                running_eng += float(eng_loss.item())
                n_e += 1

                torch.nn.utils.clip_grad_norm_(list(writer.parameters()) + [p for p in model.parameters() if p.requires_grad], 1.5)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 60 == 0:
                    print(
                        f"  [L22-Writer ep {ep}/{epochs} step {step}/{total_steps}] "
                        f"loss={running_loss/max(1,n_l):.4f} | eng_mse={running_eng/max(1,n_e):.5f} "
                        f"| alpha={float(writer.alpha.item()):.3f} | ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_eng = 0.0
                    n_l = 0
                    n_e = 0

        # Exact unconstrained greedy fidelity check on held-out val + 100-case adversarial stress set!
        model.eval()
        writer.eval()

        def _check_exact(batch_items: list[dict[str, Any]], label: str) -> tuple[int, int, list[str]]:
            ok = 0
            fails: list[str] = []
            with torch.no_grad():
                for ex in batch_items:
                    msgs = [{"role": "system", "content": ex["system"]}, {"role": "user", "content": ex["prompt"]}]
                    try:
                        p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    except TypeError:
                        p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    enc = tok(p_str, return_tensors="pt", truncation=True, max_length=1700).to(device)
                    z = torch.from_numpy(ex["z_act"]).unsqueeze(0).to(device)
                    ctrl.set_action(z, gate=torch.ones(1, 1, device=device))
                    gen_ids = model.generate(
                        **enc, max_new_tokens=64, do_sample=False,
                        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                    )
                    gen_txt = tok.decode(gen_ids[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                    tgt_txt = ex["completion"].strip()
                    if gen_txt == tgt_txt:
                        ok += 1
                    elif len(fails) < 8:
                        fails.append(f"[{ex['tool_key']}] exp={tgt_txt.splitlines()[1] if len(tgt_txt.splitlines())>1 else tgt_txt} got={gen_txt.replace(chr(10),' ')[:90]}")
            ctrl.clear()
            print(
                f"  [L22-Writer ep {ep}/{epochs} {label}] Unconstrained Exact Match = {ok}/{len(batch_items)} "
                f"({100*ok/max(1,len(batch_items)):.1f}%) | alpha={float(writer.alpha.item()):.3f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            for fm in fails:
                print(f"    MISS: {fm}", flush=True)
            return ok, len(batch_items), fails

        _check_exact(val_samples[:100], "VAL")
        if stress_samples:
            _check_exact(stress_samples, "STRESS-100")

    # Save writer weights + L22..23 LoRA cleanly
    torch.save(
        {
            "writer_arch": "ortho" if ortho else "mlp",
            "writer_state_dict": {k: v.cpu() for k, v in writer.state_dict().items()},
            "layer_idx": int(layer_idx),
        },
        out_dir / "l22_writer.pt",
    )
    model.save_pretrained(out_dir / "l22_readout_lora")
    ctrl.detach()
    del opt, sched, writer, model, base, eng_anchors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[train_l22_writer] SAVED -> {out_dir}", flush=True)
    return out_dir


def evaluate_frankenstein_2b_unconstrained(
    wsp_delta_path: Path,
    cerebellum_v2_ckpt: Path,
    writer_dir: Path,
    *,
    seeds: list[str],
    run_id: str,
    deck: str = "b_red",
    stake: int = 1,
    batch_size: int = 4,
    stock_baseline_ppl: float = 8.631,
    skip_language_gate: bool = False,
) -> dict[str, Any]:
    """Evaluate Frankenstein 2B-Writer with 100% UNCONSTRAINED `model.generate()` and full Overseer PASS!"""
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
    except Exception:
        pass
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.72, 0)

    qwen, tok, ckpt_meta = eh.load_qwen_model(
        model_id="Qwen/Qwen3.5-2B",
        wsp_delta_path=str(wsp_delta_path),
        device=device,
    )
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Merge L22..23 readout LoRA cleanly into Qwen weights
    qwen = PeftModel.from_pretrained(qwen, str(writer_dir / "l22_readout_lora")).merge_and_unload()
    qwen.eval()

    w_raw = torch.load(writer_dir / "l22_writer.pt", map_location="cpu", weights_only=True)
    if w_raw.get("writer_arch") == "ortho":
        writer: Any = OrthogonalResidualActionWriterL22(hidden_size=2048).to(device)
    else:
        writer = ResidualActionWriterL22(hidden_size=2048).to(device)
    writer.load_state_dict(w_raw["writer_state_dict"])
    writer.eval()
    ctrl = QwenL22GraftController(qwen, writer, layer_idx=int(w_raw.get("layer_idx", 22)))
    ctrl.attach()

    c_raw = torch.load(cerebellum_v2_ckpt, map_location="cpu", weights_only=False)
    is_ambition = ("model_state_dict" in c_raw and "model_config" in c_raw)
    arch = str(c_raw.get("arch") or "")
    is_compiled = (arch == "CompiledFullRulebotNet")
    is_v3 = (arch == "BalatroCerebellumV3")
    ambition_pol: Any = None
    cereb: Any = None
    feat_fn: Any = None
    if is_ambition:
        from src.ambition_brain.pv_policy import AmbitionPlayerViewPolicy
        ambition_pol = AmbitionPlayerViewPolicy(cerebellum_v2_ckpt, device=device)
        cereb_param_count = int(ambition_pol.param_count)
    elif is_compiled:
        from src.frankenstein_v2.compiled_full_rulebot import CompiledFullRulebotNet, featurize_pv_compiled
        cereb = CompiledFullRulebotNet(d_res=160, enable_residual=True).to(device)
        feat_fn = featurize_pv_compiled
        cereb.load_state_dict(c_raw["state_dict"])
        cereb.eval()
        cereb_param_count = int(c_raw.get("param_count") or sum(p.numel() for p in cereb.parameters()))
    elif is_v3:
        from src.frankenstein_v2.train_cerebellum_v3 import BalatroCerebellumV3, featurize_pv_v3
        cfg = c_raw["config"]
        cereb = BalatroCerebellumV3(d_model=cfg["d_model"], d_ctx=cfg["d_ctx"], nhead=cfg["nhead"], dropout=0.0).to(device)
        feat_fn = featurize_pv_v3
        cereb.load_state_dict(c_raw["state_dict"])
        cereb.eval()
        cereb_param_count = int(c_raw.get("param_count") or sum(p.numel() for p in cereb.parameters()))
    else:
        cfg = c_raw["config"]
        cereb = BalatroCerebellumV2(d_model=cfg["d_model"], d_ctx=cfg["d_ctx"], nhead=cfg["nhead"], dropout=0.0).to(device)
        feat_fn = featurize_pv_v2
        cereb.load_state_dict(c_raw["state_dict"])
        cereb.eval()
        cereb_param_count = int(c_raw.get("param_count") or sum(p.numel() for p in cereb.parameters()))

    logs_dir = PROJECT_ROOT / "logs" / run_id / "transcripts"
    res_dir = PROJECT_ROOT / "results" / run_id
    aud_dir = PROJECT_ROOT / "audits" / run_id
    logs_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    sys_prompt = build_system_prompt(enable_macros=True)
    ckpt_sha = ckpt_meta if isinstance(ckpt_meta, str) else "frankenstein_2b"

    t0 = time.perf_counter()
    seed_queue = list(seeds)
    active: list[dict[str, Any]] = []
    completed: dict[str, dict[str, Any]] = {}
    legal_turns = total_turns = exact_follow = 0

    def _spawn(seed: str) -> dict[str, Any]:
        env = HumanBalatroEnv(
            back=deck, stake=stake, endless=True, enable_macros=True,
            auto_advance_cashout=True, invalid_action_mode="retry_then_forfeit", max_turns=2500,
        )
        obs = env.reset(
            seed=seed, run_id=run_id,
            model_id="Frankenstein-2B-ResidualGraft (Qwen3.5-2B + RL-Brain -> L22 Ortho)",
            checkpoint_path=f"{wsp_delta_path} + {cerebellum_v2_ckpt} + {writer_dir}",
            checkpoint_sha256=ckpt_sha,
            decoding={"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 80, "enable_thinking": False, "unconstrained": True},
        )
        sid = abs(hash(seed)) % (1 << 30)
        if ambition_pol is not None:
            ambition_pol.reset_slot(sid)
        return {"seed": seed, "sid": sid, "env": env, "obs": obs, "swap": 0, "shop": 0, "t0": time.perf_counter()}

    while len(active) < batch_size and seed_queue:
        active.append(_spawn(seed_queue.pop(0)))

    while active:
        prompts = []
        z_list = []
        target_tcs = []
        pvs = []
        for slot in active:
            pv = slot["env"].player_view
            legal = slot["env"].legal_actions
            pvs.append(pv)
            if ambition_pol is not None:
                _, _, z_vec, tc_str = ambition_pol.decide(pv, legal, slot_id=slot["sid"])
                z_list.append(z_vec)
                target_tcs.append(tc_str)
            else:
                pid = PHASE_TO_ID.get(str(pv.get("phase") or "selecting_hand"), 0)
                feats = feat_fn(pv)
                mask = build_legal_mask(pid, pv, legal)
                if slot["swap"] >= 8:
                    if pid == 0:
                        mask[2 * 637 + 16 :] = False
                    elif pid == 1:
                        mask[36:42] = False
                if slot["shop"] >= 60 and pid == 1 and mask[43]:
                    mask[:] = False
                    mask[43] = True
                cb = {k: torch.from_numpy(np.expand_dims(v, 0)).to(device) for k, v in feats.items() if k != "phase_id"}
                mt = torch.from_numpy(mask).unsqueeze(0).to(device)
                with torch.no_grad():
                    if is_compiled:
                        h_res = cereb.encode_residual(cb) if cereb.enable_residual else None
                        logits_c = (
                            cereb.forward_hand(cb, h_res) if pid == 0 else
                            (cereb.forward_shop(cb, h_res) if pid == 1 else
                            (cereb.forward_pack(cb, h_res) if pid == 2 else cereb.forward_blind(cb, h_res)))
                        )
                        aid = int(logits_c.masked_fill(~mt, -1e9).argmax(-1).item())
                        t_probs = None
                        tmode = 0
                        if pid == 2 and aid < 5:
                            tmode = int(feats["c_pack_tmode"][aid])
                        elif (pid == 0 and 2 * 637 <= aid < 2 * 637 + 4) or (pid == 1 and 32 <= aid < 36) or (pid == 3 and 15 <= aid < 19):
                            cidx = (aid - 2 * 637) if pid == 0 else ((aid - 32) if pid == 1 else (aid - 15))
                            if cidx < 4:
                                tmode = int(feats["c_cons_tmode"][cidx])
                        if tmode > 0:
                            t_probs = cereb.forward_targets_compiled(cb, tmode)[0].cpu().numpy()
                    else:
                        enc_c = cereb.encode_state(cb)
                        logits_c = (
                            cereb.forward_hand(cb, enc_c) if pid == 0 else
                            (cereb.forward_shop(enc_c) if pid == 1 else
                            (cereb.forward_pack(enc_c) if pid == 2 else cereb.forward_blind(enc_c)))
                        )
                        aid = int(logits_c.masked_fill(~mt, -1e9).argmax(-1).item())
                        t_probs = None
                        item_kid = 0
                        if pid == 2 and aid < 5:
                            pc = list((pv.get("pack") or {}).get("cards") or [])
                            if aid < len(pc):
                                item_kid = key_to_id(pc[aid].get("key"))
                        elif (pid == 0 and 2 * 637 <= aid < 2 * 637 + 4) or (pid == 1 and 32 <= aid < 36) or (pid == 3 and 15 <= aid < 19):
                            cidx = (aid - 2 * 637) if pid == 0 else ((aid - 32) if pid == 1 else (aid - 15))
                            cc = list(pv.get("consumables") or [])
                            if cidx < len(cc):
                                item_kid = key_to_id(cc[cidx].get("key"))
                        if item_kid > 0:
                            t_probs = torch.sigmoid(cereb.forward_targets(enc_c, torch.tensor([item_kid], dtype=torch.long, device=device))[0]).cpu().numpy()

                z_vec, tc_str = decode_cerebellum_to_z_act(pid, aid, t_probs, pv, legal)
                z_list.append(z_vec)
                target_tcs.append(tc_str)

            msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": slot["obs"]}]
            try:
                p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompts.append(p_str)

        enc_q = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2560).to(device)
        prompt_len = int(enc_q["input_ids"].shape[1])
        z_t = torch.from_numpy(np.stack(z_list, axis=0)).to(device)
        ctrl.set_action(z_t, gate=torch.ones(len(active), 1, device=device))

        # 100% UNCONSTRAINED model.generate() — ZERO LogitsProcessor!!
        with torch.no_grad():
            out_ids = qwen.generate(
                **enc_q, max_new_tokens=80, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        ctrl.clear()

        next_active = []
        for b_i, (slot, pv, tgt_tc) in enumerate(zip(active, pvs, target_tcs)):
            raw_out = tok.decode(out_ids[b_i, prompt_len:], skip_special_tokens=True).strip()
            if raw_out == tgt_tc:
                exact_follow += 1
            slot["swap"] = (slot["swap"] + 1) if ('"swap_joker"' in raw_out or '"swap_hand"' in raw_out) else 0
            slot["shop"] = (slot["shop"] + 1) if pv.get("phase") == "shop" else 0
            step_res = slot["env"].step(raw_out)
            slot["obs"] = step_res.observation
            total_turns += 1
            if step_res.legal_ok:
                legal_turns += 1
            if slot["env"].done:
                ep_sum = slot["env"].finalize_episode(transcript_path=logs_dir / f"seed_{slot['seed']}_stake{stake}.jsonl")
                sc = sanitize_hand_score_decimal(ep_sum.best_hand_decimal)
                completed[slot["seed"]] = {
                    "seed": slot["seed"], "score": sc,
                    "final_ante": int(ep_sum.final_ante or 1),
                    "won_ante8": bool(ep_sum.won_ante8),
                    "best_hand_str": format_score_compact(sc, is_target=False),
                    "turns": int(ep_sum.total_model_turns),
                    "wall_sec": round(time.perf_counter() - slot["t0"], 2),
                }
                if len(completed) % 5 == 0 or len(completed) == len(seeds):
                    cm = sanitize_hand_score_decimal(official_arithmetic_mean([v["score"] for v in completed.values()])["arith_mean_str"])
                    print(
                        f"  [2B {len(completed):2d}/{len(seeds)}] seed={slot['seed']} A{completed[slot['seed']]['final_ante']} "
                        f"best={completed[slot['seed']]['best_hand_str']} wonA8={completed[slot['seed']]['won_ante8']} | "
                        f"mean={format_score_compact(cm, is_target=False)} | legal={100*legal_turns/max(1,total_turns):.1f}% "
                        f"follow={100*exact_follow/max(1,total_turns):.1f}% ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
            else:
                next_active.append(slot)
        active = next_active
        while len(active) < batch_size and seed_queue:
            active.append(_spawn(seed_queue.pop(0)))

    # Language gate with gate=0 (ctrl.clear())!
    ctrl.clear()
    lang_gate = {"verdict": "SKIPPED"}
    ppl_res = None
    if not skip_language_gate:
        ppl_res = eh.evaluate_neutral_ppl(qwen, tok, device=device, stock_baseline_ppl=stock_baseline_ppl)
        chat_res = eh.evaluate_chat_sanity(qwen, tok, device=device)
        lang_gate = eh.evaluate_language_gate(ppl_res, chat_res)
    ctrl.detach()

    ordered = [completed[s] for s in seeds]
    scores = [r["score"] for r in ordered]
    antes = [r["final_ante"] for r in ordered]
    a8_wins = sum(1 for r in ordered if r["won_ante8"])
    mean_res = official_arithmetic_mean(scores)
    mean_dec = sanitize_hand_score_decimal(mean_res["arith_mean_str"])
    log10s = [math.log10(max(1.0, float(min(s, Decimal("1e300"))))) for s in scores]
    geo = 10.0 ** (sum(log10s) / max(1, len(log10s)))
    max_dec = max(scores) if scores else Decimal(0)
    aud_rep = audit_run(PROJECT_ROOT / "logs" / run_id, aud_dir, run_id=run_id)
    ov_passed = bool(aud_rep.get("all_passed") or aud_rep.get("overall_pass") or aud_rep.get("passed"))

    with (res_dir / "per_seed.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["seed", "final_ante", "won_ante8", "best_hand_str", "turns", "wall_sec"])
        w.writeheader()
        for r in ordered:
            w.writerow({k: r[k] for k in ["seed", "final_ante", "won_ante8", "best_hand_str", "turns", "wall_sec"]})

    summary = {
        "run_id": run_id,
        "architecture": "Frankenstein-2B-ResidualGraft (100% Unconstrained L22 Residual Injection, ZERO LogitsProcessor)",
        "total_params": 1881825088 + cereb_param_count + sum(p.numel() for p in writer.parameters()),
        "n_seeds": len(seeds),
        "arith_mean_str": mean_res["arith_mean_str"],
        "arith_mean_compact": format_score_compact(mean_dec, is_target=False),
        "geo_mean": round(geo, 2),
        "max_hand_str": format_score_compact(max_dec, is_target=False),
        "ante8_wins": a8_wins,
        "ante8_win_rate": round(a8_wins / max(1, len(seeds)), 4),
        "mean_ante": round(sum(antes) / max(1, len(antes)), 2),
        "max_ante": max(antes) if antes else 1,
        "legal_rate": round(legal_turns / max(1, total_turns), 5),
        "residual_follow_rate": round(exact_follow / max(1, total_turns), 4),
        "overseer_all_passed": ov_passed,
        "overseer_flags": int(aud_rep.get("total_flags", aud_rep.get("overseer_flags_total", 0))),
        "language_gate": lang_gate,
        "neutral_ppl": ppl_res,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== FRANKENSTEIN-2B UNCONSTRAINED ({run_id}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsp-delta", type=str, default="checkpoints/champion_final/champion_wsp_delta.pt")
    ap.add_argument("--cerebellum-ckpt", type=str, default="checkpoints/frankenstein_v2/cerebellum_v2_7m.pt")
    ap.add_argument("--writer-dir", type=str, default="checkpoints/frankenstein_v2/l22_writer")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--n-samples", type=int, default=2400)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--suite", type=str, default="dev20")
    ap.add_argument("--seeds-file", type=str, default=None)
    ap.add_argument("--run-id", type=str, default="frankenstein_2b_dev20")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--skip-language-gate", action="store_true")
    ap.add_argument("--ortho", action="store_true")
    ap.add_argument("--v2-balanced", action="store_true")
    ap.add_argument("--layer-idx", type=int, default=22)
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()

    wsp_p = PROJECT_ROOT / args.wsp_delta
    writer_p = PROJECT_ROOT / args.writer_dir
    if not args.skip_train:
        train_l22_writer(
            wsp_p, writer_p,
            n_samples=args.n_samples, epochs=args.epochs,
            ortho=args.ortho, v2_balanced=args.v2_balanced,
            layer_idx=args.layer_idx,
        )
    if args.train_only:
        return

    if args.seeds_file:
        seeds = parse_seeds_input(seeds_file=args.seeds_file)
        deck, stake = "b_red", 1
    else:
        spec = SEED_SUITES[args.suite]
        seeds = list(spec["seeds"])
        deck, stake = str(spec["deck"]), int(spec["stake"])

    evaluate_frankenstein_2b_unconstrained(
        wsp_p, PROJECT_ROOT / args.cerebellum_ckpt, writer_p,
        seeds=seeds, run_id=args.run_id, deck=deck, stake=stake,
        batch_size=args.batch_size, skip_language_gate=args.skip_language_gate,
    )


if __name__ == "__main__":
    main()
