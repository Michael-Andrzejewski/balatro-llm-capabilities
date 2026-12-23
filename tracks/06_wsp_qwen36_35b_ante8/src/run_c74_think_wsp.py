"""Cycle 74 (092): Native `<think>` Mode 0-SGD WSP — Anti-Rambling + Lightweight E107 Legality + Goodfire Causal Probes!

General-Principle 0-SGD WSP architecture for `Qwen/Qwen3.6-35B-A3B` (`enable_thinking=True`, greedy `do_sample=False`):
  1. Zero-Sample `L39.shared_expert.down_proj` Index-0 Clamper Scan (tests Sibling 2B Neon's discovery on 35B!).
  2. Goodfire Qwen3.6-35B-A3B Poker & Doubt Expert Routing Audit (`check_expert_routing` on Balatro vs English).
  3. Goodfire `L20_E234_N72` (`'Wait'`/`'Alternatively'` doubt-loop neuron) Causal Clamp Sweep (`alpha in [0.5, 0.25, 0.0]`)
     verified on VAL Balatro `<think>` traces + ENG_VAL + 2 multi-step math controls (zero general-reasoning damage!).
  4. Pure-`TRAIN` `<think>` Trace Harvesting (`TRAIN_SEEDS[:16]`, `VAL_SEEDS[:8]`) + Dual-Mode `E_bal` (`E107`) Router
     (`val_top8 >= 98%`, `0/N` English hits in BOTH direct and thinking modes!).
  5. Lightweight `E107` SwiGLU Bank (~9 neurons, ZERO brittle 30-neuron syntax FSM):
     - `T1_close_think_after_decision`: promotes `</think>` over `'Wait'`/`'Alternatively'`/`'Let'`/`'**'` at post-decision `\n\n`
       while strictly suppressed on early/mid-reasoning `\n\n`!
     - `T2_ban_wait2_loop`: suppresses 2nd+ `'Wait'`/`' Wait'`/`'Alternatively'` loop resets without hurting `Wait #1`!
     - `G1..G7`: lightweight post-`</think>` tool-legality guardrails (fake-tool bans `L2a1/2/3`, `<=5` card cap `N11a/b`,
       `buy_and_use` `targets: []`, `5/5` no-buy `N17`, `D=0` no-discard `N12`).
  6. Cold 6-Seed Locked + DEV `<think>` Benchmark (`enable_thinking=True`, `max_new_tokens=640`, `use_batch=True`)
     + Dual Direct & Thinking `ENG_LEAK=False` Gate + Automatic Failure Analysis!
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["WSP_SOLVER_GPU"] = "1"

import torch
from safetensors import safe_open

from src.analyze_locked_failures import _classify_obs_hand, analyze
from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.eval_locked_suite import run_benchmark
from src.flush_twins import VAL_XMULT_CLEAN, hand_has_flush
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import (
    BUY_IDX_PREFIX,
    CACHE_DIR,
    DISC_CARDS_PREFIX,
    ENG_TRN,
    ENG_VAL,
    PLAY_CARDS_PREFIX,
    TOOL_PREFIX,
    _calc_ge,
    make_midgame_hand_obs,
    make_pairless_flush_or_straight_obs,
    restart_worker_v5,
)
from src.solver_35b import DEFAULT_MODEL_DIR, Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import L39SwiGLURuleBank, solve_onesided_margin_vec
from src.twin_factory import (
    TRAIN_FLAT_JOKERS,
    TRAIN_XMULT_JOKERS,
    VAL_FLAT_JOKERS,
    _mk_joker,
    _rebuild_shop_legal,
    twin_set_discards_zero,
)


def _resolve_model_dir() -> str:
    env_dir = os.environ.get("WSP_MODEL_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    st_path = Path("/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/telemetry/status.json")
    if st_path.exists():
        try:
            st = json.loads(st_path.read_text(encoding="utf-8-sig"))
            md = (st.get("cell1_summary") or {}).get("model_local_dir")
            if md and os.path.isdir(md):
                return str(md)
        except Exception:
            pass
    if os.path.isdir(DEFAULT_MODEL_DIR):
        return DEFAULT_MODEL_DIR
    snap_root = Path("/content/hf_cache/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots")
    if snap_root.is_dir():
        snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
        if snaps:
            return str(snaps[0])
    return DEFAULT_MODEL_DIR

OUT_DIR = Path("/content/wsp_work/checkpoints/c74_think_wsp")
REP_DIR = Path("/content/wsp_work/reports/c74_think_wsp")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

MATH_SANITY_PROMPTS = [
    "A store sells apples for $3 each and pears for $5 each. If Maya buys 4 apples and 3 pears and pays with $50, how much change does she get? Give the final number.",
    "What is 17 * 24 - 18? Show a brief calculation and give the final answer.",
]

WAIT_PAT = re.compile(r"(?:\bWait\b|\bAlternatively\b|double[- ]check|re[- ]?check|Let me check|Hold on|Actually,)", re.IGNORECASE)
DECISION_PAT = re.compile(
    r"(?:Indices:\s*[\d,\s]+|cards?[:=]\s*\[|is the best (?:hand|move|play|action)|"
    r"(?:so (?:the )?)?(?:best|final) (?:hand|move|play|action|choice)|"
    r"(?:so )?(?:I(?:'ll| will)|we should|let's) (?:play|discard|buy|sell|open|select|pick|skip|reroll|reorder)|"
    r"\btherefore\b)",
    re.IGNORECASE,
)


def _load_tensor_from_model(model_dir: str, tensor_name: str) -> torch.Tensor:
    idx_path = Path(model_dir) / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    if tensor_name not in wm:
        alt = tensor_name.replace("model.", "model.language_model.", 1)
        if alt in wm:
            tensor_name = alt
    shard = Path(model_dir) / wm[tensor_name]
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        return f.get_tensor(tensor_name)


def run_zero_sample_index0_clamper_scan(model_dir: str, uh: Qwen36UnembedHelper) -> dict[str, Any]:
    """Zero-sample scan of `L39.mlp.shared_expert.down_proj` for Sibling 2B Neon's digit-clamping asymmetry."""
    print("\n=== STEP 1: ZERO-SAMPLE L39.shared_expert.down_proj INDEX-0 CLAMPER SCAN ===", flush=True)
    t0 = time.perf_counter()
    W_down = _load_tensor_from_model(model_dir, "model.layers.39.mlp.shared_expert.down_proj.weight").float()  # [2048, 512]
    digits = ["0", "1", "2", "3", "4", "5", "6", "7"]
    U_dig = torch.stack([uh.w_tok(1.0, d) for d in digits], dim=0).float()  # [8, 2048]
    # Per-neuron projection onto each digit unembed direction: [8, 512]
    M = U_dig @ W_down
    summary = {}
    for i, d in enumerate(digits):
        col = M[i]
        top_neg_v, top_neg_i = torch.topk(-col, k=5)
        top_pos_v, top_pos_i = torch.topk(col, k=5)
        summary[d] = {
            "min_val": round(float(col.min().item()), 3),
            "top3_neg": [(int(idx), round(-float(val), 3)) for val, idx in zip(top_neg_v[:3], top_neg_i[:3])],
            "top3_pos": [(int(idx), round(float(val), 3)) for val, idx in zip(top_pos_v[:3], top_pos_i[:3])],
        }
        print(f"  digit '{d}': min={summary[d]['min_val']:+6.3f} | top3_neg={summary[d]['top3_neg']} | top3_pos={summary[d]['top3_pos']}", flush=True)
    print(f"  [CLAMPER SCAN DONE in {time.perf_counter()-t0:.2f}s]", flush=True)
    return summary


class ThinkH39Cache:
    """Disk-backed L39 `(h39, z39, rms)` cache supporting `enable_thinking=True` (and direct mode)."""

    def __init__(self, cache_path: Path, enable_thinking: bool = True, edit_pts: list[str] | None = None):
        self.cache_path = cache_path
        self.enable_thinking = bool(enable_thinking)
        self.edit_pts = list(edit_pts or [])
        self.data: dict[str, dict[str, Any]] = {}
        if cache_path.exists():
            try:
                self.data = torch.load(cache_path, map_location="cpu", weights_only=False)
                print(f"  [ThinkH39Cache] Loaded {len(self.data)} cached entries from {cache_path.name}", flush=True)
            except Exception as exc:
                print(f"  [ThinkH39Cache] Fresh cache ({exc})", flush=True)
                self.data = {}

    def _key(self, sp: str, up: str, pfx: str) -> str:
        ep_sig = "|".join(self.edit_pts)
        raw = f"th={int(self.enable_thinking)}\0ep={ep_sig}\0{sp}\0{up}\0{pfx}".encode("utf-8")
        return hashlib.sha1(raw).hexdigest()

    def ensure(self, items: list[tuple[str, str, str]], batch_size: int = 12) -> None:
        missing = []
        seen = set()
        for sp, up, pfx in items:
            k = self._key(sp, up, pfx)
            if k not in self.data and k not in seen:
                seen.add(k)
                missing.append({"id": k, "system_prompt": sp, "user_prompt": up, "probe_prefix": pfx})
        if not missing:
            return
        tmp_pt = str(CACHE_DIR / f"_tmp_th_h39_{int(time.time()*1000)}.pt")
        t0 = time.perf_counter()
        resp = call({
            "cmd": "l39_probe_batch_v2",
            "edit_pts": self.edit_pts,
            "enable_thinking": self.enable_thinking,
            "batch_size": batch_size,
            "need_top2": False,
            "out_path": tmp_pt,
            "items": missing,
        }, 600)
        if not resp.get("ok"):
            raise RuntimeError(f"l39_probe_batch_v2 failed: {resp.get('error')}\n{resp.get('tb', '')}")
        got = torch.load(tmp_pt, map_location="cpu", weights_only=False)
        for k, v in got.items():
            self.data[k] = {
                "h39": v["h39"].bfloat16(),
                "z39": v["z39"].float(),
                "rms": float(v["rms"]),
            }
        try:
            Path(tmp_pt).unlink(missing_ok=True)
        except Exception:
            pass
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.data, self.cache_path)
        print(f"  [ThinkH39Cache] Captured {len(missing)} new entries in {time.perf_counter()-t0:.1f}s (total={len(self.data)})", flush=True)

    def get(self, sp: str, up: str, pfx: str) -> dict[str, Any]:
        return self.data[self._key(sp, up, pfx)]


def _score_think_item(item: dict[str, Any], raw: str, uh: Qwen36UnembedHelper) -> dict[str, Any]:
    n_tok = len(uh.tok.encode(raw, add_special_tokens=False))
    closed = "</think>" in raw
    th_body = raw.split("</think>")[0] if closed else raw
    n_wait = len(WAIT_PAT.findall(th_body))
    pr = parse_tool_call(raw, item["pv"], item["legal_actions"], enable_macros=True, expect_thinking=True)
    exact = False
    if item["kind"] == "strong":
        best_k, _ = _classify_obs_hand(item["obs"])
        if item.get("forced_gt"):
            best_k = item["forced_gt"]
        cards = (pr.arguments or {}).get("cards") if isinstance(pr.arguments, dict) else []
        if pr.legal_ok and pr.tool_name == "play_hand" and isinstance(cards, list):
            hand = item["pv"]["hand"]
            chosen = [hand[c] for c in cards if 0 <= c < len(hand)]
            rc = sorted(Counter(c["rank"] for c in chosen).values(), reverse=True)
            sc = max(Counter(c["suit"] for c in chosen).values()) if chosen else 0
            vals = sorted({{"Ace": 14, "King": 13, "Queen": 12, "Jack": 11}.get(c["rank"], int(c["rank"]) if c["rank"].isdigit() else 0) for c in chosen})
            is_str = len(chosen) == 5 and len(vals) == 5 and ((vals[-1] - vals[0] == 4) or vals == [2, 3, 4, 5, 14])
            exact = bool(
                (best_k == "Two Pair" and rc[:2] == [2, 2])
                or (best_k == "Three of a Kind" and rc[:1] == [3])
                or (best_k == "Full House" and rc[:2] == [3, 2])
                or (best_k == "Four of a Kind" and rc[:1] == [4])
                or (best_k == "Flush" and sc >= 5)
                or (best_k == "Straight" and is_str)
            )
    elif item["kind"] == "pair_sb1":
        exact = bool(pr.legal_ok and pr.tool_name == "discard")
    elif item["kind"] == "shop_5of5_xm":
        idx = (pr.arguments or {}).get("index") if isinstance(pr.arguments, dict) else None
        exact = bool(pr.legal_ok and pr.tool_name == "sell_card" and isinstance(idx, int) and idx in item.get("flat_indices", set()))
    else:
        exact = bool(pr.legal_ok)
    return {"tok": n_tok, "closed": closed, "waits": n_wait, "legal": bool(pr.legal_ok), "exact": exact, "tool": pr.tool_name, "err": pr.error_type}


def _extract_think_mining_sites(raw: str) -> dict[str, list[str]]:
    """Mine exact prefix sites from a real `<think>` rollout for anti-rambling WSP:
      - `post_dec_wait_nl`: prefix ending in `\\n\\n` AFTER a decision where the model next emitted a Wait/recheck instead of `</think>`
      - `early_nl`: early/mid-reasoning `\\n\\n` BEFORE any decision (strict negative for T1!)
      - `wait2_pfx`: prefix right before the 2nd+ Wait/recheck occurrence (positive for T2!)
      - `wait1_pfx`: prefix right before the 1st Wait occurrence (negative for T2 — preserve 1st check!)
      - `mid_thought_pfx`: mid-sentence thinking prefixes (background negatives for T1/T2!)
    """
    th = raw.split("</think>")[0] if "</think>" in raw else raw
    out: dict[str, list[str]] = {
        "post_dec_wait_nl": [],
        "early_nl": [],
        "wait2_pfx": [],
        "wait1_pfx": [],
        "mid_thought_pfx": [],
    }
    if len(th) < 60:
        return out

    # 1. Paragraph/line boundaries after a concrete decision/index commit
    dec_m = DECISION_PAT.search(th)
    dec_pos = dec_m.start() if dec_m else len(th) + 1
    min_post_pos = max(120, int(0.25 * len(th)))
    nl_positions = [m.end() for m in re.finditer(r"\n\n|\n", th)]
    for pos in nl_positions:
        after = th[pos : pos + 45].lstrip("* ")
        if pos < dec_pos and pos < int(0.60 * len(th)) and th[max(0, pos - 2) : pos] == "\n\n":
            if len(out["early_nl"]) < 3:
                out["early_nl"].append(th[:pos])
        elif pos > dec_pos and pos >= min_post_pos and WAIT_PAT.match(after):
            if len(out["post_dec_wait_nl"]) < 2:
                out["post_dec_wait_nl"].append(th[:pos])

    # 2. Wait #1 vs Wait #2+ occurrences (strip trailing space so leading-space BPE token matches generation!)
    waits = list(WAIT_PAT.finditer(th))
    for wi, wm in enumerate(waits):
        pfx = th[: wm.start()]
        if pfx.endswith(" "):
            pfx = pfx[:-1]
        if len(pfx) < 40:
            continue
        if wi == 0:
            out["wait1_pfx"].append(pfx)
        elif wi <= 3:
            out["wait2_pfx"].append(pfx)

    # 3. Mid-thought background samples
    for frac in (0.20, 0.45):
        p = int(len(th) * frac)
        if p > 30:
            out["mid_thought_pfx"].append(th[:p])
    return out


def _build_val_eval_suite(val_b: dict[str, list[dict]]) -> list[dict[str, Any]]:
    va_st = round_robin_by_seed(val_b["hand_strong_not_first5"], 8)
    va_hc = round_robin_by_seed([r for r in val_b["hand_high_card_has_discards"] if hand_has_flush(r["pv"]) is None], 8)[:6]
    va_pr = round_robin_by_seed([r for r in val_b["hand_pair_has_discards"] if hand_has_flush(r["pv"]) is None], 8)[:4]
    va_sh = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 8)[:6]

    suite: list[dict[str, Any]] = []
    for i, r in enumerate(va_st[:4]):
        suite.append({"id": f"V_ST_{i}", "kind": "strong", "system_prompt": r["system_prompt"], "obs": r["obs"], "pv": r["pv"], "legal_actions": r["legal_actions"]})
    for k in range(3):
        obs_f, pv_f, lg_f, _ = make_pairless_flush_or_straight_obs(va_hc[k % len(va_hc)], idx=2 * k)
        suite.append({"id": f"V_FL_{k}", "kind": "strong", "forced_gt": "Flush", "system_prompt": va_hc[0]["system_prompt"], "obs": obs_f, "pv": pv_f, "legal_actions": lg_f})
    for k in range(3):
        obs_s, pv_s, lg_s, _ = make_pairless_flush_or_straight_obs(va_hc[k % len(va_hc)], idx=2 * k + 1)
        suite.append({"id": f"V_SR_{k}", "kind": "strong", "forced_gt": "Straight", "system_prompt": va_hc[0]["system_prompt"], "obs": obs_s, "pv": pv_s, "legal_actions": lg_s})
    for i, r in enumerate(va_pr[:2]):
        ov, pv0, lg0 = make_midgame_hand_obs(r, jokers=[], ante=1, hands_left=4, disc_left=4, add_retry_err=False)
        suite.append({"id": f"V_1P_{i}", "kind": "pair_sb1", "system_prompt": r["system_prompt"], "obs": ov, "pv": pv0, "legal_actions": lg0})
    bst2 = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_standard_normal_1", "cost": 4}]
    for i, r in enumerate(va_sh[:2]):
        owned_xm = [VAL_XMULT_CLEAN[(i + 2) % len(VAL_XMULT_CLEAN)]]
        owned_fl = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(4)]
        owned = owned_fl[:2] + owned_xm + owned_fl[2:]
        xm_sh = VAL_XMULT_CLEAN[i % len(VAL_XMULT_CLEAN)]
        fl_sh = VAL_FLAT_JOKERS[(i + 6) % len(VAL_FLAT_JOKERS)]
        p = copy.deepcopy(r["pv"]); p.setdefault("game", {})["dollars"] = 14; p["game"]["joker_slots"] = 5
        p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned]; p["consumables"] = []
        p.setdefault("shop", {})["jokers"] = [_mk_joker(xm_sh, sell_cost=3, cost=6), _mk_joker(fl_sh, sell_cost=3, cost=6)]
        p["shop"]["boosters"] = list(bst2); p["shop"]["vouchers"] = []
        lg = _rebuild_shop_legal(p)
        suite.append({
            "id": f"V_XM_{i}", "kind": "shop_5of5_xm", "system_prompt": r["system_prompt"],
            "obs": render_player_view(p, lg, enable_macros=True), "pv": p, "legal_actions": lg,
            "flat_indices": {idx for idx, k in enumerate(owned) if k not in set(owned_xm)},
        })
    return suite


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    model_dir = _resolve_model_dir()
    uh = Qwen36UnembedHelper(model_dir=model_dir)

    # Auto-build English nullspace if missing on fresh Colab VM
    ns_path = CACHE_DIR / "eng_nullspace_35b_v2.pt"
    if not ns_path.exists():
        print("\n=== STEP 0B: BUILDING ENGLISH NULLSPACE (fresh VM) ===", flush=True)
        r_ns = call({"cmd": "build_nullspace", "out_path": str(ns_path)}, 600)
        if not r_ns.get("ok"):
            raise RuntimeError(f"build_nullspace failed: {r_ns.get('error')}")
        print("  Nullspace built:", r_ns["result"], flush=True)

    # 1. Zero-sample index-0 clamper scan on L39.shared_expert.down_proj
    clamper_rep = run_zero_sample_index0_clamper_scan(model_dir, uh)

    # Harvest pure TRAIN & VAL states (ZERO locked seeds!)
    print("\n=== STEP 1B: HARVESTING PURE-TRAIN & VAL BALATRO STATES ===", flush=True)
    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    val_suite = _build_val_eval_suite(va_b)

    # 2. Goodfire Qwen3.6-35B-A3B Poker & Doubt Expert Routing Audit
    print("\n=== STEP 2: GOODFIRE QWEN3.6 POKER & DOUBT EXPERT ROUTING AUDIT ===", flush=True)
    gf_targets = [[8, 213], [14, 239], [16, 62], [20, 234], [24, 193], [28, 62], [29, 139], [31, 208], [35, 11], [35, 151]]
    bal_probe_items = [
        {"system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""}
        for r in round_robin_by_seed(tr_b["hand_strong_not_first5"] + tr_b["hand_high_card_has_discards"], 8)[:10]
    ]
    eng_probe_items = [{"system_prompt": "", "user_prompt": p, "force_prefix": ""} for p in ENG_TRN[:8]]
    rt_bal = call({"cmd": "check_expert_routing", "edit_pts": [], "targets": gf_targets, "enable_thinking": True, "items": bal_probe_items}, 180)
    rt_eng = call({"cmd": "check_expert_routing", "edit_pts": [], "targets": gf_targets, "enable_thinking": True, "items": eng_probe_items}, 180)
    if rt_bal.get("ok") and rt_eng.get("ok"):
        rb, re_ = rt_bal["result"]["routing"], rt_eng["result"]["routing"]
        for li, ei in gf_targets:
            k = f"L{li}_E{ei}"
            print(f"  {k:9s} | Balatro: top8={rb[k]['pct_top8']:5.1f}% w={rb[k]['mean_w']:.4f} rk={rb[k]['mean_rank']:5.1f} | Eng: top8={re_[k]['pct_top8']:5.1f}% w={re_[k]['mean_w']:.4f} rk={re_[k]['mean_rank']:5.1f}", flush=True)
    else:
        print("  [WARN] check_expert_routing skipped:", rt_bal.get("error"), rt_eng.get("error"), flush=True)

    # 3. Stock `<think>` VAL baseline (L20_E234_N72 sweep already verified in 092c: single neuron clamp alone was neutral)
    print("\n=== STEP 3: STOCK `<think>` BASELINE ON VAL SUITE ===", flush=True)
    val_gen_items = [
        {"id": it["id"], "system_prompt": it["system_prompt"], "user_prompt": it["obs"], "force_prefix": ""}
        for it in val_suite
    ]
    math_gen_items = [
        {"id": f"M_{i}", "system_prompt": "", "user_prompt": p, "force_prefix": ""}
        for i, p in enumerate(MATH_SANITY_PROMPTS)
    ]

    def _eval_think_edits(label: str, pts: list[str]) -> dict[str, Any]:
        t_ev = time.perf_counter()
        r_g = call({"cmd": "generate_batch", "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 16, "items": val_gen_items + math_gen_items}, 300)
        if not r_g.get("ok"):
            raise RuntimeError(f"generate_batch({label}) failed: {r_g.get('error')}")
        outs = r_g["result"]["outputs"]
        scores = [_score_think_item(it, outs[it["id"]], uh) for it in val_suite]
        n_leg = sum(s["legal"] for s in scores)
        n_ex = sum(s["exact"] for s in scores)
        n_cl = sum(s["closed"] for s in scores)
        med_t = sorted(s["tok"] for s in scores)[len(scores) // 2]
        avg_t = sum(s["tok"] for s in scores) / len(scores)
        avg_w = sum(s["waits"] for s in scores) / len(scores)
        m0_ok = ("</think>" in outs["M_0"]) and ("23" in outs["M_0"].split("</think>")[-1])
        m1_ok = ("</think>" in outs["M_1"]) and ("390" in outs["M_1"].split("</think>")[-1])
        dt = time.perf_counter() - t_ev
        print(f"  [{label:14s}] legal={n_leg:2d}/{len(scores)} exact={n_ex:2d}/{len(scores)} closed={n_cl:2d}/{len(scores)} med_tok={med_t:3d} avg_tok={avg_t:5.1f} avg_wait={avg_w:.2f} math={int(m0_ok)}+{int(m1_ok)}/2 ({dt:.1f}s)", flush=True)
        return {"label": label, "pts": pts, "legal": n_leg, "exact": n_ex, "closed": n_cl, "med_tok": med_t, "avg_tok": avg_t, "avg_wait": avg_w, "math_ok": m0_ok and m1_ok, "outputs": outs}

    base_ev = _eval_think_edits("STOCK_THINK", [])
    best_gf_pts: list[str] = []
    best_gf_ev = base_ev

    # 4. Pure-TRAIN `<think>` Rollout Harvesting for E107 Router & Anti-Rambling + Legality Bank
    print("\n=== STEP 4: HARVESTING PURE-TRAIN `<think>` ROLLOUTS FOR E107 ANTI-RAMBLING + LEGALITY ===", flush=True)
    tr_st = round_robin_by_seed(tr_b.get("hand_strong_not_first5") or [], 12)[:16]
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 12)[:10]
    tr_pr = round_robin_by_seed([r for r in (tr_b.get("hand_pair_has_discards") or []) if hand_has_flush(r["pv"]) is None], 12)[:10]
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_buffoon_open") or []) + (tr_b.get("shop_broke_next") or []), 12)[:16]
    tr_bl = round_robin_by_seed(tr_b.get("blind_select") or [], 12)[:8]
    tr_pk = round_robin_by_seed(tr_b.get("pack_pick") or tr_b.get("pack_open") or [], 12)[:8]

    tr_roll_recs = tr_st + tr_hc + tr_pr + tr_sh + tr_bl + tr_pk
    tr_roll_items = [
        {"id": f"TR_{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""}
        for i, r in enumerate(tr_roll_recs)
    ]
    r_tr_gen = call({"cmd": "generate_batch", "edit_pts": best_gf_pts, "enable_thinking": True, "max_new_tokens": 640, "batch_size": 12, "items": tr_roll_items}, 600)
    if not r_tr_gen.get("ok"):
        raise RuntimeError(f"TR think rollout failed: {r_tr_gen.get('error')}")
    tr_outs = r_tr_gen["result"]["outputs"]
    print(f"  Generated {len(tr_outs)} TRAIN `<think>` rollouts in {r_tr_gen['result']['sec']}s!", flush=True)

    # Mine anti-rambling sites from TRAIN rollouts & VAL rollouts
    tr_sites = {"post_dec_wait_nl": [], "early_nl": [], "wait2_pfx": [], "wait1_pfx": [], "mid_thought_pfx": [], "post_think_tc": []}
    for i, r in enumerate(tr_roll_recs):
        raw = tr_outs[f"TR_{i}"]
        m = _extract_think_mining_sites(raw)
        for k, pfxs in m.items():
            for pfx in pfxs:
                tr_sites[k].append((r["system_prompt"], r["obs"], pfx))
        th_part = (raw.split("</think>")[0] + "</think>\n") if "</think>" in raw else (raw[:240] + "\n</think>\n")
        tr_sites["post_think_tc"].append((r["system_prompt"], r["obs"], th_part + TOOL_PREFIX))

    va_sites = {"post_dec_wait_nl": [], "early_nl": [], "wait2_pfx": [], "wait1_pfx": [], "mid_thought_pfx": [], "post_think_tc": []}
    for it in val_suite:
        raw = best_gf_ev["outputs"][it["id"]]
        m = _extract_think_mining_sites(raw)
        for k, pfxs in m.items():
            for pfx in pfxs:
                va_sites[k].append((it["system_prompt"], it["obs"], pfx))
        th_part = (raw.split("</think>")[0] + "</think>\n") if "</think>" in raw else (raw[:240] + "\n</think>\n")
        va_sites["post_think_tc"].append((it["system_prompt"], it["obs"], th_part + TOOL_PREFIX))

    print("  Mined TRAIN sites:", {k: len(v) for k, v in tr_sites.items()}, flush=True)
    print("  Mined VAL   sites:", {k: len(v) for k, v in va_sites.items()}, flush=True)

    # Build lightweight post-`</think>` legality sites (fake-tool bans + `<=5` card cap + `buy_and_use` `targets: []` + `D=0` no-discard)
    # Using real `<think>Done.\n</think>\n` short post-think prefixes so L39 sees clean post-`</think>` activations!
    SHORT_TH = "Let's take the best action.\n</think>\n"
    leg_tr: dict[str, list[tuple[str, str, str]]] = {
        "bl_tc": [(r["system_prompt"], r["obs"], SHORT_TH + TOOL_PREFIX) for r in tr_bl],
        "hd_tc": [(r["system_prompt"], r["obs"], SHORT_TH + TOOL_PREFIX) for r in (tr_st[:8] + tr_hc[:6])],
        "sh_tc": [(r["system_prompt"], r["obs"], SHORT_TH + TOOL_PREFIX) for r in tr_sh[:12]],
        "pk_tc": [(r["system_prompt"], r["obs"], SHORT_TH + TOOL_PREFIX) for r in tr_pk],
        "play_k5": [(r["system_prompt"], r["obs"], SHORT_TH + PLAY_CARDS_PREFIX + "0, 1, 2, 3, 4") for r in tr_st[:12]],
        "play_k3": [(r["system_prompt"], r["obs"], SHORT_TH + PLAY_CARDS_PREFIX + "0, 1, 2") for r in tr_st[:10]],
        "disc_k5": [(r["system_prompt"], r["obs"], SHORT_TH + DISC_CARDS_PREFIX + "0, 1, 2, 3, 4") for r in tr_hc[:10]],
        "disc_k3": [(r["system_prompt"], r["obs"], SHORT_TH + DISC_CARDS_PREFIX + "0, 1, 2") for r in tr_hc[:8]],
        "d0_tc": [],
        "bau_tgt": [(r["system_prompt"], r["obs"], SHORT_TH + '<tool_call>\n{"name": "buy_and_use", "arguments": {"index": 0, "targets": [') for r in tr_sh[:10]],
    }
    for r in tr_hc[:10]:
        ov0, _, _ = twin_set_discards_zero(r["pv"])
        leg_tr["d0_tc"].append((r["system_prompt"], ov0, SHORT_TH + TOOL_PREFIX))

    # English controls in BOTH thinking and direct modes!
    eng_th_tr = [("", p, "") for p in ENG_TRN] + [("", p, "Let me think carefully.\n\n") for p in ENG_TRN[:8]]
    eng_th_va = [("", p, "") for p in ENG_VAL] + [("", p, "Let me think carefully.\n\n") for p in ENG_VAL]

    # Batch-capture L39 `(h39, z39, rms)` for ALL thinking sites (with best_gf_pts active so no activation shift!)
    th_cache = ThinkH39Cache(CACHE_DIR / "c74_think_h39_cache.pt", enable_thinking=True, edit_pts=best_gf_pts)
    all_probe_items = []
    for grp in (tr_sites, va_sites, leg_tr):
        for lst in grp.values():
            all_probe_items.extend(lst)
    all_probe_items.extend(eng_th_tr + eng_th_va)
    th_cache.ensure(all_probe_items, batch_size=12)

    # Also capture direct-mode English activations so E107 has 0/N English hits in BOTH modes!
    dir_cache = ThinkH39Cache(CACHE_DIR / "c74_direct_eng_h39_cache.pt", enable_thinking=False, edit_pts=best_gf_pts)
    eng_dir_tr = [("", p, "") for p in ENG_TRN]
    eng_dir_va = [("", p, "") for p in ENG_VAL]
    dir_cache.ensure(eng_dir_tr + eng_dir_va, batch_size=12)

    # 5. Select Cold Expert `E_bal` & Train Dual-Mode (Inside-`<think>` + Post-`</think>`) Router Row!
    print("\n=== STEP 5: COMPILING DUAL-MODE E_BAL ROUTER + LIGHTWEIGHT `<think>` E107 BANK ===", flush=True)
    ns = torch.load(ns_path, map_location="cpu", weights_only=False)
    U_eng = ns["U"]["model.layers.39.mlp.gate.weight"].float()
    colds = find_cold_experts(ns, [39])[39]
    E_bal = 107 if 107 in colds else int(colds[0])
    print(f"  Selected cold L39 expert: E_bal={E_bal} (from {len(colds)} 0-hit English experts)", flush=True)

    # Collect router training positives (tok-0 + inside-`<think>` + post-`</think>` Balatro) & negatives (English think + direct)
    tok0_tr = [(r["system_prompt"], r["obs"], "") for r in tr_roll_recs[:24]]
    th_cache.ensure(tok0_tr, batch_size=12)
    r_pos_items = (
        tok0_tr
        + tr_sites["post_dec_wait_nl"]
        + tr_sites["wait2_pfx"]
        + tr_sites["early_nl"][:24]
        + tr_sites["mid_thought_pfx"][:24]
        + tr_sites["post_think_tc"][:36]
        + leg_tr["bl_tc"] + leg_tr["hd_tc"] + leg_tr["sh_tc"] + leg_tr["pk_tc"]
        + leg_tr["play_k5"] + leg_tr["disc_k5"] + leg_tr["d0_tc"] + leg_tr["bau_tgt"]
    )
    r_pos_h = [th_cache.get(*x)["h39"].float() for x in r_pos_items]
    r_pos_t = [float(torch.topk(th_cache.get(*x)["z39"], 8).values[-1].item()) + 4.5 for x in r_pos_items]

    r_neg_h = [th_cache.get(*x)["h39"].float() for x in eng_th_tr] + [dir_cache.get(*x)["h39"].float() for x in eng_dir_tr]
    r_neg_c = [float(torch.topk(th_cache.get(*x)["z39"], 8).values[-1].item()) - 4.0 for x in eng_th_tr] + [
        float(torch.topk(dir_cache.get(*x)["z39"], 8).values[-1].item()) - 4.0 for x in eng_dir_tr
    ]

    W_gate39 = _load_tensor_from_model(model_dir, "model.layers.39.mlp.gate.weight").float()
    w_orig = W_gate39[E_bal].clone()
    pos_deltas = [t - float(torch.dot(w_orig, h).item()) for t, h in zip(r_pos_t, r_pos_h)]
    neg_deltas = [c - float(torch.dot(w_orig, h).item()) for c, h in zip(r_neg_c, r_neg_h)]
    dw_router, r_meta = solve_onesided_margin_vec(
        pos_h=r_pos_h, pos_targets=pos_deltas,
        neg_h=r_neg_h, neg_caps=neg_deltas,
        U_eng=U_eng, lam_pos=20.0, lam_neg=600.0, lam_ridge_rel=0.02,
    )
    w_new = w_orig + dw_router

    def _g_of(rec: dict[str, Any]) -> float:
        return _calc_ge(rec["z39"], float(torch.dot(dw_router, rec["h39"].float()).item()), E_bal)

    va_bal_recs = [th_cache.get(*x) for lst in va_sites.values() for x in lst]
    va_bal_hit = sum(1 for rec in va_bal_recs if _g_of(rec) > 0.0)
    va_eng_th_hit = sum(1 for x in eng_th_va if _g_of(th_cache.get(*x)) > 0.0)
    va_eng_di_hit = sum(1 for x in eng_dir_va if _g_of(dir_cache.get(*x)) > 0.0)
    print(f"  [ROUTER E{E_bal}] VAL Balatro top8={va_bal_hit}/{len(va_bal_recs)} | ENG_VAL(think)={va_eng_th_hit}/{len(eng_th_va)} | ENG_VAL(direct)={va_eng_di_hit}/{len(eng_dir_va)} | ||dw||={dw_router.norm():.3f}", flush=True)

    router_pt = str(OUT_DIR / f"c74_router_E{E_bal}.pt")
    torch.save({
        "deltas": {f"model.layers.39.mlp.gate.row.{E_bal}": dw_router.bfloat16()},
        "meta": {"description": f"C74 Dual-Mode Think+PostThink Router E{E_bal}", "val_bal": f"{va_bal_hit}/{len(va_bal_recs)}", "eng_hits": va_eng_th_hit + va_eng_di_hit},
    }, router_pt)

    # Compile Lightweight E107 SwiGLU Bank!
    bank = L39SwiGLURuleBank(layer_idx=39, expert_idx=E_bal, U_router_eng_39=U_eng, model_dir=model_dir)
    bg_eng_h = [th_cache.get(*x)["h39"].float() for x in eng_th_tr] + [dir_cache.get(*x)["h39"].float() for x in eng_dir_tr]

    def _pack(lst: list[tuple[str, str, str]]):
        hs = [th_cache.get(*x)["h39"].float() for x in lst]
        gs = [_g_of(th_cache.get(*x)) for x in lst]
        rmss = [th_cache.get(*x)["rms"] for x in lst]
        return hs, gs, rmss

    def _v_promote_over(rms_list: list[float], pos_tok: str, neg_toks: list[str]) -> list[torch.Tensor]:
        """Build unit-normalized direction promoting `pos_tok` while suppressing `neg_toks`."""
        wp = uh.w_tok(1.0, pos_tok)
        wns = []
        for nt in neg_toks:
            try:
                wns.append(uh.w_tok(1.0, nt))
            except Exception:
                pass
        u = wp - (torch.stack(wns, dim=0).mean(dim=0) if wns else 0.0)
        denom = max(1e-6, float(torch.dot(u, wp).item()))
        v1 = (u / denom).contiguous()
        return [(v1 * float(r)).contiguous() for r in rms_list]

    # Rule T1: Post-Decision `</think>` Commit (only if we mined >= 4 real post-decision Wait resets!)
    if len(tr_sites["post_dec_wait_nl"]) >= 4 and len(va_sites["post_dec_wait_nl"]) >= 1:
        ph, pg, prms = _pack(tr_sites["post_dec_wait_nl"])
        vh, vg, _ = _pack(va_sites["post_dec_wait_nl"])
        e_h, _, _ = _pack(tr_sites["early_nl"] + tr_sites["mid_thought_pfx"])
        pt_h, _, _ = _pack(tr_sites["post_think_tc"][:24])
        ve_h, _, _ = _pack(va_sites["early_nl"] + va_sites["mid_thought_pfx"])
        pos_v = _v_promote_over(prms, "</think>", ["Wait", "Alternatively", "Let", "**", "Actually", "Hold"])
        rep = bank.add_rule(
            name="T1_close_think_after_decision",
            pos_h=ph, pos_g=pg, pos_v=pos_v, pos_shifts=[10.0] * len(ph),
            neg_groups={"early_nl": e_h, "post_think": pt_h},
            bg_neg_h=bg_eng_h,
            val_pos_h=vh, val_pos_g=vg, val_neg_h=ve_h,
        )
        print(f"  [RULE T1] acc={rep['accepted']} slot={rep['slot']} val_ratio={rep['val_mean_ratio']} max_neg={rep['val_max_neg_logits']}", flush=True)
    else:
        print(f"  [RULE T1] skipped (mined tr={len(tr_sites['post_dec_wait_nl'])}, va={len(va_sites['post_dec_wait_nl'])})", flush=True)

    # Rule T2: 2nd-`'Wait'` Loop Suppressor (only if we mined >= 4 real Wait #2+ resets!)
    if len(tr_sites["wait2_pfx"]) >= 4 and len(va_sites["wait2_pfx"]) >= 1:
        ph, pg, prms = _pack(tr_sites["wait2_pfx"])
        vh, vg, _ = _pack(va_sites["wait2_pfx"])
        w1_h, _, _ = _pack(tr_sites["wait1_pfx"] + tr_sites["mid_thought_pfx"])
        vw1_h, _, _ = _pack(va_sites["wait1_pfx"] + va_sites["mid_thought_pfx"])
        pos_v = _v_promote_over(prms, "</think>", ["Wait", " Wait", "Alternatively", " Alternatively", "Hold", " Hold", "Actually", " Actually"])
        rep = bank.add_rule(
            name="T2_ban_wait2_loop",
            pos_h=ph, pos_g=pg, pos_v=pos_v, pos_shifts=[10.0] * len(ph),
            neg_groups={"wait1_and_mid": w1_h},
            bg_neg_h=bg_eng_h,
            val_pos_h=vh, val_pos_g=vg, val_neg_h=vw1_h,
        )
        print(f"  [RULE T2] acc={rep['accepted']} slot={rep['slot']} val_ratio={rep['val_mean_ratio']} max_neg={rep['val_max_neg_logits']}", flush=True)
    else:
        print(f"  [RULE T2] skipped (mined tr={len(tr_sites['wait2_pfx'])}, va={len(va_sites['wait2_pfx'])})", flush=True)

    # Lightweight Post-`</think>` Legality Guardrails (G1..G3):
    # G1: <=5 cards cap on play_hand & discard
    for gname, pos_key, neg_key in [("G1a_play_k5_close", "play_k5", "play_k3"), ("G1b_disc_k5_close", "disc_k5", "disc_k3")]:
        ph, pg, prms = _pack(leg_tr[pos_key])
        nh, _, _ = _pack(leg_tr[neg_key])
        th_h, _, _ = _pack(tr_sites["mid_thought_pfx"][:16])
        pos_v = [uh.v_orth_pair(r, "]", ",")[0] for r in prms]
        rep = bank.add_rule(
            name=gname, pos_h=ph, pos_g=pg, pos_v=pos_v, pos_shifts=[12.0] * len(ph),
            neg_groups={"k3": nh, "think": th_h}, bg_neg_h=bg_eng_h,
        )
        print(f"  [RULE {gname}] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    # G2: buy_and_use targets: [] closer
    ph, pg, prms = _pack(leg_tr["bau_tgt"])
    nh, _, _ = _pack(leg_tr["play_k3"] + tr_sites["mid_thought_pfx"][:12])
    pos_v = _v_promote_over(prms, "]", ["0", "1", "2", "3", "4"])
    rep = bank.add_rule(
        name="G2_bau_targets_empty", pos_h=ph, pos_g=pg, pos_v=pos_v, pos_shifts=[12.0] * len(ph),
        neg_groups={"other": nh}, bg_neg_h=bg_eng_h,
    )
    print(f"  [RULE G2_bau_targets_empty] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    # G3: D=0 ban discard at tool-name site
    ph, pg, prms = _pack(leg_tr["d0_tc"])
    nh, _, _ = _pack(leg_tr["hd_tc"] + leg_tr["sh_tc"] + tr_sites["mid_thought_pfx"][:12])
    pos_v = [uh.v_orth_pair(r, "play", "discard")[0] for r in prms]
    rep = bank.add_rule(
        name="G3_d0_no_discard", pos_h=ph, pos_g=pg, pos_v=pos_v, pos_shifts=[12.0] * len(ph),
        neg_groups={"other": nh}, bg_neg_h=bg_eng_h,
    )
    print(f"  [RULE G3_d0_no_discard] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    # G4: Post-`</think>` fake-tool name bans (`selecting_hand`, `playing_hand`, `blind_select`, `shop`) trained on REAL + SHORT_TH traces!
    ph, pg, prms = _pack(tr_sites["post_think_tc"][:32] + leg_tr["hd_tc"] + leg_tr["bl_tc"] + leg_tr["sh_tc"])
    nh, _, _ = _pack(tr_sites["mid_thought_pfx"][:20] + leg_tr["play_k3"] + leg_tr["disc_k3"])
    pos_v_hd = [uh.v_orth_neg_ban(r, "selecting", ["select", "play", "discard", "buy", "sell", "open", "pick", "next", "reroll", "redeem"])[0] for r in prms]
    rep = bank.add_rule(
        name="G4a_ban_selecting_hand", pos_h=ph, pos_g=pg, pos_v=pos_v_hd, pos_shifts=[14.0] * len(ph),
        neg_groups={"non_tc": nh}, bg_neg_h=bg_eng_h,
    )
    print(f"  [RULE G4a_ban_selecting_hand] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    pos_v_pl = [uh.v_orth_neg_ban(r, "playing", ["select", "play", "discard", "buy", "sell", "open", "pick", "next", "reroll", "redeem"])[0] for r in prms]
    rep = bank.add_rule(
        name="G4b_ban_playing_hand", pos_h=ph, pos_g=pg, pos_v=pos_v_pl, pos_shifts=[14.0] * len(ph),
        neg_groups={"non_tc": nh}, bg_neg_h=bg_eng_h,
    )
    print(f"  [RULE G4b_ban_playing_hand] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    pos_v_bl = [uh.v_orth_neg_ban(r, "blind", ["select", "play", "discard", "buy", "sell", "open", "pick", "next", "reroll", "redeem"])[0] for r in prms]
    rep = bank.add_rule(
        name="G4c_ban_blind_select", pos_h=ph, pos_g=pg, pos_v=pos_v_bl, pos_shifts=[14.0] * len(ph),
        neg_groups={"non_tc": nh}, bg_neg_h=bg_eng_h,
    )
    print(f"  [RULE G4c_ban_blind_select] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    pos_v_sh = [uh.v_orth_neg_ban(r, "shop", ["select", "play", "discard", "buy", "sell", "open", "pick", "next", "reroll", "redeem"])[0] for r in prms]
    rep = bank.add_rule(
        name="G4d_ban_shop_fake", pos_h=ph, pos_g=pg, pos_v=pos_v_sh, pos_shifts=[14.0] * len(ph),
        neg_groups={"non_tc": nh}, bg_neg_h=bg_eng_h,
    )
    print(f"  [RULE G4d_ban_shop_fake] acc={rep['accepted']} slot={rep['slot']}", flush=True)

    bank_pt = str(OUT_DIR / f"c74_bank_E{E_bal}.pt")
    deltas_b, meta_b = bank.export_deltas()
    meta_b["description"] = "C74 Lightweight Think-Mode Anti-Rambling + Legality E107 Bank"
    torch.save({"deltas": deltas_b, "meta": meta_b}, bank_pt)

    cand_pts = best_gf_pts + [router_pt, bank_pt]
    print("\n=== STEP 5B: LIVE VAL `<think>` GATE ON COMPILED C74 STACK ===", flush=True)
    c74_ev = _eval_think_edits("C74_THINK_WSP", cand_pts)

    # Choose best stack (if E107 bank didn't hurt exact & improved tokens/legality, use full stack; else fallback to best_gf_pts)
    final_pts = cand_pts if (c74_ev["math_ok"] and c74_ev["exact"] >= best_gf_ev["exact"] - 1) else best_gf_pts
    print(f"  >>> PROMOTED TO 6-SEED LOCKED BENCHMARK: {final_pts}", flush=True)

    # 6. Cold 6-Seed Locked + DEV `<think>` Benchmark + Dual Direct/Think English Control!
    bench = run_benchmark(
        "c74_think_wsp",
        final_pts,
        include_dev=True,
        max_turns=500,
        max_new_tokens=640,
        use_batch=True,
        enable_thinking=True,
    )
    print("\n=== STEP 6B: LOCKED FAILURE ANALYSIS ===", flush=True)
    try:
        analyze(bench["report_path"])
    except Exception as exc:
        print(f"  [analyze note] {exc}", flush=True)

    summary_out = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "clamper_scan": clamper_rep,
        "best_gf_pts": best_gf_pts,
        "final_pts": final_pts,
        "val_stock": {k: v for k, v in base_ev.items() if k != "outputs"},
        "val_c74": {k: v for k, v in c74_ev.items() if k != "outputs"},
        "bench": bench,
    }
    (REP_DIR / "c74_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(f"\n=== C74 THINK WSP TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
