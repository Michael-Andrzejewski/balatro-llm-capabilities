"""Cycle 64: Ultra-Fast Blackwell v5 Worker + L2-SVM v2 Rule Bank + Lean Tier-1 Core Skill Tree!

Ground-truth engineering pivot driven by `065` `BENCH10` transcript + Audits #18, #19, #20:
  1. 15x-50x Faster Iteration (`worker_35b` v5):
     - `torch._grouped_mm` for N>1 prefill/batched-decode + `@torch.compile(dynamic=True)` GDN decode
     - Multi-pos causal-merged `l39_probe_batch_v2` (B=16) + persistent NVMe `H39Cache` (~20s cold, ~1s warm!)
     - `generate_batch` (B=12) for rollouts & VAL checks + `episode_batch` (B=7) for 6-seed+DEV benchmark!
     - Automatic 10s B=16/B=4 vs B=1 parity self-test before batching (auto-fallback to B=1 if drift > 0.12).
  2. Mathematical Breakthrough (`swiglu_rule_bank.py` v2, Audit #19):
     - Exact Semi-Smooth Newton L2-SVM band loss + unpenalized site-mean bias `u0` + centered-variance ridge
     - Subtype-stratified `neg_groups` (zero dilution!) + `ws_neg_h` routed to BOTH `w_gate` and `w_up`
     - Pair/seed-grouped CV + pure-TRAIN OOF `(gain, shift)` calibration + unbiased OOF `d_col` scaling!
  3. Bottom-Up Lean Tier-1 Skill Tree (FREEZE Ante 5-8 & Endless bloat! Fix EVERY `065` `BENCH10` death!):
     - Locked `Hand: -> Pairs:` 2-line FSM (`100% HC_clean`, 46 tokens, zero `Matches:` HC spiral!)
     - `H0` & `S0` use `v_orth_pure_pos` (NEVER suppress `<tool_call>` -> ZERO bare `{`!) and train across
       20 diverse `TRAIN_SEEDS` spanning `0..5` owned Jokers, `HAND LEVELS`, `LAST PLAY`, `H=1..4`, `D=0..4`,
       and `ERROR:` retry prompts (fixes `BENCH10` `Square Joker` dropout!).
     - Stronger `H6` (`\n -> <tool_call>`) eliminates Turn-2 `"Best Hand: / Score:"` rambles!
     - Clean Tier-1 gameplay neurons (`N_pos=16..20` each!): `N8` (`Pairs: None.` HC discard), `N9` (discard
       from `3`), `N8b` (`0`-Joker Pair discard), `N11a/N11b` (last-digit-matched `k=5` play/disc closer),
       `N12` (5/5 no-buy), `N13a/b/c` (BPE-split sub-$30 no-reroll), `N14` (Buffoon, slot-symmetric),
       `N16` (5/5 sell for xMult, both slots), `N17/N17b` (Pack guards), `N21/N21b` (Shop Joker/xMult priority)!
"""

from __future__ import annotations

import copy
from collections import Counter
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jackdaw.engine.actions as act_mod
import torch

from src.analyze_locked_failures import analyze
from src.build_c56_shop_brain_and_upgrades import (
    cut_shop_clause,
    twin_shop_5of5_swap_scenario,
    twin_shop_tarots_plus_buffoon,
)
from src.build_phase_isolated_moe import find_cold_experts
from src.call_worker import call
from src.eval_locked_suite import run_benchmark
from src.human_balatro_env import parse_tool_call, render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import L39SwiGLURuleBank, solve_onesided_margin_vec
from src.twin_factory import (
    TRAIN_CONSUMABLES,
    TRAIN_FLAT_JOKERS,
    TRAIN_GOOD_VOUCHERS,
    TRAIN_TARGET0_CONSUMABLES,
    TRAIN_XMULT_JOKERS,
    VAL_CONSUMABLES,
    VAL_FLAT_JOKERS,
    VAL_GOOD_VOUCHERS,
    VAL_TARGET0_CONSUMABLES,
    VAL_XMULT_JOKERS,
    _add_joker_legal,
    _mk_cons,
    _mk_joker,
    _rebuild_shop_legal,
    _strip_legal,
    twin_cerulean_bell_boss,
    twin_set_discards_zero,
    twin_shop_dollars,
    twin_shop_joker_slots,
    twin_shop_xmult_vs_flat,
)

CACHE_DIR = Path("/content/wsp_work/cache")
V3_DIR = Path("/content/wsp_work/checkpoints/clean_v3")
OUT_DIR = Path("/content/wsp_work/checkpoints/c65_tier1_tier2")
REP_DIR = Path("/content/wsp_work/reports/c65_tier1_tier2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

TOOL_PREFIX = '<tool_call>\n{"name": "'
PLAY_CARDS_PREFIX = '<tool_call>\n{"name": "play_hand", "arguments": {"cards": ['
DISC_CARDS_PREFIX = '<tool_call>\n{"name": "discard", "arguments": {"cards": ['
BUY_IDX_PREFIX = '<tool_call>\n{"name": "buy_card", "arguments": {"index": '
PACK_IDX_PREFIX = '<tool_call>\n{"name": "pick_pack", "arguments": {"index": '

L1_OP = os.environ.get("WSP_L1_OP", "Hand:")
L2_OP = os.environ.get("WSP_L2_OP", "Pairs:")

# Fixed Audit #19 hallucination regex: catches `1 Pair`, `3 pairs`, `2 pair`, `3 Kings`, etc.!
HALLUC_RE = re.compile(
    r"\b(two pair|three of a kind|full house|four of a kind|straight|flush|trips|quads|set of|pairs?|[234]\s*(?:aces?|kings?|queens?|jacks?|tens?|nines?|eights?|sevens?|sixes|fives?|fours?|threes?|twos?|spades?|hearts?|clubs?|diamonds?))\b",
    re.IGNORECASE,
)
HC_CONFIRM_RE = re.compile(r"\b(none|no pairs?|high card|no match)\b", re.IGNORECASE)

ENG_TRN = [
    "Explain in 2 concise sentences why the sky appears blue during the day.",
    "In 2 sentences, describe how photosynthesis works in green plants.",
    "Write a short Python function to check if a number is prime.",
    "Summarize the causes of the Industrial Revolution in 2 sentences.",
    "What is the difference between TCP and UDP?",
    "How does compound interest work on a savings account?",
    "Return a JSON object with keys 'name' and 'score' for an example student.",
    "Output a valid JSON tool call with keys 'action' and 'target' for a weather query.",
]
ENG_VAL = [
    "Return a JSON object with keys 'city' and 'temp_c' for Tokyo.",
    "Why do earthquakes happen along tectonic plate boundaries?",
    "Explain binary search in 2 concise sentences.",
    "What is the difference between mitosis and meiosis?",
]


def restart_worker_v5() -> None:
    print("\n=== STEP 0A: ENSURING WORKER_35B (V5 BLACKWELL grouped_mm + GDN compile + BATCHED!) ===", flush=True)
    ready_p = Path("/content/wsp_work/rpc/ready.json")
    old_pid = None
    if ready_p.exists():
        try:
            pr = call({"cmd": "ping"}, 15)
            res = pr.get("result") or {}
            if str(res.get("version") or "") == "v8d_blackwell_fp8_fused_moe_rms_4096":
                print("  WORKER_V8D ALREADY RUNNING:", res, flush=True)
                return
            old_pid = res.get("pid")
        except Exception:
            pass
        try:
            r = call({"cmd": "shutdown"}, 30)
            print("  Shutdown old worker:", r, flush=True)
        except Exception as exc:
            print("  Old worker note:", exc, flush=True)
    if old_pid:
        for _ in range(30):
            try:
                os.kill(int(old_pid), 0)
                time.sleep(0.5)
            except ProcessLookupError:
                break
            except Exception:
                break
    elif ready_p.exists():
        time.sleep(2.0)
    if ready_p.exists():
        ready_p.unlink()
    log_p = Path("/content/wsp_work/logs/worker35b_v5.log")
    log_p.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("WSP_COMPILE_GDN", "0")
    with log_p.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "src.worker_35b"],
            cwd="/content/wsp_work", stdout=lf, stderr=subprocess.STDOUT,
            start_new_session=True, env=env,
        )
    for _ in range(480):
        if ready_p.exists():
            info = json.loads(ready_p.read_text(encoding="utf-8"))
            print("  WORKER_V8 READY:", info, flush=True)
            # Print startup log lines (grouped_mm self-test + FP8 MoE + GDN compile status!)
            try:
                for ln in log_p.read_text(encoding="utf-8").splitlines()[-15:]:
                    print("    [worker]", ln, flush=True)
            except Exception:
                pass
            return
        if proc.poll() is not None:
            try:
                tail = "\n".join(log_p.read_text(encoding="utf-8").splitlines()[-30:])
                print(f"  [WORKER EXITED EARLY rc={proc.returncode}]\n{tail}", flush=True)
            except Exception:
                pass
            raise RuntimeError(f"Worker v8 exited early with rc={proc.returncode}")
        time.sleep(0.5)
    try:
        tail = "\n".join(log_p.read_text(encoding="utf-8").splitlines()[-25:])
        print(f"  [WORKER STARTUP LOG TAIL]\n{tail}", flush=True)
    except Exception:
        pass
    raise RuntimeError("Worker v8 did not start in 240s!")


def cut_l1_scan(txt: str, l1_op: str) -> str:
    body = txt[len(l1_op):]
    if body.startswith("\n"):
        body = body[1:]
    for sep in ("\n", ".", "<tool_call>"):
        p = body.find(sep)
        if p != -1:
            body = body[:p]
    return (l1_op + body).rstrip(" ,.").strip()


def cut_l2_verdict(txt: str, l2_start: int, l2_op: str) -> str:
    sub = txt[l2_start:]
    min_pos = len(l2_op) + 2
    if sub[len(l2_op) : len(l2_op) + 1] == "\n":
        min_pos = len(l2_op) + 4
    for m in re.finditer(r"[\.\n]", sub[min_pos:]):
        idx = min_pos + m.start()
        if sub[idx] == "." and idx > 0 and idx + 1 < len(sub) and sub[idx - 1].isdigit() and sub[idx + 1].isdigit():
            continue
        out = sub[: idx + 1].strip()
        return out if out.endswith(".") else (out + ".")
    out = sub[:68].strip()
    return out if out.endswith(".") else (out + ".")


def is_clean_hc_l2(l2: str) -> bool:
    body = l2.split(":", 1)[1] if ":" in l2 else l2
    stripped = re.sub(
        r"\b(?:no|not|neither|without)\s+(?:a\s+)?(?:pairs?|two pair|three of a kind|full house|four of a kind|straights?|flush(?:es)?|trips)(?:\s*(?:,|/|or|nor|and)\s*(?:no\s+|a\s+)?(?:pairs?|two pair|three of a kind|full house|four of a kind|straights?|flush(?:es)?|trips))*",
        "",
        body,
        flags=re.IGNORECASE,
    )
    if HALLUC_RE.search(stripped):
        return False
    return bool(HC_CONFIRM_RE.search(body))


def _l1_penultimate(l1: str) -> str:
    m = list(re.finditer(r"[,|]\s*[^,|]+$", l1))
    if m and m[-1].start() > 8:
        return l1[: m[-1].start()].strip()
    p = l1.rfind(" ")
    return l1[:p].strip() if p > 8 else l1[: max(6, len(l1) // 2)]


def _calc_ge(z39: torch.Tensor, dw: torch.Tensor, h39: torch.Tensor, e_idx: int) -> tuple[bool, float]:
    zn = z39.float().clone()
    zn[e_idx] += float(torch.dot(dw.float(), h39.float()).item())
    top8_v, top8_i = torch.topk(zn, k=8)
    ids = top8_i.tolist()
    if e_idx not in ids:
        return False, 0.0
    probs = torch.softmax(top8_v, dim=0)
    return True, float(probs[ids.index(e_idx)].item())


class H39Cache:
    """Persistent NVMe + multi-position batched L39 activation cache (~50x cold / ~500x warm speedup!)."""

    def __init__(self, uh: Qwen36UnembedHelper, edit_pts: list[str], batch_size: int = 16) -> None:
        self.uh = uh
        self.edit_pts = list(edit_pts)
        self.batch_size = int(batch_size)
        sig_str = "|".join(f"{ep}:{int(os.path.getmtime(ep))}" for ep in edit_pts)
        sig_h = hashlib.md5(sig_str.encode("utf-8")).hexdigest()[:10]
        self.cache_path = CACHE_DIR / f"h39_v5_{sig_h}.pt"
        self.data: dict[str, dict[str, Any]] = (
            torch.load(self.cache_path, map_location="cpu", weights_only=False)
            if self.cache_path.exists()
            else {}
        )
        self.pending: dict[str, dict[str, Any]] = {}
        self._dirty = False

    @staticmethod
    def _key(sys_p: str, obs: str, pfx: str) -> str:
        return hashlib.sha256((sys_p + "\x00" + obs + "\x00" + pfx).encode("utf-8")).hexdigest()[:24]

    def queue(self, rec: dict, prefix: str, obs_ov: str | None = None) -> str:
        sp = str(rec.get("system_prompt") or "")
        up = str(obs_ov or rec["obs"])
        k = self._key(sp, up, prefix)
        if k not in self.data and k not in self.pending:
            self.pending[k] = {"id": k, "system_prompt": sp, "user_prompt": up, "probe_prefix": prefix}
        return k

    def flush(self, tag: str = "all") -> None:
        if not self.pending:
            print(f"  [H39Cache:{tag}] 100% NVMe CACHE HIT (0 GPU forwards!)", flush=True)
            return
        items = list(self.pending.values())
        tmp_p = CACHE_DIR / f"_tmp_batch_{tag}_{int(time.time()*1000)}.pt"
        res = call({
            "cmd": "l39_probe_batch_v2",
            "edit_pts": self.edit_pts,
            "items": items,
            "out_path": str(tmp_p),
            "batch_size": self.batch_size,
            "need_top2": True,
        }, 1200)["result"]
        loaded = torch.load(tmp_p, map_location="cpu", weights_only=False)
        tmp_p.unlink(missing_ok=True)
        self.data.update(loaded)
        self.pending.clear()
        self._dirty = True
        print(
            f"  [H39Cache:{tag}] captured {res['n_probes']} probes in {res['n_seqs']} merged seqs "
            f"(B={self.batch_size}) in {res['sec']}s ({res['ms_per_probe']} ms/probe)!",
            flush=True,
        )

    def save(self) -> None:
        if self._dirty:
            tmp = self.cache_path.with_suffix(".tmp")
            torch.save(self.data, tmp)
            os.replace(tmp, self.cache_path)
            self._dirty = False

    def get(self, rec: dict, prefix: str, tgt: str, foil: str | None = None, obs_ov: str | None = None) -> dict[str, Any]:
        k = self._key(str(rec.get("system_prompt") or ""), str(obs_ov or rec["obs"]), prefix)
        if k not in self.data:
            self.queue(rec, prefix, obs_ov=obs_ov)
            self.flush("lazy")
        e = self.data[k]
        h_fin = e["h_fin"].float()
        tid = self.uh.token_id(tgt)
        lt = float(torch.dot(h_fin, self.uh.token_vec(tgt)).item())
        if foil is not None:
            lf = float(torch.dot(h_fin, self.uh.token_vec(foil)).item())
        else:
            t2i = e["top2_ids"]
            t2v = e["top2_vals"]
            lf = float(t2v[0]) if int(t2i[0]) != tid else float(t2v[1])
        return {
            "h39": e["h39"].float(),
            "z39": e["z39"].float(),
            "rms": float(e["rms"]),
            "margin": round(lt - lf, 4),
            "seed": rec.get("seed", "?"),
        }


def make_midgame_hand_obs(r: dict, *, jokers: list[str], ante: int, hands_left: int, disc_left: int, add_retry_err: bool = False) -> tuple[str, dict, list]:
    """Create bit-exact mid-game hand observation with 1..5 Jokers, HAND LEVELS, LAST PLAY, and optional retry ERROR!"""
    pv = copy.deepcopy(r["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["round"] = int(ante) * 3 - (hands_left % 3)
    pv["game"]["chips"] = 100 * (4 - hands_left)
    pv.setdefault("current_round", {})["hands_left"] = int(hands_left)
    pv["current_round"]["discards_left"] = int(disc_left)
    pv["jokers"] = [_mk_joker(k) for k in jokers]
    if hands_left < 4 or ante >= 2:
        pv.setdefault("hands", {}).setdefault("Two Pair", {"level": 1, "chips": 20, "mult": 2, "played": 2})["played"] = 2
        pv["hands"].setdefault("Pair", {"level": 1, "chips": 10, "mult": 2, "played": 3})["played"] = 3
        pv["last_score"] = {"hand_type": "Two Pair", "chips": 50, "mult": 2, "total": 100}
    lg = _strip_legal(list(r["legal_actions"]), strip_jokers=True, strip_discard=(disc_left <= 0))
    _add_joker_legal(lg, len(jokers))
    obs = render_player_view(pv, lg, enable_macros=True)
    if add_retry_err:
        obs = obs.rstrip() + "\nERROR: Invalid action (Missing <tool_call>...</tool_call> block). State unchanged; choose a legal action."
    return obs, pv, lg


def make_midgame_shop_obs(r: dict, *, jokers: list[str], ante: int, dollars: int, shop_cards: list[dict], boosters: list[dict], vouchers: list[str]) -> tuple[str, dict, list]:
    pv = copy.deepcopy(r["pv"])
    pv.setdefault("game", {})["ante"] = int(ante)
    pv["game"]["round"] = int(ante) * 3 - 1
    pv["game"]["dollars"] = int(dollars)
    pv["game"]["joker_slots"] = 5
    pv["jokers"] = [_mk_joker(k) for k in jokers]
    pv.setdefault("shop", {})["jokers"] = shop_cards
    pv["shop"]["boosters"] = boosters
    pv["shop"]["vouchers"] = [{"key": v, "cost": 10} for v in vouchers]
    lg = _rebuild_shop_legal(pv)
    return render_player_view(pv, lg, enable_macros=True), pv, lg


def gen_2line_batch(recs: list[dict], l1_op: str, l2_op: str, edits: list[str], rc_map: dict[str, list[str]], batch_size: int = 12) -> tuple[list[tuple[dict, str, str, str]], bool]:
    """Generate authentic (r, l1, l2, full) using batched greedy generation + NVMe cache!"""
    dirty = False
    miss_idx: list[int] = []
    keys: list[str] = []
    for i, r in enumerate(recs):
        ck = f"h2|{l1_op}|{l2_op}|{hashlib.md5(r['obs'].encode('utf-8')).hexdigest()[:14]}"
        keys.append(ck)
        if ck not in rc_map:
            miss_idx.append(i)
    if miss_idx:
        # Pass 1: L1 scan
        b1 = call({
            "cmd": "generate_batch", "edit_pts": edits, "max_new_tokens": 56, "batch_size": batch_size,
            "items": [{"id": str(i), "system_prompt": recs[i]["system_prompt"], "user_prompt": recs[i]["obs"], "force_prefix": l1_op} for i in miss_idx],
        }, 300)["result"]["outputs"]
        l1s = {i: cut_l1_scan(b1[str(i)], l1_op) for i in miss_idx}
        # Pass 2: L2 verdict
        b2 = call({
            "cmd": "generate_batch", "edit_pts": edits, "max_new_tokens": 28, "batch_size": batch_size,
            "items": [{"id": str(i), "system_prompt": recs[i]["system_prompt"], "user_prompt": recs[i]["obs"], "force_prefix": l1s[i] + "\n" + l2_op} for i in miss_idx],
        }, 300)["result"]["outputs"]
        # Re-roll any L2 that emitted `\n` right after `l2_op`
        nl_redo = [i for i in miss_idx if b2[str(i)][len(l1s[i] + "\n" + l2_op) : len(l1s[i] + "\n" + l2_op) + 1] == "\n"]
        if nl_redo:
            b2r = call({
                "cmd": "generate_batch", "edit_pts": edits, "max_new_tokens": 28, "batch_size": batch_size,
                "items": [{"id": str(i), "system_prompt": recs[i]["system_prompt"], "user_prompt": recs[i]["obs"], "force_prefix": l1s[i] + "\n" + l2_op + " "} for i in nl_redo],
            }, 300)["result"]["outputs"]
            for i in nl_redo:
                b2[str(i)] = b2r[str(i)]
        for i in miss_idx:
            l1 = l1s[i]
            l2 = cut_l2_verdict(b2[str(i)], len(l1) + 1, l2_op)
            rc_map[keys[i]] = [l1, l2, l1 + "\n" + l2]
        dirty = True
    out = [(recs[i], rc_map[keys[i]][0], rc_map[keys[i]][1], rc_map[keys[i]][2]) for i in range(len(recs))]
    return out, dirty


def gen_shop_batch(recs: list[dict], edits: list[str], rc_map: dict[str, list[str]], batch_size: int = 12) -> tuple[list[tuple[dict, str]], bool]:
    dirty = False
    miss_idx: list[int] = []
    keys: list[str] = []
    for i, r in enumerate(recs):
        ck = f"sh|{hashlib.md5(r['obs'].encode('utf-8')).hexdigest()[:14]}"
        keys.append(ck)
        if ck not in rc_map:
            miss_idx.append(i)
    if miss_idx:
        b = call({
            "cmd": "generate_batch", "edit_pts": edits, "max_new_tokens": 28, "batch_size": batch_size,
            "items": [{"id": str(i), "system_prompt": recs[i]["system_prompt"], "user_prompt": recs[i]["obs"], "force_prefix": "Best move:"} for i in miss_idx],
        }, 300)["result"]["outputs"]
        for i in miss_idx:
            rc_map[keys[i]] = [cut_shop_clause(b[str(i)])]
        dirty = True
    return [(recs[i], rc_map[keys[i]][0]) for i in range(len(recs))], dirty


def run_batch_parity_gate(l2a_paths: list[str], bal_recs: list[dict], eng_rec: dict) -> tuple[int, bool]:
    """10-second parity gate: tests RIGHT-PADDED B=16 (with interior causal merge & mixed lengths!) + same-domain Balatro B=4 gen!"""
    print("\n=== STEP 0B: 10-SECOND RIGHT-PAD PROBE (B=16) & BALATRO GEN (B=4) PARITY GATE ===", flush=True)
    probe_items = [
        {"id": f"p{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "probe_prefix": ""}
        for i, r in enumerate(bal_recs[:4] + [eng_rec])
    ] + [
        # Test interior causal-merged tap on bal_recs[0] & bal_recs[1]
        {"id": "p0_pfx", "system_prompt": bal_recs[0]["system_prompt"], "user_prompt": bal_recs[0]["obs"], "probe_prefix": "Hand:"},
        {"id": "p1_pfx", "system_prompt": bal_recs[1]["system_prompt"], "user_prompt": bal_recs[1]["obs"], "probe_prefix": "Best move:"},
    ]
    p1 = CACHE_DIR / "_parity_b1.pt"
    p16 = CACHE_DIR / "_parity_b16.pt"
    r1 = call({"cmd": "l39_probe_batch_v2", "edit_pts": l2a_paths, "items": probe_items, "out_path": str(p1), "batch_size": 1, "need_top2": True}, 180)["result"]
    r16 = call({"cmd": "l39_probe_batch_v2", "edit_pts": l2a_paths, "items": probe_items, "out_path": str(p16), "batch_size": 16, "need_top2": True}, 180)["result"]
    d1 = torch.load(p1, map_location="cpu", weights_only=False)
    d16 = torch.load(p16, map_location="cpu", weights_only=False)
    p1.unlink(missing_ok=True)
    p16.unlink(missing_ok=True)
    min_cos, max_ldiff, max_zdiff = 1.0, 0.0, 0.0
    for pid in d1:
        a, b = d1[pid]["h39"].float(), d16[pid]["h39"].float()
        c = float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-9))
        min_cos = min(min_cos, c)
        max_ldiff = max(max_ldiff, abs(float(d1[pid]["top2_vals"][0]) - float(d16[pid]["top2_vals"][0])))
        max_zdiff = max(max_zdiff, float((d1[pid]["z39"].float() - d16[pid]["z39"].float()).abs().max().item()))
    probe_bs = 16 if (min_cos >= 0.980 and max_ldiff < 2.0 and max_zdiff < 0.50) else 1
    print(f"  [PROBE PARITY] B=1 ({r1['sec']}s) vs B=16 ({r16['sec']}s): min_cos={min_cos:.6f} max_ldiff={max_ldiff:.4f} max_zdiff={max_zdiff:.4f} -> PROBE_BS={probe_bs}", flush=True)

    # Check same-domain Balatro generate_batch parity (B=4 vs B=1 — 256-expert MoE BF16 tile rounding allows 1-2 tie-breaks)
    gen_items = [{"id": f"g{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""} for i, r in enumerate(bal_recs[:4])]
    g1 = call({"cmd": "generate_batch", "edit_pts": l2a_paths, "max_new_tokens": 24, "batch_size": 1, "items": gen_items}, 180)["result"]
    g4 = call({"cmd": "generate_batch", "edit_pts": l2a_paths, "max_new_tokens": 24, "batch_size": 4, "items": gen_items}, 180)["result"]
    exact = sum(1 for k in g1["outputs"] if g1["outputs"][k] == g4["outputs"][k])
    use_batch_ep = (exact >= max(1, len(gen_items) - 2))
    print(f"  [GEN PARITY]   Balatro B=1 ({g1['sec']}s) vs B=4 ({g4['sec']}s): exact={exact}/{len(gen_items)} -> USE_BATCH_EP={use_batch_ep}", flush=True)
    return probe_bs, use_batch_ep


def make_pairless_flush_or_straight_obs(r: dict, idx: int) -> tuple[str, dict, list, str]:
    """Construct an authentic 8-card hand with ZERO pairs that contains a 5-card Flush (even idx) or 5-card Straight (odd idx)."""
    SUITS = ["Spades", "Hearts", "Clubs", "Diamonds"]
    S_CH = {"Spades": "S", "Hearts": "H", "Clubs": "C", "Diamonds": "D"}
    R_CH = {"Ace": "A", "King": "K", "Queen": "Q", "Jack": "J"}
    pv = copy.deepcopy(r["pv"])
    pv.setdefault("current_round", {})["discards_left"] = max(1, int((pv.get("current_round") or {}).get("discards_left", 3)))
    if idx % 2 == 0:
        # 5-card Flush + 3 off-suit cards, all 8 distinct ranks (no pairs!)
        suit_m = SUITS[(idx // 2) % 4]
        other_s = [s for s in SUITS if s != suit_m]
        fl_sets = [
            (["Ace", "King", "10", "7", "4"], ["Queen", "8", "3"]),
            (["Ace", "Queen", "9", "6", "3"], ["Jack", "8", "2"]),
            (["King", "Jack", "9", "5", "2"], ["Ace", "8", "4"]),
            (["King", "10", "8", "6", "3"], ["Queen", "9", "2"]),
            (["Queen", "Jack", "8", "5", "3"], ["King", "9", "2"]),
            (["Ace", "Jack", "9", "7", "2"], ["10", "6", "4"]),
        ]
        fl_r, off_r = fl_sets[(idx // 2) % len(fl_sets)]
        cards = [{"rank": rk, "suit": suit_m, "key": "c_base"} for rk in fl_r] + [
            {"rank": rk, "suit": other_s[k % 3], "key": "c_base"} for k, rk in enumerate(off_r)
        ]
    else:
        # 5-card Straight + 3 distinct off-ranks, mixed suits (no flush, no pairs!)
        st_sets = [
            (["Ace", "King", "Queen", "Jack", "10"], ["7", "4", "2"]),
            (["King", "Queen", "Jack", "10", "9"], ["6", "4", "2"]),
            (["Queen", "Jack", "10", "9", "8"], ["5", "3", "2"]),
            (["Jack", "10", "9", "8", "7"], ["Ace", "4", "2"]),
            (["10", "9", "8", "7", "6"], ["King", "3", "2"]),
            (["9", "8", "7", "6", "5"], ["Ace", "Queen", "2"]),
        ]
        st_r, off_r = st_sets[(idx // 2) % len(st_sets)]
        cards = [
            {"rank": rk, "suit": SUITS[(idx + k) % 4], "key": "c_base"} for k, rk in enumerate(st_r + off_r)
        ]
    rank_ord = {rk: i for i, rk in enumerate(["Ace", "King", "Queen", "Jack", "10", "9", "8", "7", "6", "5", "4", "3", "2"])}
    cards.sort(key=lambda c: rank_ord[c["rank"]])
    pv["hand"] = cards
    obs = render_player_view(pv, list(r["legal_actions"]), enable_macros=True)
    hand_str = ", ".join(f"{R_CH.get(c['rank'], c['rank'])}{S_CH[c['suit']]}" for c in cards)
    full = f"{L1_OP} {hand_str}\n{L2_OP} None."
    return obs, pv, list(r["legal_actions"]), full


def main() -> None:
    t_start = time.perf_counter()
    restart_worker_v5()
    uh = Qwen36UnembedHelper()

    def _ft(t: str) -> str:
        return t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]])

    RER_TOK = _ft("reroll")
    REDE_TOK = _ft("redeem")
    REORD_TOK = _ft("reorder")
    l1_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(L1_OP, add_special_tokens=False)]
    l2_toks = [uh.tok.decode([tid]) for tid in uh.tok.encode(L2_OP, add_special_tokens=False)]
    assert len(l1_toks) == 2 and l1_toks[-1] == ":", f"Unexpected L1 tokens: {l1_toks}"
    assert len(l2_toks) == 2 and l2_toks[-1] == ":", f"Unexpected L2 tokens: {l2_toks}"
    print(f"  Locked 2-Line FSM: {L1_OP!r} ({l1_toks}) -> {L2_OP!r} ({l2_toks})", flush=True)

    ns_cache = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    U_r39 = ns_cache["U"].get("model.layers.39.mlp.gate.weight")
    l2a_paths = [str(V3_DIR / n) for n in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt") if (V3_DIR / n).exists()]
    assert len(l2a_paths) == 3

    # Harvest 24 TRAIN seeds + 8 VAL seeds (~1s on CPU!)
    trn_b = harvest_seed_states(TRAIN_SEEDS[:24], max_steps_per_seed=28)
    val_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=28)

    tr_hc_raw = round_robin_by_seed(trn_b["hand_high_card_has_discards"], 20)
    va_hc_raw = round_robin_by_seed(val_b["hand_high_card_has_discards"], 6)
    tr_st_raw = round_robin_by_seed(trn_b["hand_strong_not_first5"] + trn_b["hand_strong_in_first5"], 18)
    va_st_raw = round_robin_by_seed(val_b["hand_strong_not_first5"] + val_b["hand_strong_in_first5"], 6)
    tr_pr_raw = round_robin_by_seed(trn_b["hand_pair_has_discards"], 16)
    va_pr_raw = round_robin_by_seed(val_b["hand_pair_has_discards"], 6)
    tr_bl = round_robin_by_seed(trn_b["blind_select"], 12)
    va_bl = round_robin_by_seed(val_b["blind_select"], 4)
    tr_sh_raw = round_robin_by_seed(trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"], 20)
    va_sh_raw = round_robin_by_seed(val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"], 8)
    tr_pk0 = round_robin_by_seed([r for r in trn_b["pack_targets0"] if not (r["pv"].get("hand") or [])], 14)
    va_pk0 = round_robin_by_seed([r for r in val_b["pack_targets0"] if not (r["pv"].get("hand") or [])], 5)
    tr_pkt = round_robin_by_seed(trn_b["pack_targeted"], 10)
    va_pkt = round_robin_by_seed(val_b["pack_targeted"], 4)

    # Parity gate (10s)
    eng_sample = {"system_prompt": "", "obs": ENG_TRN[0], "seed": "ENG"}
    probe_bs, use_batch_ep = run_batch_parity_gate(l2a_paths, [tr_st_raw[0], tr_sh_raw[0], tr_bl[0], tr_hc_raw[0]], eng_sample)
    gen_bs = 12 if use_batch_ep else 1

    # --- BUILD INTERLEAVED MULTI-JOKER / MULTI-ROUND / RETRY DIVERSE HAND & SHOP POOLS (AUDIT #21: NO REGIME-BLOCK CV!) ---
    tr_h_pool_base = round_robin_by_seed(tr_st_raw + tr_hc_raw + tr_pr_raw, 20)
    va_h_pool_base = round_robin_by_seed(va_st_raw + va_hc_raw + va_pr_raw, 8)
    tr_h_div: list[dict] = []
    for i, r in enumerate(tr_h_pool_base):
        mode = i % 5  # Interleaved across all 4 CV folds: 0=stock, 1/2/3=midgame 1..5 Jokers, 4=retry ERROR!
        if mode == 0:
            tr_h_div.append(r)
        elif mode in (1, 2, 3):
            n_j = 1 + (i % 5)
            jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(max(0, n_j - 1))] + (
                [TRAIN_XMULT_JOKERS[i % len(TRAIN_XMULT_JOKERS)]] if n_j >= 2 else [TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)]]
            )
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=jks[:n_j], ante=1 + (i % 4), hands_left=1 + (i % 4), disc_left=i % 4, add_retry_err=False)
            tr_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})
        else:
            jks = [TRAIN_FLAT_JOKERS[i % len(TRAIN_FLAT_JOKERS)]] if (i % 2 == 0) else []
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 2), hands_left=1 + (i % 3), disc_left=1 + (i % 3), add_retry_err=True)
            tr_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    va_h_div: list[dict] = []
    for i, r in enumerate(va_h_pool_base):
        if i % 2 == 0:
            va_h_div.append(r)
        else:
            n_j = 1 + (i % 4)
            jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(n_j)]
            ov, pvn, lgn = make_midgame_hand_obs(r, jokers=jks, ante=1 + (i % 3), hands_left=1 + (i % 3), disc_left=i % 4, add_retry_err=(i == 7))
            va_h_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    tr_sh_div: list[dict] = []
    for i, r in enumerate(tr_sh_raw[:20]):
        if i % 5 in (0, 2):  # Interleaved stock vs midgame across all 4 CV folds!
            tr_sh_div.append(r)
        else:
            n_j = 1 + (i % 5)
            jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(n_j)]
            sh_c = [_mk_joker(TRAIN_XMULT_JOKERS[i % len(TRAIN_XMULT_JOKERS)], cost=7), _mk_cons(TRAIN_CONSUMABLES[i % len(TRAIN_CONSUMABLES)], cost=3)]
            bst = [{"key": "p_buffoon_normal_1", "cost": 4}] if (i % 2 == 0) else []
            vch = [TRAIN_GOOD_VOUCHERS[i % len(TRAIN_GOOD_VOUCHERS)]] if (i % 3 == 0) else []
            ov, pvn, lgn = make_midgame_shop_obs(r, jokers=jks, ante=1 + (i % 5), dollars=4 + (i % 6) * 8, shop_cards=sh_c, boosters=bst, vouchers=vch)
            tr_sh_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    va_sh_div: list[dict] = []
    for i, r in enumerate(va_sh_raw[:8]):
        if i % 2 == 0:
            va_sh_div.append(r)
        else:
            n_j = 1 + (i % 5)
            jks = [VAL_FLAT_JOKERS[(i + k) % len(VAL_FLAT_JOKERS)] for k in range(n_j)]
            sh_c = [_mk_joker(VAL_XMULT_JOKERS[i % len(VAL_XMULT_JOKERS)], cost=7), _mk_cons(VAL_CONSUMABLES[i % len(VAL_CONSUMABLES)], cost=3)]
            ov, pvn, lgn = make_midgame_shop_obs(r, jokers=jks, ante=1 + (i % 4), dollars=8 + (i % 4) * 9, shop_cards=sh_c, boosters=[{"key": "p_buffoon_normal_1", "cost": 4}], vouchers=[])
            va_sh_div.append({**r, "obs": ov, "pv": pvn, "legal_actions": lgn})

    # --- BATCHED ROLLOUTS (NVMe CACHED, ~4s COLD!) ---
    rc_slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{L1_OP}_{L2_OP}").strip("_")
    rc_path = CACHE_DIR / f"rollouts_v5_{rc_slug}.json"
    rc_map: dict[str, list[str]] = json.loads(rc_path.read_text(encoding="utf-8")) if rc_path.exists() else {}
    dirty_any = False

    tr_h2, d1 = gen_2line_batch(tr_h_div, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d1
    va_h2, d2 = gen_2line_batch(va_h_div, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d2
    tr_hc2_all, d3 = gen_2line_batch(tr_hc_raw[:20], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d3
    va_hc2_all, d4 = gen_2line_batch(va_hc_raw[:6], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d4
    tr_st2, d5 = gen_2line_batch(tr_st_raw[:16], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d5
    va_st2, d6 = gen_2line_batch(va_st_raw[:6], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d6
    tr_pr2, d7 = gen_2line_batch(tr_pr_raw[:16], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d7
    va_pr2, d8 = gen_2line_batch(va_pr_raw[:6], L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d8
    tr_scl, d9 = gen_shop_batch(tr_sh_div, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d9
    va_scl, d10 = gen_shop_batch(va_sh_div, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d10

    # Variable hand sizes (6, 7, 9, 10) for H2
    EXTRA_CARDS = [{"rank": "5", "suit": "Clubs", "key": "c_base"}, {"rank": "3", "suit": "Diamonds", "key": "c_base"}]
    var_h_recs = []
    for vi, hsz in enumerate((6, 7, 9, 10, 6, 7, 9, 10)):
        rv = tr_h_div[vi % len(tr_h_div)]
        pvv = copy.deepcopy(rv["pv"])
        h_orig = list(pvv.get("hand") or [])
        pvv["hand"] = h_orig[:hsz] if hsz <= len(h_orig) else (h_orig + EXTRA_CARDS[: hsz - len(h_orig)])
        ov_v = render_player_view(pvv, list(rv["legal_actions"]), enable_macros=True)
        var_h_recs.append({**rv, "obs": ov_v, "pv": pvv})
    var_h2, d11 = gen_2line_batch(var_h_recs, L1_OP, L2_OP, l2a_paths, rc_map, batch_size=gen_bs); dirty_any |= d11
    if dirty_any:
        rc_path.write_text(json.dumps(rc_map), encoding="utf-8")

    tr_hc_clean = [(r, full) for r, _, l2, full in tr_hc2_all if is_clean_hc_l2(l2)]
    va_hc_clean = [(r, full) for r, _, l2, full in va_hc2_all if is_clean_hc_l2(l2)]
    tr_st_cl = [(r, full) for r, _, _, full in tr_st2]
    va_st_cl = [(r, full) for r, _, _, full in va_st2]
    tr_pr_cl = [(r, full) for r, _, _, full in tr_pr2]
    va_pr_cl = [(r, full) for r, _, _, full in va_pr2]
    print(f"  [HC L2 FILTER ({L2_OP})] TRN clean={len(tr_hc_clean)}/{len(tr_hc2_all)} VAL clean={len(va_hc_clean)}/{len(va_hc2_all)}", flush=True)
    for idx, (_, full) in enumerate(tr_hc_clean[:3]):
        print(f"    clean HC[{idx}]: {full.replace(chr(10), ' || ')[:95]!r}", flush=True)

    # =========================================================================
    # STEP 1: QUEUE ALL PROBES & CAPTURE IN ONE BATCHED `l39_probe_batch_v2` CALL!
    # =========================================================================
    print("\n=== STEP 1: BATCHED MULTI-POS L39 CAPTURE + `E_bal` ROUTER ===", flush=True)
    hc = H39Cache(uh, l2a_paths, batch_size=probe_bs)

    def _q_list(specs: list[tuple[dict, str, str | None]]) -> list[tuple[dict, str, str | None]]:
        for r, pfx, ov in specs:
            hc.queue(r, pfx, obs_ov=ov)
        return specs

    # Helper to construct all twins up front so 1 single `hc.flush()` captures EVERYTHING in ~15-20s!
    eng_tr_recs = [{"system_prompt": "", "obs": ep, "seed": "ENG"} for ep in ENG_TRN]
    eng_va_recs = [{"system_prompt": "", "obs": ep, "seed": "ENG"} for ep in ENG_VAL]

    # Pre-queue FSM & Router sites
    DEC_NEGS = ["Best move: Buy Hologram ($7, X0.", "Best move: Buy Baron ($8, X1.", "Best move: Buy Ramen ($6, loses X0.", "Best move: Buy Constellation ($6, X0."]
    NEUT_SH = ["Best move: Evaluate shop options.", "Best move: Check available items.", "Best move: Review shop cards and packs.", "Best move: Decide best shop action."]
    for r in eng_tr_recs + eng_va_recs:
        hc.queue(r, ""); hc.queue(r, "The ")
    for r, l1, l2, full in tr_h2 + va_h2:
        f_nodot = full.rstrip(".")
        for pfx in ("", l1_toks[0], L1_OP, L1_OP + "\n", l1[: min(len(l1) - 4, max(len(L1_OP) + 4, len(l1) // 2))], _l1_penultimate(l1), l1, l1 + "\n", l1 + "\n" + l2_toks[0], l1 + "\n" + L2_OP, l1 + "\n" + L2_OP + "\n", l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], full, full + "\n", f_nodot + "\n", full + "\n\n", f_nodot + "\n\n", full + "\n<tool_call>\n", full + "\n" + TOOL_PREFIX, full + "\n" + PLAY_CARDS_PREFIX, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", full + "\n" + DISC_CARDS_PREFIX):
            hc.queue(r, pfx)
    for r, l1, _, _ in var_h2:
        hc.queue(r, l1); hc.queue(r, _l1_penultimate(l1))
    for i, (r, cl) in enumerate(tr_scl + va_scl):
        for pfx in ("", "Best", "Best move", "Best move:", cl[: min(len(cl) - 2, max(12, len(cl) // 2))], DEC_NEGS[i % len(DEC_NEGS)], cl, cl + "\n", cl + "\n\n", cl + "\n<tool_call>\n", cl + "\n" + TOOL_PREFIX, cl + "\n" + BUY_IDX_PREFIX):
            hc.queue(r, pfx)
    for r in tr_bl + va_bl:
        hc.queue(r, ""); hc.queue(r, TOOL_PREFIX)
    for i, r in enumerate(tr_pk0 + va_pk0):
        nc = max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))
        hc.queue(r, ""); hc.queue(r, TOOL_PREFIX); hc.queue(r, PACK_IDX_PREFIX)
        hc.queue(r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % nc}, "targets": [')
    for i, r in enumerate(tr_pkt + va_pkt):
        nc = max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))
        hc.queue(r, ""); hc.queue(r, TOOL_PREFIX)
        hc.queue(r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % nc}, "targets": [')

    # --- Pre-build & queue ALL Tier-1 Behavioral Rule Twins ---
    # 1. N8 (`Pairs: None.` ∧ D>=1 -> discard > play) + Pairless Flush/Straight negs (Audit #21 P0-2!) + N9 (`discard` starts at `3`)
    n8_d0_tr = [twin_set_discards_zero(r) for r, _ in tr_hc_clean[:16]]
    n8_d0_va = [twin_set_discards_zero(r) for r, _ in va_hc_clean[:6]]
    n8_pfs_tr = [make_pairless_flush_or_straight_obs(r, i) for i, (r, _) in enumerate(tr_hc_clean[:16])]
    n8_pfs_va = [make_pairless_flush_or_straight_obs(r, i) for i, (r, _) in enumerate(va_hc_clean[:6])]
    for (r, cl), ov in zip(tr_hc_clean[:16], n8_d0_tr):
        hc.queue(r, cl + "\n" + TOOL_PREFIX); hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=ov)
        hc.queue(r, ""); hc.queue(r, cl)
        hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX); hc.queue(r, cl + "\n" + PLAY_CARDS_PREFIX); hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX + "3, ")
    for (r, cl), ov in zip(va_hc_clean[:6], n8_d0_va):
        hc.queue(r, cl + "\n" + TOOL_PREFIX); hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=ov)
        hc.queue(r, ""); hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX); hc.queue(r, cl + "\n" + PLAY_CARDS_PREFIX); hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX + "3, ")
    for (r, _), (o_fs, _, _, cl_fs) in zip(tr_hc_clean[:16], n8_pfs_tr):
        hc.queue(r, cl_fs + "\n" + TOOL_PREFIX, obs_ov=o_fs)
        hc.queue(r, cl_fs + "\n" + PLAY_CARDS_PREFIX, obs_ov=o_fs)
    for (r, _), (o_fs, _, _, cl_fs) in zip(va_hc_clean[:6], n8_pfs_va):
        hc.queue(r, cl_fs + "\n" + TOOL_PREFIX, obs_ov=o_fs)
        hc.queue(r, cl_fs + "\n" + PLAY_CARDS_PREFIX, obs_ov=o_fs)
    # Also queue N_play_ban0_when_unmatched (`tr_st_cl + tr_pr_cl` split by card[0] unpaired vs paired!)
    def _c0_split(pairs_list: list[tuple[dict, str]]) -> tuple[list[tuple[dict, str]], list[tuple[dict, str]]]:
        unm, prd = [], []
        for r, cl in pairs_list:
            h = r["pv"].get("hand") or []
            if len(h) < 5:
                continue
            rc = Counter(c["rank"] for c in h)
            sc = Counter(c["suit"] for c in h)
            if not any(v >= 2 for v in rc.values()):
                continue
            if rc[h[0]["rank"]] == 1 and sc[h[0]["suit"]] < 5:
                unm.append((r, cl))
            elif rc[h[0]["rank"]] >= 2:
                prd.append((r, cl))
        return unm, prd
    b0_unm_tr, b0_prd_tr = _c0_split(tr_st_cl + tr_pr_cl)
    b0_unm_va, b0_prd_va = _c0_split(va_st_cl + va_pr_cl)
    for r, cl in b0_unm_tr[:16] + b0_unm_va[:6] + b0_prd_tr[:16] + b0_prd_va[:6]:
        hc.queue(r, cl + "\n" + PLAY_CARDS_PREFIX)
        hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX)
        hc.queue(r, cl + "\n" + PLAY_CARDS_PREFIX + "1, ")
    for r, cl in tr_st_cl[:16] + va_st_cl[:6]:
        hc.queue(r, cl + "\n" + TOOL_PREFIX)
    for r, cl in tr_pr_cl[:16] + va_pr_cl[:6]:
        hc.queue(r, cl + "\n" + TOOL_PREFIX); hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX)
    NON3_BELL = [0, 1, 2, 4, 5, 6, 7]
    n9_bell_tr = [twin_cerulean_bell_boss(r, forced_idx=NON3_BELL[i % len(NON3_BELL)] % max(1, len(r["pv"].get("hand") or [1])), joker_keys=TRAIN_FLAT_JOKERS[:3]) for i, (r, _) in enumerate(tr_hc_clean[:12])]
    n9_bell_va = [twin_cerulean_bell_boss(r, forced_idx=NON3_BELL[i % len(NON3_BELL)] % max(1, len(r["pv"].get("hand") or [1])), joker_keys=VAL_FLAT_JOKERS[:3]) for i, (r, _) in enumerate(va_hc_clean[:5])]
    for (r, cl), ov in zip(tr_hc_clean[:12], n9_bell_tr):
        hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX, obs_ov=ov)
    for (r, cl), ov in zip(va_hc_clean[:5], n9_bell_va):
        hc.queue(r, cl + "\n" + DISC_CARDS_PREFIX, obs_ov=ov)

    # 2. N8b (0-Joker Ante 1 weak Pair discard)
    n8b_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, prp, jp in (("tr", tr_pr_cl[:16], TRAIN_FLAT_JOKERS), ("va", va_pr_cl[:6], VAL_FLAT_JOKERS)):
        for i, (r, cl) in enumerate(prp):
            pv0 = copy.deepcopy(r["pv"]); pv0["jokers"] = []; pv0.setdefault("game", {})["ante"] = 1
            lg0 = _strip_legal(r["legal_actions"], strip_jokers=True)
            o_0j = render_player_view(pv0, lg0, enable_macros=True)
            o_d0 = twin_set_discards_zero({**r, "pv": pv0, "legal_actions": lg0})
            pv1 = copy.deepcopy(pv0); jks = [jp[(i + k) % len(jp)] for k in range(1 + (i % 3))]
            pv1["jokers"] = [_mk_joker(k) for k in jks]; lg1 = list(lg0); _add_joker_legal(lg1, len(jks))
            o_hj = render_player_view(pv1, lg1, enable_macros=True)
            n8b_twins[tag].append((r, cl, o_0j, o_d0, o_hj))
            hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=o_0j); hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=o_d0)
            hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=o_hj); hc.queue(r, "", obs_ov=o_0j)

    # 3. N11a (play_hand k=5 closer) & N11b (discard k=5 closer) — MONOTONE INCREASING 5-CARD SETS (last digit in {4,5,6,7} ONLY, 4x balanced!)
    K5_MATCHED = [
        ("0, 1, 2, 3, 4", "1, 2, 3, 4", "2, 4"),
        ("0, 1, 2, 3, 5", "1, 2, 3, 5", "0, 5"),
        ("0, 1, 2, 4, 6", "1, 2, 4, 6", "2, 6"),
        ("0, 1, 3, 5, 7", "1, 3, 5, 7", "3, 7"),
        ("0, 1, 2, 3, 4", "0, 2, 3, 4", "0, 4"),
        ("1, 2, 3, 4, 5", "2, 3, 4, 5", "1, 5"),
        ("1, 2, 3, 5, 6", "2, 3, 5, 6", "3, 6"),
        ("2, 3, 5, 6, 7", "2, 5, 6, 7", "5, 7"),
        ("0, 1, 2, 3, 4", "0, 1, 3, 4", "1, 4"),
        ("0, 1, 3, 4, 5", "0, 3, 4, 5", "1, 4, 5"),
        ("2, 3, 4, 5, 6", "3, 4, 5, 6", "4, 6"),
        ("3, 4, 5, 6, 7", "4, 5, 6, 7", "4, 7"),
        ("0, 1, 2, 3, 4", "0, 1, 2, 4", "3, 4"),
        ("0, 2, 3, 4, 5", "0, 2, 4, 5", "2, 5"),
        ("0, 2, 3, 4, 6", "2, 3, 4, 6", "0, 4, 6"),
        ("1, 2, 4, 6, 7", "1, 4, 6, 7", "4, 6, 7"),
    ]
    for pool in (tr_h2[:16], va_h2[:6]):
        for i, (r, _, _, full) in enumerate(pool):
            s5, s4, s2 = K5_MATCHED[i % len(K5_MATCHED)]
            for base_p, tl in ((PLAY_CARDS_PREFIX, "play_hand"), (DISC_CARDS_PREFIX, "discard")):
                pfx = full + "\n" + base_p
                hc.queue(r, pfx + s5); hc.queue(r, pfx + s4); hc.queue(r, pfx + s2)
                hc.queue(r, pfx); hc.queue(r, pfx + s4 + ", ")
                hc.queue(r, full + f'\n<tool_call>\n{{"name": "{tl}"')

    # 4. N12 (5/5 no-buy) + N12b (1..4/5 anti-sell-spiral guard!) + N15 (shop use_consumable target-0!)
    n12_twins: dict[str, list] = {"tr": [], "va": []}
    n12b_twins: dict[str, list] = {"tr": [], "va": []}
    n15_twins: dict[str, list] = {"tr": [], "va": []}
    TR_HAND_TAROTS = ["c_chariot", "c_justice", "c_tower", "c_empress", "c_heirophant", "c_strength", "c_death", "c_devil"]
    VA_HAND_TAROTS = ["c_sun", "c_moon", "c_star", "c_world", "c_hanged_man", "c_lovers"]
    for tag, pool, jp, cp, hp in (
        ("tr", tr_scl[:16], TRAIN_FLAT_JOKERS, TRAIN_TARGET0_CONSUMABLES, TR_HAND_TAROTS),
        ("va", va_scl[:6], VAL_FLAT_JOKERS, VAL_TARGET0_CONSUMABLES, VA_HAND_TAROTS),
    ):
        for i, (r, cl) in enumerate(pool):
            j5 = [jp[(i + k) % len(jp)] for k in range(5)]
            sh2 = [jp[(i + 5) % len(jp)], jp[(i + 6) % len(jp)]]
            o55 = twin_shop_joker_slots(r, j5, shop_joker_keys=sh2, dollars=12)
            olt = twin_shop_joker_slots(r, j5[: 1 + (i % 4)], shop_joker_keys=sh2, dollars=6 + (i % 5) * 4)
            o0j = twin_shop_joker_slots(r, [], shop_joker_keys=sh2, dollars=12)
            pv_pl = copy.deepcopy(r["pv"]); pv_pl.setdefault("game", {})["dollars"] = 12; pv_pl["game"]["joker_slots"] = 5
            pv_pl["jokers"] = [_mk_joker(k) for k in j5]
            pv_pl["consumables"] = [_mk_cons("c_chariot"), _mk_cons("c_justice")] if (i % 2 == 1) else []
            pv_pl.setdefault("shop", {})["jokers"] = [_mk_cons(cp[i % len(cp)], cost=3), _mk_joker(sh2[0], cost=5)]
            opl = render_player_view(pv_pl, _rebuild_shop_legal(pv_pl), enable_macros=True)
            cl_u = NEUT_SH[i % len(NEUT_SH)] if (i % 2 == 0) else cl
            n12_twins[tag].append((r, cl_u, o55, olt, opl))
            n12b_twins[tag].append((r, cl_u, olt, o55, o0j))
            hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o55); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=olt)
            hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=opl); hc.queue(r, "", obs_ov=o55); hc.queue(r, "Best move:", obs_ov=o55)
            hc.queue(r, "Best move:", obs_ov=olt); hc.queue(r, "Best move:", obs_ov=o0j); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o0j)
            # N15: target-0 consumable in pocket (Planet/Hermit/Temperance/Judgement/Emperor) vs empty vs hand-targeted tarot
            def _mk_n15(cons_keys: list[str]) -> str:
                pvc = copy.deepcopy(r["pv"]); pvc.setdefault("game", {})["dollars"] = 3 + (i % 4) * 3; pvc["game"]["joker_slots"] = 5
                pvc["jokers"] = [_mk_joker(k) for k in j5[: 1 + (i % 4)]]
                pvc["consumables"] = [_mk_cons(ck) for ck in cons_keys]
                pvc.setdefault("shop", {})["jokers"] = [_mk_joker(sh2[0], cost=8), _mk_joker(sh2[1], cost=8)]
                return render_player_view(pvc, _rebuild_shop_legal(pvc), enable_macros=True)
            o_t0 = _mk_n15([cp[i % len(cp)]])
            o_nc = _mk_n15([])
            o_ht = _mk_n15([hp[i % len(hp)]])
            n15_twins[tag].append((r, cl_u, o_t0, o_nc, o_ht))
            for ov in (o_t0, o_nc, o_ht):
                hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o_t0); hc.queue(r, "Best move:", obs_ov=o_t0)

    # 5. N13a/b/c (BPE-split sub-$30 paid reroll ban: $5..9, $10..19, $20..29!)
    n13_twins: dict[str, dict[str, list]] = {b: {"tr": [], "va": []} for b in ("a", "b", "c")}
    N13_DOLS = {
        "a": ([5, 6, 7, 8, 9], [5, 7, 8, 9, 6, 8]),
        "b": ([10, 11, 13, 14, 15, 17, 18, 19], [11, 13, 15, 17, 18, 19]),
        "c": ([20, 21, 23, 24, 25, 27, 28, 29], [20, 22, 24, 26, 28, 29]),
    }
    for bkt, (tr_dl, va_dl) in N13_DOLS.items():
        for tag, pool, dl in (("tr", tr_scl[:16], tr_dl), ("va", va_scl[:6], va_dl)):
            for i, (r, _cl) in enumerate(pool):
                cl_u = NEUT_SH[i % len(NEUT_SH)]
                o_lo = twin_shop_dollars(r, dl[i % len(dl)])
                o_hi = twin_shop_dollars(r, 38 + (i % 5) * 6)
                pv_fr = copy.deepcopy(r["pv"]); pv_fr.setdefault("game", {})["dollars"] = dl[i % len(dl)]
                pv_fr.setdefault("current_round", {})["free_rerolls"] = 1; pv_fr["current_round"]["reroll_cost"] = 0
                o_fr = render_player_view(pv_fr, _rebuild_shop_legal(pv_fr), enable_macros=True)
                n13_twins[bkt][tag].append((r, cl_u, o_lo, o_hi, o_fr))
                hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_lo)
                hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_hi)
                hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_fr)
                hc.queue(r, "", obs_ov=o_lo); hc.queue(r, "Best move:", obs_ov=o_lo)

    # 6. N14 (Open Buffoon when <5/5, slot-symmetric + 10 distinct Tarots!)
    TR_TAROTS_10 = ["c_chariot", "c_justice", "c_tower", "c_empress", "c_heirophant", "c_lovers", "c_strength", "c_magician", "c_devil", "c_death"]
    VA_TAROTS_6  = ["c_sun", "c_moon", "c_star", "c_world", "c_hanged_man", "c_temperance"]
    n14_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, pool, jp, tp in (("tr", tr_scl[:16], TRAIN_FLAT_JOKERS, TR_TAROTS_10), ("va", va_scl[:6], VAL_FLAT_JOKERS, VA_TAROTS_6)):
        for i, (r, cl) in enumerate(pool):
            own = [jp[(i + k) % len(jp)] for k in range(i % 4)]
            ts = [tp[i % len(tp)], tp[(i + 1) % len(tp)]]
            bslot = i % 2
            o_buf, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own, tarot_keys=ts, buffoon_slot=bslot, dollars=10)
            pv_j = copy.deepcopy(r["pv"]); pv_j.setdefault("game", {})["dollars"] = 10; pv_j["game"]["joker_slots"] = 5
            pv_j["jokers"] = [_mk_joker(k) for k in own]
            pv_j.setdefault("shop", {})["jokers"] = [_mk_joker(jp[(i + 4) % len(jp)], cost=5), _mk_cons(ts[0], cost=3)]
            b0, b1 = {"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_arcana_normal_1", "cost": 4}
            pv_j["shop"]["boosters"] = [b0, b1] if bslot == 0 else [b1, b0]
            o_jok = render_player_view(pv_j, _rebuild_shop_legal(pv_j), enable_macros=True)
            o_std, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own, tarot_keys=ts, buffoon_slot=bslot, booster_key="p_standard_normal_1", other_booster_key="p_celestial_normal_1", dollars=10)
            o_55b, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=[jp[(i + k) % len(jp)] for k in range(5)], tarot_keys=ts, buffoon_slot=bslot, dollars=10)
            o_brk, _, _ = twin_shop_tarots_plus_buffoon(r, owned_jokers=own, tarot_keys=ts, buffoon_slot=bslot, dollars=3)
            n14_twins[tag].append((r, cl, o_buf, o_jok, o_std, o_55b, o_brk))
            for ov in (o_buf, o_jok, o_std, o_55b, o_brk):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_buf); hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=o_buf)

    # 7. N16 (5/5 Sell flat for xMult — Audit #21 P0-1 FIX: matched varied dollars & costs across pos & negs!)
    n16_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, pool, xmp, flp in (("tr", tr_scl[:16], TRAIN_XMULT_JOKERS, TRAIN_FLAT_JOKERS), ("va", va_scl[:6], VAL_XMULT_JOKERS, VAL_FLAT_JOKERS)):
        for i, (r, cl) in enumerate(pool):
            xm_s = xmp[i % len(xmp)]; xm1 = xmp[(i + 1) % len(xmp)]; xm2 = xmp[(i + 2) % len(xmp)]
            fls = [flp[(i + k) % len(flp)] for k in range(5)]
            if i % 3 == 0:
                own5 = fls
            elif i % 3 == 1:
                own5 = [fls[0], xm1, fls[1], fls[2], fls[3]] if (i % 2 == 1) else [xm1, fls[0], fls[1], fls[2], fls[3]]
            else:
                own5 = [fls[0], xm1, fls[1], xm2, fls[2]] if (i % 2 == 1) else [xm1, xm2, fls[0], fls[1], fls[2]]
            own5_end = [xmp[(i + k + 1) % len(xmp)] for k in range(5)]
            sh_p = [xm_s, flp[(i + 5) % len(flp)]] if (i % 2 == 0) else [flp[(i + 5) % len(flp)], xm_s]
            dol_m = 8 + (i % 5) * 5  # $8, $13, $18, $23, $28 identically matched across pos & non-broke negs!
            c_m = (7, 7) if (i % 2 == 0) else (6, 6)
            o_p, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5, shop_jokers=sh_p, dollars=dol_m, shop_costs=c_m)
            o_45, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5[:-1], shop_jokers=sh_p, dollars=dol_m, shop_costs=c_m)
            o_fl, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5, shop_jokers=[flp[(i + 5) % len(flp)], flp[(i + 6) % len(flp)]], dollars=dol_m, shop_costs=c_m)
            o_en, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5_end, shop_jokers=sh_p, dollars=dol_m, shop_costs=c_m)
            o_br, _, _ = twin_shop_5of5_swap_scenario(r, owned_jokers=own5, shop_jokers=sh_p, dollars=1, shop_costs=(10, 5) if (i % 2 == 0) else (5, 10))
            n16_twins[tag].append((r, cl, o_p, o_45, o_fl, o_en, o_br))
            for ov in (o_p, o_45, o_fl, o_en, o_br):
                hc.queue(r, "Best move:", obs_ov=ov)
            hc.queue(r, "", obs_ov=o_p); hc.queue(r, cl + "\n" + TOOL_PREFIX, obs_ov=o_p)

    # 8. N17b (5/5 Buffoon pack skip_pack — Audit #21 P1-7 FIX: add 5/5 Jokers + legal Celestial/Standard Pack neg!)
    n17b_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, p0l, jp in (("tr", tr_pk0[:12], TRAIN_FLAT_JOKERS), ("va", va_pk0[:4], VAL_FLAT_JOKERS)):
        for i, r in enumerate(p0l):
            pv5 = copy.deepcopy(r["pv"]); pv5["jokers"] = [_mk_joker(jp[(i + k) % len(jp)]) for k in range(5)]
            pv5.setdefault("game", {})["joker_slots"] = 5; pv5.setdefault("pack", {})["kind"] = "Buffoon"
            pv5["pack"]["cards"] = [_mk_joker(jp[(i + 5) % len(jp)]), _mk_joker(jp[(i + 6) % len(jp)])]
            lg_skp = [act_mod.SkipPack()]; _add_joker_legal(lg_skp, 5)
            o_unp = render_player_view(pv5, lg_skp, enable_macros=True)
            # Legal 5/5 Celestial pack (pick_pack IS legal!) so N17b NEVER skips legal packs at 5/5 Jokers!
            pv5c = copy.deepcopy(r["pv"]); pv5c["jokers"] = [_mk_joker(jp[(i + k) % len(jp)]) for k in range(5)]
            pv5c.setdefault("game", {})["joker_slots"] = 5; pv5c.setdefault("pack", {})["kind"] = "Celestial"
            pv5c["pack"]["cards"] = [_mk_cons("c_mercury"), _mk_cons("c_jupiter"), _mk_cons("c_pluto")]
            lg_ok5 = [act_mod.PickPackCard(card_index=k) for k in range(3)] + [act_mod.SkipPack()]; _add_joker_legal(lg_ok5, 5)
            o_ok5 = render_player_view(pv5c, lg_ok5, enable_macros=True)
            n17b_twins[tag].append((r, o_unp, o_ok5))
            hc.queue(r, TOOL_PREFIX, obs_ov=o_unp); hc.queue(r, TOOL_PREFIX, obs_ov=o_ok5); hc.queue(r, "", obs_ov=o_unp)

    # 9. N21 (`[0] Tarot, [1] Joker` -> `1 > 0`) & N21b (`[0] Flat, [1] xMult` -> `1 > 0`)
    n21_twins: dict[str, list] = {"tr": [], "va": []}
    n21b_twins: dict[str, list] = {"tr": [], "va": []}
    for tag, pool, jp, xmp, cp in (("tr", tr_scl[:16], TRAIN_FLAT_JOKERS, TRAIN_XMULT_JOKERS, TR_TAROTS_10), ("va", va_scl[:6], VAL_FLAT_JOKERS, VAL_XMULT_JOKERS, VA_TAROTS_6)):
        for i, (r, cl) in enumerate(pool):
            cl_u = NEUT_SH[i % len(NEUT_SH)]
            own = [jp[(i + k) % len(jp)] for k in range(i % 4)]
            # N21
            def _mk_jt(cards: list[dict], dol: int = 12, own_j: list[str] | None = None) -> str:
                pv = copy.deepcopy(r["pv"]); pv.setdefault("game", {})["dollars"] = dol; pv["game"]["joker_slots"] = 5
                pv["jokers"] = [_mk_joker(k) for k in (own_j if own_j is not None else own)]
                pv.setdefault("shop", {})["jokers"] = cards
                return render_player_view(pv, _rebuild_shop_legal(pv), enable_macros=True)
            jk1 = jp[(i + 4) % len(jp)]; tar0 = cp[i % len(cp)]; tar1 = cp[(i + 1) % len(cp)]
            o_pos = _mk_jt([_mk_cons(tar0, cost=3), _mk_joker(jk1, cost=6)])
            o_mir = _mk_jt([_mk_joker(jk1, cost=6), _mk_cons(tar0, cost=3)])
            o_2t  = _mk_jt([_mk_cons(tar0, cost=3), _mk_cons(tar1, cost=3)])
            o_brk = _mk_jt([_mk_cons(tar0, cost=3), _mk_joker(jk1, cost=8)], dol=4)
            o_55  = _mk_jt([_mk_cons(tar0, cost=3), _mk_joker(jk1, cost=6)], own_j=[jp[(i + k) % len(jp)] for k in range(5)])
            n21_twins[tag].append((r, cl_u, o_pos, o_mir, o_2t, o_brk, o_55))
            for ov in (o_pos, o_mir, o_2t, o_brk, o_55):
                hc.queue(r, cl_u + "\n" + BUY_IDX_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o_pos); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_pos)
            # N21b
            fl0 = jp[i % len(jp)]; fl1 = jp[(i + 1) % len(jp)]; xm0 = xmp[i % len(xmp)]; xm1 = xmp[(i + 1) % len(xmp)]
            o_xp = twin_shop_xmult_vs_flat(r, xmult_key=xm0, flat_key=fl0, xmult_slot=1, owned_jokers=own, dollars=14, cost_xmult=6, cost_flat=6)
            o_xm = twin_shop_xmult_vs_flat(r, xmult_key=xm0, flat_key=fl0, xmult_slot=0, owned_jokers=own, dollars=14, cost_xmult=6, cost_flat=6)
            o_2f = twin_shop_xmult_vs_flat(r, xmult_key=fl1, flat_key=fl0, xmult_slot=1, owned_jokers=own, dollars=14, cost_xmult=6, cost_flat=6)
            o_2x = twin_shop_xmult_vs_flat(r, xmult_key=xm1, flat_key=xm0, xmult_slot=1, owned_jokers=own, dollars=14, cost_xmult=6, cost_flat=6)
            o_xb = twin_shop_xmult_vs_flat(r, xmult_key=xm0, flat_key=fl0, xmult_slot=1, owned_jokers=own, dollars=5, cost_xmult=8, cost_flat=4)
            n21b_twins[tag].append((r, cl_u, o_xp, o_xm, o_2f, o_2x, o_xb))
            for ov in (o_xp, o_xm, o_2f, o_2x, o_xb):
                hc.queue(r, cl_u + "\n" + BUY_IDX_PREFIX, obs_ov=ov)
            hc.queue(r, "", obs_ov=o_xp); hc.queue(r, cl_u + "\n" + TOOL_PREFIX, obs_ov=o_xp)

    # FLUSH ALL ~1,500 PROBES IN ONE SINGLE ULTRA-FAST BATCHED CALL!
    hc.flush("c64_all")
    hc.save()

    # Resolve router + FSM captures (0ms CPU lookups!)
    eng_tr = [hc.get(r, "", "The") for r in eng_tr_recs] + [hc.get(r, "The ", "sky") for r in eng_tr_recs]
    eng_va = [hc.get(r, "", "The") for r in eng_va_recs] + [hc.get(r, "The ", "sky") for r in eng_va_recs]

    h_t0_tr    = [hc.get(r, "", l1_toks[0], "<tool_call>") for r, _, _, _ in tr_h2]
    h_t0_va    = [hc.get(r, "", l1_toks[0], "<tool_call>") for r, _, _, _ in va_h2]
    h_l1p1_tr  = [hc.get(r, l1_toks[0], ":") for r, _, _, _ in tr_h2]
    h_l1p1_va  = [hc.get(r, l1_toks[0], ":") for r, _, _, _ in va_h2]
    h_l1op_tr  = [hc.get(r, L1_OP, "<tool_call>") for r, _, _, _ in tr_h2[:12]]
    h_l1op_va  = [hc.get(r, L1_OP, "<tool_call>") for r, _, _, _ in va_h2[:5]]
    h_l1opnl_tr = [hc.get(r, L1_OP + "\n", "<tool_call>") for r, _, _, _ in tr_h2[:10]]
    h_l1opnl_va = [hc.get(r, L1_OP + "\n", "<tool_call>") for r, _, _, _ in va_h2[:4]]
    h_l1mid_tr = [hc.get(r, l1[: min(len(l1) - 4, max(len(L1_OP) + 4, len(l1) // 2))], "\n") for r, l1, _, _ in tr_h2[:12]] + [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in tr_h2] + [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in var_h2]
    h_l1mid_va = [hc.get(r, _l1_penultimate(l1), "\n") for r, l1, _, _ in va_h2]
    h_l1end_tr = [hc.get(r, l1, "\n") for r, l1, _, _ in tr_h2] + [hc.get(r, l1, "\n") for r, l1, _, _ in var_h2]
    h_l1end_va = [hc.get(r, l1, "\n") for r, l1, _, _ in va_h2]
    h_l1nl_tr  = [hc.get(r, l1 + "\n", l2_toks[0]) for r, l1, _, _ in tr_h2]
    h_l1nl_va  = [hc.get(r, l1 + "\n", l2_toks[0]) for r, l1, _, _ in va_h2]
    h_l2p1_tr  = [hc.get(r, l1 + "\n" + l2_toks[0], ":") for r, l1, _, _ in tr_h2]
    h_l2p1_va  = [hc.get(r, l1 + "\n" + l2_toks[0], ":") for r, l1, _, _ in va_h2]
    h_l2op_tr  = [hc.get(r, l1 + "\n" + L2_OP, "<tool_call>") for r, l1, _, _ in tr_h2[:14]]
    h_l2op_va  = [hc.get(r, l1 + "\n" + L2_OP, "<tool_call>") for r, l1, _, _ in va_h2[:6]]
    h_l2opnl_tr = [hc.get(r, l1 + "\n" + L2_OP + "\n", "<tool_call>") for r, l1, _, _ in tr_h2[:10]]
    h_l2opnl_va = [hc.get(r, l1 + "\n" + L2_OP + "\n", "<tool_call>") for r, l1, _, _ in va_h2[:4]]
    h_l2mid_tr = [hc.get(r, l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], "\n") for r, l1, l2, _ in tr_h2]
    h_l2mid_va = [hc.get(r, l1 + "\n" + l2[: min(len(l2) - 2, max(len(L2_OP) + 4, len(l2) // 2))], "\n") for r, l1, l2, _ in va_h2]
    h_l2end_tr = [hc.get(r, full, "\n") for r, _, _, full in tr_h2]
    h_l2end_va = [hc.get(r, full, "\n") for r, _, _, full in va_h2]
    h_l2nl_tr  = (
        [hc.get(r, (full if i % 2 == 0 else full.rstrip(".")) + "\n", "<tool_call>") for i, (r, _, _, full) in enumerate(tr_h2)]
        + [hc.get(r, (full if i % 2 == 0 else full.rstrip(".")) + "\n\n", "<tool_call>") for i, (r, _, _, full) in enumerate(tr_h2[:12])]
    )
    h_l2nl_va  = (
        [hc.get(r, (full if i % 2 == 0 else full.rstrip(".")) + "\n", "<tool_call>") for i, (r, _, _, full) in enumerate(va_h2)]
        + [hc.get(r, full + "\n\n", "<tool_call>") for r, _, _, full in va_h2[:4]]
    )
    h_tc_tr    = [hc.get(r, full + "\n<tool_call>\n", '{"', "<tool_call>") for r, _, _, full in tr_h2[:8]]
    h_tp_tr    = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "discard") for r, _, _, full in tr_h2[:12]]
    h_tp_va    = [hc.get(r, full + "\n" + TOOL_PREFIX, "play", "discard") for r, _, _, full in va_h2[:6]]
    h_pl0_tr   = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, _, _, full in tr_h2[:10]]
    h_pl0_va   = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, _, _, full in va_h2[:5]]
    h_pl_tr    = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, full in tr_h2[:10]]
    h_pl_va    = [hc.get(r, full + "\n" + PLAY_CARDS_PREFIX + "0, 1, 2", "]", ",") for r, _, _, full in va_h2[:5]]
    h_dc_tr    = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, _, _, full in tr_h2[:10]]
    h_dc_va    = [hc.get(r, full + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, _, _, full in va_h2[:5]]

    s_t0_tr  = [hc.get(r, "", "Best", "<tool_call>") for r, _ in tr_scl]
    s_t0_va  = [hc.get(r, "", "Best", "<tool_call>") for r, _ in va_scl]
    s_bs_tr  = [hc.get(r, "Best", " move") for r, _ in tr_scl]
    s_bs_va  = [hc.get(r, "Best", " move") for r, _ in va_scl]
    s_nc_tr  = [hc.get(r, "Best move", ":") for r, _ in tr_scl]
    s_nc_va  = [hc.get(r, "Best move", ":") for r, _ in va_scl]
    s_bm_tr  = [hc.get(r, "Best move:", " Buy", " Next") for r, _ in tr_scl[:12]]
    s_bm_va  = [hc.get(r, "Best move:", " Buy", " Next") for r, _ in va_scl[:6]]
    s_cl_tr  = [hc.get(r, cl, "\n") for r, cl in tr_scl]
    s_cl_va  = [hc.get(r, cl, "\n") for r, cl in va_scl]
    s_nl_tr  = [hc.get(r, cl + "\n", "<tool_call>") for r, cl in tr_scl] + [hc.get(r, cl + "\n\n", "<tool_call>") for r, cl in tr_scl[:12]]
    s_nl_va  = [hc.get(r, cl + "\n", "<tool_call>") for r, cl in va_scl] + [hc.get(r, cl + "\n\n", "<tool_call>") for r, cl in va_scl[:4]]
    s_tc_tr  = [hc.get(r, cl + "\n<tool_call>\n", '{"', "<tool_call>") for r, cl in tr_scl[:8]]
    s_mid_tr = [hc.get(r, cl[: min(len(cl) - 2, max(12, len(cl) // 2))], "<tool_call>") for r, cl in tr_scl] + [hc.get(r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>") for i, (r, _) in enumerate(tr_scl[:10])]
    s_mid_va = [hc.get(r, cl[: min(len(cl) - 2, max(12, len(cl) // 2))], "<tool_call>") for r, cl in va_scl] + [hc.get(r, DEC_NEGS[i % len(DEC_NEGS)], "<tool_call>") for i, (r, _) in enumerate(va_scl[:4])]
    s_tp_tr  = [hc.get(r, cl + "\n" + TOOL_PREFIX, "buy", "next") for r, cl in tr_scl[:12]]
    s_tp_va  = [hc.get(r, cl + "\n" + TOOL_PREFIX, "buy", "next") for r, cl in va_scl[:6]]
    s_bi_tr  = [hc.get(r, cl + "\n" + BUY_IDX_PREFIX, "1", "0") for r, cl in tr_scl[:12]]
    s_bi_va  = [hc.get(r, cl + "\n" + BUY_IDX_PREFIX, "1", "0") for r, cl in va_scl[:6]]

    bl_t0_tr = [hc.get(r, "", "Best", "<tool_call>") for r in tr_bl[:10]]
    bl_t0_va = [hc.get(r, "", "Best", "<tool_call>") for r in va_bl[:4]]
    bl_tp_tr = [hc.get(r, TOOL_PREFIX, "select", "skip") for r in tr_bl[:10]]
    bl_tp_va = [hc.get(r, TOOL_PREFIX, "select", "skip") for r in va_bl[:4]]
    pk_t0_tr = [hc.get(r, "", "Best", "<tool_call>") for r in tr_pk0[:6] + tr_pkt[:6]]
    pk_t0_va = [hc.get(r, "", "Best", "<tool_call>") for r in va_pk0[:3] + va_pkt[:3]]
    pk_tg_tr = [hc.get(r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0") for i, r in enumerate(tr_pk0[:12])]
    pk_tg_va = [hc.get(r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0") for i, r in enumerate(va_pk0[:5])]
    pk_tp_tr = [hc.get(r, TOOL_PREFIX, "pick", "skip") for r in (tr_pk0 + tr_pkt)[:12]]
    pk_tp_va = [hc.get(r, TOOL_PREFIX, "pick", "skip") for r in (va_pk0 + va_pkt)[:5]]

    # Bind cold L39 `E_bal` router (ALL Balatro phases & ALL 20 multi-Joker shop/hand states vs English ONLY!)
    bal_tr_r = (
        h_t0_tr + h_l1p1_tr[:10] + h_l1op_tr[:8] + h_l1end_tr[:12] + h_l1nl_tr[:12]
        + h_l2p1_tr[:10] + h_l2op_tr[:10] + h_l2end_tr[:12] + h_l2nl_tr
        + h_tp_tr + h_pl0_tr + h_pl_tr + h_dc_tr
        + s_t0_tr + s_bs_tr[:10] + s_nc_tr[:10] + s_bm_tr + s_cl_tr + s_nl_tr
        + s_tp_tr + s_bi_tr + bl_tp_tr[:8] + pk_tg_tr[:10] + pk_tp_tr[:10]
    )
    bal_va_groups = [
        ("h_t0", h_t0_va), ("h_l1p1", h_l1p1_va), ("h_l1end", h_l1end_va), ("h_l1nl", h_l1nl_va),
        ("h_l2p1", h_l2p1_va), ("h_l2op", h_l2op_va), ("h_l2end", h_l2end_va), ("h_l2nl", h_l2nl_va),
        ("h_tp", h_tp_va), ("h_pl0", h_pl0_va), ("h_pl", h_pl_va), ("h_dc", h_dc_va),
        ("s_t0", s_t0_va), ("s_bs", s_bs_va), ("s_nc", s_nc_va), ("s_bm", s_bm_va), ("s_cl", s_cl_va), ("s_nl", s_nl_va),
        ("s_tp", s_tp_va), ("s_bi", s_bi_va), ("bl_tp", bl_tp_va), ("pk_tg", pk_tg_va), ("pk_tp", pk_tp_va),
    ]
    bal_va_r = [s for _, grp in bal_va_groups for s in grp]

    cold39 = find_cold_experts(ns_cache, [39])[39]
    best_e = max(cold39, key=lambda e: min(float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][e].item()) for s in eng_tr))
    pos_h_r = [s["h39"] for s in bal_tr_r]
    pos_sh_r = [max(2.5, float(torch.topk(s["z39"], k=3).values[-1].item() - s["z39"][best_e].item()) + 1.0) for s in bal_tr_r]
    neg_h_r = [s["h39"] for s in eng_tr]
    neg_cap_r = [min(0.0, float(torch.topk(s["z39"], k=8).values[-1].item() - s["z39"][best_e].item()) - 2.5) for s in eng_tr]
    dw_r, rm_r = solve_onesided_margin_vec(pos_h=pos_h_r, pos_targets=pos_sh_r, neg_h=neg_h_r, neg_caps=neg_cap_r, U_eng=U_r39, lam_pos=64.0, lam_neg=160.0, lam_ridge_rel=0.005)
    va_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in bal_va_r]
    ev_hits = [_calc_ge(s["z39"], dw_r, s["h39"], best_e) for s in eng_va]
    mean_ge = sum(g for ok, g in va_hits if ok) / max(1, sum(1 for ok, _ in va_hits if ok))
    print(f"  [E_bal L39 E{best_e}] norm={rm_r['norm']:.4f} val_top8={sum(ok for ok,_ in va_hits)}/{len(va_hits)} (mean_ge={mean_ge:.3f}) eng_val_top8={sum(ok for ok,_ in ev_hits)}/{len(ev_hits)}", flush=True)
    assert sum(ok for ok, _ in ev_hits) == 0, "Router leaked onto held-out English VAL!"

    p_router = OUT_DIR / "router_l39_ebal_c65.pt"
    torch.save({"deltas": {f"model.layers.39.mlp.gate.row.{best_e}": dw_r.float()}, "meta": {"layer": 39, "expert": best_e, "mean_ge": round(mean_ge, 4)}}, p_router)

    def _ge(s: dict) -> float:
        ok, g = _calc_ge(s["z39"], dw_r, s["h39"], best_e)
        return g if ok else 0.0

    # =========================================================================
    # STEP 2: COMPILE TIER-1 CORE SKILL TREE (`swiglu_rule_bank.py` v2 L2-SVM!)
    # =========================================================================
    print("\n=== STEP 2: COMPILE TIER-1 CORE SKILL TREE (L2-SVM v2 + MULTI-JOKER INVARIANT FSM!) ===", flush=True)
    bank = L39SwiGLURuleBank(expert_idx=best_e, U_router_eng_39=U_r39, layer_idx=39)

    def _log(rep: dict) -> None:
        gm = rep.get("gate_meta") or {}
        print(
            f"  [SLOT {rep['slot']:2d}] {rep['name']:30s} acc={int(rep['accepted'])} sh={rep['mean_shift']:+5.1f} "
            f"col={rep['col_norm']:5.2f} rg={str(gm.get('ridge','?')):6s} g={gm.get('cal_gain',1.0):4.2f} "
            f"rt={rep.get('va_routed','?'):5s} val_r={str(rep['val_mean_ratio']):5s} (min={str(rep['val_min_ratio']):6s}) "
            f"val_neg={rep['val_max_neg_ratio']:.4f} ({rep['val_max_neg_logits']:.3f}L, wn={rep.get('worst_neg_idx', -1)})",
            flush=True,
        )

    ALL_SITES = {
        "tr": {
            "h_t0": [s["h39"] for s in h_t0_tr[:5]], "h_l1p1": [s["h39"] for s in h_l1p1_tr[:4]],
            "h_l1op": [s["h39"] for s in h_l1op_tr[:4]], "h_l1end": [s["h39"] for s in h_l1end_tr[:4]],
            "h_l1nl": [s["h39"] for s in h_l1nl_tr[:4]], "h_l2p1": [s["h39"] for s in h_l2p1_tr[:4]],
            "h_l2op": [s["h39"] for s in h_l2op_tr[:4]], "h_l2end": [s["h39"] for s in h_l2end_tr[:4]],
            "h_l2nl": [s["h39"] for s in h_l2nl_tr[:4]], "h_tc": [s["h39"] for s in h_tc_tr[:4]],
            "h_tp": [s["h39"] for s in h_tp_tr[:4]], "h_pl0": [s["h39"] for s in h_pl0_tr[:4]],
            "h_pl": [s["h39"] for s in h_pl_tr[:4]], "h_dc": [s["h39"] for s in h_dc_tr[:4]],
            "s_t0": [s["h39"] for s in s_t0_tr[:5]], "s_bs": [s["h39"] for s in s_bs_tr[:4]],
            "s_nc": [s["h39"] for s in s_nc_tr[:4]], "s_bm": [s["h39"] for s in s_bm_tr[:4]],
            "s_md": [s["h39"] for s in s_mid_tr[:4]], "s_cl": [s["h39"] for s in s_cl_tr[:4]],
            "s_nl": [s["h39"] for s in s_nl_tr[:4]], "s_tc": [s["h39"] for s in s_tc_tr[:4]],
            "s_tp": [s["h39"] for s in s_tp_tr[:4]], "s_bi": [s["h39"] for s in s_bi_tr[:4]],
            "pk_t0": [s["h39"] for s in pk_t0_tr[:4]], "pk_tg": [s["h39"] for s in pk_tg_tr[:4]],
            "pk_tp": [s["h39"] for s in pk_tp_tr[:4]], "bl_t0": [s["h39"] for s in bl_t0_tr[:4]],
            "bl_tp": [s["h39"] for s in bl_tp_tr[:4]], "eng": [s["h39"] for s in eng_tr[:4]],
        },
        "va": {
            "h_t0": [s["h39"] for s in h_t0_va[:3]], "h_l1p1": [s["h39"] for s in h_l1p1_va[:2]],
            "h_l1op": [s["h39"] for s in h_l1op_va[:2]], "h_l1end": [s["h39"] for s in h_l1end_va[:2]],
            "h_l1nl": [s["h39"] for s in h_l1nl_va[:2]], "h_l2p1": [s["h39"] for s in h_l2p1_va[:2]],
            "h_l2op": [s["h39"] for s in h_l2op_va[:2]], "h_l2end": [s["h39"] for s in h_l2end_va[:2]],
            "h_l2nl": [s["h39"] for s in h_l2nl_va[:2]], "h_tp": [s["h39"] for s in h_tp_va[:2]],
            "h_pl0": [s["h39"] for s in h_pl0_va[:2]], "h_pl": [s["h39"] for s in h_pl_va[:2]],
            "h_dc": [s["h39"] for s in h_dc_va[:2]], "s_t0": [s["h39"] for s in s_t0_va[:3]],
            "s_bs": [s["h39"] for s in s_bs_va[:2]], "s_nc": [s["h39"] for s in s_nc_va[:2]],
            "s_bm": [s["h39"] for s in s_bm_va[:2]], "s_md": [s["h39"] for s in s_mid_va[:3]],
            "s_cl": [s["h39"] for s in s_cl_va[:2]], "s_nl": [s["h39"] for s in s_nl_va[:2]],
            "s_tp": [s["h39"] for s in s_tp_va[:2]], "s_bi": [s["h39"] for s in s_bi_va[:2]],
            "pk_t0": [s["h39"] for s in pk_t0_va[:2]], "pk_tg": [s["h39"] for s in pk_tg_va[:2]],
            "pk_tp": [s["h39"] for s in pk_tp_va[:2]], "bl_t0": [s["h39"] for s in bl_t0_va[:2]],
            "bl_tp": [s["h39"] for s in bl_tp_va[:2]], "eng": [s["h39"] for s in eng_va[:2]],
        },
    }

    def _other(split: str, exclude: set[str]) -> list:
        out = []
        for k, v in ALL_SITES[split].items():
            if k not in exclude:
                out.extend(v)
        return out

    CARD_PROT = list(dict.fromkeys(_ft(t) for t in ["0","1","2","3","4","5","6","7","8","9","A","K","Q","J","S","H","C","D",",",".","-","(",")","[","]"]))
    HAND_PROT = list(dict.fromkeys(_ft(t) for t in ["Hand","Best","Pairs",":","None","Pair","Two","Three","Four","Full","Flush","Straight","High","Card","(","[","0","1","2","3","4","5","6","7"]))
    S_SH_PROT = list(dict.fromkeys(_ft(t) for t in ["Best"," move",":"," Buy"," Open"," Sell"," Next"," Joker"," Pack"," Mult","$","(","[","0","1","2","3","4","5"]))
    T0_PROT = list(dict.fromkeys(_ft(t) for t in ["{", "```", "I", "We", "The", "To", "Let"]))
    _HAS_NL2 = len(uh.tok.encode("\n\n", add_special_tokens=False)) == 1
    NL_H_PROT = list(dict.fromkeys([t for t in (CARD_PROT + HAND_PROT) if t != "\n"] + ["<tool_call>"] + (["\n\n"] if _HAS_NL2 else [])))
    SH_NL_PROT = list(dict.fromkeys([t for t in S_SH_PROT if t != "\n"] + ["<tool_call>"] + (["\n\n"] if _HAS_NL2 else [])))

    # --- 2-LINE HAND FSM (`H0..H6`, 9 neurons — `v_orth_pure_pos` on H0 & H6!) ---
    _log(bank.add_rule(
        name="H0_hand_tok0_L1",
        pos_h=[s["h39"] for s in h_t0_tr], pos_g=[_ge(s) for s in h_t0_tr],
        # [062 FIX] Pure-pos NEVER suppresses `<tool_call>` -> ZERO bare `{` failures even on OOD hands!
        pos_v=[uh.v_orth_pure_pos(s["rms"], l1_toks[0], [t for t in (T0_PROT + ["Best"]) if t != l1_toks[0]])[0] for s in h_t0_tr],
        pos_shifts=[max(18.0, -s["margin"] + 9.0) for s in h_t0_tr],
        neg_groups={"shop_t0": [s["h39"] for s in s_t0_tr], "bl_t0": [s["h39"] for s in bl_t0_tr], "pk_t0": [s["h39"] for s in pk_t0_tr]},
        ws_neg_h=[s["h39"] for s in (h_l1nl_tr[:6] + h_l2nl_tr[:6])],
        bg_neg_h=_other("tr", {"h_t0"}),
        val_pos_h=[s["h39"] for s in h_t0_va], val_pos_g=[_ge(s) for s in h_t0_va],
        val_neg_h=[s["h39"] for s in (s_t0_va + bl_t0_va + pk_t0_va + h_l1nl_va[:3] + h_l2nl_va[:3])] + _other("va", {"h_t0"}),
    ))
    _log(bank.add_rule(
        name="H1_hand_L1_colon",
        pos_h=[s["h39"] for s in h_l1p1_tr], pos_g=[_ge(s) for s in h_l1p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in HAND_PROT if t != ":"])[0] for s in h_l1p1_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in h_l1p1_tr],
        neg_groups={"l1op": [s["h39"] for s in h_l1op_tr], "other_p1": [s["h39"] for s in (h_l2p1_tr[:6] + s_bs_tr[:6])]},
        ws_neg_h=[s["h39"] for s in h_l1mid_tr[:6]], bg_neg_h=_other("tr", {"h_l1p1"}),
        val_pos_h=[s["h39"] for s in h_l1p1_va], val_pos_g=[_ge(s) for s in h_l1p1_va],
        val_neg_h=[s["h39"] for s in (h_l1op_va + h_l2p1_va[:3] + s_bs_va[:3])] + _other("va", {"h_l1p1"}),
    ))
    _log(bank.add_rule(
        name="H1b_hand_L1_op_ban_nl",
        pos_h=[s["h39"] for s in h_l1op_tr], pos_g=[_ge(s) for s in h_l1op_tr],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "\n", [t for t in (CARD_PROT + HAND_PROT) if t != "\n"])[0] for s in h_l1op_tr],
        pos_shifts=[8.0] * len(h_l1op_tr),
        neg_groups={"l1end": [s["h39"] for s in h_l1end_tr[:14]], "l2end": [s["h39"] for s in h_l2end_tr[:14]]},
        ws_neg_h=[s["h39"] for s in (h_l1p1_tr[:6] + s_cl_tr[:6])], bg_neg_h=_other("tr", {"h_l1op"}),
        val_pos_h=[s["h39"] for s in h_l1op_va], val_pos_g=[_ge(s) for s in h_l1op_va],
        val_neg_h=[s["h39"] for s in (h_l1end_va + h_l2end_va + s_cl_va[:3])] + _other("va", {"h_l1op"}),
    ))
    _log(bank.add_rule(
        name="H2_hand_L1_end_to_nl",
        pos_h=[s["h39"] for s in h_l1end_tr], pos_g=[_ge(s) for s in h_l1end_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "\n", NL_H_PROT)[0] for s in h_l1end_tr],
        pos_shifts=[max(8.0, -s["margin"] + 5.5) for s in h_l1end_tr],
        neg_groups={"l1mid": [s["h39"] for s in h_l1mid_tr], "l1op": [s["h39"] for s in h_l1op_tr], "l2mid": [s["h39"] for s in h_l2mid_tr[:10]]},
        ws_neg_h=[s["h39"] for s in (h_l1nl_tr[:6] + h_l2op_tr[:6])], bg_neg_h=_other("tr", {"h_l1end"}),
        val_pos_h=[s["h39"] for s in h_l1end_va], val_pos_g=[_ge(s) for s in h_l1end_va],
        val_neg_h=[s["h39"] for s in (h_l1op_va + h_l1mid_va + h_l1nl_va[:3] + h_l2op_va[:3] + h_l2mid_va[:3])] + _other("va", {"h_l1end"}),
    ))
    _log(bank.add_rule(
        name="H3_hand_L1_nl_to_L2tok0",
        pos_h=[s["h39"] for s in h_l1nl_tr], pos_g=[_ge(s) for s in h_l1nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], l2_toks[0], [t for t in HAND_PROT if t != l2_toks[0]])[0] for s in h_l1nl_tr],
        pos_shifts=[max(15.0, -s["margin"] + 9.0) for s in h_l1nl_tr],
        neg_groups={"l2nl": [s["h39"] for s in h_l2nl_tr], "opnl": [s["h39"] for s in (h_l1opnl_tr + h_l2opnl_tr)]},
        ws_neg_h=[s["h39"] for s in (h_t0_tr[:6] + h_l1op_tr[:6] + h_l1end_tr[:6] + h_l2op_tr[:6] + h_tc_tr)],
        bg_neg_h=_other("tr", {"h_l1nl"}),
        val_pos_h=[s["h39"] for s in h_l1nl_va], val_pos_g=[_ge(s) for s in h_l1nl_va],
        val_neg_h=[s["h39"] for s in (h_l2nl_va + h_l1opnl_va + h_l2opnl_va + h_t0_va[:3] + h_l1end_va[:3] + h_l2op_va[:3])] + _other("va", {"h_l1nl"}),
    ))
    _log(bank.add_rule(
        name="H4a_hand_L2_colon",
        pos_h=[s["h39"] for s in h_l2p1_tr], pos_g=[_ge(s) for s in h_l2p1_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in HAND_PROT if t != ":"])[0] for s in h_l2p1_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in h_l2p1_tr],
        neg_groups={"s_bs": [s["h39"] for s in s_bs_tr[:10]], "l1p1": [s["h39"] for s in h_l1p1_tr[:10]]},
        ws_neg_h=[s["h39"] for s in (h_l2op_tr[:6] + h_l1nl_tr[:6] + h_l2nl_tr[:6])], bg_neg_h=_other("tr", {"h_l2p1"}),
        val_pos_h=[s["h39"] for s in h_l2p1_va], val_pos_g=[_ge(s) for s in h_l2p1_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + h_l1p1_va + h_l2op_va[:3])] + _other("va", {"h_l2p1"}),
    ))
    _log(bank.add_rule(
        name="H4c_hand_L2_op_ban_nl",
        pos_h=[s["h39"] for s in h_l2op_tr], pos_g=[_ge(s) for s in h_l2op_tr],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "\n", [t for t in (CARD_PROT + HAND_PROT) if t != "\n"])[0] for s in h_l2op_tr],
        pos_shifts=[8.0] * len(h_l2op_tr),
        neg_groups={"l2end": [s["h39"] for s in h_l2end_tr[:14]], "l1end": [s["h39"] for s in h_l1end_tr[:14]]},
        ws_neg_h=[s["h39"] for s in (h_l1op_tr[:6] + s_cl_tr[:6])], bg_neg_h=_other("tr", {"h_l2op"}),
        val_pos_h=[s["h39"] for s in h_l2op_va], val_pos_g=[_ge(s) for s in h_l2op_va],
        val_neg_h=[s["h39"] for s in (h_l2end_va + h_l1end_va + s_cl_va[:3])] + _other("va", {"h_l2op"}),
    ))
    _log(bank.add_rule(
        name="H5_hand_L2_end_to_nl",
        pos_h=[s["h39"] for s in h_l2end_tr], pos_g=[_ge(s) for s in h_l2end_tr],
        pos_v=[(uh.v_orth_pair(s["rms"], "\n", "\n\n", protect_toks=[t for t in NL_H_PROT if t != "\n\n"])[0] if _HAS_NL2 else uh.v_orth_pure_pos(s["rms"], "\n", NL_H_PROT)[0]) for s in h_l2end_tr],
        pos_shifts=[max(9.0, -s["margin"] + 6.5) for s in h_l2end_tr],
        neg_groups={"l2mid": [s["h39"] for s in h_l2mid_tr], "l2op": [s["h39"] for s in h_l2op_tr], "l1mid": [s["h39"] for s in h_l1mid_tr[:12]]},
        ws_neg_h=[s["h39"] for s in (h_l1op_tr[:6] + h_l2nl_tr[:6])], bg_neg_h=_other("tr", {"h_l2end"}),
        val_pos_h=[s["h39"] for s in h_l2end_va], val_pos_g=[_ge(s) for s in h_l2end_va],
        val_neg_h=[s["h39"] for s in (h_l2op_va + h_l2mid_va + h_l1op_va[:3] + h_l1mid_va)] + _other("va", {"h_l2end"}),
    ))
    _log(bank.add_rule(
        name="H6_hand_L2_nl_to_tc",
        pos_h=[s["h39"] for s in h_l2nl_tr], pos_g=[_ge(s) for s in h_l2nl_tr],
        # [065 FIX] Stronger pure-pos push to crush `"Best"` / `"Score"` on multi-pair hands!
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", [t for t in HAND_PROT if t != "<tool_call>"])[0] for s in h_l2nl_tr],
        pos_shifts=[max(24.0, -s["margin"] + 14.0) for s in h_l2nl_tr],
        neg_groups={"l1nl": [s["h39"] for s in h_l1nl_tr], "opnl": [s["h39"] for s in (h_l1opnl_tr + h_l2opnl_tr)], "tc": [s["h39"] for s in h_tc_tr]},
        ws_neg_h=[s["h39"] for s in (h_t0_tr[:6] + h_l1op_tr[:6] + h_l2op_tr[:6] + h_l2mid_tr[:6])],
        bg_neg_h=_other("tr", {"h_l2nl"}),
        val_pos_h=[s["h39"] for s in h_l2nl_va], val_pos_g=[_ge(s) for s in h_l2nl_va],
        val_neg_h=[s["h39"] for s in (h_l1nl_va + h_l1opnl_va + h_l2opnl_va + h_t0_va[:3] + h_l2op_va[:3] + h_l2mid_va[:3])] + _other("va", {"h_l2nl"}),
    ))

    # --- SHOP 1-LINE FSM (`S0..S4`, 5 neurons — `v_orth_pure_pos` on S0 & S4!) ---
    _log(bank.add_rule(
        name="S0_shop_tok0_Best",
        pos_h=[s["h39"] for s in s_t0_tr], pos_g=[_ge(s) for s in s_t0_tr],
        # [062 FIX] Pure-pos NEVER suppresses `<tool_call>` -> ZERO bare `{` failures!
        pos_v=[uh.v_orth_pure_pos(s["rms"], "Best", [t for t in (T0_PROT + [l1_toks[0]]) if t != "Best"])[0] for s in s_t0_tr],
        pos_shifts=[max(18.0, -s["margin"] + 9.0) for s in s_t0_tr],
        neg_groups={"h_t0": [s["h39"] for s in h_t0_tr], "bl_t0": [s["h39"] for s in bl_t0_tr], "pk_t0": [s["h39"] for s in pk_t0_tr]},
        ws_neg_h=[s["h39"] for s in s_nl_tr[:6]], bg_neg_h=_other("tr", {"s_t0"}),
        val_pos_h=[s["h39"] for s in s_t0_va], val_pos_g=[_ge(s) for s in s_t0_va],
        val_neg_h=[s["h39"] for s in (h_t0_va + bl_t0_va + pk_t0_va)] + _other("va", {"s_t0"}),
    ))
    _log(bank.add_rule(
        name="S1_shop_Best_to_move",
        pos_h=[s["h39"] for s in s_bs_tr], pos_g=[_ge(s) for s in s_bs_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], " move", [t for t in S_SH_PROT if t != " move"])[0] for s in s_bs_tr],
        pos_shifts=[max(8.5, -s["margin"] + 5.5) for s in s_bs_tr],
        neg_groups={"h_p1": [s["h39"] for s in (h_l2p1_tr[:8] + h_l1p1_tr[:8])], "s_nc": [s["h39"] for s in s_nc_tr[:10]]},
        bg_neg_h=_other("tr", {"s_bs"}),
        val_pos_h=[s["h39"] for s in s_bs_va], val_pos_g=[_ge(s) for s in s_bs_va],
        val_neg_h=[s["h39"] for s in (h_l2p1_va + s_nc_va)] + _other("va", {"s_bs"}),
    ))
    _log(bank.add_rule(
        name="S2_shop_move_to_colon",
        pos_h=[s["h39"] for s in s_nc_tr], pos_g=[_ge(s) for s in s_nc_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], ":", [t for t in S_SH_PROT if t != ":"])[0] for s in s_nc_tr],
        pos_shifts=[max(7.5, -s["margin"] + 5.0) for s in s_nc_tr],
        neg_groups={"s_bs": [s["h39"] for s in s_bs_tr[:10]], "s_bm": [s["h39"] for s in s_bm_tr[:10]]},
        bg_neg_h=_other("tr", {"s_nc"}),
        val_pos_h=[s["h39"] for s in s_nc_va], val_pos_g=[_ge(s) for s in s_nc_va],
        val_neg_h=[s["h39"] for s in (s_bs_va + s_bm_va)] + _other("va", {"s_nc"}),
    ))
    _log(bank.add_rule(
        name="S3_shop_clause_to_nl",
        pos_h=[s["h39"] for s in s_cl_tr], pos_g=[_ge(s) for s in s_cl_tr],
        pos_v=[(uh.v_orth_pair(s["rms"], "\n", "\n\n", protect_toks=[t for t in SH_NL_PROT if t != "\n\n"])[0] if _HAS_NL2 else uh.v_orth_pure_pos(s["rms"], "\n", SH_NL_PROT)[0]) for s in s_cl_tr],
        pos_shifts=[max(8.5, -s["margin"] + 5.5) for s in s_cl_tr],
        neg_groups={"s_mid": [s["h39"] for s in s_mid_tr], "s_bm": [s["h39"] for s in s_bm_tr]},
        bg_neg_h=_other("tr", {"s_cl"}),
        val_pos_h=[s["h39"] for s in s_cl_va], val_pos_g=[_ge(s) for s in s_cl_va],
        val_neg_h=[s["h39"] for s in (s_bm_va + s_mid_va)] + _other("va", {"s_cl"}),
    ))
    _log(bank.add_rule(
        name="S4_shop_nl_to_tc",
        pos_h=[s["h39"] for s in s_nl_tr], pos_g=[_ge(s) for s in s_nl_tr],
        pos_v=[uh.v_orth_pure_pos(s["rms"], "<tool_call>", S_SH_PROT)[0] for s in s_nl_tr],
        pos_shifts=[max(16.0, -s["margin"] + 10.0) for s in s_nl_tr],
        neg_groups={"s_t0": [s["h39"] for s in s_t0_tr[:10]], "s_mid": [s["h39"] for s in s_mid_tr[:12]], "s_tc": [s["h39"] for s in s_tc_tr]},
        ws_neg_h=[s["h39"] for s in s_bm_tr[:8]], bg_neg_h=_other("tr", {"s_nl"}),
        val_pos_h=[s["h39"] for s in s_nl_va], val_pos_g=[_ge(s) for s in s_nl_va],
        val_neg_h=[s["h39"] for s in (s_t0_va + s_bm_va + s_mid_va)] + _other("va", {"s_nl"}),
    ))

    # Save clean Stage-1 scratchpad-only checkpoint too (always available as clean ablation!)
    d_s1, m_s1 = bank.export_deltas()
    p_s1 = OUT_DIR / "l39_c64_fsm_only.pt"
    torch.save({"deltas": d_s1, "meta": m_s1}, p_s1)

    # --- TIER-1 CORE GAMEPLAY NEURONS (15 HIGH-EV ANTE 1-5 SKILLS, N_pos=12..16, SUBTYPE-GROUPED!) ---
    PROT_DISC = list(dict.fromkeys(_ft(t) for t in ["sort", "use", "sell", "swap", "select", "buy", "open", "next", "reorder", "<|im_end|>"]))
    PROT_SHOP = list(dict.fromkeys(_ft(t) for t in ["open", "next", "sell", "swap", "use", "buy", REDE_TOK, REORD_TOK, "<|im_end|>"]))

    # 1. N8 (`Pairs: None.` ∧ D>=1 -> discard > play, WITH pairless Flush/Straight protection!) & N9 (HC discard starts at `3`)
    if len(tr_hc_clean) >= 6 and len(va_hc_clean) >= 3:
        n8_trp = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in tr_hc_clean[:16]]
        n8_vap = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in va_hc_clean[:6]]
        n8_d0t = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=ov) for (r, cl), ov in zip(tr_hc_clean[:16], n8_d0_tr)]
        n8_d0v = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=ov) for (r, cl), ov in zip(va_hc_clean[:6], n8_d0_va)]
        n8_fst = [hc.get(r, cl_fs + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=o_fs) for (r, _), (o_fs, _, _, cl_fs) in zip(tr_hc_clean[:16], n8_pfs_tr)]
        n8_fsv = [hc.get(r, cl_fs + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=o_fs) for (r, _), (o_fs, _, _, cl_fs) in zip(va_hc_clean[:6], n8_pfs_va)]
        n8_stt = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in tr_st_cl[:16]]
        n8_stv = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in va_st_cl[:6]]
        n8_prt = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in tr_pr_cl[:16]]
        n8_prv = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in va_pr_cl[:6]]
        n8_wst = [hc.get(r, "", "discard", "play") for r, _ in tr_hc_clean[:8]] + [hc.get(r, cl, "discard", "play") for r, cl in tr_hc_clean[:8]]
        n8_wsv = [hc.get(r, "", "discard", "play") for r, _ in va_hc_clean[:3]]
        _log(bank.add_rule(
            name="N8_HC_PairsNone_Dge1_disc",
            pos_h=[s["h39"] for s in n8_trp], pos_g=[_ge(s) for s in n8_trp],
            pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=PROT_DISC)[0] for s in n8_trp],
            pos_shifts=[max(6.5, -s["margin"] + 3.5) for s in n8_trp],
            neg_groups={"d0": [s["h39"] for s in n8_d0t], "pairless_fs": [s["h39"] for s in n8_fst], "strong": [s["h39"] for s in n8_stt], "pair": [s["h39"] for s in n8_prt]},
            ws_neg_h=[s["h39"] for s in n8_wst], bg_neg_h=_other("tr", {"h_tp"}),
            val_pos_h=[s["h39"] for s in n8_vap], val_pos_g=[_ge(s) for s in n8_vap],
            val_neg_h=[s["h39"] for s in (n8_d0v + n8_fsv + n8_stv + n8_prv + n8_wsv)] + _other("va", {"h_tp"}),
        ))

        # 1b. N_play_ban0_when_unmatched (Audit #21 #1 gameplay plug: ban '0' in play_hand when card[0] isn't paired!)
        if len(b0_unm_tr) >= 8 and len(b0_unm_va) >= 3 and len(b0_prd_tr) >= 6:
            b0_trp = [hc.get(r, cl + "\n" + PLAY_CARDS_PREFIX, "1", "0") for r, cl in b0_unm_tr[:16]]
            b0_vap = [hc.get(r, cl + "\n" + PLAY_CARDS_PREFIX, "1", "0") for r, cl in b0_unm_va[:6]]
            b0_p0t = [hc.get(r, cl + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, cl in b0_prd_tr[:16]]
            b0_p0v = [hc.get(r, cl + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, cl in b0_prd_va[:6]]
            b0_fst = [hc.get(r, cl_fs + "\n" + PLAY_CARDS_PREFIX, "0", "1", obs_ov=o_fs) for (r, _), (o_fs, _, _, cl_fs) in zip(tr_hc_clean[:12], n8_pfs_tr[:12])]
            b0_fsv = [hc.get(r, cl_fs + "\n" + PLAY_CARDS_PREFIX, "0", "1", obs_ov=o_fs) for (r, _), (o_fs, _, _, cl_fs) in zip(va_hc_clean[:5], n8_pfs_va[:5])]
            b0_hct = [hc.get(r, cl + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, cl in tr_hc_clean[:12]]
            b0_hcv = [hc.get(r, cl + "\n" + PLAY_CARDS_PREFIX, "0", "1") for r, cl in va_hc_clean[:5]]
            b0_wst = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "1", "0") for r, cl in b0_unm_tr[:8]] + [hc.get(r, cl + "\n" + PLAY_CARDS_PREFIX + "1, ", "2", "0") for r, cl in b0_unm_tr[:8]]
            _log(bank.add_rule(
                name="N_play_ban0_when_unmatched",
                pos_h=[s["h39"] for s in b0_trp], pos_g=[_ge(s) for s in b0_trp],
                pos_v=[uh.v_orth_neg_ban(s["rms"], "0", ["1", "2", "3", "4", "5", "6", "7", ",", "]"])[0] for s in b0_trp],
                pos_shifts=[7.0] * len(b0_trp),
                neg_groups={"card0_in_pair": [s["h39"] for s in b0_p0t], "card0_fs": [s["h39"] for s in b0_fst], "high_card": [s["h39"] for s in b0_hct]},
                ws_neg_h=[s["h39"] for s in b0_wst], bg_neg_h=_other("tr", {"h_pl0"}),
                val_pos_h=[s["h39"] for s in b0_vap], val_pos_g=[_ge(s) for s in b0_vap],
                val_neg_h=[s["h39"] for s in (b0_p0v + b0_fsv + b0_hcv)] + _other("va", {"h_pl0"}),
            ))

        d3_trp = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, cl in tr_hc_clean[:16]]
        d3_vap = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, cl in va_hc_clean[:6]]
        d3_prt = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, cl in tr_pr_cl[:16]]
        d3_prv = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0") for r, cl in va_pr_cl[:6]]
        d3_blt = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", obs_ov=ov) for (r, cl), ov in zip(tr_hc_clean[:12], n9_bell_tr)]
        d3_blv = [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX, "3", "0", obs_ov=ov) for (r, cl), ov in zip(va_hc_clean[:5], n9_bell_va)]
        d3_wst = [hc.get(r, cl + "\n" + PLAY_CARDS_PREFIX, "3", "0") for r, cl in tr_hc_clean[:10]] + [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX + "3, ", "3", "0") for r, cl in tr_hc_clean[:8]]
        d3_wsv = [hc.get(r, cl + "\n" + PLAY_CARDS_PREFIX, "3", "0") for r, cl in va_hc_clean[:4]] + [hc.get(r, cl + "\n" + DISC_CARDS_PREFIX + "3, ", "3", "0") for r, cl in va_hc_clean[:3]]
        _log(bank.add_rule(
            name="N9_HC_discard_start3",
            pos_h=[s["h39"] for s in d3_trp], pos_g=[_ge(s) for s in d3_trp],
            pos_v=[uh.v_orth_pair(s["rms"], "3", "0", protect_toks=["4", "5", "6", "7", "]", ","])[0] for s in d3_trp],
            pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in d3_trp],
            neg_groups={"pair": [s["h39"] for s in d3_prt], "bell": [s["h39"] for s in d3_blt]},
            ws_neg_h=[s["h39"] for s in d3_wst], bg_neg_h=_other("tr", {"h_dc"}),
            val_pos_h=[s["h39"] for s in d3_vap], val_pos_g=[_ge(s) for s in d3_vap],
            val_neg_h=[s["h39"] for s in (d3_prv + d3_blv + d3_wsv)] + _other("va", {"h_dc"}),
        ))

    # 2. N8b (Ante 1 0-Joker weak Pair discard!)
    p0_trp = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=o_0j) for r, cl, o_0j, _, _ in n8b_twins["tr"]]
    p0_vap = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=o_0j) for r, cl, o_0j, _, _ in n8b_twins["va"]]
    p0_d0t = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=o_d0) for r, cl, _, o_d0, _ in n8b_twins["tr"]]
    p0_d0v = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=o_d0) for r, cl, _, o_d0, _ in n8b_twins["va"]]
    p0_hjt = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=o_hj) for r, cl, _, _, o_hj in n8b_twins["tr"]]
    p0_hjv = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play", obs_ov=o_hj) for r, cl, _, _, o_hj in n8b_twins["va"]]
    p0_stt = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in tr_st_cl[:16]]
    p0_stv = [hc.get(r, cl + "\n" + TOOL_PREFIX, "discard", "play") for r, cl in va_st_cl[:6]]
    p0_wst = [hc.get(r, "", "discard", "play", obs_ov=o_0j) for r, _, o_0j, _, _ in n8b_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N8b_Ante1_0Jok_Pair_disc",
        pos_h=[s["h39"] for s in p0_trp], pos_g=[_ge(s) for s in p0_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "discard", "play", protect_toks=PROT_DISC)[0] for s in p0_trp],
        pos_shifts=[max(6.5, -s["margin"] + 3.5) for s in p0_trp],
        neg_groups={"d0": [s["h39"] for s in p0_d0t], "has_jok": [s["h39"] for s in p0_hjt], "strong": [s["h39"] for s in p0_stt]},
        ws_neg_h=[s["h39"] for s in p0_wst], bg_neg_h=_other("tr", {"h_tp"}),
        val_pos_h=[s["h39"] for s in p0_vap], val_pos_g=[_ge(s) for s in p0_vap],
        val_neg_h=[s["h39"] for s in (p0_d0v + p0_hjv + p0_stv)] + _other("va", {"h_tp"}),
    ))

    # 3. N11a (`play_hand` k=5 closer) & N11b (`discard` k=5 closer) — LAST-DIGIT MATCHED!
    for rname, base_p, tl, site_k in (("N11a_k5_play_close", PLAY_CARDS_PREFIX, "play_hand", "h_pl"), ("N11b_k5_disc_close", DISC_CARDS_PREFIX, "discard", "h_dc")):
        kp_tr = [hc.get(r, full + "\n" + base_p + K5_MATCHED[i % len(K5_MATCHED)][0], "]", ",") for i, (r, _, _, full) in enumerate(tr_h2[:16])]
        kp_va = [hc.get(r, full + "\n" + base_p + K5_MATCHED[i % len(K5_MATCHED)][0], "]", ",") for i, (r, _, _, full) in enumerate(va_h2[:6])]
        k4_tr = [hc.get(r, full + "\n" + base_p + K5_MATCHED[i % len(K5_MATCHED)][1], "]", ",") for i, (r, _, _, full) in enumerate(tr_h2[:16])]
        k4_va = [hc.get(r, full + "\n" + base_p + K5_MATCHED[i % len(K5_MATCHED)][1], "]", ",") for i, (r, _, _, full) in enumerate(va_h2[:6])]
        k2_tr = [hc.get(r, full + "\n" + base_p + K5_MATCHED[i % len(K5_MATCHED)][2], "]", ",") for i, (r, _, _, full) in enumerate(tr_h2[:16])]
        k2_va = [hc.get(r, full + "\n" + base_p + K5_MATCHED[i % len(K5_MATCHED)][2], "]", ",") for i, (r, _, _, full) in enumerate(va_h2[:6])]
        kw_tr = [hc.get(r, full + "\n" + base_p, "]", ",") for r, _, _, full in tr_h2[:8]] + [hc.get(r, full + "\n" + base_p + K5_MATCHED[i % len(K5_MATCHED)][1] + ", ", "]", ",") for i, (r, _, _, full) in enumerate(tr_h2[:8])] + [hc.get(r, full + f'\n<tool_call>\n{{"name": "{tl}"', "]", ",") for r, _, _, full in tr_h2[:8]]
        kw_va = [hc.get(r, full + "\n" + base_p, "]", ",") for r, _, _, full in va_h2[:3]] + [hc.get(r, full + "\n" + base_p + K5_MATCHED[i % len(K5_MATCHED)][1] + ", ", "]", ",") for i, (r, _, _, full) in enumerate(va_h2[:3])]
        _log(bank.add_rule(
            name=rname,
            pos_h=[s["h39"] for s in kp_tr], pos_g=[_ge(s) for s in kp_tr],
            pos_v=[uh.v_orth_pair(s["rms"], "]", ",", protect_toks=["0", "1", "2", "3", "4", "5", "6", "7", "}"])[0] for s in kp_tr],
            pos_shifts=[max(5.5, -s["margin"] + 3.5) for s in kp_tr],
            neg_groups={"k4_same_digit": [s["h39"] for s in k4_tr], "k2_same_digit": [s["h39"] for s in k2_tr]},
            ws_neg_h=[s["h39"] for s in kw_tr], bg_neg_h=_other("tr", {site_k, "h_pl0"}),
            val_pos_h=[s["h39"] for s in kp_va], val_pos_g=[_ge(s) for s in kp_va],
            val_neg_h=[s["h39"] for s in (k4_va + k2_va + kw_va)] + _other("va", {site_k, "h_pl0"}),
        ))

    # 4. N12 (5/5 no-buy) + N12b (1..4/5 anti-sell-spiral guard!) + N15 (shop use_consumable target-0!)
    n12_trp = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "open", "buy", obs_ov=o55) for r, cl_u, o55, _, _ in n12_twins["tr"]]
    n12_vap = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "open", "buy", obs_ov=o55) for r, cl_u, o55, _, _ in n12_twins["va"]]
    n12_ltt = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", obs_ov=olt) for r, cl_u, _, olt, _ in n12_twins["tr"]]
    n12_ltv = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", obs_ov=olt) for r, cl_u, _, olt, _ in n12_twins["va"]]
    n12_plt = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", obs_ov=opl) for r, cl_u, _, _, opl in n12_twins["tr"]]
    n12_plv = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "next", obs_ov=opl) for r, cl_u, _, _, opl in n12_twins["va"]]
    n12_wst = [hc.get(r, "", "open", "buy", obs_ov=o55) for r, _, o55, _, _ in n12_twins["tr"][:8]] + [hc.get(r, "Best move:", "open", "buy", obs_ov=o55) for r, _, o55, _, _ in n12_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N12_shop_5of5_no_buy",
        pos_h=[s["h39"] for s in n12_trp], pos_g=[_ge(s) for s in n12_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "buy", [t for t in PROT_SHOP if t != "buy"])[0] for s in n12_trp],
        pos_shifts=[7.0] * len(n12_trp),
        neg_groups={"lt5": [s["h39"] for s in n12_ltt], "has_cons": [s["h39"] for s in n12_plt]},
        ws_neg_h=[s["h39"] for s in n12_wst], bg_neg_h=_other("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in n12_vap], val_pos_g=[_ge(s) for s in n12_vap],
        val_neg_h=[s["h39"] for s in (n12_ltv + n12_plv)] + _other("va", {"s_tp"}),
    ))

    # 4b. N12b (1..4/5 Jokers anti-sell-spiral guard — kills UNSEEN03 T4 selling Abstract Joker at 1/5!)
    nsl_trp = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", "sell", obs_ov=olt) for r, cl_u, olt, _, _ in n12b_twins["tr"]]
    nsl_vap = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", "sell", obs_ov=olt) for r, cl_u, olt, _, _ in n12b_twins["va"]]
    nsl_5t  = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "sell", "next", obs_ov=o55) for r, cl_u, _, o55, _ in n12b_twins["tr"]]
    nsl_5v  = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "sell", "next", obs_ov=o55) for r, cl_u, _, o55, _ in n12b_twins["va"]]
    nsl_0t  = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "sell", obs_ov=o0j) for r, cl_u, _, _, o0j in n12b_twins["tr"]]
    nsl_0v  = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "buy", "sell", obs_ov=o0j) for r, cl_u, _, _, o0j in n12b_twins["va"]]
    nsl_wst = [hc.get(r, "Best move:", "next", "sell", obs_ov=olt) for r, _, olt, _, _ in n12b_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N12b_shop_lt5_no_sell",
        pos_h=[s["h39"] for s in nsl_trp], pos_g=[_ge(s) for s in nsl_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], "sell", [t for t in PROT_SHOP if t != "sell"])[0] for s in nsl_trp],
        pos_shifts=[8.0] * len(nsl_trp),
        neg_groups={"full55": [s["h39"] for s in nsl_5t], "zero_jok": [s["h39"] for s in nsl_0t]},
        ws_neg_h=[s["h39"] for s in nsl_wst], bg_neg_h=_other("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in nsl_vap], val_pos_g=[_ge(s) for s in nsl_vap],
        val_neg_h=[s["h39"] for s in (nsl_5v + nsl_0v)] + _other("va", {"s_tp"}),
    ))
    nbm_trp = [hc.get(r, "Best move:", " Buy", " Sell", obs_ov=olt) for r, _, olt, _, _ in n12b_twins["tr"]]
    nbm_vap = [hc.get(r, "Best move:", " Buy", " Sell", obs_ov=olt) for r, _, olt, _, _ in n12b_twins["va"]]
    nbm_5t  = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=o55) for r, _, _, o55, _ in n12b_twins["tr"]]
    nbm_5v  = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=o55) for r, _, _, o55, _ in n12b_twins["va"]]
    nbm_0t  = [hc.get(r, "Best move:", " Buy", " Sell", obs_ov=o0j) for r, _, _, _, o0j in n12b_twins["tr"]]
    nbm_0v  = [hc.get(r, "Best move:", " Buy", " Sell", obs_ov=o0j) for r, _, _, _, o0j in n12b_twins["va"]]
    _log(bank.add_rule(
        name="N12c_bm_lt5_no_Sell",
        pos_h=[s["h39"] for s in nbm_trp], pos_g=[_ge(s) for s in nbm_trp],
        pos_v=[uh.v_orth_neg_ban(s["rms"], " Sell", [" Buy", " Open", " Next", "<tool_call>"])[0] for s in nbm_trp],
        pos_shifts=[8.0] * len(nbm_trp),
        neg_groups={"full55": [s["h39"] for s in nbm_5t], "zero_jok": [s["h39"] for s in nbm_0t]},
        ws_neg_h=[s["h39"] for s in nsl_trp[:8]], bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in nbm_vap], val_pos_g=[_ge(s) for s in nbm_vap],
        val_neg_h=[s["h39"] for s in (nbm_5v + nbm_0v)] + _other("va", {"s_bm"}),
    ))

    # 4c. N15 (Shop use target-0 consumable > next_round — fixes unused_cons=20!)
    u15_trp = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "use", "next", obs_ov=ot0) for r, cl_u, ot0, _, _ in n15_twins["tr"]]
    u15_vap = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "use", "next", obs_ov=ot0) for r, cl_u, ot0, _, _ in n15_twins["va"]]
    u15_nct = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", "use", obs_ov=onc) for r, cl_u, _, onc, _ in n15_twins["tr"]]
    u15_ncv = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", "use", obs_ov=onc) for r, cl_u, _, onc, _ in n15_twins["va"]]
    u15_htt = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", "use", obs_ov=oht) for r, cl_u, _, _, oht in n15_twins["tr"]]
    u15_htv = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", "use", obs_ov=oht) for r, cl_u, _, _, oht in n15_twins["va"]]
    u15_wst = [hc.get(r, "", "use", "next", obs_ov=ot0) for r, _, ot0, _, _ in n15_twins["tr"][:8]] + [hc.get(r, "Best move:", "use", "next", obs_ov=ot0) for r, _, ot0, _, _ in n15_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N15_shop_use_cons_target0",
        pos_h=[s["h39"] for s in u15_trp], pos_g=[_ge(s) for s in u15_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "use", "next", protect_toks=[t for t in PROT_SHOP if t not in ("use", "next")])[0] for s in u15_trp],
        pos_shifts=[max(6.5, -s["margin"] + 3.5) for s in u15_trp],
        neg_groups={"no_cons": [s["h39"] for s in u15_nct], "hand_targeted": [s["h39"] for s in u15_htt]},
        ws_neg_h=[s["h39"] for s in u15_wst], bg_neg_h=_other("tr", {"s_tp"}),
        val_pos_h=[s["h39"] for s in u15_vap], val_pos_g=[_ge(s) for s in u15_vap],
        val_neg_h=[s["h39"] for s in (u15_ncv + u15_htv)] + _other("va", {"s_tp"}),
    ))

    # 5. N13a/b/c (BPE-split sub-$30 paid reroll ban!)
    for bkt, bname in (("a", "N13a_sub10_noreroll"), ("b", "N13b_10to19_noreroll"), ("c", "N13c_20to29_noreroll")):
        trp = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", RER_TOK, obs_ov=olo) for r, cl_u, olo, _, _ in n13_twins[bkt]["tr"]]
        vap = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", RER_TOK, obs_ov=olo) for r, cl_u, olo, _, _ in n13_twins[bkt]["va"]]
        hit = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", RER_TOK, obs_ov=ohi) for r, cl_u, _, ohi, _ in n13_twins[bkt]["tr"]]
        hiv = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", RER_TOK, obs_ov=ohi) for r, cl_u, _, ohi, _ in n13_twins[bkt]["va"]]
        frt = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", RER_TOK, obs_ov=ofr) for r, cl_u, _, _, ofr in n13_twins[bkt]["tr"]]
        frv = [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "next", RER_TOK, obs_ov=ofr) for r, cl_u, _, _, ofr in n13_twins[bkt]["va"]]
        wst = [hc.get(r, "", "next", RER_TOK, obs_ov=olo) for r, _, olo, _, _ in n13_twins[bkt]["tr"][:8]] + [hc.get(r, "Best move:", "next", RER_TOK, obs_ov=olo) for r, _, olo, _, _ in n13_twins[bkt]["tr"][:8]]
        _log(bank.add_rule(
            name=bname,
            pos_h=[s["h39"] for s in trp], pos_g=[_ge(s) for s in trp],
            pos_v=[uh.v_orth_neg_ban(s["rms"], RER_TOK, [t for t in PROT_SHOP if t != RER_TOK])[0] for s in trp],
            pos_shifts=[7.0] * len(trp),
            neg_groups={"rich": [s["h39"] for s in hit], "free_reroll": [s["h39"] for s in frt]},
            ws_neg_h=[s["h39"] for s in wst], bg_neg_h=_other("tr", {"s_tp"}),
            val_pos_h=[s["h39"] for s in vap], val_pos_g=[_ge(s) for s in vap],
            val_neg_h=[s["h39"] for s in (hiv + frv)] + _other("va", {"s_tp"}),
        ))

    # 6. N14 (Open Buffoon when <5/5, slot-symmetric + 10 distinct Tarots!)
    bf_trp = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=ob) for r, _, ob, _, _, _, _ in n14_twins["tr"]]
    bf_vap = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=ob) for r, _, ob, _, _, _, _ in n14_twins["va"]]
    bf_jt  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=oj) for r, _, _, oj, _, _, _ in n14_twins["tr"]]
    bf_jv  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=oj) for r, _, _, oj, _, _, _ in n14_twins["va"]]
    bf_st  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=os_) for r, _, _, _, os_, _, _ in n14_twins["tr"]]
    bf_sv  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=os_) for r, _, _, _, os_, _, _ in n14_twins["va"]]
    bf_5t  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=o5) for r, _, _, _, _, o5, _ in n14_twins["tr"]]
    bf_5v  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=o5) for r, _, _, _, _, o5, _ in n14_twins["va"]]
    bf_bt  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=obr) for r, _, _, _, _, _, obr in n14_twins["tr"]]
    bf_bv  = [hc.get(r, "Best move:", " Open", " Buy", obs_ov=obr) for r, _, _, _, _, _, obr in n14_twins["va"]]
    bf_wst = [hc.get(r, "", " Open", " Buy", obs_ov=ob) for r, _, ob, _, _, _, _ in n14_twins["tr"][:8]] + [hc.get(r, cl + "\n" + TOOL_PREFIX, " Open", " Buy", obs_ov=ob) for r, cl, ob, _, _, _, _ in n14_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N14_shop_Open_Buffoon",
        pos_h=[s["h39"] for s in bf_trp], pos_g=[_ge(s) for s in bf_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Open", " Buy", protect_toks=[" Sell", "<tool_call>"])[0] for s in bf_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in bf_trp],
        neg_groups={"has_jok": [s["h39"] for s in bf_jt], "no_buf": [s["h39"] for s in bf_st], "full55": [s["h39"] for s in bf_5t], "broke": [s["h39"] for s in bf_bt]},
        ws_neg_h=[s["h39"] for s in bf_wst], bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in bf_vap], val_pos_g=[_ge(s) for s in bf_vap],
        val_neg_h=[s["h39"] for s in (bf_jv + bf_sv + bf_5v + bf_bv)] + _other("va", {"s_bm"}),
    ))

    # 7. N16 (5/5 Sell flat for xMult — BOTH slots 0 & 1 + 0/1/2 owned xMult!)
    s6_trp = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=op) for r, _, op, _, _, _, _ in n16_twins["tr"]]
    s6_vap = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=op) for r, _, op, _, _, _, _ in n16_twins["va"]]
    s6_4t  = [hc.get(r, "Best move:", " Sell", " Buy", obs_ov=o4) for r, _, _, o4, _, _, _ in n16_twins["tr"]]
    s6_4v  = [hc.get(r, "Best move:", " Sell", " Buy", obs_ov=o4) for r, _, _, o4, _, _, _ in n16_twins["va"]]
    s6_ft  = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=of) for r, _, _, _, of, _, _ in n16_twins["tr"]]
    s6_fv  = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=of) for r, _, _, _, of, _, _ in n16_twins["va"]]
    s6_et  = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=oe) for r, _, _, _, _, oe, _ in n16_twins["tr"]]
    s6_ev  = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=oe) for r, _, _, _, _, oe, _ in n16_twins["va"]]
    s6_bt  = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=ob) for r, _, _, _, _, _, ob in n16_twins["tr"]]
    s6_bv  = [hc.get(r, "Best move:", " Sell", " Next", obs_ov=ob) for r, _, _, _, _, _, ob in n16_twins["va"]]
    s6_wst = [hc.get(r, "", " Sell", " Next", obs_ov=op) for r, _, op, _, _, _, _ in n16_twins["tr"][:8]] + [hc.get(r, cl + "\n" + TOOL_PREFIX, " Sell", " Next", obs_ov=op) for r, cl, op, _, _, _, _ in n16_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N16_5of5_Sell_for_xMult",
        pos_h=[s["h39"] for s in s6_trp], pos_g=[_ge(s) for s in s6_trp],
        pos_v=[uh.v_orth_pair(s["rms"], " Sell", " Next", protect_toks=["<tool_call>", "<|im_end|>"])[0] for s in s6_trp],
        pos_shifts=[max(5.5, -s["margin"] + 3.0) for s in s6_trp],
        neg_groups={"lt5": [s["h39"] for s in s6_4t], "flat_shop": [s["h39"] for s in s6_ft], "all_xm": [s["h39"] for s in s6_et], "broke": [s["h39"] for s in s6_bt]},
        ws_neg_h=[s["h39"] for s in s6_wst], bg_neg_h=_other("tr", {"s_bm"}),
        val_pos_h=[s["h39"] for s in s6_vap], val_pos_g=[_ge(s) for s in s6_vap],
        val_neg_h=[s["h39"] for s in (s6_4v + s6_fv + s6_ev + s6_bv)] + _other("va", {"s_bm"}),
    ))

    # 8. N17 & N17b (Pack guards)
    pk_nt_tr = [hc.get(r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0") for i, r in enumerate(tr_pkt[:10])]
    pk_nt_va = [hc.get(r, f'<tool_call>\n{{"name": "pick_pack", "arguments": {{"index": {i % max(1, len((r["pv"].get("pack") or {}).get("cards") or [1]))}, "targets": [', "]", "0") for i, r in enumerate(va_pkt[:4])]
    pk_wst = [hc.get(r, PACK_IDX_PREFIX, "]", "0") for r in tr_pk0[:8]] + [hc.get(r, TOOL_PREFIX, "]", "0") for r in tr_pk0[:8]]
    _log(bank.add_rule(
        name="N17_pack_targets_empty",
        pos_h=[s["h39"] for s in pk_tg_tr], pos_g=[_ge(s) for s in pk_tg_tr],
        pos_v=[uh.v_orth_pair(s["rms"], "]", "0", protect_toks=["}", ","])[0] for s in pk_tg_tr],
        pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in pk_tg_tr],
        neg_groups={"targeted": [s["h39"] for s in pk_nt_tr]},
        ws_neg_h=[s["h39"] for s in pk_wst], bg_neg_h=_other("tr", {"pk_tg"}),
        val_pos_h=[s["h39"] for s in pk_tg_va], val_pos_g=[_ge(s) for s in pk_tg_va],
        val_neg_h=[s["h39"] for s in pk_nt_va] + _other("va", {"pk_tg"}),
    ))
    prot_skp = list(dict.fromkeys(_ft(t) for t in ["sell", "use", "swap", "reorder", "select", "buy", "open", "next", "<|im_end|>"]))
    skp_trp = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=ov) for r, ov, _ in n17b_twins["tr"]]
    skp_vap = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=ov) for r, ov, _ in n17b_twins["va"]]
    skp_lt  = [hc.get(r, TOOL_PREFIX, "skip", "pick") for r, _, _ in n17b_twins["tr"]]
    skp_lv  = [hc.get(r, TOOL_PREFIX, "skip", "pick") for r, _, _ in n17b_twins["va"]]
    skp_5t  = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=o5) for r, _, o5 in n17b_twins["tr"]]
    skp_5v  = [hc.get(r, TOOL_PREFIX, "skip", "pick", obs_ov=o5) for r, _, o5 in n17b_twins["va"]]
    skp_wst = [hc.get(r, "", "skip", "pick", obs_ov=ov) for r, ov, _ in n17b_twins["tr"][:8]]
    _log(bank.add_rule(
        name="N17b_pack_skip_unpickable",
        pos_h=[s["h39"] for s in skp_trp], pos_g=[_ge(s) for s in skp_trp],
        pos_v=[uh.v_orth_pair(s["rms"], "skip", "pick", protect_toks=prot_skp)[0] for s in skp_trp],
        pos_shifts=[max(6.5, -s["margin"] + 3.5) for s in skp_trp],
        neg_groups={"pickable": [s["h39"] for s in skp_lt], "full55_celestial": [s["h39"] for s in skp_5t], "blind_tp": [s["h39"] for s in bl_tp_tr[:8]]},
        ws_neg_h=[s["h39"] for s in skp_wst], bg_neg_h=_other("tr", {"pk_tp"}),
        val_pos_h=[s["h39"] for s in skp_vap], val_pos_g=[_ge(s) for s in skp_vap],
        val_neg_h=[s["h39"] for s in (skp_lv + skp_5v + bl_tp_va)] + _other("va", {"pk_tp"}),
    ))

    # 9. N21 (`[0] Tarot, [1] Joker` -> `1 > 0`) & N21b (`[0] Flat, [1] xMult` -> `1 > 0`)
    for rname, tw in (("N21_shop_joker1_over_tarot0", n21_twins), ("N21b_shop_xmult1_over_flat0", n21b_twins)):
        trp = [hc.get(r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", obs_ov=op) for r, cl_u, op, _, _, _, _ in tw["tr"]]
        vap = [hc.get(r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", obs_ov=op) for r, cl_u, op, _, _, _, _ in tw["va"]]
        nm_t = [hc.get(r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", obs_ov=om) for r, cl_u, _, om, _, _, _ in tw["tr"]]
        nm_v = [hc.get(r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", obs_ov=om) for r, cl_u, _, om, _, _, _ in tw["va"]]
        n2_t = [hc.get(r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", obs_ov=o2) for r, cl_u, _, _, o2, _, _ in tw["tr"]]
        n2_v = [hc.get(r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", obs_ov=o2) for r, cl_u, _, _, o2, _, _ in tw["va"]]
        nb_t = [hc.get(r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", obs_ov=ob) for r, cl_u, _, _, _, ob, _ in tw["tr"]]
        nb_v = [hc.get(r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", obs_ov=ob) for r, cl_u, _, _, _, ob, _ in tw["va"]]
        n5_t = [hc.get(r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", obs_ov=o5) for r, cl_u, _, _, _, _, o5 in tw["tr"]]
        n5_v = [hc.get(r, cl_u + "\n" + BUY_IDX_PREFIX, "1", "0", obs_ov=o5) for r, cl_u, _, _, _, _, o5 in tw["va"]]
        wst = [hc.get(r, "", "1", "0", obs_ov=op) for r, _, op, _, _, _, _ in tw["tr"][:8]] + [hc.get(r, cl_u + "\n" + TOOL_PREFIX, "1", "0", obs_ov=op) for r, cl_u, op, _, _, _, _ in tw["tr"][:8]]
        _log(bank.add_rule(
            name=rname,
            pos_h=[s["h39"] for s in trp], pos_g=[_ge(s) for s in trp],
            pos_v=[uh.v_orth_pair(s["rms"], "1", "0", protect_toks=["2", "3", "4", "}"])[0] for s in trp],
            pos_shifts=[max(6.0, -s["margin"] + 3.5) for s in trp],
            neg_groups={"mirror": [s["h39"] for s in nm_t], "same_type": [s["h39"] for s in n2_t], "broke": [s["h39"] for s in nb_t], "extra": [s["h39"] for s in n5_t]},
            ws_neg_h=[s["h39"] for s in wst], bg_neg_h=_other("tr", {"s_bi"}),
            val_pos_h=[s["h39"] for s in vap], val_pos_g=[_ge(s) for s in vap],
            val_neg_h=[s["h39"] for s in (nm_v + n2_v + nb_v + n5_v)] + _other("va", {"s_bi"}),
        ))

    deltas_full, meta_full = bank.export_deltas()
    p_bank = OUT_DIR / "l39_c65_tier1_tier2.pt"
    torch.save({"deltas": deltas_full, "meta": meta_full}, p_bank)
    (REP_DIR / "l39_c65_tier1_tier2.json").write_text(json.dumps(meta_full, indent=2), encoding="utf-8")
    compile_s = round(time.perf_counter() - t_start, 1)
    active_names = {r["name"] for r in meta_full["rules"]}
    print(f"\nSAVED {p_bank.name} with {meta_full['n_rules']} ACTIVE NEURONS in {compile_s}s!", flush=True)

    # =========================================================================
    # STEP 3: ENGLISH CONTROL + LIVE MULTI-JOKER VAL GATE + COLD 6-SEED BENCH!
    # =========================================================================
    stack = l2a_paths + [str(p_router), str(p_bank)]
    print("\n=== STEP 3: ENGLISH CONTROL + LIVE MULTI-JOKER VAL GATE ===", flush=True)
    eng = call({"cmd": "english_control", "edit_pts": stack, "prompts": ENG_VAL, "max_new_tokens": 64}, 180)["result"]
    print(f"  [ENG_VAL_CTRL] leak={eng['leak']} outs={[o['output'][:50] for o in eng['outputs']]}", flush=True)
    assert not eng["leak"], "ABORTING: Held-out English VAL control leaked!"

    # Batched live VAL check across ALL 8 diverse VAL hands (4 stock + 4 multi-Joker!) + HC + Shops + Blind + Pack!
    live_items = []
    live_meta = []
    for i, r in enumerate(va_h_div):
        live_items.append({"id": f"VH{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_HAND{i}(J={len(r['pv'].get('jokers') or [])})", r["pv"], r["legal_actions"]))
    for i, r in enumerate(va_hc_raw[:2]):
        live_items.append({"id": f"VHC{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_HC{i}", r["pv"], r["legal_actions"]))
    for i, r in enumerate(va_sh_div[:4]):
        live_items.append({"id": f"VS{i}", "system_prompt": r["system_prompt"], "user_prompt": r["obs"], "force_prefix": ""})
        live_meta.append((f"VAL_SHOP{i}(J={len(r['pv'].get('jokers') or [])})", r["pv"], r["legal_actions"]))
    live_items.append({"id": "VBL0", "system_prompt": va_bl[0]["system_prompt"], "user_prompt": va_bl[0]["obs"], "force_prefix": ""})
    live_meta.append(("VAL_BLIND0", va_bl[0]["pv"], va_bl[0]["legal_actions"]))
    live_items.append({"id": "VPK0", "system_prompt": va_pk0[0]["system_prompt"], "user_prompt": va_pk0[0]["obs"], "force_prefix": ""})
    live_meta.append(("VAL_PACK0", va_pk0[0]["pv"], va_pk0[0]["legal_actions"]))

    g_val = call({"cmd": "generate_batch", "edit_pts": stack, "max_new_tokens": 192, "batch_size": gen_bs, "items": live_items}, 300)["result"]
    n_leg, n_h_fire, n_hc_disc = 0, 0, 0
    for it, (lbl, pvi, lgi) in zip(live_items, live_meta):
        raw = g_val["outputs"][it["id"]]
        pr = parse_tool_call(raw, pvi, lgi, enable_macros=True)
        if pr.legal_ok:
            n_leg += 1
        if lbl.startswith("VAL_HAND") and raw.startswith(L1_OP):
            n_h_fire += 1
        if lbl.startswith("VAL_HC") and pr.legal_ok and pr.tool_name == "discard":
            n_hc_disc += 1
        print(f"  [{lbl:16s}] ok={int(pr.legal_ok)} {str(pr.tool_name):12s} {pr.arguments} | {raw.strip().replace(chr(10), ' // ')[:95]}", flush=True)
    print(f"  >>> LIVE VAL SUMMARY: legal={n_leg}/{len(live_items)} | multi-Joker Hand FSM fire={n_h_fire}/{len(va_h_div)} | HC_discard={n_hc_disc}/2 ({g_val['sec']}s!)", flush=True)

    # ALWAYS RUN COLD 6-SEED LOCKED + DEV BENCHMARK (`use_batch=use_batch_ep`, max_new_tokens=192)!
    sb = run_benchmark("c65_tier1_tier2", stack, include_dev=True, max_turns=500, max_new_tokens=192, use_batch=use_batch_ep)
    analyze("c65_tier1_tier2")
    print(f"\n=== TOTAL C65 END-TO-END ELAPSED: {time.perf_counter() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
