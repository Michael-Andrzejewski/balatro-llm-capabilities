"""Cycle 109 (127): 8-Layer Multi-Phase Self-Gating Shared-Expert Contrastive Spine
(L22, L24, L26, L28, L30, L32, L34, L36 in P_eng) covering BOTH Combat AND Shop!

Builds directly on our 8/8-combat-intent breakthrough in C108 (L28-L34 a=0.65 -> 7/8 combat skill, 0 unknown_tool):
  1. Expands the self-gating shared_expert.down_proj spine from 4 layers -> 8 layers (L22..L36 even layers).
  2. Adds a SECOND disjoint rank-1 head in each layer for SHOP discipline (buy +Mult/xMult Jokers first at 0..3/5,
     hold $25 interest in Ante 2+, swap flat->xMult at 5/5) alongside the COMBAT head (exact Balatro formula,
     5-card max discipline, Straight/Flush/Full House hunting, weak-hand discarding).
  3. Sweeps ALPHA in [0.40, 0.55, 0.70] on our 18-second 12-State Batched VAL_SEEDS Skill Gym (targeting 9-11/12!),
     then runs BENCHMRK n=1 + dual ENG_LEAK=False control on the highest Skill Gym winner!
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from pathlib import Path
from typing import Any

os.environ["WSP_SOLVER_GPU"] = "1"

import torch

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.flush_twins import hand_has_flush
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import CACHE_DIR, ENG_TRN, ENG_VAL, restart_worker_v5
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import solve_onesided_margin_vec

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
C108_DIR = Path("/content/wsp_work/checkpoints/c108_beat_boss")
OUT_DIR = Path("/content/wsp_work/checkpoints/c109_spine8")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SP8_CACHE = CACHE_DIR / "c109_spine8_cache.pt"
SPINE_LAYERS = [22, 24, 26, 28, 30, 32, 34, 36]

PRO_COMBAT = [
    "Check remaining chips = Target - Score and scan all 8 cards by rank and suit.\nExact Balatro formula: (Base + ScoringCards + JokerChips) * (BaseMult + JokerMult).\nIf I hold a made Straight, Flush, Full House, or strong Two Pair (with +Mult Joker), play those exact 2-5 cards (max 5!).\nIf I only hold High Card or a weak Pair and Discards >= 1, discard 4-5 dead cards (strictly <= 5 cards!) to draw a Straight, Flush, or Full House.\n",
    "First compute Target - Score and check active Jokers (e.g. +Chips, +Mult, XMult).\nCount suits (S/H/C/D) for 5-card Flush and check exact consecutive ranks for 5-card Straight; never hallucinate missing ranks.\nIf a made hand clears or makes big progress on Target - Score, play it (<= 5 cards). Otherwise use a discard (<= 5 cards) to improve.\n",
    "Scan hand descending by rank and check Flush, Straight, Full House, Three of a Kind, Two Pair.\nInclude all Joker bonuses in (Base + Cards + JokerChips) * Mult.\nNever output more than 5 card indices in play_hand or discard. Use discards aggressively on weak hands when Discards >= 1.\n",
]

NAIVE_COMBAT = [
    "The user wants me to play a hand in Balatro.\nPair is 30 points. Not enough. No straight possible. So I must play the Pair.\n",
    "The user is playing Balatro, Red Deck, White Stake, Ante 1.\nI will just play the first 5 cards [0, 1, 2, 3, 4] or discard 6 cards [0, 1, 2, 3, 4, 5].\n",
    "The player is in the selecting_hand phase.\nNo flush or straight. Playing High Card [0] is the only option right now.\n",
]

PRO_SHOP = [
    "Shop evaluation: I have open Joker slots and enough money to buy a scoring Joker (+Mult, +Chips, or XMult).\nBuying a strong +Mult or XMult Joker from SHOP CARDS is much higher EV than buying a single random Planet card or skipping.\nCheck exact cost and slot index (0 or 1), then call buy_card with that Joker's index.\n",
    "In the shop with <5 Jokers, prioritize buying a scaling or +Mult/XMult Joker from SHOP CARDS first.\nOnce I have 2-3 solid Jokers, protect $25 for +$5 interest per round and look for XMult Jokers and Planets for my main hand.\n",
]

NAIVE_SHOP = [
    "The user wants me to play Balatro in the shop phase.\nMaybe I should buy the Planet card or open a random booster pack or skip to next round.\n",
    "The user is in the shop phase of Ante 1.\nI will buy index 1 or skip the shop without checking the Joker in slot 0.\n",
]


def _key(sp: str, up: str, pfx: str, think: bool) -> str:
    return hashlib.sha1(f"sp8||{int(think)}||{sp}||{up}||{pfx}".encode("utf-8")).hexdigest()


def _capture_cache(items: list[tuple[str, str, str, bool]]) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if SP8_CACHE.exists():
        cache = torch.load(SP8_CACHE, map_location="cpu", weights_only=False)
    missing = [it for it in items if _key(*it) not in cache]
    if missing:
        t0 = time.perf_counter()
        print(f"  [SP8Cache] Capturing {len(missing)} states across 8 layers {SPINE_LAYERS}...", flush=True)
        for idx, (sp, up, pfx, thk) in enumerate(missing):
            resp = call({
                "cmd": "microscope", "system_prompt": sp, "user_prompt": up,
                "probe_prefix": pfx, "enable_thinking": thk, "skip_gen": True,
                "edit_pts": [GF_PT], "run_id": f"c109_sp8_{idx}",
            }, 120)
            if not resp.get("ok"):
                raise RuntimeError(f"microscope failed on idx={idx}: {resp.get('error')}")
            sp_path = Path(resp["result"]["snap_path"])
            snap = torch.load(sp_path, map_location="cpu", weights_only=False)
            cache[_key(sp, up, pfx, thk)] = {
                "a": {li: snap["shared_act_dec"][li].half().cpu() for li in SPINE_LAYERS},
                "h": {li: snap["resid_after_20_39"][li].half().cpu() for li in SPINE_LAYERS},
            }
            try:
                sp_path.unlink()
            except Exception:
                pass
        torch.save(cache, SP8_CACHE)
        print(f"  [SP8Cache] Captured {len(missing)} states in {time.perf_counter()-t0:.1f}s (total={len(cache)})", flush=True)
    else:
        print(f"  [SP8Cache] Loaded {len(cache)} cached 8-layer spine states.", flush=True)
    return cache


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:8]
    tr_pr = round_robin_by_seed([r for r in (tr_b.get("hand_pair_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:8]
    tr_sh = round_robin_by_seed(tr_b.get("shop_buyable_joker") or [], 16)[:12]
    tr_bl = round_robin_by_seed(tr_b.get("blind_select") or [], 16)[:6]

    hand_tr = (tr_hc[:7] + tr_pr[:7])[:14]
    pro_c = [(r["system_prompt"], r["obs"], PRO_COMBAT[i % len(PRO_COMBAT)], True) for i, r in enumerate(hand_tr)]
    nai_c = [(r["system_prompt"], r["obs"], NAIVE_COMBAT[i % len(NAIVE_COMBAT)], True) for i, r in enumerate(hand_tr)]
    t0_c = [(r["system_prompt"], r["obs"], "", True) for r in hand_tr[:10]]

    pro_s = [(r["system_prompt"], r["obs"], PRO_SHOP[i % len(PRO_SHOP)], True) for i, r in enumerate(tr_sh[:10])]
    nai_s = [(r["system_prompt"], r["obs"], NAIVE_SHOP[i % len(NAIVE_SHOP)], True) for i, r in enumerate(tr_sh[:10])]
    t0_s = [(r["system_prompt"], r["obs"], "", True) for r in tr_sh[:10]]

    t0_bl = [(r["system_prompt"], r["obs"], "", True) for r in tr_bl[:6]]
    eng_tr = [("", p, "", True) for p in ENG_TRN[:10]] + [("", p, "", False) for p in ENG_TRN[:6]]

    cache = _capture_cache(pro_c + nai_c + t0_c + pro_s + nai_s + t0_s + t0_bl + eng_tr)

    print("\n=== SOLVING 8-LAYER (L22..L36) COMBAT + SHOP SHARED_EXPERT.DOWN_PROJ SPINE (P_eng) ===", flush=True)
    base_dws: dict[int, torch.Tensor] = {}
    for li in SPINE_LAYERS:
        U_sh = ns["U"][f"model.layers.{li}.mlp.shared_expert.down_proj.weight"].float()
        U_out = ns["U"].get(f"model.layers.{li + 1}.mlp.gate.weight")

        def _proj_out(v: torch.Tensor) -> torch.Tensor:
            if U_out is not None:
                Uo = U_out.float()
                v = v - Uo @ (Uo.T @ v)
            return v

        # Head 1: Combat (selecting_hand)
        dv_c = _proj_out(torch.stack([cache[_key(*p)]["h"][li].float() - cache[_key(*n)]["h"][li].float() for p, n in zip(pro_c, nai_c)], dim=0).mean(dim=0))
        u_c, _ = solve_onesided_margin_vec(
            pos_h=[cache[_key(*x)]["a"][li].float() for x in (t0_c + pro_c[:8])], pos_targets=[1.0] * (len(t0_c) + 8),
            neg_h=[cache[_key(*x)]["a"][li].float() for x in (eng_tr + t0_s + t0_bl)], neg_caps=[0.0] * (len(eng_tr) + len(t0_s) + len(t0_bl)),
            U_eng=U_sh, lam_pos=16.0, lam_neg=600.0, lam_ridge_rel=0.05,
        )
        dw_c = min(2.0, float(dv_c.norm().item())) * torch.outer(dv_c / max(1e-6, float(dv_c.norm().item())), u_c)

        # Head 2: Shop (shop_buyable_joker)
        dv_s = _proj_out(torch.stack([cache[_key(*p)]["h"][li].float() - cache[_key(*n)]["h"][li].float() for p, n in zip(pro_s, nai_s)], dim=0).mean(dim=0))
        u_s, _ = solve_onesided_margin_vec(
            pos_h=[cache[_key(*x)]["a"][li].float() for x in (t0_s + pro_s[:6])], pos_targets=[1.0] * (len(t0_s) + 6),
            neg_h=[cache[_key(*x)]["a"][li].float() for x in (eng_tr + t0_c + t0_bl)], neg_caps=[0.0] * (len(eng_tr) + len(t0_c) + len(t0_bl)),
            U_eng=U_sh, lam_pos=16.0, lam_neg=600.0, lam_ridge_rel=0.05,
        )
        dw_s = min(2.0, float(dv_s.norm().item())) * torch.outer(dv_s / max(1e-6, float(dv_s.norm().item())), u_s)

        base_dws[li] = (dw_c + 0.8 * dw_s).contiguous()
        print(f"  [SPINE8] L{li:02d} | frob_c={float(dw_c.norm().item()):.3f} frob_s={float(dw_s.norm().item()):.3f}", flush=True)

    gym = _build_12_skill_gym()
    g_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in gym]
    l39_r = str(C108_DIR / "c108_router_E107.pt")
    l39_b = str(C108_DIR / "c108_swarm_bank_E107.pt")

    best_sc, best_alpha, best_pt = -1, 0.40, None
    for alpha in (0.35, 0.50, 0.65):
        sp_pt = str(OUT_DIR / f"c109_spine8_a{int(alpha*100)}.pt")
        torch.save({
            "deltas": {f"model.layers.{li}.mlp.shared_expert.down_proj.weight": (alpha * base_dws[li]).bfloat16() for li in SPINE_LAYERS},
            "meta": {"description": f"C109 8-Layer Combat+Shop Spine alpha={alpha}"},
        }, sp_pt)
        e_try = [GF_PT, sp_pt, l39_r, l39_b]
        gresp = call({"cmd": "generate_batch", "items": g_items, "edit_pts": e_try, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        gouts = gresp["result"]["outputs"]
        cats, misses = {}, []
        for g in gym:
            ok, msg = _score_item(g, str(gouts.get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
            if not ok: misses.append(f"{g['tag']}={msg}")
        tot_ok = sum(sum(v) for v in cats.values())
        print(f"  >>> [12-STATE SKILL GYM SP8 a={alpha:.2f}] SCORE={tot_ok:2d}/12 | " + " | ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()), flush=True)
        if misses: print(f"      MISSES: {'; '.join(misses)}", flush=True)
        if tot_ok > best_sc:
            best_sc, best_alpha, best_pt = tot_ok, alpha, sp_pt

    edit_pts = [GF_PT, best_pt, l39_r, l39_b]
    print(f"\n=== BENCHMRK n=1 ON BEST 8-LAYER SPINE (a={best_alpha:.2f}, Skill Gym={best_sc}/12) ===", flush=True)
    resp = call({
        "cmd": "episode", "seed": "BENCHMRK", "run_id": f"c109_sp8_a{int(best_alpha*100)}_benchmrk",
        "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1536,
        "max_turns": 500, "stop_on_ante8_win": False,
    }, 1800)
    res = resp["result"]
    print(f"  >>> [BENCHMRK n=1] A{res['final_ante']} blinds={res['blinds_beaten']} won8={res['won_ante8']} best={res['best_hand_str']} legal={res['legal_turns']}/{res['total_turns']} term={res['termination_reason']} errs={res['error_breakdown']} | {res['total_gen_sec']}s ({res['tok_s']} tok/s)", flush=True)
    if res.get("txt_path") and Path(res["txt_path"]).exists():
        dst = "/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c109_n1_benchmrk.txt"
        shutil.copy2(res["txt_path"], dst)
        print(f"  [COPIED TRANSCRIPT] -> {dst}", flush=True)

    e_dir = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)["result"]
    e_thk = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)["result"]
    leak = bool(e_dir.get("leak")) or bool(e_thk.get("leak"))
    print(f"  >>> [ENGLISH CONTROL] direct_leak={e_dir.get('leak')} | think_leak={e_thk.get('leak')} | OVERALL_LEAK={leak}", flush=True)
    print(f"\n=== C109 8-LAYER SPINE TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
