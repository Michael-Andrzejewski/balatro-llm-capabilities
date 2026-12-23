"""Cycle 112 (130): 8-Layer Shared-Expert Contrastive Spine v2 (+ Specialist #1's Boss-Debuff / 4-Card-Draw Head!)
+ Fast Dual-Candidate BENCHMRK Test (`a=0.80` from C111 + new `v2` 3-Head Spine)!

C111 (a=0.72) reached 558/600 on Ante 1 Boss (The Pillar 600) with ZERO tool errors across all 31 turns
(Full House 324 -> j_runner -> Straight 300 -> Full House 328 -> 3oaK 225 -> Pair 90 -> 3oaK 153 -> Pair 90)!
Adding Specialist #1's Boss-Debuff / 4-Card-Draw contrastive head (gated strictly on D>=1 + debuffed/draw states)
and testing both C111's untested 8/12 `a=0.80` AND the new 3-head spine on BENCHMRK n=1!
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
from src.multiseed_wsp import TRAIN_SEEDS
from src.run_c64_fast_core import CACHE_DIR, ENG_TRN, restart_worker_v5
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import solve_onesided_margin_vec
from src.twin_factory import TRAIN_FLAT_JOKERS, twin_set_discards_zero, twin_suit_debuff_boss

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
C110_DIR = Path("/content/wsp_work/checkpoints/c110_gf_sp8a65_l39")
C111_A80 = Path("/content/wsp_work/checkpoints/c111_sp8_boss/c111_sp8_a80.pt")
SP8_65 = Path("/content/wsp_work/checkpoints/c109_spine8/c109_spine8_a65.pt")
OUT_DIR = Path("/content/wsp_work/checkpoints/c112_sp8_boss_head")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BOSS_CACHE = CACHE_DIR / "c112_boss_head_cache.pt"
SPINE_LAYERS = [22, 24, 26, 28, 30, 32, 34, 36]

PRO_BOSS = [
    "This hand has debuffed cards or only a weak Pair/High Card while Discards >= 1 remain.\nNever waste a hand playing High Card or debuffed cards when I can discard up to 5 debuffed/off-suit cards to draw a high-scoring Flush, Straight, Full House, or Two Pair.\nCheck Target - Score carefully and use discards aggressively to beat the Boss Blind.\n",
    "Boss Blind alert: debuffed cards score 0 chips and do not trigger enhancements.\nWith Discards >= 1 left, discard up to 5 debuffed or non-synergy cards to build a clean 5-card Straight, Flush, or Full House.\nNever play a weak High Card or weak Pair if a single discard can draw a winning hand.\n",
]

NAIVE_BOSS = [
    "Debuffed cards reduce chips. Maybe I should just play a High Card or weak Pair anyway.\n",
    "The score is below the Boss Blind. I will play a Pair of 2 cards even though I still have discards left.\n",
]


def _key(sp: str, up: str, pfx: str, think: bool) -> str:
    return hashlib.sha1(f"bh12||{int(think)}||{sp}||{up}||{pfx}".encode("utf-8")).hexdigest()


def _capture_cache(items: list[tuple[str, str, str, bool]]) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if BOSS_CACHE.exists():
        cache = torch.load(BOSS_CACHE, map_location="cpu", weights_only=False)
    missing = [it for it in items if _key(*it) not in cache]
    if missing:
        t0 = time.perf_counter()
        print(f"  [BossCache] Capturing {len(missing)} states across 8 layers...", flush=True)
        for idx, (sp, up, pfx, thk) in enumerate(missing):
            resp = call({
                "cmd": "microscope", "system_prompt": sp, "user_prompt": up,
                "probe_prefix": pfx, "enable_thinking": thk, "skip_gen": True,
                "edit_pts": [GF_PT], "run_id": f"c112_bh_{idx}",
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
        torch.save(cache, BOSS_CACHE)
        print(f"  [BossCache] Captured {len(missing)} states in {time.perf_counter()-t0:.1f}s (total={len(cache)})", flush=True)
    else:
        print(f"  [BossCache] Loaded {len(cache)} cached boss-head states.", flush=True)
    return cache


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    l39_r = str(C110_DIR / "c110_router_E107.pt")
    l39_b = str(C110_DIR / "c110_swarm_bank_E107.pt")

    # 1. First run C111's untested 8/12 `a=0.80` (3/3 made_hand!) on BENCHMRK n=1!
    print("\n=== TEST #1: C111 SP8 a=0.80 (8/12 Skill Gym, 3/3 made_hand) ON BENCHMRK n=1 ===", flush=True)
    e80 = [GF_PT, str(C111_A80), l39_r, l39_b]
    r80 = call({
        "cmd": "episode", "seed": "BENCHMRK", "run_id": "c112_a80_benchmrk",
        "edit_pts": e80, "enable_thinking": True, "max_new_tokens": 1536,
        "max_turns": 500, "stop_on_ante8_win": False,
    }, 1800)["result"]
    print(f"  >>> [C111 a=0.80] A{r80['final_ante']} blinds={r80['blinds_beaten']} won8={r80['won_ante8']} best={r80['best_hand_str']} legal={r80['legal_turns']}/{r80['total_turns']} term={r80['termination_reason']} errs={r80['error_breakdown']} | {r80['total_gen_sec']}s ({r80['tok_s']} tok/s)", flush=True)
    if r80.get("txt_path") and Path(r80["txt_path"]).exists():
        shutil.copy2(r80["txt_path"], "/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c112_a80_benchmrk.txt")

    # 2. Build Specialist #1's 3rd Head (Boss-Debuff / Anti-High-Card when D>=1) and add to SP8 a=0.72!
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:12]
    tr_st = round_robin_by_seed(tr_b.get("hand_strong_not_first5") or [], 16)[:10]
    debuff_bosses = ["bl_club", "bl_goad", "bl_head", "bl_window", "bl_plant"]

    pro_b, nai_b, t0_b, neg_d0, neg_st = [], [], [], [], []
    for i, r in enumerate(tr_hc[:12]):
        jks = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(1 + (i % 3))]
        obs_deb = twin_suit_debuff_boss(r, debuff_bosses[i % len(debuff_bosses)], jks)
        pro_b.append((r["system_prompt"], obs_deb, PRO_BOSS[i % len(PRO_BOSS)], True))
        nai_b.append((r["system_prompt"], obs_deb, NAIVE_BOSS[i % len(NAIVE_BOSS)], True))
        t0_b.append((r["system_prompt"], obs_deb, "", True))
        neg_d0.append((r["system_prompt"], twin_set_discards_zero(r), "", True))
    for r in tr_st[:8]:
        neg_st.append((r["system_prompt"], r["obs"], "", True))
    eng_tr = [("", p, "", True) for p in ENG_TRN[:10]] + [("", p, "", False) for p in ENG_TRN[:6]]

    cache = _capture_cache(pro_b + nai_b + t0_b + neg_d0 + neg_st + eng_tr)
    sp65 = torch.load(SP8_65, map_location="cpu", weights_only=False)

    new_deltas: dict[str, torch.Tensor] = {}
    for li in SPINE_LAYERS:
        key_w = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        U_sh = ns["U"][key_w].float()
        U_out = ns["U"].get(f"model.layers.{li + 1}.mlp.gate.weight")
        dv_b = torch.stack([cache[_key(*p)]["h"][li].float() - cache[_key(*n)]["h"][li].float() for p, n in zip(pro_b, nai_b)], dim=0).mean(dim=0)
        if U_out is not None:
            Uo = U_out.float()
            dv_b = dv_b - Uo @ (Uo.T @ dv_b)
        u_b, _ = solve_onesided_margin_vec(
            pos_h=[cache[_key(*x)]["a"][li].float() for x in (t0_b + pro_b[:6])], pos_targets=[1.0] * (len(t0_b) + 6),
            neg_h=[cache[_key(*x)]["a"][li].float() for x in (eng_tr + neg_d0 + neg_st)], neg_caps=[0.0] * (len(eng_tr) + len(neg_d0) + len(neg_st)),
            U_eng=U_sh, lam_pos=16.0, lam_neg=600.0, lam_ridge_rel=0.05,
        )
        dw_b = 0.35 * min(2.0, float(dv_b.norm().item())) * torch.outer(dv_b / max(1e-6, float(dv_b.norm().item())), u_b)
        # Base = C111 a=0.72 (558/600 on Ante 1 Boss!) + 0.35 * Boss-Debuff Head
        new_deltas[key_w] = (sp65["deltas"][key_w].float() * (0.72 / 0.65) + dw_b).bfloat16()

    sp_bh_pt = str(OUT_DIR / "c112_sp8_a72_bosshead.pt")
    torch.save({"deltas": new_deltas, "meta": {"description": "C112 8-Layer Spine a=0.72 + Boss-Debuff Head"}}, sp_bh_pt)
    e_bh = [GF_PT, sp_bh_pt, l39_r, l39_b]

    gym = _build_12_skill_gym()
    g_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in gym]
    gresp = call({"cmd": "generate_batch", "items": g_items, "edit_pts": e_bh, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
    gouts = gresp["result"]["outputs"]
    cats, misses = {}, []
    for g in gym:
        ok, msg = _score_item(g, str(gouts.get(g["tag"]) or ""))
        cats.setdefault(g["cat"], []).append(ok)
        if not ok: misses.append(f"{g['tag']}={msg}")
    print(f"  >>> [12-STATE SKILL GYM C112 BOSS-HEAD] SCORE={sum(sum(v) for v in cats.values()):2d}/12 | " + " | ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()), flush=True)
    if misses: print(f"      MISSES: {'; '.join(misses)}", flush=True)

    print("\n=== TEST #2: C112 SP8 a=0.72 + BOSS-DEBUFF HEAD ON BENCHMRK n=1 ===", flush=True)
    r_bh = call({
        "cmd": "episode", "seed": "BENCHMRK", "run_id": "c112_bosshead_benchmrk",
        "edit_pts": e_bh, "enable_thinking": True, "max_new_tokens": 1536,
        "max_turns": 500, "stop_on_ante8_win": False,
    }, 1800)["result"]
    print(f"  >>> [C112 BOSS-HEAD] A{r_bh['final_ante']} blinds={r_bh['blinds_beaten']} won8={r_bh['won_ante8']} best={r_bh['best_hand_str']} legal={r_bh['legal_turns']}/{r_bh['total_turns']} term={r_bh['termination_reason']} errs={r_bh['error_breakdown']} | {r_bh['total_gen_sec']}s ({r_bh['tok_s']} tok/s)", flush=True)
    if r_bh.get("txt_path") and Path(r_bh["txt_path"]).exists():
        shutil.copy2(r_bh["txt_path"], "/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c112_bosshead_benchmrk.txt")

    best_e = e_bh if r_bh["blinds_beaten"] >= r80["blinds_beaten"] else e80
    e_dir = call({"cmd": "english_control", "edit_pts": best_e, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)["result"]
    e_thk = call({"cmd": "english_control", "edit_pts": best_e, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)["result"]
    leak = bool(e_dir.get("leak")) or bool(e_thk.get("leak"))
    print(f"  >>> [ENGLISH CONTROL] direct_leak={e_dir.get('leak')} | think_leak={e_thk.get('leak')} | OVERALL_LEAK={leak}", flush=True)
    print(f"\n=== C112 BOSS-HEAD TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
