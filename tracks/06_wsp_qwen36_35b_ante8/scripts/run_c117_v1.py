"""Cycle 117 (135): Add Head 4 (`5/5` Full-Joker Shop Discipline + xMult Scaling) directly into our
Ante-3 (`blinds=6, best=1,740, 10/12 Skill Gym`) 8-Layer `L22..L36` `shared_expert.down_proj` Spine (`bh07`)!

Follows the exact scaling law that jumped us from Stock (0/12, A1) -> 4L Spine (7/12, A1 Boss) -> 8L 3-Head Spine bh07
(10/12, ANTE 3, best=1,740) WITHOUT touching `c110_L39` (zero L39 SiLU double-negative bleed!):
  - Head 4 (`5/5` Shop + xMult): Gated strictly on `PHASE: shop` with `JOKERS (5/5)` (`neg` = ENG_TRN + <5/5 shops +
    selecting_hand + blind_select -> <= 0.0 in `U_eng[shared_expert.down_proj]`).
  - Teaches `<think>` at `5/5` Jokers: buy_card/buy_and_use on shop Jokers is ILLEGAL -> use `open_booster` for
    Celestial/Spectral/Arcana packs, `use_consumable`, `next_round`, or `sell_card` a weak flat Joker for an xMult Joker!
  - Sweeps gentle Head-4 scales (`0.12, 0.22, 0.35`) on our 18s 12-State Skill Gym + runs `BENCHMRK` n=1!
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
from src.flush_twins import make_5of5_planet_celestial_obs
from src.multiseed_wsp import TRAIN_SEEDS
from src.run_c64_fast_core import CACHE_DIR, ENG_TRN, restart_worker_v5
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import solve_onesided_margin_vec
from src.twin_factory import TRAIN_FLAT_JOKERS

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
BH07_PT = Path("/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt")
C110_DIR = Path("/content/wsp_work/checkpoints/c110_gf_sp8a65_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c117_sp8_head4_5of5")
OUT_DIR.mkdir(parents=True, exist_ok=True)
H4_CACHE = CACHE_DIR / "c117_head4_5of5_cache.pt"
SPINE_LAYERS = [22, 24, 26, 28, 30, 32, 34, 36]
TRAIN_PLANETS = ["c_mercury", "c_jupiter", "c_pluto", "c_mars", "c_neptune"]

PRO_5OF5 = [
    "My Joker slots are 5/5 (FULL), so buy_card and buy_and_use on shop Jokers are ILLEGAL.\nInstead, use open_booster on Celestial, Spectral, or Arcana packs to scale hand levels and Glass/Steel cards, use held consumables, or call next_round to protect $25 interest.\nOnly sell a weak flat Joker via sell_card first if a strong X-Mult Joker is in the shop.\n",
    "JOKERS (5/5) is full! Never call buy_card or buy_and_use on a Booster Pack or shop Joker.\nTo open a Celestial, Spectral, or Arcana Pack, call open_booster with its booster index (0 or 1).\nPrioritize X-Mult scaling (placed right of +Mult Jokers) and Planet levels to clear Ante 3-8 Boss Blinds.\n",
]

NAIVE_5OF5 = [
    "I will call buy_and_use on the Celestial Pack or buy_card on the shop Joker even though I have 5/5 Jokers.\n",
    "Let me buy index 0 from shop cards to get 6 jokers.\n",
]


def _key(sp: str, up: str, pfx: str, think: bool) -> str:
    return hashlib.sha1(f"h4_55||{int(think)}||{sp}||{up}||{pfx}".encode("utf-8")).hexdigest()


def _capture_cache(items: list[tuple[str, str, str, bool]]) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if H4_CACHE.exists():
        cache = torch.load(H4_CACHE, map_location="cpu", weights_only=False)
    missing = [it for it in items if _key(*it) not in cache]
    if missing:
        t0 = time.perf_counter()
        print(f"  [H4Cache] Capturing {len(missing)} states across 8 layers...", flush=True)
        for idx, (sp, up, pfx, thk) in enumerate(missing):
            resp = call({
                "cmd": "microscope", "system_prompt": sp, "user_prompt": up,
                "probe_prefix": pfx, "enable_thinking": thk, "skip_gen": True,
                "edit_pts": [GF_PT], "run_id": f"c117_h4_{idx}",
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
        torch.save(cache, H4_CACHE)
        print(f"  [H4Cache] Captured {len(missing)} states in {time.perf_counter()-t0:.1f}s (total={len(cache)})", flush=True)
    else:
        print(f"  [H4Cache] Loaded {len(cache)} cached Head-4 states.", flush=True)
    return cache


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or []), 16)[:16]
    tr_hd = round_robin_by_seed((tr_b.get("hand_strong_not_first5") or []) + (tr_b.get("hand_high_card_has_discards") or []), 16)[:12]
    tr_bl = round_robin_by_seed(tr_b.get("blind_select") or [], 16)[:6]

    pro_55, nai_55, t0_55 = [], [], []
    for i in range(12):
        r = tr_sh[i % len(tr_sh)]
        jks5 = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(5)]
        fl2 = [TRAIN_FLAT_JOKERS[(i + 5) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 6) % len(TRAIN_FLAT_JOKERS)]]
        plk = TRAIN_PLANETS[i % len(TRAIN_PLANETS)]
        obs55 = make_5of5_planet_celestial_obs(r, mode="jokers_only", joker_keys=jks5, planet_key=plk, flat_jokers=fl2, dollars=10 + (i % 15), slot_idx=i % 2)
        pro_55.append((r["system_prompt"], obs55, PRO_5OF5[i % len(PRO_5OF5)], True))
        nai_55.append((r["system_prompt"], obs55, NAIVE_5OF5[i % len(NAIVE_5OF5)], True))
        t0_55.append((r["system_prompt"], obs55, "", True))

    neg_lt5 = [(r["system_prompt"], r["obs"], "", True) for r in tr_sh[:10]]
    neg_hd = [(r["system_prompt"], r["obs"], "", True) for r in tr_hd[:10]]
    neg_bl = [(r["system_prompt"], r["obs"], "", True) for r in tr_bl[:6]]
    eng_tr = [("", p, "", True) for p in ENG_TRN[:10]] + [("", p, "", False) for p in ENG_TRN[:6]]

    cache = _capture_cache(pro_55 + nai_55 + t0_55 + neg_lt5 + neg_hd + neg_bl + eng_tr)
    bh07_d = torch.load(BH07_PT, map_location="cpu", weights_only=False)["deltas"]

    dw_h4: dict[str, torch.Tensor] = {}
    for li in SPINE_LAYERS:
        key_w = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        U_sh = ns["U"][key_w].float()
        U_out = ns["U"].get(f"model.layers.{li + 1}.mlp.gate.weight")
        dv = torch.stack([cache[_key(*p)]["h"][li].float() - cache[_key(*n)]["h"][li].float() for p, n in zip(pro_55, nai_55)], dim=0).mean(dim=0)
        if U_out is not None:
            Uo = U_out.float()
            dv = dv - Uo @ (Uo.T @ dv)
        u_l, _ = solve_onesided_margin_vec(
            pos_h=[cache[_key(*x)]["a"][li].float() for x in (t0_55 + pro_55[:6])], pos_targets=[1.0] * (len(t0_55) + 6),
            neg_h=[cache[_key(*x)]["a"][li].float() for x in (eng_tr + neg_lt5 + neg_hd + neg_bl)],
            neg_caps=[0.0] * (len(eng_tr) + len(neg_lt5) + len(neg_hd) + len(neg_bl)),
            U_eng=U_sh, lam_pos=16.0, lam_neg=800.0, lam_ridge_rel=0.05,
        )
        dw_h4[key_w] = min(2.0, float(dv.norm().item())) * torch.outer(dv / max(1e-6, float(dv.norm().item())), u_l)

    l39_r = str(C110_DIR / "c110_router_E107.pt")
    l39_b = str(C110_DIR / "c110_swarm_bank_E107.pt")
    gym = _build_12_skill_gym()
    g_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in gym]

    best_blinds, best_tag, best_epts = -1, "", None
    for sc, tag in ((0.12, "h4_12"), (0.22, "h4_22"), (0.35, "h4_35")):
        sp_pt = str(OUT_DIR / f"c117_bh07_{tag}.pt")
        torch.save({
            "deltas": {k: (bh07_d[k].float() + sc * dw_h4[k]).bfloat16() for k in bh07_d},
            "meta": {"description": f"C117 bh07 + {tag}"},
        }, sp_pt)
        e_try = [GF_PT, sp_pt, l39_r, l39_b]
        gresp = call({"cmd": "generate_batch", "items": g_items, "edit_pts": e_try, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        gouts = gresp["result"]["outputs"]
        cats = {}
        for g in gym:
            ok, _ = _score_item(g, str(gouts.get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
        print(f"  >>> [SKILL GYM {tag}] SCORE={sum(sum(v) for v in cats.values()):2d}/12 | " + " | ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()), flush=True)

        resp = call({
            "cmd": "episode", "seed": "BENCHMRK", "run_id": f"c117_{tag}_benchmrk",
            "edit_pts": e_try, "enable_thinking": True, "max_new_tokens": 1536,
            "max_turns": 500, "stop_on_ante8_win": False,
        }, 1800)
        res = resp["result"]
        print(
            f"  >>> [BENCHMRK {tag}] A{res['final_ante']} blinds={res['blinds_beaten']} won8={res['won_ante8']} "
            f"best={res['best_hand_str']} legal={res['legal_turns']}/{res['total_turns']} term={res['termination_reason']} "
            f"errs={res['error_breakdown']} | {res['total_gen_sec']}s ({res['tok_s']} tok/s)",
            flush=True,
        )
        if res["blinds_beaten"] > best_blinds:
            best_blinds, best_tag, best_epts = res["blinds_beaten"], tag, e_try
            if res.get("txt_path") and Path(res["txt_path"]).exists():
                dst = f"/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c117_best_{tag}_benchmrk.txt"
                shutil.copy2(res["txt_path"], dst)
                print(f"  [COPIED BEST TRANSCRIPT] -> {dst}", flush=True)

    e_dir = call({"cmd": "english_control", "edit_pts": best_epts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)["result"]
    e_thk = call({"cmd": "english_control", "edit_pts": best_epts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)["result"]
    leak = bool(e_dir.get("leak")) or bool(e_thk.get("leak"))
    print(f"  >>> [BEST {best_tag} ENGLISH CONTROL] direct_leak={e_dir.get('leak')} | think_leak={e_thk.get('leak')} | OVERALL_LEAK={leak}", flush=True)
    print(f"\n=== C117 HEAD-4 5/5 SHOP TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
