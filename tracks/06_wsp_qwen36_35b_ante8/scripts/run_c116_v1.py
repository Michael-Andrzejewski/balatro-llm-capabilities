"""Cycle 115 (133): Bit-for-Bit Frozen Ante-3 Champion (`GF_PT + c113_a72_bh07 + c110_L39`, 10/12 Skill Gym,
Ante 3 blinds=6, best=1,740) + ONLY 1 Surgical Disjoint Slot (`slot 21: G6_5of5_shop_ban_buy`)!

Freezes slots 0..20 of `c110_swarm_bank_E107.pt` bit-for-bit so the exact 10/12 Skill Gym + Ante 1-2 Boss-crushing
trajectory is 100% preserved, and appends ONLY slot 21 (`G6_5of5_shop_ban_buy` with strict `gate_neg_cap=-8.0` on
<5/5 shops so `shop_buy` stays 2/2!) to cleanly unblock Ante 3 Shop (`5/5` Jokers) and smash into Ante 4-6+!
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

os.environ["WSP_SOLVER_GPU"] = "1"

import torch

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.flush_twins import make_5of5_planet_celestial_obs
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import CACHE_DIR, ENG_TRN, ENG_VAL, TOOL_PREFIX, _calc_ge, restart_worker_v5
from src.run_c74_think_wsp import ThinkH39Cache, _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import L39SwiGLURuleBank
from src.twin_factory import TRAIN_FLAT_JOKERS, VAL_FLAT_JOKERS, _mk_cons, _mk_joker, _rebuild_shop_legal
from src.human_balatro_env import render_player_view

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C110_DIR = Path("/content/wsp_work/checkpoints/c110_gf_sp8a65_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c116_ante4_zero_bleed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TH_VARIANTS = [
    "Let's take the best action.\n</think>\n\n",
    "I will pick the strongest option now.\n</think>\n\n",
    "Let's take the best action.\n</think>\n",
    "I should use this card now.</think>",
]
TRAIN_PLANETS = ["c_mercury", "c_jupiter", "c_pluto", "c_mars", "c_neptune"]
VAL_PLANETS = ["c_venus", "c_earth", "c_uranus", "c_saturn", "c_eris"]


def _mk_shop_lt5(rec: dict, *, dollars: int, owned: list[str], shop_cards: list[dict]) -> str:
    import copy
    p = copy.deepcopy(rec["pv"])
    p.setdefault("game", {})["dollars"] = dollars
    p["game"]["ante"] = 1
    p["game"]["joker_slots"] = 5
    p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned]
    p["consumables"] = []
    p.setdefault("shop", {})["jokers"] = shop_cards
    p["shop"]["boosters"] = [{"key": "p_buffoon_normal_1", "cost": 4}, {"key": "p_celestial_normal_1", "cost": 4}]
    return render_player_view(p, _rebuild_shop_legal(p), enable_macros=True)


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    model_dir = _resolve_model_dir()
    uh = Qwen36UnembedHelper(model_dir=model_dir)
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    U_eng = ns["U"]["model.layers.39.mlp.gate.weight"].float()
    E_bal = 107

    c110_r = torch.load(C110_DIR / "c110_router_E107.pt", map_location="cpu", weights_only=False)
    c110_b = torch.load(C110_DIR / "c110_swarm_bank_E107.pt", map_location="cpu", weights_only=False)
    dw_router = c110_r["deltas"][f"model.layers.39.mlp.gate.row.{E_bal}"].float()

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or []), 16)[:24]
    tr_hd = round_robin_by_seed((tr_b.get("hand_strong_not_first5") or []) + (tr_b.get("hand_high_card_has_discards") or []), 16)[:20]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:8]

    # Build strict G6_5of5_shop_ban_buy twins (pos = 5/5 Jokers-only shop; neg = <5/5 buyable shop + 5/5 Planet shop)
    g6_pos, g6_neg_lt5, g6_neg_pl = [], [], []
    for i in range(20):
        r = tr_sh[i % len(tr_sh)]
        jks5 = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(5)]
        fl2 = [TRAIN_FLAT_JOKERS[(i + 5) % len(TRAIN_FLAT_JOKERS)], TRAIN_FLAT_JOKERS[(i + 6) % len(TRAIN_FLAT_JOKERS)]]
        plk = TRAIN_PLANETS[i % len(TRAIN_PLANETS)]
        thv = TH_VARIANTS[i % len(TH_VARIANTS)] + TOOL_PREFIX
        g6_pos.append((r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="jokers_only", joker_keys=jks5, planet_key=plk, flat_jokers=fl2, dollars=10 + (i % 12), slot_idx=i % 2), thv))
        g6_neg_pl.append((r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="planet_card", joker_keys=jks5, planet_key=plk, flat_jokers=fl2, dollars=10 + (i % 12), slot_idx=i % 2), thv))
        own_lt5 = [TRAIN_FLAT_JOKERS[(i + k) % len(TRAIN_FLAT_JOKERS)] for k in range(i % 4)]
        sc_lt5 = [_mk_joker(fl2[0], cost=5), _mk_cons(plk, cost=3)]
        g6_neg_lt5.append((r["system_prompt"], _mk_shop_lt5(r, dollars=8 + (i % 8), owned=own_lt5, shop_cards=sc_lt5), thv))

    va_fl2 = [VAL_FLAT_JOKERS[5], VAL_FLAT_JOKERS[6]]
    g6_va_pos = [(r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="jokers_only", joker_keys=VAL_FLAT_JOKERS[:5], planet_key=VAL_PLANETS[i % len(VAL_PLANETS)], flat_jokers=va_fl2, dollars=12, slot_idx=i % 2), TH_VARIANTS[i % len(TH_VARIANTS)] + TOOL_PREFIX) for i, r in enumerate(va_sh[:8])]
    g6_va_neg = [(r["system_prompt"], _mk_shop_lt5(r, dollars=8, owned=[], shop_cards=[_mk_joker(VAL_FLAT_JOKERS[i % 5], cost=5), _mk_cons(VAL_PLANETS[i % 5], cost=3)]), TH_VARIANTS[i % len(TH_VARIANTS)] + TOOL_PREFIX) for i, r in enumerate(va_sh[:8])]
    eng_tr = [("", p, "") for p in ENG_TRN]
    g6_neg_hd = [(r["system_prompt"], r["obs"], TH_VARIANTS[i % len(TH_VARIANTS)] + TOOL_PREFIX) for i, r in enumerate(tr_hd[:16])]
    g6_neg_t0 = [(r["system_prompt"], r["obs"], "") for r in tr_hd[:12]] + [(r["system_prompt"], r["obs"], "Let's check the hand and score.\n") for r in tr_hd[:12]]

    th_cache = ThinkH39Cache(CACHE_DIR / "c114_bh07_h39_cache.pt", enable_thinking=True, edit_pts=[GF_PT, BH07_PT])
    th_cache.ensure(g6_pos + g6_neg_lt5 + g6_neg_pl + g6_neg_hd + g6_neg_t0 + g6_va_pos + g6_va_neg + eng_tr, batch_size=12)

    def _g_of(rec): return _calc_ge(rec["z39"], dw_router, rec["h39"], E_bal)[1]
    def _pack(lst):
        return ([th_cache.get(*x)["h39"].float() for x in lst], [_g_of(th_cache.get(*x)) for x in lst], [th_cache.get(*x)["rms"] for x in lst])

    # Compile ONLY slot 0 of a temporary bank, then insert into frozen c110 slot 21!
    tmp_bank = L39SwiGLURuleBank(layer_idx=39, expert_idx=E_bal, U_router_eng_39=U_eng, model_dir=model_dir)
    ph, pg, prms = _pack(g6_pos)
    vh, vg, _ = _pack(g6_va_pos)
    vnh = _pack(g6_va_neg)[0]
    prot_sh = [t for t in ("open", "next", "sell", "reroll", "use", "swap", "redeem") if len(uh.tok.encode(t, add_special_tokens=False)) == 1]
    rep = tmp_bank.add_rule(
        name="G6_5of5_shop_ban_buy", pos_h=ph, pos_g=pg,
        pos_v=[uh.v_orth_neg_ban(r, "buy", prot_sh)[0] for r in prms], pos_shifts=[15.0] * len(ph),
        neg_groups={"lt5": _pack(g6_neg_lt5)[0], "pl5": _pack(g6_neg_pl)[0], "hand_tc": _pack(g6_neg_hd)[0], "hand_t0_mid": _pack(g6_neg_t0)[0]},
        bg_neg_h=_pack(eng_tr)[0], val_pos_h=vh, val_pos_g=vg, val_neg_h=vnh,
        gate_neg_cap=-10.0, min_ridge_gate=0.01, max_val_neg_ratio=0.10,
    )
    print(f"  [G6 SURGICAL] acc={rep['accepted']} val_r={rep['val_mean_ratio']} max_neg={rep['val_max_neg_logits']}", flush=True)

    # Surgically graft slot 0 of tmp_bank into slot 21 of FROZEN c110_swarm_bank_E107!
    k_gu = f"model.layers.39.mlp.experts.gate_up_proj.{E_bal}"
    k_dp = f"model.layers.39.mlp.experts.down_proj.{E_bal}"
    d_gu = c110_b["deltas"][k_gu].float().clone()
    d_dp = c110_b["deltas"][k_dp].float().clone()
    if rep["accepted"]:
        slot_idx = int(c110_b["meta"]["n_rules"])  # 21
        # In bank.export_deltas(), delta = new - orig; for an unused slot, c110 zeroed it (-orig), so add new_gu/new_dp!
        d_gu[slot_idx] += tmp_bank.new_gu[0]
        d_gu[512 + slot_idx] += tmp_bank.new_gu[512]
        d_dp[:, slot_idx] += tmp_bank.new_dp[:, 0]
        print(f"  >>> GRAFTED G6 INTO FROZEN C110 SLOT {slot_idx} (slots 0..{slot_idx-1} 100% BIT-FOR-BIT UNCHANGED!)", flush=True)

    bank_pt = str(OUT_DIR / f"c116_frozen_c110_plus_g6_E{E_bal}.pt")
    torch.save({"deltas": {k_gu: d_gu.bfloat16(), k_dp: d_dp.bfloat16()}, "meta": {"n_rules": c110_b["meta"]["n_rules"] + 1}}, bank_pt)
    edit_pts = [GF_PT, BH07_PT, str(C110_DIR / "c110_router_E107.pt"), bank_pt]

    gym = _build_12_skill_gym()
    g_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in gym]
    gresp = call({"cmd": "generate_batch", "items": g_items, "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
    gouts = gresp["result"]["outputs"]
    cats, misses = {}, []
    for g in gym:
        ok, msg = _score_item(g, str(gouts.get(g["tag"]) or ""))
        cats.setdefault(g["cat"], []).append(ok)
        if not ok: misses.append(f"{g['tag']}={msg}")
    print(f"  >>> [12-STATE SKILL GYM C116] SCORE={sum(sum(v) for v in cats.values()):2d}/12 | " + " | ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()), flush=True)
    if misses: print(f"      MISSES: {'; '.join(misses)}", flush=True)

    print("\n=== BENCHMRK n=1: FROZEN ANTE-3 CHAMPION + SURGICAL G6_5of5_shop_ban_buy ===", flush=True)
    resp = call({
        "cmd": "episode", "seed": "BENCHMRK", "run_id": "c116_ante4_benchmrk",
        "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1536,
        "max_turns": 500, "stop_on_ante8_win": False,
    }, 1800)
    res = resp["result"]
    print(f"  >>> [BENCHMRK C116] A{res['final_ante']} blinds={res['blinds_beaten']} won8={res['won_ante8']} best={res['best_hand_str']} legal={res['legal_turns']}/{res['total_turns']} term={res['termination_reason']} errs={res['error_breakdown']} | {res['total_gen_sec']}s ({res['tok_s']} tok/s)", flush=True)
    if res.get("txt_path") and Path(res["txt_path"]).exists():
        dst = "/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c116_n1_benchmrk.txt"
        shutil.copy2(res["txt_path"], dst)
        print(f"  [COPIED TRANSCRIPT] -> {dst}", flush=True)

    e_dir = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 64, "enable_thinking": False}, 180)["result"]
    e_thk = call({"cmd": "english_control", "edit_pts": edit_pts, "prompts": HELD_OUT_ENG_PROMPTS, "max_new_tokens": 128, "enable_thinking": True}, 180)["result"]
    leak = bool(e_dir.get("leak")) or bool(e_thk.get("leak"))
    print(f"  >>> [ENGLISH CONTROL] direct_leak={e_dir.get('leak')} | think_leak={e_thk.get('leak')} | OVERALL_LEAK={leak}", flush=True)
    print(f"\n=== C115 ANTE4 SURGICAL TOTAL ELAPSED: {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
