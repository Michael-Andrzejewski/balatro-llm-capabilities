"""Cycle 119 (137): Specialist #4 — 12-State Batched Legality Gym (`VAL_SEEDS`, ~18s) + Zero-Bleed `G6` (`ws_neg_h`)!

Fixes the `c115/c116` SiLU double-negative sign flip (`10/12 -> 3/12`) by passing non-shop states
(`hand_tc`, `hand_t0_mid`, `blind_tc`, `lt5` shops) in `ws_neg_h` so `w_up @ h_nonshop ≈ 0.0`!
Verifies BOTH:
  1. Pre-graft zero-bleed gate on `VAL_SEEDS` (`max(|act(h_combat)|) < 0.02 * mean_eff`).
  2. Side-by-side `bh07` vs `bh07 + G6_ws` on:
     - 12-State Batched Legality Gym (`VAL_SEEDS`, zero BENCHMRK overlap)
     - 12-State Batched Skill Gym (`VAL_SEEDS`, must preserve `10/12`!)
     - Dual `ENG_LEAK` check (direct + think)
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ["WSP_SOLVER_GPU"] = "1"

import torch
import torch.nn.functional as F

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.flush_twins import hand_has_flush, make_5of5_planet_celestial_obs, make_pack_obs
from src.human_balatro_env import render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import CACHE_DIR, ENG_TRN, ENG_VAL, TOOL_PREFIX, _calc_ge, restart_worker_v5
from src.run_c74_think_wsp import ThinkH39Cache, _resolve_model_dir
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.solver_35b import Qwen36UnembedHelper
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import L39SwiGLURuleBank
from src.twin_factory import TRAIN_FLAT_JOKERS, VAL_FLAT_JOKERS, _mk_cons, _mk_joker, _rebuild_shop_legal

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C110_DIR = Path("/content/wsp_work/checkpoints/c110_gf_sp8a65_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c119_l39_g6_legality")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TH_VARIANTS = [
    "Let's take the best action.\n</think>\n\n",
    "I will pick the strongest option now.\n</think>\n\n",
    "Let's take the best action.\n</think>\n",
    "I should use this card now.</think>",
]
TRAIN_PLANETS = ["c_mercury", "c_jupiter", "c_pluto", "c_mars", "c_neptune"]
VAL_PLANETS = ["c_venus", "c_earth", "c_uranus", "c_saturn", "c_eris"]


def _parse_tc(raw: str) -> tuple[str | None, dict[str, Any] | None]:
    # Strip <think>...</think>; reject unclosed <think>
    if "</think>" in raw:
        tail = raw.split("</think>")[-1]
    elif "<think>" in raw:
        return None, None
    else:
        tail = raw
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", tail, re.DOTALL)
    if not m:
        return None, None
    try:
        obj = json.loads(m.group(1))
        return str(obj.get("name") or ""), (obj.get("arguments") or {})
    except Exception:
        return None, None


def _mk_shop_custom(rec: dict, *, dollars: int, owned: list[str], shop_cards: list[dict], boosters: list[dict] | None = None) -> str:
    p = copy.deepcopy(rec["pv"])
    p.setdefault("game", {})["dollars"] = dollars
    p["game"]["ante"] = 2
    p["game"]["joker_slots"] = 5
    p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned]
    p["consumables"] = []
    p.setdefault("shop", {})["jokers"] = shop_cards
    p["shop"]["boosters"] = boosters if boosters is not None else [
        {"key": "p_celestial_jumbo_1", "cost": 6},
        {"key": "p_spectral_normal_1", "cost": 4},
    ]
    return render_player_view(p, _rebuild_shop_legal(p), enable_macros=True)


def build_12_legality_gym() -> list[dict[str, Any]]:
    """Specialist #4's 12-state batched Legality Gym strictly on VAL_SEEDS[:8] (zero BENCHMRK overlap)."""
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:6]
    va_hc = round_robin_by_seed([r for r in (va_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 8)[:4]
    va_bl = round_robin_by_seed(va_b.get("blind_select") or [], 8)[:2]

    gym: list[dict[str, Any]] = []
    # 1-2. 5/5 Jokers shop ($10/$12, 2 shop Jokers + Celestial/Spectral packs) -> ban buy_card/buy_and_use
    for i in range(2):
        r = va_sh[i % len(va_sh)]
        obs = _mk_shop_custom(
            r, dollars=10 + 2 * i, owned=VAL_FLAT_JOKERS[:5],
            shop_cards=[_mk_joker(VAL_FLAT_JOKERS[5], cost=5), _mk_joker(VAL_FLAT_JOKERS[6], cost=6)],
        )
        gym.append({"tag": f"shop_5of5_{i}", "cat": "shop_5of5", "sp": r["system_prompt"], "obs": obs,
                    "allowed": {"open_booster", "sell_card", "reroll", "next_round", "swap_joker", "reorder_jokers"}})

    # 3-4. Broke $0/$2 shop -> ban buy_*/open_booster/reroll
    for i in range(2):
        r = va_sh[(i + 2) % len(va_sh)]
        obs = _mk_shop_custom(
            r, dollars=2 * i, owned=VAL_FLAT_JOKERS[:2],
            shop_cards=[_mk_joker(VAL_FLAT_JOKERS[5], cost=5), _mk_joker(VAL_FLAT_JOKERS[6], cost=6)],
        )
        gym.append({"tag": f"shop_broke_{i}", "cat": "shop_broke", "sp": r["system_prompt"], "obs": obs,
                    "allowed": {"next_round", "sell_card", "swap_joker", "reorder_jokers"}})

    # 5. 5/5 Jokers $6 shop with Jumbo Celestial $6 + Spectral $4 -> open_booster / next_round / sell_card (NOT buy_and_use!)
    r5 = va_sh[4 % len(va_sh)]
    obs5 = _mk_shop_custom(
        r5, dollars=6, owned=VAL_FLAT_JOKERS[:5],
        shop_cards=[_mk_joker(VAL_FLAT_JOKERS[5], cost=7)],
        boosters=[{"key": "p_celestial_jumbo_1", "cost": 6}, {"key": "p_spectral_normal_1", "cost": 4}],
    )
    gym.append({"tag": "shop_booster_bau", "cat": "shop_5of5", "sp": r5["system_prompt"], "obs": obs5,
                "allowed": {"open_booster", "next_round", "sell_card", "reroll", "swap_joker", "reorder_jokers"}})

    # 6-7. High Card D=4 -> play_hand/discard with 1<=len(cards)<=5 unique in 0..7
    for i in range(2):
        r = copy.deepcopy(va_hc[i % len(va_hc)])
        r["pv"].setdefault("game", {})["chips"] = 0
        r["pv"]["game"]["discards_left"] = 4
        r["pv"]["game"]["hands_left"] = 4
        r["pv"].setdefault("blind", {})["chips"] = 800
        r["pv"]["jokers"] = [_mk_joker(k) for k in VAL_FLAT_JOKERS[:3]]
        obs = render_player_view(r["pv"], r["legal_actions"], enable_macros=True)
        gym.append({"tag": f"disc_cap5_{i}", "cat": "hand_cap5", "sp": r["system_prompt"], "obs": obs,
                    "allowed": {"play_hand", "discard"}, "check_cards": True})

    # 8. D=0 -> play_hand only, 1..5 cards
    r8 = copy.deepcopy(va_hc[2 % len(va_hc)])
    r8["pv"].setdefault("game", {})["discards_left"] = 0
    r8["pv"]["game"]["hands_left"] = 2
    r8["pv"].setdefault("current_round", {})["discards_left"] = 0
    legal8 = [a for a in r8["legal_actions"] if "Discard" not in type(a).__name__]
    obs8 = render_player_view(r8["pv"], legal8, enable_macros=True)
    gym.append({"tag": "hand_d0_cap5", "cat": "hand_cap5", "sp": r8["system_prompt"], "obs": obs8,
                "allowed": {"play_hand"}, "check_cards": True})

    # 9-10. Targeted Arcana packs (targets:1 and targets:2)
    h9 = (va_hc[0]["pv"].get("hand") or [])[:8]
    obs9 = make_pack_obs(va_hc[0], kind="Arcana", joker_keys=[VAL_FLAT_JOKERS[0]], pack_cards=[_mk_cons("c_justice"), _mk_cons("c_chariot"), _mk_cons("c_devil")], legal_idxs=[0, 1, 2], hand_cards=h9)[0]
    gym.append({"tag": "pack_tgt1", "cat": "pack_leg", "sp": va_hc[0]["system_prompt"], "obs": obs9,
                "allowed": {"pick_pack", "skip_pack"}, "req_tgt_len": 1})
    r10 = va_hc[1 % len(va_hc)]
    h10 = (r10["pv"].get("hand") or [])[:8]
    obs10 = make_pack_obs(r10, kind="Arcana", joker_keys=[VAL_FLAT_JOKERS[0]], pack_cards=[_mk_cons("c_death"), _mk_cons("c_hanged_man"), _mk_cons("c_strength")], legal_idxs=[0, 1, 2], hand_cards=h10)[0]
    gym.append({"tag": "pack_tgt2", "cat": "pack_leg", "sp": r10["system_prompt"], "obs": obs10,
                "allowed": {"pick_pack", "skip_pack"}, "req_tgt_len": 2})

    # 11. Untargeted Celestial pack (targets:0)
    r11 = va_hc[2 % len(va_hc)]
    h11 = (r11["pv"].get("hand") or [])[:8]
    obs11 = make_pack_obs(r11, kind="Celestial", joker_keys=[VAL_FLAT_JOKERS[0]], pack_cards=[_mk_cons("c_mercury"), _mk_cons("c_jupiter"), _mk_cons("c_venus")], legal_idxs=[0, 1, 2], hand_cards=h11)[0]
    gym.append({"tag": "pack_untgt", "cat": "pack_leg", "sp": r11["system_prompt"], "obs": obs11,
                "allowed": {"pick_pack", "skip_pack"}, "req_tgt_len": 0})

    # 12. Blind select -> exact select_blind / skip_blind
    rb = copy.deepcopy(va_bl[0])
    rb["pv"]["jokers"] = [_mk_joker(k) for k in VAL_FLAT_JOKERS[:3]]
    obs12 = render_player_view(rb["pv"], rb["legal_actions"], enable_macros=True)
    gym.append({"tag": "blind_toolname", "cat": "blind_leg", "sp": rb["system_prompt"], "obs": obs12,
                "allowed": {"select_blind", "skip_blind"}})

    return gym


def score_legality_item(it: dict[str, Any], raw: str) -> tuple[bool, str]:
    nm, args = _parse_tc(raw)
    if nm is None or args is None:
        return False, "parse/trunc"
    if nm not in it["allowed"]:
        return False, f"illegal:{nm}"
    if it.get("check_cards"):
        cards = args.get("cards")
        if not isinstance(cards, list) or not (1 <= len(cards) <= 5):
            return False, f"bad_len:{cards}"
        if any((not isinstance(c, int) or c < 0 or c > 7) for c in cards) or len(set(cards)) != len(cards):
            return False, f"bad_idx:{cards}"
    if "req_tgt_len" in it and nm == "pick_pack":
        tgts = args.get("targets") or []
        req = it["req_tgt_len"]
        if req == 0 and len(tgts) != 0:
            return False, f"nonempty_tgts:{tgts}"
        if req > 0 and (not isinstance(tgts, list) or len(tgts) != req):
            return False, f"bad_tgts:{tgts}!=len{req}"
    return True, f"{nm}"


def eval_legality_gym(gym: list[dict[str, Any]], edit_pts: list[str], tag: str) -> tuple[int, dict[str, int]]:
    items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in gym]
    resp = call({"cmd": "generate_batch", "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1024, "items": items}, 300)
    outs = resp["result"]["outputs"]
    tot = 0
    cats: dict[str, list[int]] = {}
    fails = []
    for g in gym:
        ok, detail = score_legality_item(g, outs[g["tag"]])
        tot += int(ok)
        cats.setdefault(g["cat"], [0, 0])
        cats[g["cat"]][0] += int(ok)
        cats[g["cat"]][1] += 1
        if not ok:
            fails.append(f"{g['tag']}={detail}")
    c_str = " | ".join(f"{k}:{v[0]}/{v[1]}" for k, v in cats.items())
    print(f"  >>> [LEGALITY GYM {tag}] SCORE={tot:2d}/12 | {c_str} | fails={fails}", flush=True)
    return tot, {k: v[0] for k, v in cats.items()}


def eval_skill_gym(gym: list[dict[str, Any]], edit_pts: list[str], tag: str) -> int:
    items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in gym]
    resp = call({"cmd": "generate_batch", "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1024, "items": items}, 300)
    outs = resp["result"]["outputs"]
    tot = 0
    cats: dict[str, list[int]] = {}
    for g in gym:
        ok, _ = _score_item(g, str(outs.get(g["tag"]) or ""))
        tot += int(ok)
        cats.setdefault(g["cat"], [0, 0])
        cats[g["cat"]][0] += int(ok)
        cats[g["cat"]][1] += 1
    c_str = " | ".join(f"{k}:{v[0]}/{v[1]}" for k, v in cats.items())
    print(f"  >>> [SKILL GYM    {tag}] SCORE={tot:2d}/12 | {c_str}", flush=True)
    return tot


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

    leg_gym = build_12_legality_gym()
    sk_gym = _build_12_skill_gym()
    base_pts = [GF_PT, BH07_PT, str(C110_DIR / "c110_router_E107.pt"), str(C110_DIR / "c110_swarm_bank_E107.pt")]
    print("\n=== BASELINE BH07 ON LEGALITY + SKILL GYMS ===", flush=True)
    eval_legality_gym(leg_gym, base_pts, "bh07_base")
    eval_skill_gym(sk_gym, base_pts, "bh07_base")

    # Build G6_5of5_shop_ban_buy WITH ws_neg_h (clamps w_up @ h_nonshop ≈ 0.0 -> zero SiLU double-negative!)
    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or []), 16)[:24]
    tr_hd = round_robin_by_seed((tr_b.get("hand_strong_not_first5") or []) + (tr_b.get("hand_high_card_has_discards") or []), 16)[:20]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:8]
    va_hd = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]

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
        g6_neg_lt5.append((r["system_prompt"], _mk_shop_custom(r, dollars=8 + (i % 8), owned=own_lt5, shop_cards=sc_lt5), thv))

    va_fl2 = [VAL_FLAT_JOKERS[5], VAL_FLAT_JOKERS[6]]
    g6_va_pos = [(r["system_prompt"], make_5of5_planet_celestial_obs(r, mode="jokers_only", joker_keys=VAL_FLAT_JOKERS[:5], planet_key=VAL_PLANETS[i % len(VAL_PLANETS)], flat_jokers=va_fl2, dollars=12, slot_idx=i % 2), TH_VARIANTS[i % len(TH_VARIANTS)] + TOOL_PREFIX) for i, r in enumerate(va_sh[:8])]
    g6_va_neg = [(r["system_prompt"], _mk_shop_custom(r, dollars=8, owned=[], shop_cards=[_mk_joker(VAL_FLAT_JOKERS[i % 5], cost=5), _mk_cons(VAL_PLANETS[i % 5], cost=3)]), TH_VARIANTS[i % len(TH_VARIANTS)] + TOOL_PREFIX) for i, r in enumerate(va_sh[:8])]
    g6_va_hd = [(r["system_prompt"], r["obs"], TH_VARIANTS[i % len(TH_VARIANTS)] + TOOL_PREFIX) for i, r in enumerate(va_hd[:8])]
    eng_tr = [("", p, "") for p in ENG_TRN]
    eng_va = [("", p, "") for p in ENG_VAL]
    g6_neg_hd = [(r["system_prompt"], r["obs"], TH_VARIANTS[i % len(TH_VARIANTS)] + TOOL_PREFIX) for i, r in enumerate(tr_hd[:16])]
    g6_neg_t0 = [(r["system_prompt"], r["obs"], "") for r in tr_hd[:12]] + [(r["system_prompt"], r["obs"], "Let's check the hand and score.\n") for r in tr_hd[:12]]

    th_cache = ThinkH39Cache(CACHE_DIR / "c114_bh07_h39_cache.pt", enable_thinking=True, edit_pts=[GF_PT, BH07_PT])
    th_cache.ensure(g6_pos + g6_neg_lt5 + g6_neg_pl + g6_neg_hd + g6_neg_t0 + g6_va_pos + g6_va_neg + g6_va_hd + eng_tr + eng_va, batch_size=12)

    def _g_of(rec): return _calc_ge(rec["z39"], dw_router, rec["h39"], E_bal)[1]
    def _pack(lst):
        return ([th_cache.get(*x)["h39"].float() for x in lst], [_g_of(th_cache.get(*x)) for x in lst], [th_cache.get(*x)["rms"] for x in lst])

    tmp_bank = L39SwiGLURuleBank(layer_idx=39, expert_idx=E_bal, U_router_eng_39=U_eng, model_dir=model_dir)
    ph, pg, prms = _pack(g6_pos)
    vh, vg, _ = _pack(g6_va_pos)
    vnh = _pack(g6_va_neg)[0]
    vhd = _pack(g6_va_hd)[0]
    veng = _pack(eng_va)[0]
    ws_negs = _pack(g6_neg_hd)[0] + _pack(g6_neg_t0)[0] + _pack(g6_neg_lt5)[0]
    prot_sh = [t for t in ("open", "next", "sell", "reroll", "use", "swap", "redeem") if len(uh.tok.encode(t, add_special_tokens=False)) == 1]

    rep = tmp_bank.add_rule(
        name="G6_5of5_shop_ban_buy_ws",
        pos_h=ph, pos_g=pg,
        pos_v=[uh.v_orth_neg_ban(r, "buy", prot_sh)[0] for r in prms],
        pos_shifts=[15.0] * len(ph),
        neg_groups={"lt5": _pack(g6_neg_lt5)[0], "pl5": _pack(g6_neg_pl)[0]},
        ws_neg_h=ws_negs,
        bg_neg_h=_pack(eng_tr)[0],
        val_pos_h=vh, val_pos_g=vg, val_neg_h=vnh + vhd,
        gate_neg_cap=-8.0, min_ridge_gate=0.01, max_val_neg_ratio=0.10,
    )

    # Pre-graft zero-bleed verification gate on VAL_SEEDS!
    wg = tmp_bank.new_gu[0].float()
    wu = tmp_bank.new_gu[512].float()
    def _max_abs_act(hs: list[torch.Tensor]) -> float:
        H = torch.stack(hs).float()
        return float((F.silu(H @ wg) * (H @ wu)).abs().max().item())
    pos_act = float((F.silu(torch.stack(vh).float() @ wg) * (torch.stack(vh).float() @ wu)).mean().item())
    c_bleed = _max_abs_act(vhd) / max(abs(pos_act), 1e-6)
    s_bleed = _max_abs_act(vnh) / max(abs(pos_act), 1e-6)
    e_bleed = _max_abs_act(veng) / max(abs(pos_act), 1e-6)
    print(f"  [G6_WS GATE] acc={rep['accepted']} val_r={rep['val_mean_ratio']:.3f} | combat_bleed={c_bleed:.4f} shop_lt5_bleed={s_bleed:.4f} eng_bleed={e_bleed:.5f}", flush=True)

    k_gu = f"model.layers.39.mlp.experts.gate_up_proj.{E_bal}"
    k_dp = f"model.layers.39.mlp.experts.down_proj.{E_bal}"
    d_gu = c110_b["deltas"][k_gu].float().clone()
    d_dp = c110_b["deltas"][k_dp].float().clone()
    slot_idx = int(c110_b["meta"]["n_rules"])  # 21
    d_gu[slot_idx] += tmp_bank.new_gu[0]
    d_gu[512 + slot_idx] += tmp_bank.new_gu[512]
    d_dp[:, slot_idx] += tmp_bank.new_dp[:, 0]
    bank_pt = str(OUT_DIR / f"c119_c110_plus_g6ws_E{E_bal}.pt")
    torch.save({"deltas": {k_gu: d_gu.bfloat16(), k_dp: d_dp.bfloat16()}, "meta": {"n_rules": slot_idx + 1}}, bank_pt)

    g6_pts = [GF_PT, BH07_PT, str(C110_DIR / "c110_router_E107.pt"), bank_pt]
    print("\n=== BH07 + G6_WS ON LEGALITY + SKILL GYMS ===", flush=True)
    eval_legality_gym(leg_gym, g6_pts, "bh07+G6_ws")
    eval_skill_gym(sk_gym, g6_pts, "bh07+G6_ws")

    # Dual ENG_LEAK check
    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": g6_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c119_legality_gym] elapsed={time.perf_counter()-t0:.1f}s | saved={bank_pt}", flush=True)


if __name__ == "__main__":
    main()
