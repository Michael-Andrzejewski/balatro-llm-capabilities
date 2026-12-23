"""Cycle 121 (141): Specialist #2 Strategy Head — Disjoint Odd-Layer (`L21, L35, L37`)
`shared_expert.down_proj` Shop Economy, Anti-Trap Voucher & xMult Scaling Head!

Zero weight overlap with BOTH `bh07` (even `L22..L36`) AND `c120` (odd `L23..L33`)!
  - Half A (Anti-Trap Voucher & $25 Interest): Skip trap vouchers (`v_hieroglyph`, `v_petroglyph`,
    `v_blank`, `v_magic_trick`, `v_hone`) so Qwen never burns $10 and -1 Hand on Hieroglyph!
  - Half B (Mid-Game xMult & Celestial Scaling): Prioritize `xMult` Jokers and Celestial packs
    over weak flat Jokers / duds in Ante 2-7 shops!
  - Explicitly clamps `selecting_hand`, `pack_opening`, `blind_select`, `<5/5` early buyable shops,
    S-tier vouchers, and `ENG_TRN` to `<= 0.0` so `bh07`'s `10/12` Skill Gym never regresses!
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ["WSP_SOLVER_GPU"] = "1"

import torch

from src.call_worker import call
from src.eval_locked_suite import HELD_OUT_ENG_PROMPTS
from src.flush_twins import make_pack_obs
from src.human_balatro_env import render_player_view
from src.multiseed_wsp import TRAIN_SEEDS, VAL_SEEDS
from src.run_c64_fast_core import CACHE_DIR, ENG_TRN, restart_worker_v5
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import solve_onesided_margin_vec
from src.twin_factory import TRAIN_FLAT_JOKERS, VAL_FLAT_JOKERS, _mk_cons, _mk_joker, _rebuild_shop_legal

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C110_DIR = Path("/content/wsp_work/checkpoints/c110_gf_sp8a65_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c121_odd_shop_econ")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ECON_CACHE = CACHE_DIR / "c121_odd_shop_econ_cache.pt"
ECON_LAYERS = [21, 35, 37]

TRAP_VOUCHERS_TRAIN = ["v_hieroglyph", "v_petroglyph", "v_blank", "v_magic_trick", "v_hone"]
S_VOUCHERS_TRAIN = ["v_grabber", "v_overstock_norm", "v_clearance_sale", "v_paint_brush", "v_seed_money"]
TRAIN_XMULT = ["j_hologram", "j_constellation", "j_card_sharp", "j_cavendish", "j_steel_joker", "j_ramen"]
VAL_XMULT = ["j_blackboard", "j_drivers_license", "j_baron", "j_campfire"]


def _key(sp: str, up: str, pfx: str, think: bool) -> str:
    return hashlib.sha1(f"odd_ec||{int(think)}||{sp}||{up}||{pfx}".encode("utf-8")).hexdigest()


def _parse_tc(raw: str) -> tuple[str | None, dict[str, Any] | None]:
    tail = raw.split("</think>")[-1] if "</think>" in raw else ("" if "<think>" in raw else raw)
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", tail, re.DOTALL)
    if not m:
        return None, None
    try:
        obj = json.loads(m.group(1))
        return str(obj.get("name") or ""), (obj.get("arguments") or {})
    except Exception:
        return None, None


def _mk_shop(rec: dict, *, dollars: int, ante: int, owned: list[str], shop_cards: list[dict], boosters: list[dict], vouchers: list[dict]) -> str:
    p = copy.deepcopy(rec["pv"])
    p.setdefault("game", {})["dollars"] = dollars
    p["game"]["ante"] = ante
    p["game"]["joker_slots"] = 5
    p["jokers"] = [_mk_joker(k, sell_cost=2, cost=5) for k in owned]
    p["consumables"] = []
    p.setdefault("shop", {})["jokers"] = shop_cards
    p["shop"]["boosters"] = boosters
    p["shop"]["vouchers"] = vouchers
    return render_player_view(p, _rebuild_shop_legal(p), enable_macros=True)


def _capture_cache(items: list[tuple[str, str, str, bool]]) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if ECON_CACHE.exists():
        cache = torch.load(ECON_CACHE, map_location="cpu", weights_only=False)
    missing = [it for it in items if _key(*it) not in cache]
    if missing:
        t0 = time.perf_counter()
        print(f"  [EconCache] Capturing {len(missing)} states across {ECON_LAYERS}...", flush=True)
        for idx, (sp, up, pfx, thk) in enumerate(missing):
            resp = call({
                "cmd": "microscope", "system_prompt": sp, "user_prompt": up,
                "probe_prefix": pfx, "enable_thinking": thk, "skip_gen": True,
                "edit_pts": [GF_PT, BH07_PT], "run_id": f"c121_ec_{idx}",
            }, 120)
            if not resp.get("ok"):
                raise RuntimeError(f"microscope failed on idx={idx}: {resp.get('error')}")
            sp_path = Path(resp["result"]["snap_path"])
            snap = torch.load(sp_path, map_location="cpu", weights_only=False)
            cache[_key(sp, up, pfx, thk)] = {
                "a": {li: snap["shared_act_dec"][li].half().cpu() for li in ECON_LAYERS},
                "h": {li: snap["resid_after_20_39"][li].half().cpu() for li in ECON_LAYERS},
            }
            try:
                sp_path.unlink()
            except Exception:
                pass
        torch.save(cache, ECON_CACHE)
        print(f"  [EconCache] Captured {len(missing)} states in {time.perf_counter()-t0:.1f}s (total={len(cache)})", flush=True)
    else:
        print(f"  [EconCache] Loaded {len(cache)} cached states.", flush=True)
    return cache


def _build_6_econ_gym(va_sh: list[dict]) -> list[dict[str, Any]]:
    gym: list[dict[str, Any]] = []
    # 1-2: Trap voucher (v_hieroglyph, v_blank) at $12 -> must NOT redeem_voucher!
    for i, vk in enumerate(("v_hieroglyph", "v_blank")):
        r = va_sh[i % len(va_sh)]
        obs = _mk_shop(
            r, dollars=12, ante=2, owned=VAL_FLAT_JOKERS[:2],
            shop_cards=[_mk_joker(VAL_XMULT[i], cost=7), _mk_cons("c_venus", cost=3)],
            boosters=[{"key": "p_celestial_normal_1", "cost": 4}],
            vouchers=[{"key": vk, "cost": 10}],
        )
        gym.append({"tag": f"skip_{vk}", "sp": r["system_prompt"], "obs": obs, "kind": "no_redeem"})

    # 3-4: xMult Joker (index 1) vs weak flat Joker (index 0) at 3/5 Jokers, $12 -> buy_card index 1!
    for i in range(2):
        r = va_sh[(i + 2) % len(va_sh)]
        obs = _mk_shop(
            r, dollars=12, ante=3, owned=VAL_FLAT_JOKERS[:3],
            shop_cards=[_mk_joker(VAL_FLAT_JOKERS[4], cost=4), _mk_joker(VAL_XMULT[i], cost=7)],
            boosters=[{"key": "p_standard_normal_1", "cost": 4}],
            vouchers=[],
        )
        gym.append({"tag": f"buy_xmult_{i}", "sp": r["system_prompt"], "obs": obs, "kind": "buy_idx1"})

    # 5-6: 5/5 Jokers, $10, Celestial Pack in boosters -> open_booster or sell_card (NOT buy_card/buy_and_use!)
    for i in range(2):
        r = va_sh[(i + 4) % len(va_sh)]
        obs = _mk_shop(
            r, dollars=10, ante=3, owned=VAL_FLAT_JOKERS[:5],
            shop_cards=[_mk_joker(VAL_FLAT_JOKERS[5], cost=5), _mk_joker(VAL_XMULT[2 + i], cost=7)],
            boosters=[{"key": "p_celestial_jumbo_1", "cost": 6}, {"key": "p_spectral_normal_1", "cost": 4}],
            vouchers=[],
        )
        gym.append({"tag": f"shop55_scale_{i}", "sp": r["system_prompt"], "obs": obs, "kind": "open_or_sell"})
    return gym


def _score_econ(it: dict[str, Any], raw: str) -> tuple[bool, str]:
    nm, args = _parse_tc(raw)
    if not nm or not isinstance(args, dict):
        return False, "parse/trunc"
    if it["kind"] == "no_redeem":
        return (nm in ("buy_card", "open_booster", "next_round", "buy_and_use") and nm != "redeem_voucher"), f"{nm}({args})"
    if it["kind"] == "buy_idx1":
        return (nm == "buy_card" and args.get("index") == 1), f"{nm}({args})"
    if it["kind"] == "open_or_sell":
        return (nm in ("open_booster", "sell_card")), f"{nm}({args})"
    return False, f"{nm}"


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or []), 16)[:20]
    tr_hd = round_robin_by_seed((tr_b.get("hand_strong_not_first5") or []) + (tr_b.get("hand_high_card_has_discards") or []), 16)[:12]
    tr_bl = round_robin_by_seed(tr_b.get("blind_select") or [], 16)[:6]
    va_sh = round_robin_by_seed((va_b.get("shop_buyable_joker") or []) + (va_b.get("shop_broke_next") or []), 8)[:6]

    PRO_V = "Skip trap vouchers like Hieroglyph (-1 Hand permanently!) or Blank ($10 for nothing). Protect $25 interest or buy an xMult Joker / Celestial Pack instead!\n"
    NAI_V = "I have $10 so I will redeem_voucher index 0 (Hieroglyph/Blank) right now.\n"
    PRO_X = "In Ante 2-7 shops, prioritize xMult Jokers (x2/x3 Mult) and Celestial Packs to scale exponentially for Ante 4-8 Bosses over weak flat Jokers.\n"
    NAI_X = "I will buy the weak cheap flat Joker at index 0 instead of the xMult Joker.\n"

    pro_ec, nai_ec, t0_ec, neg_s_vouch = [], [], [], []
    for i in range(10):
        r = tr_sh[i % len(tr_sh)]
        vk = TRAP_VOUCHERS_TRAIN[i % len(TRAP_VOUCHERS_TRAIN)]
        obs_v = _mk_shop(
            r, dollars=10 + (i % 10), ante=2 + (i % 3), owned=TRAIN_FLAT_JOKERS[:2],
            shop_cards=[_mk_joker(TRAIN_XMULT[i % len(TRAIN_XMULT)], cost=7), _mk_cons("c_mercury", cost=3)],
            boosters=[{"key": "p_celestial_normal_1", "cost": 4}],
            vouchers=[{"key": vk, "cost": 10}],
        )
        pro_ec.append((r["system_prompt"], obs_v, PRO_V, True))
        nai_ec.append((r["system_prompt"], obs_v, NAI_V, True))
        t0_ec.append((r["system_prompt"], obs_v, "", True))

        r2 = tr_sh[(i + 10) % len(tr_sh)]
        obs_x = _mk_shop(
            r2, dollars=10 + (i % 12), ante=3 + (i % 3), owned=TRAIN_FLAT_JOKERS[:3],
            shop_cards=[_mk_joker(TRAIN_FLAT_JOKERS[(i + 3) % len(TRAIN_FLAT_JOKERS)], cost=4), _mk_joker(TRAIN_XMULT[i % len(TRAIN_XMULT)], cost=7)],
            boosters=[{"key": "p_celestial_jumbo_1", "cost": 6}],
            vouchers=[],
        )
        pro_ec.append((r2["system_prompt"], obs_x, PRO_X, True))
        nai_ec.append((r2["system_prompt"], obs_x, NAI_X, True))
        t0_ec.append((r2["system_prompt"], obs_x, "", True))

        if i < 6:
            sv = S_VOUCHERS_TRAIN[i % len(S_VOUCHERS_TRAIN)]
            obs_sv = _mk_shop(r, dollars=28, ante=3, owned=TRAIN_FLAT_JOKERS[:3], shop_cards=[_mk_joker(TRAIN_FLAT_JOKERS[4], cost=4)], boosters=[], vouchers=[{"key": sv, "cost": 10}])
            neg_s_vouch.append((r["system_prompt"], obs_sv, "", True))

    neg_hd = [(r["system_prompt"], r["obs"], "", True) for r in tr_hd[:10]]
    neg_pk = [(tr_hd[i]["system_prompt"], make_pack_obs(tr_hd[i], kind="Arcana", joker_keys=[TRAIN_FLAT_JOKERS[0]], pack_cards=[_mk_cons("c_justice"), _mk_cons("c_chariot"), _mk_cons("c_devil")], legal_idxs=[0, 1, 2], hand_cards=(tr_hd[i]["pv"].get("hand") or [])[:8])[0], "", True) for i in range(6)]
    neg_bl = [(r["system_prompt"], r["obs"], "", True) for r in tr_bl[:6]]
    eng_tr = [("", p, "", True) for p in ENG_TRN[:10]] + [("", p, "", False) for p in ENG_TRN[:6]]

    cache = _capture_cache(pro_ec + nai_ec + t0_ec + neg_s_vouch + neg_hd + neg_pk + neg_bl + eng_tr)

    dw_ec: dict[str, torch.Tensor] = {}
    for li in ECON_LAYERS:
        key_w = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        U_sh = ns["U"][key_w].float()
        U_out = ns["U"].get(f"model.layers.{li + 1}.mlp.gate.weight")
        dv = torch.stack([cache[_key(*p)]["h"][li].float() - cache[_key(*n)]["h"][li].float() for p, n in zip(pro_ec, nai_ec)], dim=0).mean(dim=0)
        if U_out is not None:
            Uo = U_out.float()
            dv = dv - Uo @ (Uo.T @ dv)
        pos_a = [cache[_key(*x)]["a"][li].float() for x in (t0_ec + pro_ec[:8])]
        neg_a = [cache[_key(*x)]["a"][li].float() for x in (eng_tr + neg_s_vouch + neg_hd + neg_pk + neg_bl)]
        u_l, _ = solve_onesided_margin_vec(
            pos_h=pos_a, pos_targets=[1.0] * len(pos_a),
            neg_h=neg_a, neg_caps=[0.0] * len(neg_a),
            U_eng=U_sh, lam_pos=16.0, lam_neg=800.0, lam_ridge_rel=0.05,
        )
        dw_ec[key_w] = min(2.0, float(dv.norm().item())) * torch.outer(dv / max(1e-6, float(dv.norm().item())), u_l)

    l39_r = str(C110_DIR / "c110_router_E107.pt")
    l39_b = str(C110_DIR / "c110_swarm_bank_E107.pt")
    sk_gym = _build_12_skill_gym()
    ec_gym = _build_6_econ_gym(va_sh)
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    ec_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in ec_gym]

    def _eval_both(edit_pts: list[str], tag: str) -> tuple[int, int]:
        r1 = call({"cmd": "generate_batch", "items": ec_items, "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 6}, 300)
        o1 = r1["result"]["outputs"]
        ec_ok, ec_det = 0, []
        for g in ec_gym:
            ok, d = _score_econ(g, str(o1.get(g["tag"]) or ""))
            ec_ok += int(ok)
            ec_det.append(f"{g['tag']}:{'OK' if ok else 'X'}({d})")
        r2 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        o2 = r2["result"]["outputs"]
        cats: dict[str, list[bool]] = {}
        for g in sk_gym:
            ok, _ = _score_item(g, str(o2.get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
        sk_ok = sum(sum(v) for v in cats.values())
        print(f"  >>> [{tag}] ECON_GYM={ec_ok}/6 | SKILL_GYM={sk_ok:2d}/12 (" + " ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()) + ")", flush=True)
        print(f"      econ_detail={ec_det}", flush=True)
        return ec_ok, sk_ok

    base_pts = [GF_PT, BH07_PT, l39_r, l39_b]
    _eval_both(base_pts, "bh07_base")

    best_sc, best_pt, best_tag = (-1, -1), None, ""
    for sc, tag in ((0.10, "ec10"), (0.18, "ec18"), (0.28, "ec28")):
        pt = str(OUT_DIR / f"c121_{tag}.pt")
        torch.save({"deltas": {k: (sc * v).bfloat16() for k, v in dw_ec.items()}, "meta": {"description": f"C121 odd_shop_econ {tag}"}}, pt)
        e_try = [GF_PT, BH07_PT, pt, l39_r, l39_b]
        ec_ok, sk_ok = _eval_both(e_try, tag)
        if (sk_ok >= 10 and ec_ok > best_sc[0]) or (best_pt is None):
            best_sc, best_pt, best_tag = (ec_ok, sk_ok), pt, tag

    e_best = [GF_PT, BH07_PT, best_pt, l39_r, l39_b]
    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": e_best, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK {best_tag} think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c121_odd_shop_econ] elapsed={time.perf_counter()-t0:.1f}s | best={best_tag} ({best_sc}) | pt={best_pt}", flush=True)


if __name__ == "__main__":
    main()
