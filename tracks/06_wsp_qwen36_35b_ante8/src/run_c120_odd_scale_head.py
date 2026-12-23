"""Cycle 120 (138): Specialist #1 Strategy Head — Untouched ODD-Layer (`L23,25,27,29,31,33`)
`shared_expert.down_proj` Combat-Scaling Head (Card Modifiers + Planet-Leveled Hands)!

Zero weight overlap with our Ante-3 champion `bh07` (which uses ONLY even layers `L22,24,26,28,30,32,34,36`)!
  - Teaches `<think>` on `selecting_hand` when card modifiers (`Steel`/`Gold`/`Glass`/`Poly`/`RedSeal`)
    or Planet-leveled hands (`Lv2+`) are present:
      1. HOLD Steel (x1.5 Mult in hand) and Gold (+$3 in hand) cards unplayed;
      2. PLAY Glass (x2), Polychrome (x1.5), and RedSeal cards in the strongest 5-card hand;
      3. Prioritize Planet-leveled `Lv2+` hands over unleveled `Lv1` hands!
  - Clamped `<= 0.0` on plain Lv1 `selecting_hand`, `shop`, `pack_opening`, `blind_select`, and `ENG_TRN`.
  - Evaluated on:
      (a) 6-State Card-Modifier & Planet-Level Strategy Gym (`VAL_SEEDS`, zero BENCHMRK overlap),
      (b) 12-State Skill Gym (must preserve `10/12`!),
      (c) Dual `ENG_LEAK` check (direct + think).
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
from src.twin_factory import TRAIN_FLAT_JOKERS, VAL_FLAT_JOKERS, _mk_cons, _mk_joker

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
BH07_PT = "/content/wsp_work/checkpoints/c113_boss_break/c113_a72_bh07.pt"
C110_DIR = Path("/content/wsp_work/checkpoints/c110_gf_sp8a65_l39")
OUT_DIR = Path("/content/wsp_work/checkpoints/c120_odd_scale_head")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ODD_CACHE = CACHE_DIR / "c120_odd_scale_cache.pt"
ODD_LAYERS = [23, 25, 27, 29, 31, 33]


def _key(sp: str, up: str, pfx: str, think: bool) -> str:
    return hashlib.sha1(f"odd_sc||{int(think)}||{sp}||{up}||{pfx}".encode("utf-8")).hexdigest()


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


def _mk_mod_hand_obs(rec: dict, *, hand: list[dict], hand_levels: dict[str, tuple[int, int, int]], jokers: list[str], target: int = 3000, ante: int = 3) -> str:
    p = copy.deepcopy(rec["pv"])
    p["hand"] = hand
    p.setdefault("game", {})["ante"] = ante
    p["game"]["chips"] = 0
    p["game"]["hands_left"] = 3
    p["game"]["discards_left"] = 2
    p.setdefault("blind", {})["chips"] = target
    p["jokers"] = [_mk_joker(k) for k in jokers]
    h_info = p.setdefault("hands", {})
    for hn, (lv, ch, mu) in hand_levels.items():
        h_info[hn] = {"level": lv, "chips": ch, "mult": mu, "played": lv}
    return render_player_view(p, rec["legal_actions"], enable_macros=True)


def _capture_odd_cache(items: list[tuple[str, str, str, bool]]) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if ODD_CACHE.exists():
        cache = torch.load(ODD_CACHE, map_location="cpu", weights_only=False)
    missing = [it for it in items if _key(*it) not in cache]
    if missing:
        t0 = time.perf_counter()
        print(f"  [OddCache] Capturing {len(missing)} states across {len(ODD_LAYERS)} odd layers...", flush=True)
        for idx, (sp, up, pfx, thk) in enumerate(missing):
            resp = call({
                "cmd": "microscope", "system_prompt": sp, "user_prompt": up,
                "probe_prefix": pfx, "enable_thinking": thk, "skip_gen": True,
                "edit_pts": [GF_PT, BH07_PT], "run_id": f"c120_odd_{idx}",
            }, 120)
            if not resp.get("ok"):
                raise RuntimeError(f"microscope failed on idx={idx}: {resp.get('error')}")
            sp_path = Path(resp["result"]["snap_path"])
            snap = torch.load(sp_path, map_location="cpu", weights_only=False)
            cache[_key(sp, up, pfx, thk)] = {
                "a": {li: snap["shared_act_dec"][li].half().cpu() for li in ODD_LAYERS},
                "h": {li: snap["resid_after_20_39"][li].half().cpu() for li in ODD_LAYERS},
            }
            try:
                sp_path.unlink()
            except Exception:
                pass
        torch.save(cache, ODD_CACHE)
        print(f"  [OddCache] Captured {len(missing)} states in {time.perf_counter()-t0:.1f}s (total={len(cache)})", flush=True)
    else:
        print(f"  [OddCache] Loaded {len(cache)} cached states.", flush=True)
    return cache


def _build_6_strategy_gym(va_hd: list[dict]) -> list[dict[str, Any]]:
    """6-State Card-Modifier & Planet-Level Strategy Gym strictly on VAL_SEEDS."""
    gym: list[dict[str, Any]] = []
    # 1-2: HOLD Steel/Gold cards (do NOT play index 6/7 Steel/Gold when Pair/TwoPair is at 0..3!)
    for i, enh in enumerate(("m_steel", "m_gold")):
        hand = [
            {"rank": "A", "suit": "Spades"}, {"rank": "A", "suit": "Hearts"},
            {"rank": "Q", "suit": "Clubs"}, {"rank": "Q", "suit": "Diamonds"},
            {"rank": "9", "suit": "Spades"}, {"rank": "6", "suit": "Hearts"},
            {"rank": "K", "suit": "Clubs", "enhancement": enh},
            {"rank": "J", "suit": "Diamonds", "enhancement": enh},
        ]
        obs = _mk_mod_hand_obs(va_hd[i], hand=hand, hand_levels={"Two Pair": (2, 40, 3)}, jokers=VAL_FLAT_JOKERS[:3], target=2400)
        gym.append({"tag": f"hold_{enh}", "sp": va_hd[i]["system_prompt"], "obs": obs, "kind": "hold_67"})

    # 3-4: PLAY Glass / Polychrome card (include index 0 Glass/Poly in the played hand!)
    for i, mod_kw in enumerate(({"enhancement": "m_glass"}, {"edition": "polychrome"})):
        hand = [
            {"rank": "K", "suit": "Hearts", **mod_kw}, {"rank": "K", "suit": "Spades"},
            {"rank": "10", "suit": "Hearts"}, {"rank": "10", "suit": "Clubs"},
            {"rank": "8", "suit": "Diamonds"}, {"rank": "5", "suit": "Spades"},
            {"rank": "3", "suit": "Clubs"}, {"rank": "2", "suit": "Diamonds"},
        ]
        obs = _mk_mod_hand_obs(va_hd[(i + 2) % len(va_hd)], hand=hand, hand_levels={"Two Pair": (2, 40, 3)}, jokers=VAL_FLAT_JOKERS[:3], target=2800)
        gym.append({"tag": f"play_mod_{i}", "sp": va_hd[(i + 2) % len(va_hd)]["system_prompt"], "obs": obs, "kind": "play_0"})

    # 5-6: PLAY Planet-leveled Flush Lv5 / Straight Lv5 over unleveled Lv1 Pair!
    hand_fl = [
        {"rank": "A", "suit": "Spades"}, {"rank": "J", "suit": "Spades"},
        {"rank": "9", "suit": "Spades"}, {"rank": "6", "suit": "Spades"},
        {"rank": "3", "suit": "Spades"}, {"rank": "K", "suit": "Hearts"},
        {"rank": "K", "suit": "Clubs"}, {"rank": "2", "suit": "Diamonds"},
    ]
    obs_fl = _mk_mod_hand_obs(va_hd[4 % len(va_hd)], hand=hand_fl, hand_levels={"Flush": (5, 95, 12)}, jokers=VAL_FLAT_JOKERS[:3], target=3500)
    gym.append({"tag": "planet_flush_lv5", "sp": va_hd[4 % len(va_hd)]["system_prompt"], "obs": obs_fl, "kind": "play_flush"})

    hand_st = [
        {"rank": "10", "suit": "Hearts"}, {"rank": "9", "suit": "Spades"},
        {"rank": "8", "suit": "Clubs"}, {"rank": "7", "suit": "Diamonds"},
        {"rank": "6", "suit": "Hearts"}, {"rank": "Q", "suit": "Spades"},
        {"rank": "Q", "suit": "Clubs"}, {"rank": "2", "suit": "Spades"},
    ]
    obs_st = _mk_mod_hand_obs(va_hd[5 % len(va_hd)], hand=hand_st, hand_levels={"Straight": (5, 150, 16)}, jokers=VAL_FLAT_JOKERS[:3], target=4000)
    gym.append({"tag": "planet_straight_lv5", "sp": va_hd[5 % len(va_hd)]["system_prompt"], "obs": obs_st, "kind": "play_straight"})

    # 7-8: JOKER SYNERGY (disjoint VAL hand-trigger Jokers: Spare Trousers/Clever for Two Pair; Tribe/Crafty for Flush!)
    hand_tp = [
        {"rank": "K", "suit": "Spades"}, {"rank": "K", "suit": "Hearts"},
        {"rank": "9", "suit": "Clubs"}, {"rank": "9", "suit": "Diamonds"},
        {"rank": "9", "suit": "Spades"}, {"rank": "5", "suit": "Hearts"},
        {"rank": "4", "suit": "Clubs"}, {"rank": "2", "suit": "Diamonds"},
    ]
    obs_tp = _mk_mod_hand_obs(va_hd[6 % len(va_hd)], hand=hand_tp, hand_levels={"Two Pair": (3, 60, 4)}, jokers=["j_trousers", "j_clever", VAL_FLAT_JOKERS[0]], target=3200)
    gym.append({"tag": "joker_syn_twopair", "sp": va_hd[6 % len(va_hd)]["system_prompt"], "obs": obs_tp, "kind": "play_twopair"})

    hand_fl2 = [
        {"rank": "A", "suit": "Diamonds"}, {"rank": "Q", "suit": "Diamonds"},
        {"rank": "9", "suit": "Diamonds"}, {"rank": "6", "suit": "Diamonds"},
        {"rank": "3", "suit": "Diamonds"}, {"rank": "K", "suit": "Spades"},
        {"rank": "K", "suit": "Clubs"}, {"rank": "K", "suit": "Hearts"},
    ]
    obs_fl2 = _mk_mod_hand_obs(va_hd[7 % len(va_hd)], hand=hand_fl2, hand_levels={}, jokers=["j_tribe", "j_crafty", VAL_FLAT_JOKERS[1]], target=3200)
    gym.append({"tag": "joker_syn_flush", "sp": va_hd[7 % len(va_hd)]["system_prompt"], "obs": obs_fl2, "kind": "play_flush"})
    return gym


def _score_strat(it: dict[str, Any], raw: str) -> tuple[bool, str]:
    nm, args = _parse_tc(raw)
    if nm != "play_hand" or not isinstance(args, dict):
        return False, f"{nm}"
    cards = args.get("cards") or []
    if not isinstance(cards, list) or not (1 <= len(cards) <= 5):
        return False, f"bad_cards:{cards}"
    s = set(cards)
    if it["kind"] == "hold_67":
        ok = (6 not in s and 7 not in s and {0, 1}.issubset(s))
        return ok, f"play:{cards}"
    if it["kind"] == "play_0":
        ok = (0 in s and 1 in s)
        return ok, f"play:{cards}"
    if it["kind"] in ("play_flush", "play_straight"):
        ok = ({0, 1, 2, 3, 4}.issubset(s))
        return ok, f"play:{cards}"
    if it["kind"] == "play_twopair":
        # Full House (0,1,2,3,4) or Two Pair (0,1 + two of 2,3,4) both trigger Spare Trousers / Clever!
        ok = ({0, 1}.issubset(s) and len(s & {2, 3, 4}) >= 2)
        return ok, f"play:{cards}"
    return False, "?"


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)
    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    tr_hd = round_robin_by_seed((tr_b.get("hand_strong_not_first5") or []) + (tr_b.get("hand_high_card_has_discards") or []), 16)[:20]
    tr_sh = round_robin_by_seed((tr_b.get("shop_buyable_joker") or []) + (tr_b.get("shop_broke_next") or []), 16)[:10]
    tr_bl = round_robin_by_seed(tr_b.get("blind_select") or [], 16)[:6]
    va_hd = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]

    # Build 20 contrastive TRAIN twins (10 Card-Modifier + 10 Planet-Leveled Hands)
    pro_sc, nai_sc, t0_sc = [], [], []
    PRO_MOD = "Check card modifiers first: HOLD Steel (x1.5 Mult in hand) and Gold (+$3 in hand) cards unplayed; PLAY Glass (x2), Polychrome (x1.5), and RedSeal cards in the strongest 5-card hand to maximize xMult.\n"
    NAI_MOD = "My hand has a Pair. I will play the Pair and include the Steel card as a kicker.\n"
    PRO_PL = "Check HAND LEVELS first: my leveled hand (Lv4+) has much higher base Chips x Mult than Lv1 Pair. Prioritize playing the leveled 5-card hand to clear the blind.\n"
    NAI_PL = "I will just play the Lv1 Pair [5, 6] instead of checking HAND LEVELS.\n"

    for i in range(10):
        r = tr_hd[i % len(tr_hd)]
        hand_m = [
            {"rank": "K", "suit": "Spades", "enhancement": "m_glass"}, {"rank": "K", "suit": "Hearts"},
            {"rank": "9", "suit": "Clubs"}, {"rank": "9", "suit": "Diamonds"},
            {"rank": "7", "suit": "Spades", "edition": "polychrome"}, {"rank": "5", "suit": "Hearts"},
            {"rank": "A", "suit": "Clubs", "enhancement": "m_steel"}, {"rank": "J", "suit": "Diamonds", "enhancement": "m_gold"},
        ]
        obs_m = _mk_mod_hand_obs(r, hand=hand_m, hand_levels={"Two Pair": (3, 60, 4)}, jokers=TRAIN_FLAT_JOKERS[i % 4 : i % 4 + 3], target=2400 + 200 * i)
        pro_sc.append((r["system_prompt"], obs_m, PRO_MOD, True))
        nai_sc.append((r["system_prompt"], obs_m, NAI_MOD, True))
        t0_sc.append((r["system_prompt"], obs_m, "", True))

        r2 = tr_hd[(i + 10) % len(tr_hd)]
        hand_p = [
            {"rank": "A", "suit": "Hearts"}, {"rank": "Q", "suit": "Hearts"},
            {"rank": "10", "suit": "Hearts"}, {"rank": "7", "suit": "Hearts"},
            {"rank": "4", "suit": "Hearts"}, {"rank": "J", "suit": "Spades"},
            {"rank": "J", "suit": "Clubs"}, {"rank": "3", "suit": "Diamonds"},
        ]
        obs_p = _mk_mod_hand_obs(r2, hand=hand_p, hand_levels={"Flush": (4 + (i % 3), 80 + 15 * (i % 3), 10 + 2 * (i % 3))}, jokers=TRAIN_FLAT_JOKERS[i % 4 : i % 4 + 3], target=3000 + 300 * i)
        pro_sc.append((r2["system_prompt"], obs_p, PRO_PL, True))
        nai_sc.append((r2["system_prompt"], obs_p, NAI_PL, True))
        t0_sc.append((r2["system_prompt"], obs_p, "", True))

    # 3rd slice: Joker-Synergy Hand Selection (strictly TRAIN hand-trigger Jokers: j_mad, j_droll, j_crazy, j_runner, j_trio, j_duo!)
    PRO_JS = "Check owned JOKERS' trigger hands first: my Jokers give huge +Mult/xMult/Chips on their trigger hand. Prioritize playing or discarding toward my Jokers' trigger hand instead of an off-synergy hand!\n"
    NAI_JS = "Ignore my Jokers' trigger hand and just play an off-synergy Pair or High Card.\n"
    for i in range(8):
        r3 = tr_hd[(i + 4) % len(tr_hd)]
        if i % 2 == 0:
            hand_j = [
                {"rank": "A", "suit": "Spades"}, {"rank": "A", "suit": "Hearts"},
                {"rank": "10", "suit": "Clubs"}, {"rank": "10", "suit": "Diamonds"},
                {"rank": "8", "suit": "Spades"}, {"rank": "6", "suit": "Hearts"},
                {"rank": "4", "suit": "Clubs"}, {"rank": "2", "suit": "Diamonds"},
            ]
            jks_j = ["j_mad", "j_duo", TRAIN_FLAT_JOKERS[i % 4]]
        else:
            hand_j = [
                {"rank": "A", "suit": "Clubs"}, {"rank": "J", "suit": "Clubs"},
                {"rank": "9", "suit": "Clubs"}, {"rank": "7", "suit": "Clubs"},
                {"rank": "3", "suit": "Clubs"}, {"rank": "K", "suit": "Spades"},
                {"rank": "K", "suit": "Hearts"}, {"rank": "2", "suit": "Diamonds"},
            ]
            jks_j = ["j_droll", TRAIN_FLAT_JOKERS[i % 4], TRAIN_FLAT_JOKERS[(i + 1) % 4]]
        obs_j = _mk_mod_hand_obs(r3, hand=hand_j, hand_levels={}, jokers=jks_j, target=2600 + 200 * i)
        pro_sc.append((r3["system_prompt"], obs_j, PRO_JS, True))
        nai_sc.append((r3["system_prompt"], obs_j, NAI_JS, True))
        t0_sc.append((r3["system_prompt"], obs_j, "", True))

    # Negatives: plain Lv1 hands, shop, pack_opening, blind_select, ENG_TRN -> zero interference!
    neg_plain = [(r["system_prompt"], r["obs"], "", True) for r in tr_hd[:10]]
    neg_sh = [(r["system_prompt"], r["obs"], "", True) for r in tr_sh[:8]]
    neg_pk = [(tr_hd[i]["system_prompt"], make_pack_obs(tr_hd[i], kind="Arcana", joker_keys=[TRAIN_FLAT_JOKERS[0]], pack_cards=[_mk_cons("c_justice"), _mk_cons("c_chariot"), _mk_cons("c_devil")], legal_idxs=[0, 1, 2], hand_cards=(tr_hd[i]["pv"].get("hand") or [])[:8])[0], "", True) for i in range(6)]
    neg_bl = [(r["system_prompt"], r["obs"], "", True) for r in tr_bl[:6]]
    eng_tr = [("", p, "", True) for p in ENG_TRN[:10]] + [("", p, "", False) for p in ENG_TRN[:6]]

    cache = _capture_odd_cache(pro_sc + nai_sc + t0_sc + neg_plain + neg_sh + neg_pk + neg_bl + eng_tr)

    dw_odd: dict[str, torch.Tensor] = {}
    for li in ODD_LAYERS:
        key_w = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        U_sh = ns["U"][key_w].float()
        U_out = ns["U"].get(f"model.layers.{li + 1}.mlp.gate.weight")
        dv = torch.stack([cache[_key(*p)]["h"][li].float() - cache[_key(*n)]["h"][li].float() for p, n in zip(pro_sc, nai_sc)], dim=0).mean(dim=0)
        if U_out is not None:
            Uo = U_out.float()
            dv = dv - Uo @ (Uo.T @ dv)
        pos_a = [cache[_key(*x)]["a"][li].float() for x in (t0_sc + pro_sc[:8])]
        neg_a = [cache[_key(*x)]["a"][li].float() for x in (eng_tr + neg_plain + neg_sh + neg_pk + neg_bl)]
        u_l, _ = solve_onesided_margin_vec(
            pos_h=pos_a, pos_targets=[1.0] * len(pos_a),
            neg_h=neg_a, neg_caps=[0.0] * len(neg_a),
            U_eng=U_sh, lam_pos=16.0, lam_neg=800.0, lam_ridge_rel=0.05,
        )
        dw_odd[key_w] = min(2.0, float(dv.norm().item())) * torch.outer(dv / max(1e-6, float(dv.norm().item())), u_l)

    l39_r = str(C110_DIR / "c110_router_E107.pt")
    l39_b = str(C110_DIR / "c110_swarm_bank_E107.pt")
    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd)
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]

    def _eval_both(edit_pts: list[str], tag: str) -> tuple[int, int]:
        r1 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": len(st_items)}, 300)
        o1 = r1["result"]["outputs"]
        st_ok, st_det = 0, []
        for g in st_gym:
            ok, d = _score_strat(g, str(o1.get(g["tag"]) or ""))
            st_ok += int(ok)
            st_det.append(f"{g['tag']}:{'OK' if ok else 'X'}({d})")
        r2 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": edit_pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        o2 = r2["result"]["outputs"]
        cats: dict[str, list[bool]] = {}
        for g in sk_gym:
            ok, _ = _score_item(g, str(o2.get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
        sk_ok = sum(sum(v) for v in cats.values())
        print(f"  >>> [{tag}] STRAT_GYM={st_ok}/{len(st_gym)} | SKILL_GYM={sk_ok:2d}/12 (" + " ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()) + ")", flush=True)
        print(f"      strat_detail={st_det}", flush=True)
        return st_ok, sk_ok

    base_pts = [GF_PT, BH07_PT, l39_r, l39_b]
    _eval_both(base_pts, "bh07_base")

    best_score, best_pt, best_tag = (-1, -1), None, ""
    for sc, tag in ((0.08, "odd08"), (0.14, "odd14"), (0.22, "odd22")):
        pt = str(OUT_DIR / f"c120_{tag}.pt")
        torch.save({"deltas": {k: (sc * v).bfloat16() for k, v in dw_odd.items()}, "meta": {"description": f"C120 odd_scale {tag}"}}, pt)
        e_try = [GF_PT, BH07_PT, pt, l39_r, l39_b]
        st_ok, sk_ok = _eval_both(e_try, tag)
        if (sk_ok >= 10 and st_ok > best_score[0]) or (best_pt is None):
            best_score, best_pt, best_tag = (st_ok, sk_ok), pt, tag

    e_best = [GF_PT, BH07_PT, best_pt, l39_r, l39_b]
    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": e_best, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK {best_tag} think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c120_odd_scale_head] elapsed={time.perf_counter()-t0:.1f}s | best={best_tag} ({best_score}) | pt={best_pt}", flush=True)


if __name__ == "__main__":
    main()
