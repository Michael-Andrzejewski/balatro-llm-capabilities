"""Cycle 127 (148): Upgraded 8-Layer `bh07_v2` Spine (`L22..L36` `shared_expert.down_proj`, `P_eng`) —
ZERO extra heads, ZERO extra Frobenius budget!

Directly upgrades the EXISTING Combat & Shop Heads inside our Ante-3 champion (`bh07`) using
our exact empirical failure lessons from `c113`, `c118`, and `c125`:
  1. Combat Head upgrade (Specialist #1):
     - Kills Single-Pair Blindness (`Pair of Jacks vs Pair of Sixes` -> combine into Two Pair 4-card hand
       or discard 4 kickers to hunt Full House / Flush / Straight!).
     - Adds Joker-Synergy hand selection + Card Modifiers (hold Steel/Gold, play Glass/Poly) + Planet Lv2+ priority.
  2. Shop Head upgrade (Specialist #2 + #3):
     - Kills Hieroglyph/Blank trap voucher redemptions (`-1 Hand` / `$10 -> $0`).
     - Prioritizes `xMult` Jokers + Celestial Packs + `open_booster` / `sell_card` at `5/5` Jokers.
  3. Preserves exact `bh07` Boss-Debuff Head (`0.20 * (C112_BH35 - C111_A72)`) and `c110_L39_E107`.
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
from src.run_c64_fast_core import CACHE_DIR, ENG_TRN, restart_worker_v5
from src.run_c104_skill_gym import _build_12_skill_gym, _score_item
from src.run_c120_odd_scale_head import _build_6_strategy_gym, _score_strat
from src.state_harvester import harvest_seed_states, round_robin_by_seed
from src.swiglu_rule_bank import solve_onesided_margin_vec

GF_PT = "/content/wsp_work/checkpoints/c96_goodfire_midlayer/c96_goodfire_routers.pt"
C110_DIR = Path("/content/wsp_work/checkpoints/c110_gf_sp8a65_l39")
C111_A72 = Path("/content/wsp_work/checkpoints/c111_sp8_boss/c111_sp8_a72.pt")
C112_BH35 = Path("/content/wsp_work/checkpoints/c112_sp8_boss_head/c112_sp8_a72_bosshead.pt")
OUT_DIR = Path("/content/wsp_work/checkpoints/c127_bh07_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SP8_CACHE = CACHE_DIR / "c109_spine8_cache.pt"
SPINE_LAYERS = [22, 24, 26, 28, 30, 32, 34, 36]

PRO_COMBAT_V2 = [
    "Check remaining chips = Target - Score and scan all 8 cards by rank and suit.\nNever play a single Pair when TWO pairs are in hand: combine all 4 cards into Two Pair, or if D>=1 discard the 4 non-pair kickers to hunt a Full House (40x4) / Flush (35x4) / Straight (30x4).\nAlways play a made 5-card hand (Full House, Flush, Straight) or Joker-trigger hand over a single Pair (strictly <= 5 cards!).\n",
    "Check owned Jokers' trigger hands, HAND LEVELS (Lv2+), and card modifiers first: HOLD Steel (x1.5) and Gold (+$3) in hand; PLAY Glass (x2), Polychrome (x1.5), and RedSeal cards.\nCompute (Base + ScoringCards + JokerChips) * Mult. If I only hold High Card or weak Pair with Discards >= 1, discard 4-5 dead cards (<= 5!) to draw a Flush, Straight, or Full House.\n",
    "Scan hand descending by rank and check Full House, Flush, Straight, Three of a Kind, Two Pair.\nIf two pairs exist, NEVER compare them as single Pairs — play all 4 cards as Two Pair or discard 4 kickers for Full House.\nNever output more than 5 card indices in play_hand or discard.\n",
]

NAIVE_COMBAT_V2 = [
    "The user wants me to play Balatro. I have a pair of Queens and a pair of Eights. Queens is the higher pair, so I should play the single pair of Queens [1, 2].\n",
    "The user is playing Balatro, Red Deck, White Stake.\nI will ignore my Jokers and card modifiers and just play a single Pair or discard 6 cards [0, 1, 2, 3, 4, 5].\n",
    "The player is in selecting_hand. No flush or straight. Playing High Card [0] or a single Pair is the only option right now.\n",
]

PRO_SHOP_V2 = [
    "Shop evaluation: With <5 Jokers, buy strong +Mult or xMult Jokers from SHOP CARDS first.\nSkip trap vouchers like Hieroglyph (-1 Hand permanently!) or Blank ($10 for nothing). Protect $25 interest and prioritize xMult Jokers and Celestial Packs (via open_booster) to scale for Ante 3-8 Boss Blinds.\n",
    "In the shop: if JOKERS is 5/5 (FULL), buy_card on shop Jokers is ILLEGAL — use open_booster on Celestial/Spectral Packs, use held consumables, sell a weak flat Joker for an xMult Joker, or call next_round.\nNever buy Hieroglyph when low on money or scaling.\n",
]

NAIVE_SHOP_V2 = [
    "The user wants me to play Balatro in the shop phase.\nI have $10 so I will redeem_voucher Hieroglyph (-1 Hand) or buy a random weak Joker at index 0.\n",
    "The user is in the shop phase.\nI will call buy_card on a shop Joker even when 5/5 Jokers are full, or skip buying an xMult Joker.\n",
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
        print(f"  [SP8v2Cache] Capturing {len(missing)} new states across {SPINE_LAYERS}...", flush=True)
        for idx, (sp, up, pfx, thk) in enumerate(missing):
            resp = call({
                "cmd": "microscope", "system_prompt": sp, "user_prompt": up,
                "probe_prefix": pfx, "enable_thinking": thk, "skip_gen": True,
                "edit_pts": [GF_PT], "run_id": f"c127_sp8_{idx}",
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
        print(f"  [SP8v2Cache] Captured {len(missing)} states in {time.perf_counter()-t0:.1f}s (total={len(cache)})", flush=True)
    else:
        print(f"  [SP8v2Cache] Loaded {len(cache)} cached states.", flush=True)
    return cache


def main() -> None:
    t0 = time.perf_counter()
    restart_worker_v5()
    ns = torch.load(CACHE_DIR / "eng_nullspace_35b_v2.pt", map_location="cpu", weights_only=False)

    tr_b = harvest_seed_states(TRAIN_SEEDS[:16], max_steps_per_seed=30)
    va_b = harvest_seed_states(VAL_SEEDS[:8], max_steps_per_seed=30)
    tr_hc = round_robin_by_seed([r for r in (tr_b.get("hand_high_card_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:8]
    tr_pr = round_robin_by_seed([r for r in (tr_b.get("hand_pair_has_discards") or []) if hand_has_flush(r["pv"]) is None], 16)[:8]
    tr_sh = round_robin_by_seed(tr_b.get("shop_buyable_joker") or [], 16)[:12]
    tr_bl = round_robin_by_seed(tr_b.get("blind_select") or [], 16)[:6]
    va_hd_all = round_robin_by_seed((va_b.get("hand_strong_not_first5") or []) + (va_b.get("hand_high_card_has_discards") or []), 8)[:8]

    hand_tr = (tr_hc[:7] + tr_pr[:7])[:14]
    pro_c = [(r["system_prompt"], r["obs"], PRO_COMBAT_V2[i % len(PRO_COMBAT_V2)], True) for i, r in enumerate(hand_tr)]
    nai_c = [(r["system_prompt"], r["obs"], NAIVE_COMBAT_V2[i % len(NAIVE_COMBAT_V2)], True) for i, r in enumerate(hand_tr)]
    t0_c = [(r["system_prompt"], r["obs"], "", True) for r in hand_tr[:10]]

    pro_s = [(r["system_prompt"], r["obs"], PRO_SHOP_V2[i % len(PRO_SHOP_V2)], True) for i, r in enumerate(tr_sh[:10])]
    nai_s = [(r["system_prompt"], r["obs"], NAIVE_SHOP_V2[i % len(NAIVE_SHOP_V2)], True) for i, r in enumerate(tr_sh[:10])]
    t0_s = [(r["system_prompt"], r["obs"], "", True) for r in tr_sh[:10]]

    t0_bl = [(r["system_prompt"], r["obs"], "", True) for r in tr_bl[:6]]
    eng_tr = [("", p, "", True) for p in ENG_TRN[:10]] + [("", p, "", False) for p in ENG_TRN[:6]]

    cache = _capture_cache(pro_c + nai_c + t0_c + pro_s + nai_s + t0_s + t0_bl + eng_tr)

    d72 = torch.load(C111_A72, map_location="cpu", weights_only=False)["deltas"]
    dbh = torch.load(C112_BH35, map_location="cpu", weights_only=False)["deltas"]

    base_dws: dict[int, torch.Tensor] = {}
    for li in SPINE_LAYERS:
        key_w = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
        U_sh = ns["U"][key_w].float()
        U_out = ns["U"].get(f"model.layers.{li + 1}.mlp.gate.weight")

        def _proj_out(v: torch.Tensor) -> torch.Tensor:
            if U_out is not None:
                Uo = U_out.float()
                v = v - Uo @ (Uo.T @ v)
            return v

        dv_c = _proj_out(torch.stack([cache[_key(*p)]["h"][li].float() - cache[_key(*n)]["h"][li].float() for p, n in zip(pro_c, nai_c)], dim=0).mean(dim=0))
        u_c, _ = solve_onesided_margin_vec(
            pos_h=[cache[_key(*x)]["a"][li].float() for x in (t0_c + pro_c[:8])], pos_targets=[1.0] * (len(t0_c) + 8),
            neg_h=[cache[_key(*x)]["a"][li].float() for x in (eng_tr + t0_s + t0_bl)], neg_caps=[0.0] * (len(eng_tr) + len(t0_s) + len(t0_bl)),
            U_eng=U_sh, lam_pos=16.0, lam_neg=600.0, lam_ridge_rel=0.05,
        )
        dw_c = min(2.0, float(dv_c.norm().item())) * torch.outer(dv_c / max(1e-6, float(dv_c.norm().item())), u_c)

        dv_s = _proj_out(torch.stack([cache[_key(*p)]["h"][li].float() - cache[_key(*n)]["h"][li].float() for p, n in zip(pro_s, nai_s)], dim=0).mean(dim=0))
        u_s, _ = solve_onesided_margin_vec(
            pos_h=[cache[_key(*x)]["a"][li].float() for x in (t0_s + pro_s[:6])], pos_targets=[1.0] * (len(t0_s) + 6),
            neg_h=[cache[_key(*x)]["a"][li].float() for x in (eng_tr + t0_c + t0_bl)], neg_caps=[0.0] * (len(eng_tr) + len(t0_c) + len(t0_bl)),
            U_eng=U_sh, lam_pos=16.0, lam_neg=600.0, lam_ridge_rel=0.05,
        )
        dw_s = min(2.0, float(dv_s.norm().item())) * torch.outer(dv_s / max(1e-6, float(dv_s.norm().item())), u_s)

        base_dws[li] = (dw_c + 0.8 * dw_s).contiguous()
        print(f"  [SPINE8_V2] L{li:02d} | frob_c={float(dw_c.norm().item()):.3f} frob_s={float(dw_s.norm().item()):.3f}", flush=True)

    l39_r = str(C110_DIR / "c110_router_E107.pt")
    l39_b = str(C110_DIR / "c110_swarm_bank_E107.pt")
    sk_gym = _build_12_skill_gym()
    st_gym = _build_6_strategy_gym(va_hd_all)
    sk_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in sk_gym]
    st_items = [{"id": g["tag"], "system_prompt": g["sp"], "user_prompt": g["obs"]} for g in st_gym]

    best_tot, best_tag, best_pts = -1, "", None
    for alpha in (0.65, 0.72):
        tag = f"v2_a{int(alpha*100)}"
        sp_pt = str(OUT_DIR / f"c127_{tag}_bh07.pt")
        deltas = {}
        for li in SPINE_LAYERS:
            kw = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
            bh_delta = 0.20 * (dbh[kw].float() - d72[kw].float())
            deltas[kw] = (alpha * base_dws[li] + bh_delta).bfloat16()
        torch.save({"deltas": deltas, "meta": {"description": f"C127 bh07_v2 {tag}"}}, sp_pt)
        pts = [GF_PT, sp_pt, l39_r, l39_b]
        r1 = call({"cmd": "generate_batch", "items": sk_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 12}, 300)
        o1 = r1["result"]["outputs"]
        cats = {}
        for g in sk_gym:
            ok, _ = _score_item(g, str(o1.get(g["tag"]) or ""))
            cats.setdefault(g["cat"], []).append(ok)
        sk_ok = sum(sum(v) for v in cats.values())
        r2 = call({"cmd": "generate_batch", "items": st_items, "edit_pts": pts, "enable_thinking": True, "max_new_tokens": 1024, "batch_size": 8}, 300)
        o2 = r2["result"]["outputs"]
        st_ok = sum(int(_score_strat(g, str(o2.get(g["tag"]) or ""))[0]) for g in st_gym)
        print(f"  >>> [{tag}] SKILL_GYM={sk_ok:2d}/12 (" + " ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in cats.items()) + f") | STRAT_GYM={st_ok}/{len(st_gym)}", flush=True)
        if sk_ok + st_ok > best_tot:
            best_tot, best_tag, best_pts = sk_ok + st_ok, tag, pts

    print(f"\n=== CANONICAL BENCHMRK ON WINNER: {best_tag} (tot={best_tot}/20) ===", flush=True)
    ep = call({"cmd": "episode", "seed": "BENCHMRK", "run_id": f"c127_{best_tag}_benchmrk", "edit_pts": best_pts, "enable_thinking": True, "max_new_tokens": 1536, "max_turns": 500, "stop_on_ante8_win": False}, 1500)["result"]
    print(f"  >>> [BENCHMRK {best_tag}] A{ep['final_ante']} blinds={ep['blinds_beaten']} won8={ep['won_ante8']} best={ep['best_hand_str']} legal={ep['legal_turns']}/{ep['total_turns']} term={ep['termination_reason']} errs={ep['error_breakdown']} | {ep['total_gen_sec']}s ({ep['tok_s']} tok/s)", flush=True)
    if ep.get("txt_path") and Path(ep["txt_path"]).exists():
        dst = f"/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/workspace/c127_{best_tag}_benchmrk.txt"
        shutil.copy2(ep["txt_path"], dst)
        print(f"  [COPIED TRANSCRIPT] -> {dst}", flush=True)

    for thk in (False, True):
        r_e = call({"cmd": "english_control", "edit_pts": best_pts, "prompts": HELD_OUT_ENG_PROMPTS, "enable_thinking": thk, "max_new_tokens": 64 if not thk else 128}, 180)
        print(f"  [ENG_LEAK {best_tag} think={thk}] leak={r_e['result'].get('leak')}", flush=True)
    print(f"\n[DONE c127_bh07_v2] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
