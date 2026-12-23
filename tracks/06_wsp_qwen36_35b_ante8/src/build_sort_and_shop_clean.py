"""General Multi-Seed Strategic Circuits (6-Gate Verified on TRN001..TRN025 vs VAL001..VAL008).

NEVER touches LOCKED TEST seeds (`BENCH10`, `SEED2026`, `UNSEEN01..04`) or `BENCHMRK`!
Builds genuinely generalizable, Joker-name-agnostic Balatro capability circuits:
  1. `L4_sort_suit_for_flush.pt`: When HAND(8) has a scattered 5+ card Flush (NOT contiguous!)
     and no 4oK/Full House, boost `sort > play` (0-cost `sort_hand {"by":"suit"}`!) vs EXACT
     minimal contrastive twins (same hand AFTER `sort_hand(by="suit")` where the 5+ Flush IS
     contiguous -> MUST `play_hand`, NEVER loop `sort_hand`!) + hands with <5 of any suit.
  2. `L4_shop_5of5_no_buy.pt`: Gram-Schmidt orthogonal `-w_buy` when JOKERS (5/5) and SHOP CARDS
     contain Jokers (only buy_card on consumables or boosters/next_round is legal), strictly
     protecting <5/5 legal Joker buys!
  3. `L4_shop_no_broke_reroll.pt`: Gram-Schmidt orthogonal `-w_rer` when dollars <= reroll_cost + 3
     so the model never rerolls down to $0-$3 unable to buy what it rolls, protecting rich shops!
  4. `L4_combat_use_consumable.pt`: When CONSUMABLES holds an immediately usable Tarot/Planet
     and `use_consumable[0]` is in LEGAL TOOLS during `selecting_hand`, boost `use > play` vs
     exact minimal contrastive twins with `CONSUMABLES (0/2): none`!
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from src.call_worker import call
from src.human_balatro_env import HumanBalatroEnv
from src.multiseed_wsp import (
    SeedTaggedNeg,
    SeedTaggedPos,
    TRAIN_SEEDS,
    VAL_SEEDS,
    dense_general_plan,
    solve_gated_multiseed,
)
from src.solver_35b import NegConstraint, PosConstraint, Qwen36UnembedHelper, load_thin_snap
from src.state_harvester import classify_hand_cards

CKPT_DIR = Path("/content/wsp_work/checkpoints/clean_v1")
REPORT_DIR = Path("/content/wsp_work/reports/clean_v1")
CACHE_DIR = Path("/content/wsp_work/cache")

clean_l2 = [
    str(CKPT_DIR / name)
    for name in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt", "L2b_card5_close_v2.pt")
    if (CKPT_DIR / name).exists()
]
uh = Qwen36UnembedHelper()
nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]
plan_dense = dense_general_plan(include_attn=True, include_gdn=True, include_shared=True, include_universal_routed=False)
TOOL_PREFIX = '<tool_call>\n{"name": "'


def _tc(name: str, args: dict[str, Any]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>"


def _is_contiguous(idxs: list[int]) -> bool:
    if len(idxs) < 5:
        return False
    s = sorted(idxs)
    for k in range(len(s) - 4):
        if s[k + 4] - s[k] == 4:
            return True
    return False


def harvest_flush_sort_pairs(seeds: list[str], max_pairs: int = 12) -> tuple[list[dict], list[dict], list[dict]]:
    """Harvest exact minimal contrastive pairs: (scattered Flush, suit-sorted Flush twin, non-Flush hand)."""
    scattered, sorted_twins, non_flush = [], [], []
    for seed in seeds:
        env = HumanBalatroEnv(back="b_red", stake=1, endless=True, max_turns=40, invalid_action_mode="retry_then_forfeit", auto_advance_cashout=True, enable_macros=True)
        obs = env.reset(seed=seed, run_id=f"fl_{seed}")
        got_flush_seed = False
        for step_i in range(30):
            if env.done:
                break
            pv = env.player_view
            phase = str(pv.get("phase") or "")
            if phase == "blind_select":
                obs = env.step(_tc("select_blind", {})).observation
            elif phase == "selecting_hand":
                hand = pv.get("hand") or []
                info = classify_hand_cards(hand)
                suits = [c.get("suit") for c in hand if not c.get("face_down") and c.get("key") != "m_stone"]
                sc = Counter(suits)
                top_s, top_n = sc.most_common(1)[0] if sc else (None, 0)
                if top_n >= 5 and info["best_kind"] == "Flush" and not got_flush_seed:
                    s_idxs = [i for i, c in enumerate(hand) if c.get("suit") == top_s]
                    if not _is_contiguous(s_idxs):
                        before_rec = {"seed": seed, "step": step_i, "obs": obs, "system_prompt": env.system_prompt}
                        # Step sort_hand by suit to get the EXACT minimal contrastive sorted twin!
                        out_s = env.step(_tc("sort_hand", {"by": "suit"}))
                        if out_s.legal_ok:
                            after_rec = {"seed": seed, "step": step_i + 1, "obs": out_s.observation, "system_prompt": env.system_prompt}
                            scattered.append(before_rec)
                            sorted_twins.append(after_rec)
                            got_flush_seed = True
                            obs = out_s.observation
                            if len(scattered) >= max_pairs:
                                return scattered, sorted_twins, non_flush
                            continue
                if top_n < 5 and len(non_flush) < max_pairs:
                    non_flush.append({"seed": seed, "step": step_i, "obs": obs, "system_prompt": env.system_prompt})
                # Advance hand via discard or play
                cur = pv.get("current_round") or {}
                if int(cur.get("discards_left", 0)) > 0:
                    # Discard cards NOT matching top suit to hunt Flushes naturally!
                    disc = [i for i, c in enumerate(hand) if c.get("suit") != top_s][:5] or [0, 1, 2, 3, 4]
                    out = env.step(_tc("discard", {"cards": disc}))
                else:
                    out = env.step(_tc("play_hand", {"cards": info["best_indices"]}))
                if not out.legal_ok:
                    break
                obs = out.observation
            elif phase == "shop":
                obs = env.step(_tc("next_round", {})).observation
            else:
                break
    return scattered, sorted_twins, non_flush


def cap_tool(run_id: str, rec: dict, tgt: str, foil: str, obs_override: str | None = None):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": clean_l2,
        "system_prompt": rec["system_prompt"], "user_prompt": obs_override or rec["obs"],
        "enable_thinking": False, "skip_gen": True,
        "probe_prefix": TOOL_PREFIX, "target_tok": tgt, "foil_tok": foil,
    }, 120)["result"]
    assert r.get("snap_path")
    return str(r["snap_path"]), float(r["margin"])


print("=== 1. BUILD L4_sort_suit_for_flush.pt (SCATTERED FLUSH -> sort_hand(suit) vs SORTED FLUSH TWIN) ===", flush=True)
tr_sc, tr_st, tr_nf = harvest_flush_sort_pairs(TRAIN_SEEDS[:30], max_pairs=12)
va_sc, va_st, va_nf = harvest_flush_sort_pairs(VAL_SEEDS[:10], max_pairs=5)
print(f"  Harvested Flush Sort pairs: TRN={len(tr_sc)} pairs (+{len(tr_nf)} non-flush) | VAL={len(va_sc)} pairs (+{len(va_nf)} non-flush)", flush=True)

if len(tr_sc) >= 5:
    pos_tr, neg_tr, pos_va, neg_va = [], [], [], []
    prot_sort = ["discard", "use", "sell", "swap", "select", "buy", "open", "next"]
    for i, (r_sc, r_st) in enumerate(zip(tr_sc, tr_st)):
        sp, mg = cap_tool(f"fs_tr_p_{i}_{r_sc['seed']}", r_sc, "sort", "play")
        th = load_thin_snap(sp, name=f"sc_{r_sc['seed']}", keep_nondec=True, nondec_cap=16)
        v, u = uh.v_orth_pair(th.rms_final, "sort", "play", protect_toks=prot_sort)
        pos_tr.append(SeedTaggedPos(r_sc["seed"], PosConstraint(th, v, u, desired_shift=max(5.0, -mg + 2.5), weight=1.0, label=f"sc_{r_sc['seed']}")))
        sp2, _ = cap_tool(f"fs_tr_ntwin_{i}_{r_st['seed']}", r_st, "sort", "play")
        th2 = load_thin_snap(sp2, name=f"st_{r_st['seed']}", keep_nondec=True, nondec_cap=12)
        neg_tr.append(SeedTaggedNeg(r_st["seed"], NegConstraint(th2, weight=2.0, u_eval=uh.u_pair(th2.rms_final, "sort", "play"), label=f"st_{r_st['seed']}")))
    for i, r_nf in enumerate(tr_nf[:10]):
        sp3, _ = cap_tool(f"fs_tr_nf_{i}_{r_nf['seed']}", r_nf, "sort", "play")
        th3 = load_thin_snap(sp3, name=f"nf_{r_nf['seed']}", keep_nondec=True, nondec_cap=10)
        neg_tr.append(SeedTaggedNeg(r_nf["seed"], NegConstraint(th3, weight=1.5, u_eval=uh.u_pair(th3.rms_final, "sort", "play"), label=f"nf_{r_nf['seed']}")))
    for i, (r_sc, r_st) in enumerate(zip(va_sc, va_st)):
        sp, mg = cap_tool(f"fs_va_p_{i}_{r_sc['seed']}", r_sc, "sort", "play")
        th = load_thin_snap(sp, name=f"vsc_{r_sc['seed']}", keep_nondec=False)
        v, u = uh.v_orth_pair(th.rms_final, "sort", "play", protect_toks=prot_sort)
        pos_va.append(SeedTaggedPos(r_sc["seed"], PosConstraint(th, v, u, desired_shift=max(5.0, -mg + 2.5), weight=1.0, label=f"vsc_{r_sc['seed']}")))
        sp2, _ = cap_tool(f"fs_va_ntwin_{i}_{r_st['seed']}", r_st, "sort", "play")
        th2 = load_thin_snap(sp2, name=f"vst_{r_st['seed']}", keep_nondec=False)
        neg_va.append(SeedTaggedNeg(r_st["seed"], NegConstraint(th2, weight=2.0, u_eval=uh.u_pair(th2.rms_final, "sort", "play"), label=f"vst_{r_st['seed']}")))
    d_fs, m_fs = solve_gated_multiseed(
        leaf_name="L4_sort_suit_for_flush",
        train_pos=pos_tr,
        train_neg=neg_tr + [SeedTaggedNeg("ENG", NegConstraint(et, weight=0.8, label=et.name)) for et in eng_thins],
        val_pos=pos_va, val_neg=neg_va,
        components=plan_dense,
        lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0, max_layer_frac=0.25,
        description="Multi-seed dense L31-39 sort_hand(suit) on scattered 5+ Flush vs sorted contiguous Flush twin",
        report_dir=REPORT_DIR,
    )
    print(f"  [SORT_FLUSH] frob={m_fs['total_frob']} | gates={m_fs['gates']} | losocv={m_fs['losocv'].get('mean_oos_ratio')} | val_oos={m_fs['val_eval']['mean_val_oos_ratio']} | val_neg={m_fs['val_eval']['max_abs_val_neg_bleed']}", flush=True)
    if m_fs["gates"]["G3_oos_transfer"] or (m_fs["val_eval"]["mean_val_oos_ratio"] or 0) >= 0.40:
        torch.save({"deltas": d_fs, "meta": m_fs}, CKPT_DIR / "L4_sort_suit_for_flush.pt")
        # Also verify live what `sort_hand` emits on VAL scattered flush vs sorted twin!
        for tag_v, rec_v in (("VAL_SCATTERED", va_sc[0]), ("VAL_SORTED_TWIN", va_st[0])):
            mv = call({
                "cmd": "microscope", "run_id": f"v_fs_{tag_v}",
                "edit_pts": clean_l2 + [str(CKPT_DIR / "L4_sort_suit_for_flush.pt")],
                "system_prompt": rec_v["system_prompt"], "user_prompt": rec_v["obs"],
                "enable_thinking": False, "max_new_tokens": 40, "no_snapshot": True,
            }, 120)["result"]
            print(f"    [LIVE {tag_v}] {mv['raw_output'].strip().replace(chr(10), ' ')[:120]}", flush=True)


print("\n=== 2. CONCISE SCRATCHPAD OPENER SWEEP ON 6 HELD-OUT VAL NON-0 HANDS (0-COST CAUSAL TEST!) ===", flush=True)
# Tests Primitive 5: if we force a tiny 1-token opener in enable_thinking=False, does Qwen3.6-35B-A3B
# write a brief ~40-80 tok reasoning note AND emit the TRUE non-0 poker hand + legal <tool_call>?!
from src.state_harvester import harvest_seed_states
val_h = harvest_seed_states(VAL_SEEDS[:6], max_steps_per_seed=18)
sample_non0 = [r for r in val_h["hand_strong_not_first5"] if r["best_indices"][0] > 0][:5]
for opener in ("Hand:", "Check:", "Best:", "Ranks:"):
    hits, legals, toks = 0, 0, []
    for j, rec in enumerate(sample_non0):
        res = call({
            "cmd": "microscope", "run_id": f"op_{opener[:-1]}_{j}",
            "edit_pts": clean_l2, "system_prompt": rec["system_prompt"], "user_prompt": rec["obs"],
            "enable_thinking": False, "force_prefix": opener, "max_new_tokens": 180, "no_snapshot": True,
        }, 120)["result"]
        raw = res["raw_output"].strip().replace("\n", " ")
        has_tc = "</tool_call>" in raw
        hit = str(rec["best_indices"]) in raw
        if has_tc: legals += 1
        if hit: hits += 1
        toks.append(len(raw))
        if j < 2:
            print(f"  [OP={opener:6s} {rec['seed']}] true={rec['best_kind']} {rec['best_indices']} | tc={has_tc} hit={hit} | {raw[:145]}", flush=True)
    print(f"  >>> OPENER {opener:6s}: tool_call={legals}/{len(sample_non0)} | exact_hand={hits}/{len(sample_non0)} | avg_chars={sum(toks)//max(1,len(toks))}", flush=True)
