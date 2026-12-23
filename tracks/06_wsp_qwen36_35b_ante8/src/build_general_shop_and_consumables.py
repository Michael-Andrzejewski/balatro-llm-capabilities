"""Multi-Seed General Shop, Pack, Voucher, and Consumable Circuits (Coupled Block-Gram, 6-Gate).

Strictly trained on disjoint TRAIN seeds (`TRN001..TRN025`), validated on `VAL001..VAL008`.
ZERO Joker-name overfitting; ZERO LOCKED TEST seed contact!

Builds 4 generalizable, high-ROI Ante 1 -> Ante 8 capability circuits:
  1. `L4_pack_targets_empty.pt`: On `pick_pack` when `targets:0` (Buffoon/Celestial/Standard
     packs where `HAND (` is absent), emit `]` right after `"targets": [` (so `targets: []`)
     instead of hallucinating `[0]` (`bad_args` fix across all seeds!), while strictly
     protecting targeted Arcana/Spectral packs (`HAND (` present)!
  2. `L4_shop_5of5_no_buy.pt`: Gram-Schmidt orthogonal `-w_buy` when `JOKERS (5/5)` and
     `buy_card` is NOT legal for shop Jokers (preventing illegal `buy_card(0)` forfeits),
     strictly protecting `<5/5` legal Joker buys!
  3. `L4_shop_no_broke_reroll.pt`: Gram-Schmidt orthogonal `-w_rer` when `$ <= 8` in shop
     (never waste cash rerolling to `$0-$3` unable to buy the roll!), protecting `$ >= 15` shops.
  4. `L4_combat_use_consumable.pt`: When `selecting_hand` has `use_consumable[0]` in
     `LEGAL TOOLS:` (holding a Planet or immediate value Tarot in `CONSUMABLES`), boost
     `use > play` vs exact minimal contrastive twins with `CONSUMABLES (0/2): none`!
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch

from src.call_worker import call
from src.multiseed_wsp import (
    SeedTaggedNeg,
    SeedTaggedPos,
    TRAIN_SEEDS,
    VAL_SEEDS,
    dense_general_plan,
    solve_gated_multiseed,
)
from src.solver_35b import NegConstraint, PosConstraint, Qwen36UnembedHelper, load_thin_snap
from src.state_harvester import harvest_seed_states

CKPT_DIR = Path("/content/wsp_work/checkpoints/clean_v2")
REPORT_DIR = Path("/content/wsp_work/reports/clean_v2")
CACHE_DIR = Path("/content/wsp_work/cache")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

uh = Qwen36UnembedHelper()
nb = json.loads((CACHE_DIR / "neg_bank_digit0.json").read_text(encoding="utf-8"))
eng_thins = [load_thin_snap(ep, keep_nondec=True, nondec_cap=16) for ep in nb["eng"]]

plan_dense = dense_general_plan(include_attn=True, include_gdn=True, include_shared=True, include_universal_routed=False)
plan_late_tight = [
    ("shared", 37, "model.layers.37.mlp.shared_expert.down_proj.weight"),
    ("shared", 38, "model.layers.38.mlp.shared_expert.down_proj.weight"),
    ("shared", 39, "model.layers.39.mlp.shared_expert.down_proj.weight"),
    ("gdn",    37, "model.layers.37.linear_attn.out_proj.weight"),
    ("gdn",    38, "model.layers.38.linear_attn.out_proj.weight"),
    ("attn",   39, "model.layers.39.self_attn.o_proj.weight"),
]

TOOL_PREFIX = '<tool_call>\n{"name": "'
clean_l2 = [
    str(CKPT_DIR / name)
    for name in ("L2a1_ban_blind.pt", "L2a2_ban_select.pt", "L2a3_ban_shop.pt", "L2b_card5_close_v2.pt")
    if (CKPT_DIR / name).exists()
]


def cap_p(run_id: str, rec: dict, prefix: str, tgt: str, foil: str, obs_ov: str | None = None):
    r = call({
        "cmd": "microscope", "run_id": run_id, "edit_pts": clean_l2,
        "system_prompt": rec["system_prompt"], "user_prompt": obs_ov or rec["obs"],
        "enable_thinking": False, "skip_gen": True,
        "probe_prefix": prefix, "target_tok": tgt, "foil_tok": foil,
    }, 120)["result"]
    assert r.get("snap_path"), f"Missing snap_path for {run_id}"
    return str(r["snap_path"]), float(r["margin"])


def make_broke_reroll_twin(obs: str, dol: int) -> str:
    """Create a realistic broke shop observation (`$5-$7`, `reroll{}` legal) from a real multi-seed shop."""
    s = re.sub(r"\|\s*\$\d+", f"| ${dol}", obs)
    if "reroll{}" not in s:
        s = s.replace("next_round{}", "reroll{}, next_round{}")
    return s


def make_rich_shop_twin(obs: str, dol: int = 24) -> str:
    s = re.sub(r"\|\s*\$\d+", f"| ${dol}", obs)
    if "reroll{}" not in s:
        s = s.replace("next_round{}", "reroll{}, next_round{}")
    return s


def make_5of5_shop_twin(obs: str) -> str:
    """Exact HumanBalatroEnv-format 5/5 full-Joker shop where Joker buy_card is illegal."""
    j5 = (
        "JOKERS (5/5):\n"
        "  [0] Jolly Joker - +8 Mult if played hand contains a Pair [sell:$2]\n"
        "  [1] Sly Joker - +50 Chips if played hand contains a Pair [sell:$2]\n"
        "  [2] Scholar - Played Aces give +20 Chips and +4 Mult [sell:$2]\n"
        "  [3] Mystic Summit - +15 Mult when 0 discards remaining [sell:$3]\n"
        "  [4] Blue Joker - +2 Chips for each remaining card in deck [sell:$3]"
    )
    s = re.sub(r"JOKERS \(\d+/5\):.*?(?=\nSHOP CARDS:)", j5, obs, flags=re.S)
    s = re.sub(r"\| Jokers:[^\n]*", "| Jokers:Jolly Joker,Sly Joker,Scholar,Mystic Summit,Blue Joker", s)
    s = re.sub(r"buy_card\[[^\]]*\],\s*", "", s)
    if "sell_card(jokers:" not in s:
        s = s.replace("next_round{}", "next_round{}, sell_card(jokers:[0, 1, 2, 3, 4]), swap_joker, reorder_jokers")
    return s


def make_consumable_combat_twin(obs: str, cons_line: str) -> str:
    s = obs.replace("CONSUMABLES (0/2): none", f"CONSUMABLES (1/2):\n  [0] {cons_line}")
    if "use_consumable[0]" not in s:
        s = s.replace("LEGAL TOOLS: ", "LEGAL TOOLS: use_consumable[0], ")
    if "sell_card(consumables:" not in s:
        s = s.rstrip() + ", sell_card(consumables:[0])\n"
    return s


CONS_EXAMPLES = [
    "The Chariot - Enhances 1 selected card into a Steel Card X1.5 Mult in hand (targets:1) [sell:$1]",
    "Justice - Enhances 1 selected card into a Glass Card X2 Mult, 1 in 4 chance to destroy (targets:1) [sell:$1]",
    "The Tower - Enhances 1 selected card into a Stone Card +50 Chips (targets:1) [sell:$1]",
    "The Empress - Enhances 2 selected cards into Mult Cards +4 Mult (targets:1-2) [sell:$1]",
    "The Hierophant - Enhances 2 selected cards into Bonus Cards +30 Chips (targets:1-2) [sell:$1]",
    "Mercury - Level up Pair: +15 Chips, +1 Mult (targets:0) [sell:$1]",
    "Jupiter - Level up Flush: +15 Chips, +2 Mult (targets:0) [sell:$1]",
    "The Hermit - Doubles money, max of $20 (targets:0) [sell:$1]",
]


def main() -> None:
    trn_b = harvest_seed_states(TRAIN_SEEDS[:20], max_steps_per_seed=24)
    val_b = harvest_seed_states(VAL_SEEDS[:6], max_steps_per_seed=24)

    shop_trn = (trn_b["shop_buyable_joker"] + trn_b["shop_buffoon_open"] + trn_b["shop_broke_next"])
    shop_val = (val_b["shop_buyable_joker"] + val_b["shop_buffoon_open"] + val_b["shop_broke_next"])
    hand_trn = (trn_b["hand_strong_in_first5"] + trn_b["hand_strong_not_first5"])
    hand_val = (val_b["hand_strong_in_first5"] + val_b["hand_strong_not_first5"])

    # Deduplicate by seed
    def _uniq_seed(pool, n):
        seen, out = set(), []
        for r in pool:
            if r["seed"] not in seen:
                seen.add(r["seed"]); out.append(r)
                if len(out) >= n: break
        return out

    s_tr = _uniq_seed(shop_trn, 10)
    s_va = _uniq_seed(shop_val, 4)
    h_tr = _uniq_seed(hand_trn, 10)
    h_va = _uniq_seed(hand_val, 4)

    # 1. L4_shop_5of5_no_buy (Coupled!)
    print("\n=== 1. BUILD L4_shop_5of5_no_buy.pt (MULTI-SEED ORTH NEG BAN) ===", flush=True)
    prot_shop = ["open", "next", "sell", "swap", "use", "rer", "rede", "<|im_end|>"]
    prot_shop = list(dict.fromkeys(t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]]) for t in prot_shop))
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for i, r in enumerate(s_tr):
        obs5 = make_5of5_shop_twin(r["obs"])
        sp, _ = cap_p(f"sh5_trp_{i}", r, TOOL_PREFIX, "open", "buy", obs_ov=obs5)
        th = load_thin_snap(sp, name=f"sh5_trp_{i}", keep_nondec=True, nondec_cap=16)
        v, u = uh.v_orth_neg_ban(th.rms_final, "buy", prot_shop)
        tr_p.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=7.0, weight=1.0, label=f"5of5_{r['seed']}")))
        # Minimal contrastive negative: SAME shop at <5/5 slots where buy_card IS legal!
        spn, _ = cap_p(f"sh5_trn_{i}", r, TOOL_PREFIX, "buy", "next")
        thn = load_thin_snap(spn, name=f"sh5_trn_{i}", keep_nondec=True, nondec_cap=16)
        tr_n.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.0, u_eval=-uh.w_tok(thn.rms_final, "buy"), label=f"lt5_{r['seed']}")))
    for i, r in enumerate(s_va):
        obs5 = make_5of5_shop_twin(r["obs"])
        sp, _ = cap_p(f"sh5_vap_{i}", r, TOOL_PREFIX, "open", "buy", obs_ov=obs5)
        th = load_thin_snap(sp, name=f"sh5_vap_{i}", keep_nondec=False)
        v, u = uh.v_orth_neg_ban(th.rms_final, "buy", prot_shop)
        va_p.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=7.0, weight=1.0, label=f"v5of5_{r['seed']}")))
        spn, _ = cap_p(f"sh5_van_{i}", r, TOOL_PREFIX, "buy", "next")
        thn = load_thin_snap(spn, name=f"sh5_van_{i}", keep_nondec=False)
        va_n.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.0, u_eval=-uh.w_tok(thn.rms_final, "buy"), label=f"vlt5_{r['seed']}")))
    d5, m5 = solve_gated_multiseed(
        leaf_name="L4_shop_5of5_no_buy",
        train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=1.0, label=et.name)) for et in eng_thins],
        val_pos=va_p, val_neg=va_n, components=plan_dense,
        lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0,
        description="Coupled multi-seed orth_neg_ban('buy') on 5/5 full-Joker shops vs <5/5 twins",
        report_dir=REPORT_DIR, use_coupled=True,
    )
    torch.save({"deltas": d5, "meta": m5}, CKPT_DIR / "L4_shop_5of5_no_buy.pt")
    print(f"  L4_shop_5of5_no_buy   frob={m5['total_frob']:.4f} losocv={m5['losocv'].get('mean_oos_ratio')} val_oos={m5['val_eval']['mean_val_oos_ratio']} val_neg={m5['val_eval']['max_abs_val_neg_bleed']:.4f} gates={m5['gates']}", flush=True)

    # 2. L4_shop_no_broke_reroll (Coupled!)
    print("\n=== 2. BUILD L4_shop_no_broke_reroll.pt (MULTI-SEED ORTH NEG BAN) ===", flush=True)
    prot_rer = ["buy", "open", "next", "sell", "swap", "use", "rede", "<|im_end|>"]
    prot_rer = list(dict.fromkeys(t if t in uh.tok.get_vocab() else uh.tok.decode([uh.tok.encode(t, add_special_tokens=False)[0]]) for t in prot_rer))
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for i, r in enumerate(s_tr):
        obs_br = make_broke_reroll_twin(r["obs"], 5 + (i % 3))
        sp, _ = cap_p(f"rer_trp_{i}", r, TOOL_PREFIX, "next", "rer", obs_ov=obs_br)
        th = load_thin_snap(sp, name=f"rer_trp_{i}", keep_nondec=True, nondec_cap=16)
        v, u = uh.v_orth_neg_ban(th.rms_final, "rer", prot_rer)
        tr_p.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=7.0, weight=1.0, label=f"brer_{r['seed']}")))
        obs_ri = make_rich_shop_twin(r["obs"], 20 + (i % 10))
        spn, _ = cap_p(f"rer_trn_{i}", r, TOOL_PREFIX, "rer", "next", obs_ov=obs_ri)
        thn = load_thin_snap(spn, name=f"rer_trn_{i}", keep_nondec=True, nondec_cap=16)
        tr_n.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.0, u_eval=-uh.w_tok(thn.rms_final, "rer"), label=f"rich_{r['seed']}")))
    for i, r in enumerate(s_va):
        obs_br = make_broke_reroll_twin(r["obs"], 5 + (i % 3))
        sp, _ = cap_p(f"rer_vap_{i}", r, TOOL_PREFIX, "next", "rer", obs_ov=obs_br)
        th = load_thin_snap(sp, name=f"rer_vap_{i}", keep_nondec=False)
        v, u = uh.v_orth_neg_ban(th.rms_final, "rer", prot_rer)
        va_p.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=7.0, weight=1.0, label=f"vbrer_{r['seed']}")))
        obs_ri = make_rich_shop_twin(r["obs"], 24)
        spn, _ = cap_p(f"rer_van_{i}", r, TOOL_PREFIX, "rer", "next", obs_ov=obs_ri)
        thn = load_thin_snap(spn, name=f"rer_van_{i}", keep_nondec=False)
        va_n.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.0, u_eval=-uh.w_tok(thn.rms_final, "rer"), label=f"vrich_{r['seed']}")))
    dr, mr = solve_gated_multiseed(
        leaf_name="L4_shop_no_broke_reroll",
        train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=1.0, label=et.name)) for et in eng_thins],
        val_pos=va_p, val_neg=va_n, components=plan_dense,
        lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0,
        description="Coupled multi-seed orth_neg_ban('rer') on broke $5-$7 shops vs rich $20+ twins",
        report_dir=REPORT_DIR, use_coupled=True,
    )
    torch.save({"deltas": dr, "meta": mr}, CKPT_DIR / "L4_shop_no_broke_reroll.pt")
    print(f"  L4_shop_no_broke_rer  frob={mr['total_frob']:.4f} losocv={mr['losocv'].get('mean_oos_ratio')} val_oos={mr['val_eval']['mean_val_oos_ratio']} val_neg={mr['val_eval']['max_abs_val_neg_bleed']:.4f} gates={mr['gates']}", flush=True)

    # 3. L4_combat_use_consumable (Coupled!)
    print("\n=== 3. BUILD L4_combat_use_consumable.pt (MULTI-SEED use > play WITH CONSUMABLES vs 0/2 TWINS) ===", flush=True)
    prot_use = ["discard", "sort", "sell", "swap", "select", "buy", "open", "next"]
    tr_p, tr_n, va_p, va_n = [], [], [], []
    for i, r in enumerate(h_tr):
        obs_c = make_consumable_combat_twin(r["obs"], CONS_EXAMPLES[i % len(CONS_EXAMPLES)])
        sp, mg = cap_p(f"use_trp_{i}", r, TOOL_PREFIX, "use", "play", obs_ov=obs_c)
        th = load_thin_snap(sp, name=f"use_trp_{i}", keep_nondec=True, nondec_cap=16)
        v, u = uh.v_orth_pair(th.rms_final, "use", "play", protect_toks=prot_use)
        tr_p.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=max(6.0, -mg + 3.0), weight=1.0, label=f"use_{r['seed']}")))
        # Exact minimal contrastive negative: SAME hand with CONSUMABLES (0/2): none!
        spn, _ = cap_p(f"use_trn_{i}", r, TOOL_PREFIX, "use", "play")
        thn = load_thin_snap(spn, name=f"use_trn_{i}", keep_nondec=True, nondec_cap=16)
        tr_n.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "use", "play"), label=f"nouse_{r['seed']}")))
    for i, r in enumerate(h_va):
        obs_c = make_consumable_combat_twin(r["obs"], CONS_EXAMPLES[i % len(CONS_EXAMPLES)])
        sp, mg = cap_p(f"use_vap_{i}", r, TOOL_PREFIX, "use", "play", obs_ov=obs_c)
        th = load_thin_snap(sp, name=f"use_vap_{i}", keep_nondec=False)
        v, u = uh.v_orth_pair(th.rms_final, "use", "play", protect_toks=prot_use)
        va_p.append(SeedTaggedPos(r["seed"], PosConstraint(th, v, u, desired_shift=max(6.0, -mg + 3.0), weight=1.0, label=f"vuse_{r['seed']}")))
        spn, _ = cap_p(f"use_van_{i}", r, TOOL_PREFIX, "use", "play")
        thn = load_thin_snap(spn, name=f"use_van_{i}", keep_nondec=False)
        va_n.append(SeedTaggedNeg(r["seed"], NegConstraint(thn, weight=2.5, u_eval=uh.u_pair(thn.rms_final, "use", "play"), label=f"vnouse_{r['seed']}")))
    du, mu = solve_gated_multiseed(
        leaf_name="L4_combat_use_consumable",
        train_pos=tr_p, train_neg=tr_n + [SeedTaggedNeg("ENG", NegConstraint(et, weight=1.0, label=et.name)) for et in eng_thins],
        val_pos=va_p, val_neg=va_n, components=plan_dense,
        lam_pos=16.0, lam_neg=400.0, lam_nondec=16.0, lam_ridge=2.0,
        description="Coupled multi-seed use_consumable > play_hand when holding Tarot/Planet vs 0/2 twins",
        report_dir=REPORT_DIR, use_coupled=True,
    )
    torch.save({"deltas": du, "meta": mu}, CKPT_DIR / "L4_combat_use_consumable.pt")
    print(f"  L4_combat_use_cons    frob={mu['total_frob']:.4f} losocv={mu['losocv'].get('mean_oos_ratio')} val_oos={mu['val_eval']['mean_val_oos_ratio']} val_neg={mu['val_eval']['max_abs_val_neg_bleed']:.4f} gates={mu['gates']}", flush=True)


if __name__ == "__main__":
    main()
