"""Static weight, embedding, gate, and synthetic item-valuation analysis of Ambition-exp12.

Strictly read-only with respect to balatro-bot and jackdaw.
Outputs JSON artifacts to exp12_analysis/.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BALATRO_BOT_ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-bot")
sys.path.insert(0, str(BALATRO_BOT_ROOT))

from jackdaw.engine.data import load as jd_load
from jackdaw.env.observation import center_key_id
from src.action_pack import BLIND_KEY_TO_ID, HAND_ORDER
from src.evaluate import load_model_from_checkpoint

CKPT_PATH = BALATRO_BOT_ROOT / "runs" / "exp12_ambition_v84_huber_splitadv_40M" / "best_winrate.pt"
OUT_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\exp12_analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ACTION_TYPE_NAMES = [
    "PlayHand",          # 0
    "Discard",           # 1
    "SelectBlind",       # 2
    "SkipBlind",         # 3
    "CashOut",           # 4
    "NextRound",         # 5
    "Reroll",            # 6
    "SortHand",          # 7 (or unused)
    "BuyCard",           # 8
    "SellJoker",         # 9
    "SellConsumable",    # 10
    "UseConsumable",     # 11
    "RedeemVoucher",     # 12
    "OpenBooster",       # 13
    "PickPackCard",      # 14
    "SwapJokersLeft",    # 15
    "SwapJokersRight",   # 16
    "SwapHandLeft",      # 17
    "SwapHandRight",     # 18
    "SkipPack",          # 19
    "SelectPackTarget",  # 20 (or unused)
    "Unused21",          # 21
    "BuyAndUse",         # 22
    "SwapBuyJoker",      # 23
]


def get_subset_feature_names(cfg) -> list[str]:
    names = []
    # hand_oh (12)
    for h in HAND_ORDER:
        names.append(f"hand_oh:{h}")
    # sel_hl (4): level, log_chips, log_mult, played
    names.extend(["sel_hl:level", "sel_hl:log_chips", "sel_hl:log_mult", "sel_hl:played"])
    # sel_flags (12)
    names.extend([
        "sel:count", "sel:rank_sum", "sel:is_face", "sel:debuffed", "sel:face_down",
        "sel:in_best", "sel:has_enh", "sel:has_ed", "sel:has_seal", "sel:gold_enh",
        "sel:blue_seal", "sel:purple_seal",
    ])
    # held_flags_sub (5): count, is_face, has_enh, gold_enh, blue_seal
    names.extend(["held:count", "held:is_face", "held:has_enh", "held:gold_enh", "held:blue_seal"])
    # extra_parts base (13)
    names.extend([
        "log_est_score", "score_vs_best", "score_vs_blind",
        "sel_glass", "sel_poly", "held_steel",
        "held_max_suit", "held_max_rank", "held_num_pairs",
        "held_straight_prox", "held_kings", "held_queens", "has_sel",
    ])
    if cfg.use_joker_score_feats:
        names.extend(["log_tot_est", "margin_rem", "will_clear", "log_jxm"])
    if cfg.use_round_state:
        names.extend(["hand_played_round", "boss_forbids", "card_sharp_active"])
    if cfg.use_endless_feats:
        names.extend([
            "sel_king", "sel_queen", "sel_red_seal", "sel_steel", "sel_glass_gold",
            "sel_junk", "death_pol", "log2_baron", "log2_play_retrig", "held_rs_kings",
        ])
    return names


def build_center_id_map():
    centers = jd_load("centers")
    cid_to_info = {}
    for key, c in centers.items():
        cid = center_key_id(key)
        if cid > 0:
            cid_to_info[cid] = {
                "key": key,
                "name": c.get("name", key),
                "set": c.get("set", "Unknown"),
                "rarity": c.get("rarity", 0),
                "cost": float(c.get("cost", 0) or 0),
                "kind": c.get("kind", ""),
                "config": c.get("config", {}) if isinstance(c.get("config"), dict) else {},
            }
    return cid_to_info


@torch.no_grad()
def synthetic_shop_and_joker_probes(model, cid_to_info, device):
    """Probe every Joker, Voucher, Tarot, Planet, Spectral, and Booster through exp12
    using clean controlled Shop states to measure:
      - Shop BuyCard / RedeemVoucher / OpenBooster / BuyAndUse logit vs NextRound logit
      - Owned Joker SellJoker logit vs NextRound logit & Value delta ΔV(s)
    """
    # Construct a canonical mid-game Shop state (Ante 3, $25, 2 basic jokers or 0 jokers)
    def make_base_shop_obs(ante=3, dollars=25.0, n_jokers=0):
        obs = torch.zeros((1, 614), dtype=torch.float32, device=device)
        # global[0..5]: phase one-hot -> phase 3 = Shop
        obs[0, 3] = 1.0
        obs[0, 10] = ante / 8.0
        obs[0, 11] = min(dollars / 100.0, 1.0)
        obs[0, 12] = math.log2(dollars + 1.0) / 10.0
        obs[0, 14] = 4.0 / 4.0  # hands
        obs[0, 15] = 3.0 / 4.0  # discards
        obs[0, 16] = 8.0 / 10.0 # hand size
        obs[0, 17] = 5.0 / 10.0 # joker limit
        obs[0, 26] = 1.0 / 30.0 # generic boss
        # Base hand levels (all level 1)
        for h_idx in range(12):
            base = 30 + h_idx * 5
            obs[0, base + 0] = 1.0 / 10.0
            obs[0, base + 1] = math.log2(20.0)
            obs[0, base + 2] = math.log2(3.0)
        # entity_counts: [hand=0, joker=n_jokers, cons=0, shop=1, pack=0]
        obs[0, 609 + 1] = float(n_jokers)
        obs[0, 609 + 3] = 1.0
        return obs

    def pack_act(atype: int, ent: int = 0, low: int = 0) -> int:
        return (1 << 23) | ((atype & 0x3F) << 17) | (((ent + 1) & 0x1F) << 12) | (low & 0xFFF)

    df_zero = torch.zeros((1, 18), dtype=torch.float32, device=device)
    df_zero[0, 6] = 52.0 / 60.0
    df_zero[0, 0] = 4.0 / 52.0
    df_zero[0, 1] = 4.0 / 52.0
    df_zero[0, 8] = 12.0 / 52.0
    rp_zero = torch.zeros((1, 12), dtype=torch.float32, device=device)

    # Baseline V(s) with 0 jokers and empty shop
    base_obs_empty = make_base_shop_obs(ante=3, dollars=25.0, n_jokers=0)
    base_obs_empty[0, 609 + 3] = 0.0
    act_nr = torch.tensor([[pack_act(5)]], dtype=torch.int32, device=device)
    _, v_base_0j = model(base_obs_empty, act_nr, round_played=rp_zero, deck_feats=df_zero)
    v_base_0j = float(v_base_0j.item())

    # 1. Probe all Jokers (both as Shop item to Buy, and as Owned Joker for V(s) & Sell logit)
    joker_results = []
    other_results = {"Voucher": [], "Tarot": [], "Planet": [], "Spectral": [], "Booster": []}

    for cid, info in sorted(cid_to_info.items()):
        iset = info["set"]
        cost = info["cost"]
        cfg = info["config"]

        if iset == "Joker":
            # A) Shop Buy probe (at Ante 2 $20 and Ante 5 $30, 0 jokers)
            buy_margins = []
            for ante_v, dol_v in [(2, 20.0), (5, 30.0)]:
                obs = make_base_shop_obs(ante=ante_v, dollars=dol_v, n_jokers=0)
                # Shop slot 0 at offset 444, width 9: [cid/299, cost/20, is_joker, is_cons, is_vouch, edition, is_pack, ...]
                s0 = 444
                obs[0, s0 + 0] = cid / 299.0
                obs[0, s0 + 1] = cost / 20.0
                obs[0, s0 + 2] = 1.0  # joker
                acts = torch.tensor([[pack_act(8, 0), pack_act(5), pack_act(6)]], dtype=torch.int32, device=device)
                logits, _ = model(obs, acts, round_played=rp_zero, deck_feats=df_zero)
                buy_margins.append(float(logits[0, 0] - logits[0, 1]))  # BuyCard(0) - NextRound

            # B) Owned Joker probe (slot 0, Ante 3, $25) -> measure ΔV(s) and SellJoker - NextRound
            obs_own = make_base_shop_obs(ante=3, dollars=25.0, n_jokers=1)
            obs_own[0, 609 + 3] = 0.0  # empty shop
            j0 = 355
            obs_own[0, j0 + 0] = cid / 299.0
            obs_own[0, j0 + 1] = max(1.0, cost / 2.0) / 20.0  # sell value
            # Set printed base ability values if present
            chips_v = float(cfg.get("t_chips", 0) or cfg.get("chips", 0) or 0)
            mult_v = float(cfg.get("t_mult", 0) or cfg.get("mult", 0) or 0)
            xm_v = float(cfg.get("Xmult", 0) or cfg.get("x_mult", 0) or cfg.get("h_x_mult", 0) or 1.0)
            if xm_v < 1.0:
                xm_v = 1.0
            obs_own[0, j0 + 10] = math.log2(max(mult_v, 0.0) + 1.0)
            obs_own[0, j0 + 11] = xm_v
            obs_own[0, j0 + 12] = math.log2(max(chips_v, 0.0) + 1.0)

            acts_own = torch.tensor([[pack_act(9, 0), pack_act(5)]], dtype=torch.int32, device=device)
            logits_own, v_own = model(obs_own, acts_own, round_played=rp_zero, deck_feats=df_zero)
            sell_margin = float(logits_own[0, 0] - logits_own[0, 1])  # SellJoker(0) - NextRound (more negative = keep!)
            delta_v = float(v_own.item()) - v_base_0j

            joker_results.append({
                "cid": cid,
                "key": info["key"],
                "name": info["name"],
                "rarity": info["rarity"],
                "cost": cost,
                "buy_margin_a2": round(buy_margins[0], 4),
                "buy_margin_a5": round(buy_margins[1], 4),
                "buy_margin_avg": round(0.5 * (buy_margins[0] + buy_margins[1]), 4),
                "keep_margin": round(-sell_margin, 4),  # higher = more strongly kept
                "delta_v": round(delta_v, 4),
            })

        elif iset in other_results:
            obs = make_base_shop_obs(ante=3, dollars=25.0, n_jokers=2)
            s0 = 444
            obs[0, s0 + 0] = cid / 299.0
            obs[0, s0 + 1] = cost / 20.0
            if iset == "Voucher":
                obs[0, s0 + 4] = 1.0
                atype = 12  # RedeemVoucher
            elif iset == "Booster":
                obs[0, s0 + 6] = 1.0
                atype = 13  # OpenBooster
            else:
                obs[0, s0 + 3] = 1.0
                atype = 22 if iset == "Planet" else 8  # BuyAndUse for Planet, BuyCard for Tarot/Spectral
            acts = torch.tensor([[pack_act(atype, 0), pack_act(5)]], dtype=torch.int32, device=device)
            logits, _ = model(obs, acts, round_played=rp_zero, deck_feats=df_zero)
            margin = float(logits[0, 0] - logits[0, 1])
            other_results[iset].append({
                "cid": cid,
                "key": info["key"],
                "name": info["name"],
                "cost": cost,
                "buy_margin": round(margin, 4),
            })

    # 2. Probe all Boss Blinds for V(s) impact in BlindSelect & SelectingHand
    blinds = jd_load("blinds")
    boss_results = []
    # Canonical Ante 5 BlindSelect state with 3 jokers
    obs_bs = make_base_shop_obs(ante=5, dollars=25.0, n_jokers=2)
    obs_bs[0, 3] = 0.0
    obs_bs[0, 0] = 1.0  # BlindSelect
    obs_bs[0, 9] = 1.0  # Boss blind slot
    obs_bs[0, 609 + 3] = 0.0
    act_sel = torch.tensor([[pack_act(2)]], dtype=torch.int32, device=device)
    for bkey, bid in sorted(BLIND_KEY_TO_ID.items(), key=lambda x: x[1]):
        binfo = blinds.get(bkey, {})
        if not binfo.get("boss"):
            continue
        obs_b = obs_bs.clone()
        obs_b[0, 26] = bid / 30.0
        _, vb = model(obs_b, act_sel, round_played=rp_zero, deck_feats=df_zero)
        boss_results.append({
            "bid": bid,
            "key": bkey,
            "name": binfo.get("name", bkey),
            "v_est": round(float(vb.item()), 4),
        })
    mean_boss_v = np.mean([r["v_est"] for r in boss_results])
    for r in boss_results:
        r["v_vs_mean"] = round(r["v_est"] - float(mean_boss_v), 4)
    boss_results.sort(key=lambda x: x["v_vs_mean"])

    joker_results.sort(key=lambda x: x["buy_margin_avg"], reverse=True)
    for k in other_results:
        other_results[k].sort(key=lambda x: x["buy_margin"], reverse=True)

    return joker_results, other_results, boss_results


def analyze_weights(model, cid_to_info):
    total_params = sum(p.numel() for p in model.parameters())
    module_params = {
        name: sum(p.numel() for p in mod.parameters())
        for name, mod in model.named_children()
    }

    # 1. Action-type biases
    act_biases = {}
    if model.act_type_bias is not None:
        w = model.act_type_bias.weight.detach().cpu().numpy().reshape(-1)
        for i, val in enumerate(w):
            name = ACTION_TYPE_NAMES[i] if i < len(ACTION_TYPE_NAMES) else f"Act{i}"
            act_biases[name] = round(float(val), 4)

    # 2. Type gates L2 norms & PlayHand vs Discard effective sub_to_act linear sensitivity
    # Compute effective input sensitivity of each subset feature on PlayHand (0) vs Discard (1) vs UseCons (11)
    sub_names = get_subset_feature_names(model.cfg)
    W_sub = model.sub_to_act.weight.detach().cpu()  # (Da, F)
    # Approximate linear direction to logit via act_hidden[1].weight and act_out.weight
    # (exact for linear path; we also report L2 norm of gated column W_sub[:, f] * gate[atype])
    W_h = model.act_hidden[1].weight.detach().cpu()  # (Da//2, Da)
    W_o = model.act_out.weight.detach().cpu()        # (1, Da//2)
    linear_dir = (W_o @ W_h).squeeze(0)              # (Da,)

    sub_importance = {}
    for atype_idx, atype_name in [(0, "PlayHand"), (1, "Discard"), (11, "UseConsumable"), (14, "PickPackCard")]:
        gate = model.type_sub_gate.weight[atype_idx].detach().cpu()  # (Da,)
        gated_W = W_sub * gate.unsqueeze(1)  # (Da, F)
        col_norms = gated_W.norm(dim=0).numpy()
        signed_proj = (linear_dir @ gated_W).numpy()
        rows = []
        for idx, fname in enumerate(sub_names):
            rows.append({
                "feature": fname,
                "l2_norm": round(float(col_norms[idx]), 4),
                "signed_linear_weight": round(float(signed_proj[idx]), 4),
            })
        rows.sort(key=lambda x: x["l2_norm"], reverse=True)
        sub_importance[atype_name] = rows[:20]

    # 3. Embedding cluster analysis on center_emb for Jokers (nearest neighbors of iconic Jokers)
    emb = F.normalize(model.center_emb.weight.detach().cpu(), dim=-1)
    joker_cids = [cid for cid, info in cid_to_info.items() if info["set"] == "Joker"]
    iconic_keys = [
        "j_blueprint", "j_baron", "j_mime", "j_photograph", "j_hanging_chad",
        "j_hologram", "j_constellation", "j_card_sharp", "j_cavendish",
        "j_golden", "j_joker", "j_duo",
    ]
    key_to_cid = {info["key"]: cid for cid, info in cid_to_info.items()}
    joker_neighbors = {}
    for k in iconic_keys:
        if k not in key_to_cid:
            continue
        c0 = key_to_cid[k]
        sims = []
        for c1 in joker_cids:
            if c1 == c0:
                continue
            sim = float((emb[c0] @ emb[c1]).item())
            sims.append((sim, cid_to_info[c1]["name"], cid_to_info[c1]["key"]))
        sims.sort(reverse=True)
        joker_neighbors[cid_to_info[c0]["name"]] = [
            {"name": n, "key": ky, "cos_sim": round(s, 3)} for s, n, ky in sims[:5]
        ]

    # 4. Global projection input norm by obs group
    W_g = model.global_proj[0].weight.detach().cpu().norm(dim=0).numpy()
    global_groups = {
        "phase_onehot[0:6]": float(W_g[0:6].mean()),
        "blind_type[6:10]": float(W_g[6:10].mean()),
        "ante[10]": float(W_g[10]),
        "dollars_lin[11]": float(W_g[11]),
        "dollars_log[12]": float(W_g[12]),
        "hands_left[14]": float(W_g[14]),
        "discards_left[15]": float(W_g[15]),
        "blind_target_log[18]": float(W_g[18]),
        "score_progress[19]": float(W_g[19]),
        "boss_id_scalar[26]": float(W_g[26]),
        "hand_levels[30:90]": float(W_g[30:90].mean()),
        "vouchers[90:122]": float(W_g[90:122].mean()),
        "tags_and_misc[122:225]": float(W_g[122:225].mean()),
        "best_hand_summary[225:235]": float(W_g[225:235].mean()),
        "boss_blind_emb[235:251]": float(W_g[235:251].mean()),
    }

    # 5. Value head input pool weights (g_ctx, hand_mean, joker_mean, shop_mean)
    W_v = model.value_head[0].weight.detach().cpu()  # (192, 768)
    D = model.cfg.d_model
    val_pool_norms = {
        "global_ctx": round(float(W_v[:, 0:D].norm().item()), 4),
        "hand_mean": round(float(W_v[:, D:2*D].norm().item()), 4),
        "joker_mean": round(float(W_v[:, 2*D:3*D].norm().item()), 4),
        "shop_mean": round(float(W_v[:, 3*D:4*D].norm().item()), 4),
    }

    return {
        "total_params": total_params,
        "module_params": module_params,
        "act_type_bias": act_biases,
        "subset_feature_importance": sub_importance,
        "joker_emb_neighbors": joker_neighbors,
        "global_input_weight_norms": {k: round(v, 4) for k, v in global_groups.items()},
        "value_head_pool_norms": val_pool_norms,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_checkpoint(str(CKPT_PATH), device)
    model.eval()
    cid_to_info = build_center_id_map()

    print(f"Loaded Ambition-exp12 from {CKPT_PATH} on {device}")
    print(f"ModelConfig: {model.cfg}")

    w_stats = analyze_weights(model, cid_to_info)
    joker_ranks, other_ranks, boss_ranks = synthetic_shop_and_joker_probes(model, cid_to_info, device)

    # Save structured artifacts
    with open(OUT_DIR / "static_weights.json", "w", encoding="utf-8") as f:
        json.dump(w_stats, f, indent=2)

    joker_artifact = {
        "jokers_by_buy_margin": joker_ranks,
        "jokers_by_delta_v": sorted(joker_ranks, key=lambda x: x["delta_v"], reverse=True),
        "jokers_by_keep_margin": sorted(joker_ranks, key=lambda x: x["keep_margin"], reverse=True),
        "vouchers": other_ranks["Voucher"],
        "tarots": other_ranks["Tarot"],
        "planets": other_ranks["Planet"],
        "spectrals": other_ranks["Spectral"],
        "boosters": other_ranks["Booster"],
        "boss_blinds_by_fear": boss_ranks,
    }
    with open(OUT_DIR / "joker_rankings.json", "w", encoding="utf-8") as f:
        json.dump(joker_artifact, f, indent=2)

    print(f"\nTotal params: {w_stats['total_params']:,}")
    print("Value head pool norms:", w_stats["value_head_pool_norms"])
    print("\nTop 15 Jokers by Shop Buy Margin (BuyCard - NextRound):")
    for r in joker_ranks[:15]:
        print(f"  {r['name']:22s} cost=${int(r['cost']):2d}  buy={r['buy_margin_avg']:+6.2f}  keep={r['keep_margin']:+6.2f}  dV={r['delta_v']:+6.3f}")
    print("\nBottom 10 Jokers by Shop Buy Margin:")
    for r in joker_ranks[-10:]:
        print(f"  {r['name']:22s} cost=${int(r['cost']):2d}  buy={r['buy_margin_avg']:+6.2f}  keep={r['keep_margin']:+6.2f}  dV={r['delta_v']:+6.3f}")
    print("\nTop 10 Vouchers:")
    for r in other_ranks["Voucher"][:10]:
        print(f"  {r['name']:22s} buy={r['buy_margin']:+6.2f}")
    print("\nTop 8 Booster Packs:")
    for r in other_ranks["Booster"][:8]:
        print(f"  {r['name']:25s} cost=${int(r['cost']):2d}  open={r['buy_margin']:+6.2f}")
    print("\nTop 8 Most Feared Boss Blinds (lowest V(s) vs mean):")
    for r in boss_ranks[:8]:
        print(f"  {r['name']:20s} dV={r['v_vs_mean']:+6.3f}")
    print("\nTop 10 PlayHand subset features (by L2 norm):")
    for r in w_stats["subset_feature_importance"]["PlayHand"][:10]:
        print(f"  {r['feature']:22s} L2={r['l2_norm']:.3f}  lin={r['signed_linear_weight']:+.3f}")
    print("\nTop 10 Discard subset features (by L2 norm):")
    for r in w_stats["subset_feature_importance"]["Discard"][:10]:
        print(f"  {r['feature']:22s} L2={r['l2_norm']:.3f}  lin={r['signed_linear_weight']:+.3f}")


if __name__ == "__main__":
    main()
