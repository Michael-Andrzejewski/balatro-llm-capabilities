"""Quantitative symbolic rule fidelity, corrected money/boss counterfactuals, and
divergence analysis for Ambition-exp12.

Reads rollout_decisions.json (60 unseen seeds) and evaluates:
  1. Compact human-readable symbolic rules (extracted from exp12)
  2. Shallow decision trees (depth 3 & 5) on a strict seed-level train/test split (40/20)
  3. Exact analysis of WHERE exp12 diverges from simple rules
  4. Corrected counterfactual money sweep (using verified obs[12], obs[229], obs[233])
     + Boss Blind counterfactual on real states.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BALATRO_BOT_ROOT = Path(r"<USER_HOME>\.gemini\antigravity\scratch\balatro-bot")
sys.path.insert(0, str(BALATRO_BOT_ROOT))

from jackdaw.engine.data import load as jd_load
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.rust_gym import OBS_LEN
from src.action_pack import (
    BLIND_KEY_TO_ID,
    DECK_FEAT_DIM,
    MAX_PACK_ACTIONS,
    append_swap_buy_actions,
    compute_deck_feats,
    enrich_obs_row_from_game,
    pack_action_table_row,
    read_hand_played_counts,
    step_env_with_swap_buy,
)
from src.evaluate import _pack_obs_dict, load_model_from_checkpoint

CKPT_PATH = BALATRO_BOT_ROOT / "runs" / "exp12_ambition_v84_huber_splitadv_40M" / "best_winrate.pt"
OUT_DIR = Path(r"<USER_HOME>\.gemini\antigravity\scratch\weight-space programming experiments\exp12_analysis")


# ---------------------------------------------------------------------------
# Lightweight pure-NumPy CART Decision Tree (no sklearn dependency required)
# ---------------------------------------------------------------------------
class SimpleDecisionTree:
    def __init__(self, max_depth: int = 3, min_samples_leaf: int = 20):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.tree = None

    def _gini(self, y: np.ndarray, n_classes: int) -> float:
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y, minlength=n_classes)
        p = counts / len(y)
        return float(1.0 - np.sum(p * p))

    def _fit(self, X: np.ndarray, y: np.ndarray, depth: int, n_classes: int):
        counts = np.bincount(y, minlength=n_classes)
        pred = int(np.argmax(counts))
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or counts[pred] == len(y):
            return {"leaf": True, "pred": pred, "n": int(len(y))}

        best_gain = 0.0
        best_feat = -1
        best_thr = 0.0
        parent_gini = self._gini(y, n_classes)
        n = len(y)

        for f in range(X.shape[1]):
            vals = np.unique(X[:, f])
            if len(vals) <= 1:
                continue
            # Sample up to 24 candidate thresholds
            if len(vals) > 24:
                thrs = np.quantile(vals, np.linspace(0.05, 0.95, 24))
            else:
                thrs = 0.5 * (vals[:-1] + vals[1:])
            for thr in thrs:
                left = X[:, f] <= thr
                nl = int(np.sum(left))
                nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                g = (nl * self._gini(y[left], n_classes) + nr * self._gini(y[~left], n_classes)) / n
                gain = parent_gini - g
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_thr = float(thr)

        if best_feat == -1:
            return {"leaf": True, "pred": pred, "n": int(len(y))}

        left = X[:, best_feat] <= best_thr
        return {
            "leaf": False,
            "feat": best_feat,
            "thr": best_thr,
            "left": self._fit(X[left], y[left], depth + 1, n_classes),
            "right": self._fit(X[~left], y[~left], depth + 1, n_classes),
        }

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.n_classes = int(np.max(y)) + 1
        self.tree = self._fit(X, y, 0, self.n_classes)
        return self

    def _pred_one(self, x: np.ndarray, node: dict) -> int:
        if node["leaf"]:
            return node["pred"]
        if x[node["feat"]] <= node["thr"]:
            return self._pred_one(x, node["left"])
        return self._pred_one(x, node["right"])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._pred_one(row, self.tree) for row in X], dtype=np.int64)


def format_tree(node: dict, feat_names: list[str], class_names: list[str], indent: str = "") -> str:
    if node["leaf"]:
        return f"{indent}-> {class_names[node['pred']]} (n={node['n']})"
    fn = feat_names[node["feat"]]
    thr = node["thr"]
    s = f"{indent}if {fn} <= {thr:.3f}:\n"
    s += format_tree(node["left"], feat_names, class_names, indent + "  ") + "\n"
    s += f"{indent}else ({fn} > {thr:.3f}):\n"
    s += format_tree(node["right"], feat_names, class_names, indent + "  ")
    return s


@torch.no_grad()
def run_corrected_counterfactuals():
    """Run corrected money sweep (obs[12], obs[229], obs[233]) + Boss Blind counterfactual
    on 80 real states from unseen seeds 3_000_000..3_000_015."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint(str(CKPT_PATH), device)
    model.eval()

    seeds = list(range(3_000_000, 3_000_016))
    envs = [
        BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward(loss=0.0), max_steps=1500, end_on_win=True)
        for _ in seeds
    ]
    obs_list = [e.reset(seed=s)[0] for e, s in zip(envs, seeds)]
    active = list(range(len(seeds)))
    obs_buf = np.empty((len(seeds), OBS_LEN), dtype=np.float32)
    apack_buf = np.zeros((len(seeds), MAX_PACK_ACTIONS), dtype=np.int32)
    n_prim_buf = np.zeros((len(seeds),), dtype=np.int32)
    rplay_state = np.zeros((len(seeds), 12), dtype=np.float32)
    deckf_state = np.zeros((len(seeds), DECK_FEAT_DIM), dtype=np.float32)
    round_start_counts = np.zeros((len(seeds), 12), dtype=np.int32)
    cached_ante = [-1] * len(seeds)
    cached_boss = [0.0] * len(seeds)

    shop_bank = []
    sh_bank = []
    bs_bank = []
    step_c = 0

    while active and (len(shop_bank) < 100 or len(sh_bank) < 80 or len(bs_bank) < 60):
        m = len(active)
        max_a = 1
        for row, i in enumerate(active):
            _pack_obs_dict(obs_list[i], obs_buf[row])
            np.nan_to_num(obs_buf[row], copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
            cur_a = int(round(float(obs_buf[row, 10]) * 8.0))
            if obs_buf[row, 2] > 0.5:
                cached_ante[i] = -1
                enrich_obs_row_from_game(obs_buf[row], lambda e=envs[i]: e.game, cached_boss=cached_boss[i])
            elif cur_a != cached_ante[i]:
                cached_boss[i] = enrich_obs_row_from_game(obs_buf[row], lambda e=envs[i]: e.game, cached_boss=None)
                cached_ante[i] = cur_a
            else:
                enrich_obs_row_from_game(obs_buf[row], lambda e=envs[i]: e.game, cached_boss=cached_boss[i])
            compute_deck_feats(envs[i].game, deckf_state[i])
            tbl = envs[i]._core.action_table()
            k_prim = pack_action_table_row(tbl, apack_buf[row])
            n_prim_buf[row] = k_prim
            k = append_swap_buy_actions(envs[i].game, obs_buf[row], apack_buf[row], k_prim) if obs_buf[row, 3] > 0.5 else k_prim
            if k > max_a:
                max_a = k

            if step_c % 3 == 0:
                if obs_buf[row, 3] > 0.5 and len(shop_bank) < 100:
                    ats = (apack_buf[row, :k] >> 17) & 0x3F
                    if np.any(ats == 5) and np.any(ats == 6):  # has both NextRound and Reroll
                        shop_bank.append((obs_buf[row].copy(), apack_buf[row, :k].copy(), rplay_state[i].copy(), deckf_state[i].copy()))
                elif obs_buf[row, 1] > 0.5 and len(sh_bank) < 80:
                    ats = (apack_buf[row, :k] >> 17) & 0x3F
                    if np.any(ats == 0) and np.any(ats == 1):
                        sh_bank.append((obs_buf[row].copy(), apack_buf[row, :k].copy(), rplay_state[i].copy(), deckf_state[i].copy()))
                elif obs_buf[row, 0] > 0.5 and len(bs_bank) < 60:
                    ats = (apack_buf[row, :k] >> 17) & 0x3F
                    if np.any(ats == 2) and np.any(ats == 3):
                        bs_bank.append((obs_buf[row].copy(), apack_buf[row, :k].copy(), rplay_state[i].copy(), deckf_state[i].copy()))

        obs_t = torch.from_numpy(obs_buf[:m]).to(device)
        ap_t = torch.from_numpy(apack_buf[:m, :max_a]).to(device)
        rp_t = torch.from_numpy(np.stack([rplay_state[i] for i in active])).to(device)
        df_t = torch.from_numpy(np.stack([deckf_state[i] for i in active])).to(device)
        logits, _ = model(obs_t, ap_t, round_played=rp_t, deck_feats=df_t)
        chosen = logits.argmax(dim=-1).cpu().numpy()

        next_active = []
        for row, i in enumerate(active):
            a_idx = int(chosen[row])
            pw = int(apack_buf[row, a_idx])
            atype = (pw >> 17) & 0x3F
            o, _, term, trunc, _ = step_env_with_swap_buy(envs[i], a_idx, pw, int(n_prim_buf[row]))
            if not (term or trunc):
                if atype == 2:
                    rplay_state[i].fill(0.0)
                    round_start_counts[i] = read_hand_played_counts(envs[i].game)
                elif atype == 0 and o["global"][1] > 0.5:
                    cur_c = read_hand_played_counts(envs[i].game)
                    rplay_state[i] = (cur_c > round_start_counts[i]).astype(np.float32)
                elif o["global"][1] < 0.5:
                    rplay_state[i].fill(0.0)
                obs_list[i] = o
                next_active.append(i)
        active = next_active
        step_c += 1

    def eval_bank(bank, modifier_fn):
        B = len(bank)
        max_a = max(len(x[1]) for x in bank)
        obs_a = np.stack([x[0].copy() for x in bank])
        ap_a = np.zeros((B, max_a), dtype=np.int32)
        for idx, x in enumerate(bank):
            ap_a[idx, :len(x[1])] = x[1]
        rp_a = np.stack([x[2].copy() for x in bank])
        df_a = np.stack([x[3].copy() for x in bank])
        modifier_fn(obs_a)
        logits, vals = model(
            torch.from_numpy(obs_a).to(device),
            torch.from_numpy(ap_a).to(device),
            round_played=torch.from_numpy(rp_a).to(device),
            deck_feats=torch.from_numpy(df_a).to(device),
        )
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        return probs, vals.float().cpu().numpy(), [x[1] for x in bank]

    # 1. Corrected Money Sweep on shop_bank (obs[12] = log2(d+1), obs[229] = min(d//5,5)/5, obs[233] = log2(max(0,d-25)+1))
    money_levels = [0, 5, 10, 15, 20, 24, 25, 28, 30, 35, 45, 60, 100]
    money_sweep = []
    for dol in money_levels:
        def _mod_m(obs_a, d=dol):
            obs_a[:, 12] = math.log2(d + 1.0)
            obs_a[:, 229] = min(d // 5, 5) / 5.0
            obs_a[:, 233] = math.log2(max(0, d - 25) + 1.0)
        probs, vals, aps = eval_bank(shop_bank, _mod_m)
        p_nr, p_rr, p_buy, p_pack = [], [], [], []
        for idx, ap in enumerate(aps):
            ats = (ap >> 17) & 0x3F
            pr = probs[idx, :len(ap)]
            p_nr.append(float(pr[ats == 5].sum()))
            p_rr.append(float(pr[ats == 6].sum()))
            if np.any(ats == 8):
                p_buy.append(float(pr[ats == 8].sum()))
            if np.any(ats == 13):
                p_pack.append(float(pr[ats == 13].sum()))
        money_sweep.append({
            "dollars": dol,
            "mean_v": round(float(np.mean(vals)), 4),
            "p_next_round": round(float(np.mean(p_nr)), 4),
            "p_reroll": round(float(np.mean(p_rr)), 4),
            "p_buy_card": round(float(np.mean(p_buy)) if p_buy else 0.0, 4),
            "p_open_pack": round(float(np.mean(p_pack)) if p_pack else 0.0, 4),
        })

    # 2. Corrected Hands-Left & Discards-Left sweep (obs[13] = hands/10, obs[14] = discards/10)
    hands_sweep = []
    for h_left in [1, 2, 3, 4, 5]:
        def _mod_h(obs_a, h=h_left):
            obs_a[:, 13] = h / 10.0
        probs, vals, aps = eval_bank(sh_bank, _mod_h)
        p_pl = [float(probs[idx, :len(ap)][((ap >> 17) & 0x3F) == 0].sum()) for idx, ap in enumerate(aps)]
        p_di = [float(probs[idx, :len(ap)][((ap >> 17) & 0x3F) == 1].sum()) for idx, ap in enumerate(aps)]
        hands_sweep.append({
            "hands_left": h_left,
            "mean_v": round(float(np.mean(vals)), 4),
            "p_play": round(float(np.mean(p_pl)), 4),
            "p_discard": round(float(np.mean(p_di)), 4),
        })

    discards_sweep = []
    for d_left in [0, 1, 2, 3, 4]:
        def _mod_d(obs_a, d=d_left):
            obs_a[:, 14] = d / 10.0
        probs, vals, aps = eval_bank(sh_bank, _mod_d)
        p_pl = [float(probs[idx, :len(ap)][((ap >> 17) & 0x3F) == 0].sum()) for idx, ap in enumerate(aps)]
        p_di = [float(probs[idx, :len(ap)][((ap >> 17) & 0x3F) == 1].sum()) for idx, ap in enumerate(aps)]
        discards_sweep.append({
            "discards_left": d_left,
            "mean_v": round(float(np.mean(vals)), 4),
            "p_play": round(float(np.mean(p_pl)), 4),
            "p_discard": round(float(np.mean(p_di)), 4),
        })

    # 3. Boss Blind counterfactual on real SelectingHand states
    blinds = jd_load("blinds")
    boss_cf = []
    for bkey, bid in sorted(BLIND_KEY_TO_ID.items(), key=lambda x: x[1]):
        binfo = blinds.get(bkey, {})
        if not binfo.get("boss"):
            continue
        def _mod_b(obs_a, b=bid):
            obs_a[:, 6:10] = 0.0
            obs_a[:, 9] = 1.0  # Boss blind active
            obs_a[:, 26] = b / 30.0
        probs, vals, aps = eval_bank(sh_bank, _mod_b)
        p_pl = [float(probs[idx, :len(ap)][((ap >> 17) & 0x3F) == 0].sum()) for idx, ap in enumerate(aps)]
        boss_cf.append({
            "key": bkey,
            "name": binfo.get("name", bkey),
            "mean_v": round(float(np.mean(vals)), 4),
            "p_play": round(float(np.mean(p_pl)), 4),
        })
    mv = float(np.mean([r["mean_v"] for r in boss_cf]))
    for r in boss_cf:
        r["dv_vs_mean"] = round(r["mean_v"] - mv, 4)
    boss_cf.sort(key=lambda x: x["dv_vs_mean"])

    return {
        "shop_money_sweep_corrected": money_sweep,
        "hands_left_sweep_corrected": hands_sweep,
        "discards_left_sweep_corrected": discards_sweep,
        "boss_blind_real_cf": boss_cf,
    }


def evaluate_rule_fidelity(logs: dict) -> dict:
    train_seeds = set(range(3_000_000, 3_000_040))
    test_seeds = set(range(3_000_040, 3_000_060))
    out = {}

    # ------------------------------------------------------------------
    # 1. BLIND SELECT: Symbolic Rule = "NEVER SKIP (always SelectBlind)"
    # ------------------------------------------------------------------
    bs_test = [r for r in logs["blind_select"] if r["seed"] in test_seeds]
    bs_acc = float(np.mean([r["chose_skip"] == 0 for r in bs_test])) if bs_test else 1.0
    out["blind_select"] = {
        "test_n": len(bs_test),
        "symbolic_rule": "Always SelectBlind (Never Skip)",
        "symbolic_fidelity": round(bs_acc, 4),
    }

    # ------------------------------------------------------------------
    # 2. PACK OPENING: Symbolic Rule = "NEVER SKIP + Pick Mercury/Uranus > Econ Tarot > Highest Tier"
    # ------------------------------------------------------------------
    pk_test = [r for r in logs["pack"] if r["seed"] in test_seeds]
    pk_noskip_acc = float(np.mean([r["chose_skip"] == 0 for r in pk_test])) if pk_test else 1.0
    # Planet pack priority rule: if c_mercury in avail -> pick c_mercury; elif c_uranus -> pick c_uranus
    cel_matches, cel_n = 0, 0
    for r in pk_test:
        av = r.get("avail_keys", [])
        if any(k in ("c_mercury", "c_uranus") for k in av) and r["picked_set"] == "Planet":
            cel_n += 1
            pred = "c_mercury" if "c_mercury" in av else "c_uranus"
            if r["picked_key"] == pred:
                cel_matches += 1
    out["pack_opening"] = {
        "test_n": len(pk_test),
        "never_skip_fidelity": round(pk_noskip_acc, 4),
        "celestial_pair_twopair_priority_n": cel_n,
        "celestial_pair_twopair_priority_fidelity": round(cel_matches / max(1, cel_n), 4),
    }

    # ------------------------------------------------------------------
    # 3. SELECTING HAND: PlayHand vs Discard (when both legal)
    # ------------------------------------------------------------------
    sh_all = [r for r in logs["selecting_hand"] if r["has_discard"] == 1 and r["chosen_atype"] in ("PlayHand", "Discard")]
    sh_train = [r for r in sh_all if r["seed"] in train_seeds]
    sh_test = [r for r in sh_all if r["seed"] in test_seeds]

    def sh_feats(rows):
        # [best_clears, best_play_rem_ratio, hands_left, discards_left, score_ratio, ante, is_boss, best_is_pair_or_2p]
        X = []
        y = []
        for r in rows:
            bht = r["best_ht"]
            is_p2p = 1.0 if bht in ("Pair", "Two Pair") else 0.0
            is_hi = 1.0 if bht == "High Card" else 0.0
            X.append([
                float(r["best_clears"]),
                min(float(r["best_play_rem_ratio"]), 3.0),
                float(r["hands_left"]),
                float(r["discards_left"]),
                float(r["score_ratio"]),
                float(r["ante"]),
                float(r["is_boss"]),
                is_p2p,
                is_hi,
            ])
            y.append(0 if r["chosen_atype"] == "PlayHand" else 1)  # 0=Play, 1=Discard
        return np.array(X, dtype=np.float64), np.array(y, dtype=np.int64)

    X_tr, y_tr = sh_feats(sh_train)
    X_te, y_te = sh_feats(sh_test)
    sh_fnames = ["best_clears", "best_play_rem_ratio", "hands_left", "discards_left", "score_ratio", "ante", "is_boss", "best_is_pair_2p", "best_is_high_card"]

    # Hand-crafted symbolic rule for Play vs Discard:
    # Play if best_clears == 1 OR best_play_rem_ratio >= 0.45 OR (hands_left >= 2 and best_is_pair_2p and best_play_rem_ratio >= 0.25)
    sym_preds = []
    for r in sh_test:
        if r["best_clears"] == 1:
            sym_preds.append(0)
        elif r["best_play_rem_ratio"] >= 0.50:
            sym_preds.append(0)
        elif r["best_ht"] == "High Card" and r["discards_left"] >= 1:
            sym_preds.append(1)
        elif r["best_play_rem_ratio"] < 0.30 and r["discards_left"] >= 1:
            sym_preds.append(1)
        else:
            sym_preds.append(0)
    sym_acc = float(np.mean(np.array(sym_preds) == y_te))

    dt3 = SimpleDecisionTree(max_depth=3, min_samples_leaf=25).fit(X_tr, y_tr)
    dt5 = SimpleDecisionTree(max_depth=5, min_samples_leaf=20).fit(X_tr, y_tr)
    dt3_acc = float(np.mean(dt3.predict(X_te) == y_te))
    dt5_acc = float(np.mean(dt5.predict(X_te) == y_te))

    # Breakdown of Play vs Discard by (best_clears, best_play_rem_ratio bucket)
    pvd_table = {}
    for label, cond in [
        ("best_clears (ratio>=1.0)", lambda r: r["best_clears"] == 1),
        ("strong (0.5 <= ratio < 1.0)", lambda r: r["best_clears"] == 0 and r["best_play_rem_ratio"] >= 0.5),
        ("medium (0.25 <= ratio < 0.5)", lambda r: r["best_clears"] == 0 and 0.25 <= r["best_play_rem_ratio"] < 0.5),
        ("weak (ratio < 0.25)", lambda r: r["best_clears"] == 0 and r["best_play_rem_ratio"] < 0.25),
    ]:
        sub = [r for r in sh_all if cond(r)]
        pvd_table[label] = {
            "n": len(sub),
            "play_rate": round(float(np.mean([r["chosen_atype"] == "PlayHand" for r in sub])), 4) if sub else 0.0,
            "discard_rate": round(float(np.mean([r["chosen_atype"] == "Discard" for r in sub])), 4) if sub else 0.0,
        }

    # Divergence analysis: WHEN best_clears == 1, WHY did exp12 Discard (22.2% of cases)?
    clear_disc = [r for r in sh_all if r["best_clears"] == 1 and r["chosen_atype"] == "Discard"]
    clear_play = [r for r in sh_all if r["best_clears"] == 1 and r["chosen_atype"] == "PlayHand"]
    divergence_clear_discard = {
        "n_clear_discard": len(clear_disc),
        "n_clear_play": len(clear_play),
        "clear_discard_mean_ante": round(float(np.mean([r["ante"] for r in clear_disc])), 2) if clear_disc else 0.0,
        "clear_discard_mean_hands_left": round(float(np.mean([r["hands_left"] for r in clear_disc])), 2) if clear_disc else 0.0,
        "clear_play_mean_hands_left": round(float(np.mean([r["hands_left"] for r in clear_play])), 2) if clear_play else 0.0,
        "clear_discard_best_ht_dist": dict(Counter(r["best_ht"] for r in clear_disc).most_common(6)),
        "clear_discard_sel_purple_rate": round(float(np.mean([r.get("sel_purple", 0) > 0 for r in clear_disc])), 4) if clear_disc else 0.0,
        "clear_discard_is_boss_rate": round(float(np.mean([r["is_boss"] for r in clear_disc])), 4) if clear_disc else 0.0,
    }

    # Divergence analysis: WHEN Playing, WHY did exp12 choose a non-max-score hand (oracle_ratio < 0.99)?
    plays_all = [r for r in logs["selecting_hand"] if r["chosen_atype"] == "PlayHand" and r["oracle_ratio"] >= 0]
    non_opt = [r for r in plays_all if r["oracle_ratio"] < 0.99]
    opt = [r for r in plays_all if r["oracle_ratio"] >= 0.99]
    divergence_non_opt_play = {
        "n_opt": len(opt),
        "n_non_opt": len(non_opt),
        "non_opt_mean_oracle_ratio": round(float(np.mean([r["oracle_ratio"] for r in non_opt])), 4) if non_opt else 0.0,
        "non_opt_chosen_ht": dict(Counter(r["chosen_ht"] for r in non_opt).most_common(6)),
        "non_opt_best_ht": dict(Counter(r["best_ht"] for r in non_opt).most_common(6)),
        "non_opt_mean_cards_played": round(float(np.mean([r.get("n_sel", 0) for r in non_opt])), 2) if non_opt else 0.0,
        "opt_mean_cards_played": round(float(np.mean([r.get("n_sel", 0) for r in opt])), 2) if opt else 0.0,
        "non_opt_held_steel_gold_blue_rate": round(float(np.mean([(r.get("held_steel", 0) + r.get("held_gold", 0) + r.get("held_blue", 0)) > 0 for r in non_opt])), 4) if non_opt else 0.0,
    }

    out["selecting_hand_play_vs_discard"] = {
        "test_n": len(sh_test),
        "majority_baseline": round(float(max(np.mean(y_te == 0), np.mean(y_te == 1))), 4),
        "symbolic_rule_fidelity": round(sym_acc, 4),
        "dt_depth3_fidelity": round(dt3_acc, 4),
        "dt_depth5_fidelity": round(dt5_acc, 4),
        "dt_depth3_rules": format_tree(dt3.tree, sh_fnames, ["PlayHand", "Discard"]),
        "pvd_by_score_ratio": pvd_table,
        "divergence_clear_discard": divergence_clear_discard,
        "divergence_non_opt_play": divergence_non_opt_play,
    }

    # ------------------------------------------------------------------
    # 4. SHOP: Coarse Action Prediction (NextRound vs Reroll vs OpenBooster vs Buy/SwapBuy)
    # ------------------------------------------------------------------
    # Filter to main strategic shop actions (exclude pure joker reordering swaps for coarse policy)
    coarse_map = {
        "NextRound": 0,
        "Reroll": 1,
        "OpenBooster": 2,
        "BuyCard": 3,
        "BuyAndUse": 3,
        "SwapBuyJoker": 3,
    }
    sp_all = [r for r in logs["shop"] if r["chosen_atype"] in coarse_map]
    sp_train = [r for r in sp_all if r["seed"] in train_seeds]
    sp_test = [r for r in sp_all if r["seed"] in test_seeds]

    def sp_feats(rows):
        X, y = [], []
        for r in rows:
            X.append([
                float(r["dollars"]),
                float(r["ante"]),
                float(r["n_jokers"]),
                float(r["joker_limit"] - r["n_jokers"]),
                float(r["reroll_cost"]),
                float(r["rerolls_so_far"]),
                float(r["can_buy_joker"]),
                float(r["can_buy_xmult"]),
                float(r["can_open_pack"]),
                float(r["can_reroll"]),
                float(r["can_swap_buy"]),
            ])
            y.append(coarse_map[r["chosen_atype"]])
        return np.array(X, dtype=np.float64), np.array(y, dtype=np.int64)

    Xs_tr, ys_tr = sp_feats(sp_train)
    Xs_te, ys_te = sp_feats(sp_test)
    sp_fnames = ["dollars", "ante", "n_jokers", "open_joker_slots", "reroll_cost", "rerolls_so_far", "can_buy_joker", "can_buy_xmult", "can_open_pack", "can_reroll", "can_swap_buy"]
    sp_cnames = ["NextRound", "Reroll", "OpenBooster", "Buy/SwapBuy"]

    # Hand-crafted symbolic shop rule:
    # 1. If can_open_pack and dollars >= 6 -> OpenBooster
    # 2. Elif can_buy_xmult and open_joker_slots > 0 -> Buy/SwapBuy
    # 3. Elif can_reroll and dollars - reroll_cost >= 20 -> Reroll
    # 4. Else -> NextRound
    sp_sym = []
    for r in sp_test:
        if r["can_open_pack"] == 1:
            sp_sym.append(2)
        elif (r["can_buy_xmult"] == 1 or (r["can_buy_joker"] == 1 and r["n_jokers"] < r["joker_limit"])):
            sp_sym.append(3)
        elif r["can_reroll"] == 1 and (r["dollars"] - r["reroll_cost"] >= 20):
            sp_sym.append(1)
        else:
            sp_sym.append(0)
    sp_sym_acc = float(np.mean(np.array(sp_sym) == ys_te))

    dt3_sp = SimpleDecisionTree(max_depth=3, min_samples_leaf=25).fit(Xs_tr, ys_tr)
    dt5_sp = SimpleDecisionTree(max_depth=5, min_samples_leaf=20).fit(Xs_tr, ys_tr)
    dt3_sp_acc = float(np.mean(dt3_sp.predict(Xs_te) == ys_te))
    dt5_sp_acc = float(np.mean(dt5_sp.predict(Xs_te) == ys_te))

    # Shop action distribution by dollars bracket
    shop_by_dollars = {}
    for label, lo, hi in [("$0-9", 0, 9), ("$10-19", 10, 19), ("$20-24", 20, 24), ("$25-29", 25, 29), ("$30-39", 30, 39), ("$40+", 40, 9999)]:
        sub = [r for r in sp_all if lo <= r["dollars"] <= hi]
        cnt = Counter(sp_cnames[coarse_map[r["chosen_atype"]]] for r in sub)
        tot = max(1, len(sub))
        shop_by_dollars[label] = {
            "n": len(sub),
            **{k: round(cnt[k] / tot, 3) for k in sp_cnames},
        }

    # SwapBuyJoker upgrade analysis
    sb_rows = [r for r in logs["shop"] if r["chosen_atype"] == "SwapBuyJoker"]
    sb_pairs = Counter((r["sold_key"], r["item_key"]) for r in sb_rows if r["sold_key"] and r["item_key"])

    out["shop_coarse_action"] = {
        "test_n": len(sp_test),
        "majority_baseline": round(float(max(np.bincount(ys_te)) / len(ys_te)), 4),
        "symbolic_rule_fidelity": round(sp_sym_acc, 4),
        "dt_depth3_fidelity": round(dt3_sp_acc, 4),
        "dt_depth5_fidelity": round(dt5_sp_acc, 4),
        "dt_depth3_rules": format_tree(dt3_sp.tree, sp_fnames, sp_cnames),
        "shop_by_dollars": shop_by_dollars,
        "swap_buy_count": len(sb_rows),
        "top_swap_buy_sold": dict(Counter(r["sold_key"] for r in sb_rows if r["sold_key"]).most_common(10)),
        "top_swap_buy_bought": dict(Counter(r["item_key"] for r in sb_rows if r["item_key"]).most_common(10)),
    }

    return out


def main():
    with open(OUT_DIR / "rollout_decisions.json", "r", encoding="utf-8") as f:
        logs = json.load(f)

    fidelity = evaluate_rule_fidelity(logs)
    cf_corr = run_corrected_counterfactuals()

    with open(OUT_DIR / "rule_fidelity.json", "w", encoding="utf-8") as f:
        json.dump(fidelity, f, indent=2)
    with open(OUT_DIR / "counterfactuals_corrected.json", "w", encoding="utf-8") as f:
        json.dump(cf_corr, f, indent=2)

    print("=== RULE FIDELITY SUMMARY (HELD-OUT 20 SEEDS) ===")
    print("BlindSelect Never-Skip fidelity:", fidelity["blind_select"]["symbolic_fidelity"])
    print("Pack Never-Skip fidelity:", fidelity["pack_opening"]["never_skip_fidelity"],
          "| Celestial Pair/2P priority:", fidelity["pack_opening"]["celestial_pair_twopair_priority_fidelity"])
    sh = fidelity["selecting_hand_play_vs_discard"]
    print(f"SelectingHand Play-vs-Discard: maj={sh['majority_baseline']:.3f}, sym={sh['symbolic_rule_fidelity']:.3f}, DT3={sh['dt_depth3_fidelity']:.3f}, DT5={sh['dt_depth5_fidelity']:.3f}")
    print("DT3 Play-vs-Discard:\n" + sh["dt_depth3_rules"])
    sp = fidelity["shop_coarse_action"]
    print(f"\nShop Coarse Action (4-class): maj={sp['majority_baseline']:.3f}, sym={sp['symbolic_rule_fidelity']:.3f}, DT3={sp['dt_depth3_fidelity']:.3f}, DT5={sp['dt_depth5_fidelity']:.3f}")
    print("DT3 Shop:\n" + sp["dt_depth3_rules"])
    print("\nShop action mix by dollars:")
    for k, v in sp["shop_by_dollars"].items():
        print(f"  {k:8s} (n={v['n']:4d}): Next={v['NextRound']:.3f}  Reroll={v['Reroll']:.3f}  Pack={v['OpenBooster']:.3f}  Buy={v['Buy/SwapBuy']:.3f}")

    print("\n=== CORRECTED MONEY SWEEP (REAL SHOP STATES) ===")
    for r in cf_corr["shop_money_sweep_corrected"]:
        print(f"  ${r['dollars']:3d}: V={r['mean_v']:6.3f}  P(Next)={r['p_next_round']:.3f}  P(Reroll)={r['p_reroll']:.3f}  P(Buy)={r['p_buy_card']:.3f}  P(Pack)={r['p_open_pack']:.3f}")

    print("\n=== CORRECTED HANDS LEFT SWEEP ===")
    for r in cf_corr["hands_left_sweep_corrected"]:
        print(f"  hands={r['hands_left']}: V={r['mean_v']:6.3f}  P(Play)={r['p_play']:.3f}  P(Disc)={r['p_discard']:.3f}")

    print("\n=== CORRECTED DISCARDS LEFT SWEEP ===")
    for r in cf_corr["discards_left_sweep_corrected"]:
        print(f"  discs={r['discards_left']}: V={r['mean_v']:6.3f}  P(Play)={r['p_play']:.3f}  P(Disc)={r['p_discard']:.3f}")

    print("\n=== REAL-STATE BOSS BLIND COUNTERFACTUAL (TOP 8 FEARED / TOP 5 EASIEST) ===")
    for r in cf_corr["boss_blind_real_cf"][:8]:
        print(f"  FEARED  {r['name']:18s}: dV={r['dv_vs_mean']:+6.3f}  P(Play)={r['p_play']:.3f}")
    for r in cf_corr["boss_blind_real_cf"][-5:]:
        print(f"  EASIEST {r['name']:18s}: dV={r['dv_vs_mean']:+6.3f}  P(Play)={r['p_play']:.3f}")


if __name__ == "__main__":
    main()
