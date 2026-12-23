"""Probe actor probabilities, logits, V(s), and PBRS delta for S-tier Jokers in live Ante 3 shops."""
import os, sys, json
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward
from jackdaw.env.rust_gym import OBS_LEN
from src.evaluate import load_model_from_checkpoint, _pack_obs_dict
from src.action_pack import (
    DECK_FEAT_DIM, MAX_PACK_ACTIONS, SWAP_BUY_ATYPE, SnapshotAdapter,
    append_swap_buy_actions, compute_deck_feats, enrich_obs_row_from_game,
    pack_factored_table_row,
)
from src.model import compute_drspectred_potential_torch
from scripts.build_archetype_snaps_v9 import _make_card_dict

CKPT = sys.argv[1] if len(sys.argv) > 1 else "runs/exp14_ambition_v91_joker_thin_40M/latest_model.pt"

TEST_JOKERS = [
    "j_supernova", "j_green_joker", "j_hanging_chad", "j_photograph",
    "j_blueprint", "j_brainstorm", "j_hologram", "j_constellation",
    "j_red_card", "j_ride_the_bus", "j_mail", "j_dna",
    "j_baron", "j_mime", "j_sock_and_buskin", "j_idol",
    "j_ticket", "j_invisible", "j_obelisk", "j_campfire",
]

ATYPE_NAMES = {
    5: "Reroll", 6: "NextRound", 7: "SkipPack", 8: "BuyCard",
    9: "SellJoker", 12: "RedeemVoucher", 13: "OpenBooster", 22: "BuyAndUse",
    SWAP_BUY_ATYPE: "SwapBuy",
}

def _describe_pw(pw: int) -> str:
    at = (pw >> 17) & 0x3F
    ent = ((pw >> 12) & 0x1F) - 1
    buy_s = (pw & 0xFFF) - 1
    name = ATYPE_NAMES.get(at, f"at{at}")
    if at == SWAP_BUY_ATYPE:
        return f"SwapBuy(sell={ent},shop={buy_s})"
    return f"{name}({ent})" if ent >= 0 else name

def _eval_env(model, env, obs_dict):
    obs_row = np.zeros((OBS_LEN,), dtype=np.float32)
    _pack_obs_dict(obs_dict, obs_row)
    np.nan_to_num(obs_row, copy=False, nan=0.0, posinf=50.0, neginf=-50.0)
    enrich_obs_row_from_game(obs_row, lambda: env.game, cached_boss=None)
    deckf = np.zeros((DECK_FEAT_DIM,), dtype=np.float32)
    compute_deck_feats(env.game, deckf)
    apack = np.zeros((MAX_PACK_ACTIONS,), dtype=np.int32)
    k_prim = pack_factored_table_row(env._action_table, apack)
    k = append_swap_buy_actions(env.game, obs_row, apack, k_prim) if obs_row[3] > 0.5 else k_prim
    rplay = np.zeros((12,), dtype=np.float32)
    with torch.no_grad():
        ot = torch.from_numpy(obs_row[None])
        dt = torch.from_numpy(deckf[None])
        logits, val = model(ot, torch.from_numpy(apack[None, :k]), round_played=torch.from_numpy(rplay[None]), deck_feats=dt)
        probs = torch.softmax(logits[0], dim=-1).numpy()
        l_np = logits[0].numpy()
        phi = compute_drspectred_potential_torch(ot, dt).item()
    return probs, l_np, float(val.item()), float(phi), apack[:k], k_prim

def main():
    model, ckpt = load_model_from_checkpoint(CKPT, torch.device("cpu"))
    if len(sys.argv) > 2 and "," in sys.argv[2]:
        bp, sp = [float(x) for x in sys.argv[2].split(",")]
        from src.model import BalatroEntityActionNet, ModelConfig
        mc = dict(ckpt["model_config"])
        mc["use_stier_shop_prior"] = True
        model2 = BalatroEntityActionNet(ModelConfig(**mc))
        model2.load_weights_flexible(ckpt["model_state_dict"])
        with torch.no_grad():
            model2.stier_shop_prior[0] = bp
            model2.stier_shop_prior[1] = sp
        model2.eval()
        model = model2
        print(f"Applied preview stier_shop_prior = [{bp:+.2f}, {sp:+.2f}]")
    elif getattr(model, "stier_shop_prior", None) is not None:
        p = model.stier_shop_prior.detach().tolist()
        print(f"Loaded learned stier_shop_prior = [{p[0]:+.2f}, {p[1]:+.2f}]")
    with open("data/archetype_snaps_v9.json", "r") as f:
        snaps = json.load(f)
    base_snap = next(s for s in snaps if s["stage"] == "D1")
    base_d = json.loads(base_snap["snap"])
    base_d["game"]["dollars"] = 35
    base_d["round_resets"]["ante"] = 3
    base_d["round_resets"]["blind_ante"] = 3
    base_d["sim"]["next_sort_id"] = 9999
    j5 = []
    for i in range(5):
        c = _make_card_dict("j_joker")
        c["sort_id"] = 9500 + i
        j5.append(c)

    print(f"=== JOKER LOGIT, PROB, V(s) & PBRS PROBE: {CKPT} (Ante 3 Shop, $35) ===")
    print(f"{'Joker':<18} | {'0/5 P(Buy)':>10} {'Logit':>7} {'Top':>7} {'dPhi':>6} {'dV':>7} | {'5/5 P(Swap)':>11} {'TopAct(5/5)':<22}")
    print("-" * 104)

    for key in TEST_JOKERS:
        # 1) Empty 0/5 jokers
        d_emp = json.loads(json.dumps(base_d))
        d_emp["areas"]["jokers"] = []
        sj0 = _make_card_dict(key)
        sj0["sort_id"] = d_emp["areas"]["shop_jokers"][0].get("sort_id", 8801)
        d_emp["areas"]["shop_jokers"][0] = sj0
        sj_str = json.dumps(d_emp)
        env = BalatroGymnasiumEnv(adapter_factory=lambda s=sj_str: SnapshotAdapter(lambda: s), reward_fn=ShapedReward(loss=0.0), max_steps=3000, end_on_win=False)
        obs_d, _ = env.reset()
        probs, logits, val0, phi0, ap, k_prim = _eval_env(model, env, obs_d)
        buy_i = [i for i in range(len(ap)) if ((int(ap[i]) >> 17) & 0x3F) == 8 and (((int(ap[i]) >> 12) & 0x1F) - 1) == 0]
        if not buy_i:
            print(f"{key:<18} | [BuyCard(0) illegal]")
            continue
        bi = buy_i[0]
        p_buy = probs[bi]
        l_buy = logits[bi]
        l_top = logits.max()

        # Execute BuyCard(0) to measure exact dPhi & dV
        obs_d2, _, _, _, _ = env.step(bi)
        _, _, val1, phi1, _, _ = _eval_env(model, env, obs_d2)
        dphi = phi1 - phi0
        dv = val1 - val0

        # 2) Full 5/5 jokers (5 plain j_joker)
        d_full = json.loads(json.dumps(base_d))
        d_full["areas"]["jokers"] = json.loads(json.dumps(j5))
        sj1 = _make_card_dict(key)
        sj1["sort_id"] = d_full["areas"]["shop_jokers"][0].get("sort_id", 8802)
        d_full["areas"]["shop_jokers"][0] = sj1
        sj_str2 = json.dumps(d_full)
        env2 = BalatroGymnasiumEnv(adapter_factory=lambda s=sj_str2: SnapshotAdapter(lambda: s), reward_fn=ShapedReward(loss=0.0), max_steps=3000, end_on_win=False)
        obs_f, _ = env2.reset()
        probs_f, logits_f, _, _, ap_f, _ = _eval_env(model, env2, obs_f)
        swap_is = [i for i in range(len(ap_f)) if ((int(ap_f[i]) >> 17) & 0x3F) == SWAP_BUY_ATYPE and ((int(ap_f[i]) & 0xFFF) - 1) == 0]
        p_swap = float(sum(probs_f[i] for i in swap_is))
        top_f = _describe_pw(int(ap_f[int(np.argmax(probs_f))]))

        print(f"{key:<18} | {p_buy*100:9.2f}% {l_buy:+7.2f} {l_top:+7.2f} {dphi:+6.2f} {dv:+7.3f} | {p_swap*100:10.2f}% {top_f:<22}")

if __name__ == "__main__":
    main()
