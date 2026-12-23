"""X-ray actual decisions, final Jokers, final Deck, and played hands inside Gym A1 and B1!"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import Counter
import numpy as np
import torch
from src.focused_gyms import FocusedGymEnv
from src.evaluate import load_model_from_checkpoint
from src.action_pack import SWAP_BUY_ATYPE

CKPT = sys.argv[1] if len(sys.argv) > 1 else "runs/exp16_ambition_v10_gyms_stage1_40M/latest_model.pt"

AT_NAMES = {
    0: "Play", 1: "Disc", 2: "SelBlind", 3: "SkipBlind", 5: "Reroll", 6: "NextRnd",
    7: "SkipPack", 8: "Buy", 9: "SellJ", 10: "SellC", 11: "UseC", 12: "Voucher",
    13: "Booster", 14: "PickPack", 15: "SwpJL", 16: "SwpJR", 17: "SwpHL", 18: "SwpHR",
    22: "BuyUse", SWAP_BUY_ATYPE: "SwapBuy",
}

def xray(mode: str, model, n_eps: int = 5):
    print(f"\n================ X-RAY GYM {mode} ({CKPT}) ================")
    gym = FocusedGymEnv(gym_stage=mode, seed=777)
    for ep in range(n_eps):
        gym.reset()
        init_j = [j.key for j in gym.env.game.jokers]
        acts = Counter()
        pack_picks = Counter()
        j_buys = []
        hands_l10 = []
        steps = 0
        for _ in range(300):
            k = gym.k_tot
            with torch.no_grad():
                logits, val = model(
                    torch.from_numpy(gym.obs_row[None]),
                    torch.from_numpy(gym.apack[None, :k]),
                    round_played=torch.from_numpy(gym.rplay[None]),
                    deck_feats=torch.from_numpy(gym.deckf[None]),
                )
                a_idx = int(logits[0].argmax().item())
            pw = int(gym.apack[a_idx])
            at = (pw >> 17) & 0x3F
            ent = ((pw >> 12) & 0x1F) - 1
            acts[AT_NAMES.get(at, f"at{at}")] += 1
            g = gym.env.game
            if at == 14:
                pc = getattr(g, "pack_cards", [])
                if 0 <= ent < len(pc):
                    pack_picks[pc[ent].key] += 1
            elif at == 8:
                sj = getattr(g, "shop_jokers", [])
                if 0 <= ent < len(sj):
                    j_buys.append(sj[ent].key)
            elif at == SWAP_BUY_ATYPE:
                bs = (pw & 0xFFF) - 1
                sj = getattr(g, "shop_jokers", [])
                if 0 <= bs < len(sj):
                    j_buys.append("SB:" + sj[bs].key)
            r, done, info = gym.step(a_idx, pw)
            steps += 1
            if info.get("hand_l10", 0.0) > 0:
                hands_l10.append(round(float(info["hand_l10"]), 2))
            if done:
                g_end = gym.env.game
                final_j = [j.key for j in g_end.jokers]
                dk = g_end.deck
                n_dk = len(dk)
                n_k = sum(1 for c in dk if getattr(c, "rank", "") == "King" or "King" in str(c))
                n_st = sum(1 for c in dk if getattr(c, "key", "") == "m_steel")
                n_gl = sum(1 for c in dk if getattr(c, "key", "") == "m_glass")
                n_rs = sum(1 for c in dk if str(getattr(c, "seal", "") or "").lower() == "red")
                print(f"Ep {ep+1} ({steps:3d} st) | best_l10={info['best_l10']:.2f} rew={r:.2f} | hands={hands_l10}")
                print(f"   InitJ={init_j} -> FinalJ={final_j}")
                print(f"   Acts={dict(acts.most_common(8))}")
                if j_buys:
                    print(f"   JBuys={j_buys[:12]}")
                if pack_picks:
                    print(f"   PackPicks={dict(pack_picks.most_common(10))}")
                print(f"   Deck(n={n_dk}): steel={n_st} glass={n_gl} red_seal={n_rs} deckf_kings={gym.deckf[0]*n_dk:.1f}")
                break

def main():
    model, ckpt = load_model_from_checkpoint(CKPT, torch.device("cpu"))
    if len(sys.argv) > 3:
        dp = float(sys.argv[3])
        from src.model import BalatroEntityActionNet, ModelConfig
        mc = dict(ckpt["model_config"])
        mc["use_death_pack_prior"] = True
        m2 = BalatroEntityActionNet(ModelConfig(**mc))
        m2.load_weights_flexible(ckpt["model_state_dict"])
        with torch.no_grad():
            m2.death_pack_prior[0] = dp
        m2.eval()
        model = m2
        print(f"Applied preview death_pack_prior = [{dp:+.2f}]")
    modes = sys.argv[2].split(",") if len(sys.argv) > 2 else ["A1", "B1"]
    for m in modes:
        xray(m, model, n_eps=5)

if __name__ == "__main__":
    main()
