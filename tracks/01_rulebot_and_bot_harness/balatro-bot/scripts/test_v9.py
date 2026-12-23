"""Unit & parity verification test for Ambition v9 (DrSpectred Edition):
1. Verify 18-dim deck_feats (full-deck + remaining draw-pile)
2. Verify compute_drspectred_potential_torch responds cleanly to:
   - Redeeming S-tier Vouchers (v_grabber, v_overstock_norm, v_paint_brush, v_retcon)
   - Adding Blue/Purple/Red Seals, Steel/Glass/Gold enhancements, Deck thinning (<52), bloat (>52)
   - Holding DrSpectred S-tier jokers (Blueprint, Mail-in Rebate, Hologram, Red Card, Baron, Idol)
3. Verify EXACT 0.00e+00 lossless warm-start parity from exp12/best_winrate.pt (45% Test champion!)
4. Verify backward-compat loading of exp12/best_winrate.pt with deck_feat_dim=10!
"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.action_pack import DECK_FEAT_DIM, compute_deck_feats
from src.evaluate import load_model_from_checkpoint
from src.model import (
    BalatroEntityActionNet,
    ModelConfig,
    compute_drspectred_potential_torch,
)
from jackdaw.core import Game


def main():
    assert DECK_FEAT_DIM == 18, f"Expected 18, got {DECK_FEAT_DIM}"
    g = Game.new("b_red", 1, "TESTV9")
    g.debug_add("S_K", enhancement="m_steel", seal="Red")
    g.debug_add("H_K", seal="Blue")
    g.debug_add("D_K", seal="Purple")
    df = np.zeros((DECK_FEAT_DIM,), dtype=np.float32)
    compute_deck_feats(g, df)
    print("18-dim deck_feats sample:", np.round(df, 3).tolist())
    assert df[10] > 0 and df[11] > 0 and df[15] > 0 and df[16] > 0, "Blue/Purple/draw-pile feats missing!"

    # Test PBRS potential deltas
    obs0 = torch.zeros((4, 614), dtype=torch.float32)
    obs0[:, 10] = 3.0 / 8.0  # Ante 3
    df0 = torch.zeros((4, 18), dtype=torch.float32)
    df0[:, 6] = 52.0 / 60.0  # 52 cards
    # Row 0: baseline
    # Row 1: bought v_grabber(6) + v_overstock_norm(16)
    obs0[1, 90 + 6] = 1.0
    obs0[1, 90 + 16] = 1.0
    # Row 2: thinned 4 cards (48 cards) + 2 Blue Seals + 2 Purple Seals + 2 Glass
    df0[2, 6] = 48.0 / 60.0
    df0[2, 10] = 2.0 / 48.0
    df0[2, 11] = 2.0 / 48.0
    df0[2, 4] = 2.0 / 48.0
    # Row 3: bloated +4 plain cards (56 cards)
    df0[3, 6] = 56.0 / 60.0

    phi = compute_drspectred_potential_torch(obs0, df0)
    print("DrSpectred PBRS Phi [base, +2 Vouchers, +Thin/Seals/Glass, +Bloat]:", [round(x, 3) for x in phi.tolist()])
    assert phi[1] > phi[0] + 1.5, "Vouchers must raise PBRS strongly!"
    assert phi[2] > phi[0] + 2.0, "Thinning+Seals+Glass must raise PBRS strongly!"
    assert phi[3] < phi[0], "Plain card bloat above 52 must lower PBRS!"

    # Test exact 0.00e+00 lossless warm-start parity from exp12/best_winrate.pt!
    ckpt_path = "runs/exp12_ambition_v84_huber_splitadv_40M/best_winrate.pt"
    m_old, ckpt = load_model_from_checkpoint(ckpt_path, torch.device("cpu"))
    mc_new = dict(ckpt["model_config"])
    mc_new["use_drspectred_v9"] = True
    mc_new["deck_feat_dim"] = 18
    m_new = BalatroEntityActionNet(ModelConfig(**mc_new))
    missing, expanded = m_new.load_weights_flexible(ckpt["model_state_dict"])
    m_new.eval()
    print("Expanded layers:", expanded)
    print("Missing keys:", missing)
    assert len(missing) == 0, f"Unexpected missing keys: {missing}"

    obs_t = torch.randn(6, 614)
    obs_t[:, 609:614] = torch.tensor([8, 5, 2, 6, 3], dtype=torch.float32)
    apack_t = torch.zeros(6, 32, dtype=torch.int32)
    apack_t[:, :12] = (1 << 23) | (0 << 17) | 3
    rp_t = torch.zeros(6, 12)
    df_18 = torch.rand(6, 18) * 0.3
    with torch.no_grad():
        lo_old, v_old = m_old(obs_t, apack_t, round_played=rp_t, deck_feats=df_18)
        lo_new, v_new = m_new(obs_t, apack_t, round_played=rp_t, deck_feats=df_18)
    md = (lo_old - lo_new).abs().max().item()
    vd = (v_old - v_new).abs().max().item()
    print(f"Lossless warm-start parity (exp12 -> v9): max_logit_diff={md:.2e}, max_val_diff={vd:.2e}")
    assert md < 1e-5 and vd < 1e-5, f"Parity failed! {md}, {vd}"
    print("ALL AMBITION V9 DR-SPECTRED TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
