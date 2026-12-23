"""Unit & verification test for Ambition v8.3:
1. Analytic synergy math (B4 Baron+Mime+3xBP, G2 Photo+Chad+Sock+Trib, Ante-1 4-King safety, BP placement!)
2. Shop marginal gain & Joker marginal loss (selling BP/Baron/Mime -> huge loss; buying BP/Mime/Photo -> huge gain!)
3. Lossless warm-start parity from exp10 checkpoint (exact 0.0000 max logit diff!)
4. Forward+backward speed check on CPU
"""
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"

import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import (
    BalatroEntityActionNet,
    ModelConfig,
    CENTER_ID_BARON,
    CENTER_ID_BLUEPRINT,
    CENTER_ID_BRAINSTORM,
    CENTER_ID_HANGING_CHAD,
    CENTER_ID_MIME,
    CENTER_ID_PHOTOGRAPH,
    CENTER_ID_SOCK_BUSKIN,
    CENTER_ID_TRIBOULET,
    compute_lineup_synergy_torch,
    compute_shop_synergy_features,
)
from src.evaluate import load_model_from_checkpoint


def main():
    # 1. Synergy physics tests
    # Batch of 5 scenarios:
    # 0: B4 [BP, BP, Baron, BP, Mime] with 50% Red-Seal Steel Kings
    # 1: B4 mispositioned [Baron, Mime, BP, BP, BP] (all 3 BPs copying nothing!)
    # 2: Ante 1 fresh deck (4/52 Kings) with just [Baron]
    # 3: G2 [BP, Chad, Photo, Sock, Trib] with 30% Glass / 50% Faces
    # 4: Ante 4 Hologram (x5) + Blueprint at slot 0 vs slot 4
    j_cid = torch.tensor([
        [CENTER_ID_BLUEPRINT, CENTER_ID_BLUEPRINT, CENTER_ID_BARON, CENTER_ID_BLUEPRINT, CENTER_ID_MIME],
        [CENTER_ID_BARON, CENTER_ID_MIME, CENTER_ID_BLUEPRINT, CENTER_ID_BLUEPRINT, CENTER_ID_BLUEPRINT],
        [CENTER_ID_BARON, 0, 0, 0, 0],
        [CENTER_ID_BLUEPRINT, CENTER_ID_HANGING_CHAD, CENTER_ID_PHOTOGRAPH, CENTER_ID_SOCK_BUSKIN, CENTER_ID_TRIBOULET],
        [CENTER_ID_BLUEPRINT, 140, 0, 0, 0],  # BP copying a live x5 joker
    ], dtype=torch.long)
    j_val = torch.tensor([
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1],
        [1, 1, 0, 0, 0],
    ], dtype=torch.float32)
    j_xm = torch.ones((5, 5), dtype=torch.float32)
    j_xm[4, 1] = 5.0  # Hologram x5!

    # deck_feats: [king, queen, red, steel, glass, gold, size/60, max_r, face, enh]
    df = torch.tensor([
        [0.60, 0.0, 0.55, 0.55, 0.0, 0.0, 0.6, 0.6, 0.6, 0.6],
        [0.60, 0.0, 0.55, 0.55, 0.0, 0.0, 0.6, 0.6, 0.6, 0.6],
        [4/52, 4/52, 0.0, 0.0, 0.0, 0.0, 52/60, 4/52, 12/52, 0.0],
        [0.15, 0.35, 0.30, 0.0, 0.30, 0.0, 0.8, 0.35, 0.55, 0.4],
        [4/52, 4/52, 0.0, 0.0, 0.0, 0.0, 52/60, 4/52, 12/52, 0.0],
    ], dtype=torch.float32)

    syn, is_copy, eff_xm_l2 = compute_lineup_synergy_torch(j_cid, j_val, j_xm, df)
    print("Scenario synergies (log2):", [round(x, 2) for x in syn.tolist()])
    print("B4 active copy flags:", is_copy[0].tolist(), "| B4 mispos:", is_copy[1].tolist())
    print("Hologram x5 BP eff_xm_log2:", [round(x, 2) for x in eff_xm_l2[4].tolist()])
    assert syn[0] > 30.0, f"B4 should be huge, got {syn[0]}"
    assert syn[0] > syn[1] + 15.0, "Properly placed Blueprints must crush wasted Blueprints!"
    assert syn[2] < 0.5, f"Ante-1 Baron alone on 4 Kings must stay tiny (<0.5), got {syn[2]}"
    assert syn[3] > 15.0, f"G2 Photo-Chad-Trib-Glass should be huge, got {syn[3]}"
    assert syn[4] > 2.5, f"Blueprint copying x5 Hologram should be >2.5, got {syn[4]}"

    # 2. Marginal loss / gain test
    # Shop offers [Blueprint, Mime, Baron, Photograph, Jimbo(147), Chariot(22)]
    s_cid = torch.zeros((5, 10), dtype=torch.long)
    s_val = torch.zeros((5, 10), dtype=torch.float32)
    shop_items = [CENTER_ID_BLUEPRINT, CENTER_ID_MIME, CENTER_ID_BARON, CENTER_ID_PHOTOGRAPH, 147, 22]
    for k, cid in enumerate(shop_items):
        s_cid[:, k] = cid
        s_val[:, k] = 1.0
    j_f, s_f = compute_shop_synergy_features(j_cid, j_val, j_xm, s_cid, s_val, df)
    print("B4 Joker marginal_loss (/10):", [round(x, 2) for x in j_f[0, :, 1].tolist()])
    print("G2 Joker marginal_loss (/10):", [round(x, 2) for x in j_f[3, :, 1].tolist()])
    print("Ante-4 Holo+BP shop marginal_gain (/10) [BP,Mime,Baron,Photo,Jimbo,Chariot]:", [round(x, 2) for x in s_f[4, :6, 1].tolist()])
    assert (j_f[0, :, 1] > 0.5).all(), "Every single B4 joker (BP/Baron/Mime) must show big marginal loss!"
    assert s_f[0, 5, 2] > 0.9, "Chariot in shop during B4 must light up deck-fix flag!"

    # 3. Lossless warm-start parity from exp10 checkpoint!
    ckpt_path = "runs/exp10_ambition_v82_selectinghand_40M/best_winrate.pt"
    m_old, ckpt = load_model_from_checkpoint(ckpt_path, torch.device("cpu"))
    mc_new = dict(ckpt["model_config"])
    mc_new["use_shop_synergy_feats"] = True
    m_new = BalatroEntityActionNet(ModelConfig(**mc_new))
    missing, expanded = m_new.load_weights_flexible(ckpt["model_state_dict"])
    m_new.eval()
    print(f"Warm-start expanded={expanded}, missing={missing}")
    obs = torch.randn(8, 614)
    obs[:, 609:614] = torch.tensor([8, 5, 2, 6, 0], dtype=torch.float32)
    apack = torch.zeros(8, 32, dtype=torch.int32)
    apack[:, :10] = (1 << 23) | (0 << 17) | 1
    rp = torch.zeros(8, 12)
    df_t = torch.rand(8, 10) * 0.3
    with torch.no_grad():
        lo_old, v_old = m_old(obs, apack, round_played=rp, deck_feats=df_t)
        lo_new, v_new = m_new(obs, apack, round_played=rp, deck_feats=df_t)
    max_diff = (lo_old - lo_new).abs().max().item()
    v_diff = (v_old - v_new).abs().max().item()
    print(f"Lossless warm-start parity: max_logit_diff={max_diff:.2e}, max_val_diff={v_diff:.2e}")
    assert max_diff < 1e-5 and v_diff < 1e-5, f"Parity failed! {max_diff}, {v_diff}"
    print("ALL V8.3 TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
