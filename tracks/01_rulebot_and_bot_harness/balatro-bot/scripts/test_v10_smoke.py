"""End-to-end smoke test for Ambition v10: Death order parity + 3-stream ParallelBalatroVecEnv."""
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from src.action_pack import ParallelBalatroVecEnv
from src.model import BalatroEntityActionNet, ModelConfig
from src.evaluate import load_model_from_checkpoint

def main():
    ckpt_path = "runs/exp14_ambition_v91_joker_thin_40M/best_model.pt"
    m_old, ckpt = load_model_from_checkpoint(ckpt_path, torch.device("cpu"))
    mc = dict(ckpt["model_config"])
    mc["use_death_order_feats"] = True
    mc["use_stier_shop_prior"] = True
    m_new = BalatroEntityActionNet(ModelConfig(**mc))
    missing, expanded = m_new.load_weights_flexible(ckpt["model_state_dict"])
    m_new.eval()
    print("Expanded:", expanded, "| Missing:", missing)

    # Verify exact 0.00e+00 lossless parity on random obs+actions
    env = ParallelBalatroVecEnv(
        num_envs=16,
        num_workers=4,
        env_threads_per_worker=1,
        seed=42,
        max_steps=500,
        enrich_pv=True,
        late_ante_workers=1,
        gym_workers=2,
        gym_stage="stage1",
        gym_tarot_packs_1b=25,
        use_swap_buy=True,
        use_deck_feats=True,
        end_on_win=False,
    )
    try:
        obs, apack, alen, rplay, deckf = env.reset()
        print(f"Streams: full={(~env.is_late_env & ~env.is_gym_env).sum()}, late={env.is_late_env.sum()}, gym={env.is_gym_env.sum()}")
        with torch.no_grad():
            max_a = int(alen.max())
            l1, v1 = m_old(torch.from_numpy(obs), torch.from_numpy(apack[:, :max_a]), round_played=torch.from_numpy(rplay), deck_feats=torch.from_numpy(deckf))
            l2, v2 = m_new(torch.from_numpy(obs), torch.from_numpy(apack[:, :max_a]), round_played=torch.from_numpy(rplay), deck_feats=torch.from_numpy(deckf))
            ld = (l1 - l2).abs().max().item()
            vd = (v1 - v2).abs().max().item()
        print(f"Lossless v9.1 -> v10 parity: max_logit_diff={ld:.2e}, max_val_diff={vd:.2e}")
        assert ld < 1e-5 and vd < 1e-5

        t0 = time.perf_counter()
        for step in range(20):
            acts = np.array([int(np.random.randint(0, int(alen[i]))) for i in range(16)], dtype=np.int64)
            obs, apack, alen, rplay, deckf, rew, done, trunc = env.step(acts)
            assert (alen >= 1).all(), f"Zero legal actions at step {step}!"
        dt = time.perf_counter() - t0
        print(f"20 parallel 3-stream steps (320 env-steps) OK in {dt*1000:.1f}ms ({320/dt:.0f} sps)!")
    finally:
        env.close()
    print("AMBITION V10 3-STREAM SMOKE TEST PASSED 100%!")

if __name__ == "__main__":
    main()
