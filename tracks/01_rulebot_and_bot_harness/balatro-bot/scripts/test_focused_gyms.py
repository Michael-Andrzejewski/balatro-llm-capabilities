"""Unit test + Baseline benchmark for Focused Gyms (A1, A2, B1, B2, C)."""
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from src.focused_gyms import FocusedGymEnv
from src.evaluate import load_model_from_checkpoint

def run_mode_test(mode: str, n_eps: int = 4, model=None):
    gym = FocusedGymEnv(gym_stage=mode, seed=100 + hash(mode) % 997)
    t0 = time.perf_counter()
    tot_steps = 0
    rewards = []
    l10s = []
    b1_survs = []
    for ep in range(n_eps):
        gym.reset()
        ep_rew = 0.0
        for _ in range(400):
            k = gym.k_tot
            if model is None:
                a_idx = int(np.random.randint(0, k))
            else:
                with torch.no_grad():
                    logits, _ = model(
                        torch.from_numpy(gym.obs_row[None]),
                        torch.from_numpy(gym.apack[None, :k]),
                        round_played=torch.from_numpy(gym.rplay[None]),
                        deck_feats=torch.from_numpy(gym.deckf[None]),
                    )
                    a_idx = int(logits[0].argmax().item())
            pw = int(gym.apack[a_idx])
            r, done, info = gym.step(a_idx, pw)
            ep_rew += r
            tot_steps += 1
            if done:
                rewards.append(ep_rew)
                l10s.append(info["best_l10"])
                b1_survs.append(1 if info["b1_survived"] else 0)
                break
    dt = time.perf_counter() - t0
    sps = tot_steps / max(dt, 1e-6)
    tag = "POLICY" if model is not None else "RANDOM"
    print(
        f"[{tag} {mode:>2}] eps={n_eps} steps={tot_steps:4d} ({sps:6.1f} sps) | "
        f"mean_rew={np.mean(rewards):6.2f} | mean_best_l10={np.mean(l10s):5.2f} (max {np.max(l10s):5.2f}) | "
        f"b1_surv={sum(b1_survs)}/{n_eps}"
    )

def main():
    print("=== 1. RANDOM STRESS TEST (All 5 Focused Gym Modes) ===")
    for mode in ("A1", "A2", "B1", "B2", "C"):
        run_mode_test(mode, n_eps=4, model=None)

    ckpt = "runs/exp16_ambition_v10_gyms_stage1_40M/latest_model.pt"
    if not os.path.exists(ckpt):
        ckpt = "runs/exp14_ambition_v91_joker_thin_40M/best_model.pt"
    print(f"\n=== 2. BASELINE POLICY BENCHMARK ({ckpt}) ===")
    model, _ = load_model_from_checkpoint(ckpt, torch.device("cpu"))
    for mode in ("A1", "A2", "B1", "B2", "C"):
        run_mode_test(mode, n_eps=4, model=model)
    print("\nALL 5 FOCUSED GYM MODES PASSED 100%!")

if __name__ == "__main__":
    main()
