"""CPU-only smoke test for v6 Go-Explore vec env, async double-buffering, and PROMO_SEEDS."""

from __future__ import annotations

import time
import numpy as np

from src.action_pack import ParallelBalatroVecEnv
import src.evaluate
import src.train_ppo  # noqa: F401


def main() -> None:
    print(
        f"PROMO_SEEDS: {len(src.evaluate.PROMO_SEEDS)} seeds "
        f"({src.evaluate.PROMO_SEEDS[0]}..{src.evaluate.PROMO_SEEDS[-1]})"
    )
    env = ParallelBalatroVecEnv(
        num_envs=16,
        num_workers=4,
        env_threads_per_worker=1,
        seed=123,
        late_ante_workers=2,
        snap_min_ante=1,
        snap_max_ante=3,
    )
    try:
        print("worker_is_late:", env.worker_is_late, "half_slices:", env.half_slice(0), env.half_slice(1))
        obs, ap, al, rp = env.reset()
        assert obs.shape == (16, 614)
        t0 = time.perf_counter()
        for _ in range(30):
            a0 = np.zeros(8, dtype=np.int64)
            a1 = np.zeros(8, dtype=np.int64)
            env.start_step_half(0, a0)
            env.start_step_half(1, a1)
            env.finish_step_half(0)
            env.finish_step_half(1)
        dt = time.perf_counter() - t0
        print(
            f"Async 30 steps x 16 envs OK in {dt:.2f}s | "
            f"snap_pool_counts={env.snap_pool_counts()} | captured={env._snaps_captured_total}"
        )
        assert env.snap_pool_size() > 0, "Expected snapshots captured!"
        for _ in range(20):
            env.step(np.zeros(16, dtype=np.int64))
        print(
            f"Sync 20 steps OK | snap_pool_counts={env.snap_pool_counts()} | "
            f"captured={env._snaps_captured_total}"
        )
    finally:
        env.close()
    print("ALL V6 SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
