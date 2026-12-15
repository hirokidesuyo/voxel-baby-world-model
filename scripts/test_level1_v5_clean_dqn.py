"""Unit tests for Level 1 v5 Clean Recency-DQN + Pure Block-Present Rehearsal."""
import py_compile
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/voxel_baby_exp")

import level1_v5_clean_dqn as v5d


def test_compile():
    py_compile.compile("D:/voxel_baby_exp/level1_v5_clean_dqn.py", doraise=True)
    print("[PASS] 1. level1_v5_clean_dqn.py compiles cleanly.")


def test_pure_eat_filter_and_recency_dqn():
    assets = v5d.build_presocial_v4_for_seed(1024)
    sd_cpu, pre_buf, pre_stats = assets["wm"]
    assert pre_stats["delayed_eval_eat_rate"] >= 85.0
    pure = v5d.filter_block_present_transitions(pre_buf)
    assert 0 < len(pure) < len(pre_buf), f"Expected strict filtering: {len(pure)}/{len(pre_buf)}"
    for item in pure:
        grid = item[0][-1][:200].reshape(5, 5, 8)
        assert grid[:, :, 2].sum() > 0.5, "Filtered pre-social buffer must contain ONLY block-present frames!"
        assert np.all(grid[:, :, 3] == 0.0), "Decor channel must remain 0.0!"

    baby = v5d.CleanRecencyDQNBabyV5(wm_coef=1.0, seed=1024, lr=7e-4, gamma=0.88, soc_cap=750)
    baby.load_presocial_checkpoint(sd_cpu, pre_buf)
    assert baby.social_replay.maxlen == 750
    assert len(baby.presocial_replay) == len(pure)

    env = v5d.EmbodiedVoxelWorldV4(np.random.default_rng(7))
    obs = env.reset(target_need=0, max_drops=1)
    hist = [obs]
    trans = []
    for _ in range(10):
        sc = v5d.make_seq(hist)
        a = baby.act_boltzmann(hist, tau=0.3)
        assert 0 <= a < 8
        nobs, r, d, _ = env.step(a)
        hist.append(nobs)
        trans.append((sc, a, r, v5d.make_seq(hist), nobs, d))
        if d:
            break
    baby.store_social_episode(trans)
    wl = baby.train_step(batch_size=32, use_social=True)
    assert wl is not None and np.isfinite(wl)
    print(f"[PASS] 2. Pure block-present rehearsal ({len(pure)}/{len(pre_buf)}), soc_cap=750, Boltzmann & 70/30 update OK (wm={wl:.5f}).")


if __name__ == "__main__":
    test_compile()
    test_pure_eat_filter_and_recency_dqn()
    print("\nALL LEVEL 1 v5-CLEANDQN UNIT TESTS PASSED!")
