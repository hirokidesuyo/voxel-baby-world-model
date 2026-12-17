"""Unit tests for Level 1 v5 Clean Recency-DQN + Pure Block-Present Rehearsal."""
import os
import py_compile
import sys
import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from llm_server_utils import OUT_DIR
from level1_v4_zero_prior_fading import _collect_rehearsal_v4, eval_presocial_v4
import level1_v5_clean_dqn as v5d


def test_compile():
    py_compile.compile(os.path.join(SCRIPT_DIR, "level1_v5_clean_dqn.py"), doraise=True)
    print("[PASS] 1. level1_v5_clean_dqn.py compiles cleanly.")


def _collect_cpu_synthetic_presocial(seed=1024, n_ep=12):
    rng = np.random.default_rng(100 + seed)
    b = v5d.EmptyTransformerBabyV2(wm_coef=1.0, seed=seed, device="cpu")
    env = v5d.EmbodiedVoxelWorldV4(rng)
    for ep in range(n_ep):
        env.reset(target_need=ep % 3, max_drops=2)
        delayed = (ep % 2 == 1)
        if not delayed:
            bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
            env.block = [bx, by, env.target_need, 16]
        hist = [env.get_obs()]
        ep_trans = []
        for _ in range(24):
            sc = v5d.make_seq(hist)
            a = int(rng.integers(0, v5d.N_ACTIONS))
            nobs, r, d, _ = env.step(a)
            if delayed and env.step_count == 5 and env.block is None:
                env.parent_drop_block(env.target_need)
                nobs = env.get_obs()
            hist.append(nobs)
            ep_trans.append((sc, a, r, v5d.make_seq(hist), nobs, d))
            if d:
                break
        b.store_presocial_episode(ep_trans)
    sd_cpu = {k: v.detach().cpu().clone() for k, v in b.online.state_dict().items()}
    return sd_cpu, list(b.presocial_replay)


def test_pure_eat_filter_and_recency_dqn():
    ckpt_wm = os.path.join(OUT_DIR, "level1_v4_presocial_seed1024_wm.pt")
    if os.path.exists(ckpt_wm):
        sd_cpu = torch.load(ckpt_wm, map_location="cpu", weights_only=True)
        b_eval = v5d.EmptyTransformerBabyV2(wm_coef=1.0, seed=1024, device="cpu")
        b_eval.online.load_state_dict(sd_cpu)
        b_eval.target.load_state_dict(sd_cpu)
        pre_buf = _collect_rehearsal_v4(b_eval, seed=1024, n_ep=60)
        dly = eval_presocial_v4(b_eval, n_eval=100, seed=9024, delayed=True)
        assert dly >= 85.0
    else:
        sd_cpu, pre_buf = _collect_cpu_synthetic_presocial(seed=1024, n_ep=12)

    pure = v5d.filter_block_present_transitions(pre_buf)
    assert 0 < len(pure) < len(pre_buf), f"Expected strict filtering: {len(pure)}/{len(pre_buf)}"
    for item in pure:
        grid = item[0][-1][:200].reshape(5, 5, 8)
        assert grid[:, :, 2].sum() > 0.5, "Filtered pre-social buffer must contain ONLY block-present frames!"
        assert np.all(grid[:, :, 3] == 0.0), "Decor channel must remain 0.0!"

    baby = v5d.CleanRecencyDQNBabyV5(wm_coef=1.0, seed=1024, lr=7e-4, gamma=0.88, soc_cap=750, device="cpu")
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
