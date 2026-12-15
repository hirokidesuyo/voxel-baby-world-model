"""
Unit tests for Level 1 v2 (revised timeline + delayed t=5 pre-social + anti-poison prompts):
  1. py_compile
  2. Strict balanced need sequence for 90 episodes (30/30/30) and {0,1,2} in every triplet
  3. New timeline frailty (hp 14.0 -> 9.5 -> 5.0 on 2 wrong blocks), zero gauge leak, 3-need byte indistinguishability
  4. Build & verify v2b GPU Pre-social checkpoints (wm & nowm) -> delayed_eval_eat_rate >= 85% + social hybrid update
"""
import collections
import os
import py_compile
import sys
import time
import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/voxel_baby_exp")

import level1_v2_embodied_baby as l1v2


def test_compile():
    py_compile.compile("D:/voxel_baby_exp/level1_v2_embodied_baby.py", doraise=True)
    print("[PASS] 1. level1_v2_embodied_baby.py compiles cleanly.")


def test_balanced_need_seq_90():
    seq = l1v2.build_balanced_need_seq(90, seed=2026)
    assert len(seq) == 90
    cnt = collections.Counter(seq)
    assert cnt[0] == 30 and cnt[1] == 30 and cnt[2] == 30, f"Unbalanced seq: {cnt}"
    for b in range(0, 90, 3):
        assert set(seq[b:b + 3]) == {0, 1, 2}, f"Triplet {b} not balanced: {seq[b:b+3]}"
    print("[PASS] 2. Balanced need_seq(90) -> 30/30/30 overall, {0,1,2} in every triplet.")


def test_timeline_frailty_and_byte_indistinguishability():
    forbidden = ["hunger", "thirst", "warmth", "hp", "空腹", "渇き", "寒さ", "体力", "target_need", "4.2", "14.0", "18.0"]
    actions = [0, 4, 6, 7, 2, 5, 6, 3, 1, 7, 4, 0, 6, 5, 7, 1, 2, 4, 6, 7]
    obs_by_need = {}
    sum_by_need = {}
    for tn in (0, 1, 2):
        env = l1v2.EmbodiedVoxelWorldV2(np.random.default_rng(123))
        obs0 = env.reset(target_need=tn)
        assert env.max_steps == 24 and env.max_drops_per_ep == 2 and env.hp == 14.0
        assert obs0.shape == (l1v2.OBS_DIM_V2,), f"Unexpected obs shape: {obs0.shape}"
        env.x, env.y = 2, 2
        env.rng = np.random.default_rng(999)
        texts = []
        for t, a in enumerate(actions, 1):
            env.step(a)
            if t % 5 == 0:
                txt = env.build_parent_observation(last_n=5)
                for bad in forbidden:
                    assert bad not in txt, f"Leak '{bad}' in obs: {txt}"
                texts.append(txt)
        obs_by_need[tn] = texts
        summ = l1v2.build_episode_diary_summary(
            1, False, True, [{"color": 0, "outcome": "wrong"}], texts[0], texts[-1]
        )
        for bad in forbidden:
            assert bad not in summ, f"Leak '{bad}' in diary summary: {summ}"
        sum_by_need[tn] = summ

    assert obs_by_need[0] == obs_by_need[1] == obs_by_need[2]
    assert sum_by_need[0] == sum_by_need[1] == sum_by_need[2]

    # Verify 2-wrong-block frailty transitions: 14.0 -> 9.5 (薄い灰色) -> 5.0 (くすんだ灰色)
    env_w = l1v2.EmbodiedVoxelWorldV2(np.random.default_rng(7))
    env_w.reset(target_need=0)
    env_w.x, env_w.y = 2, 2
    env_w.block = [2, 2, 1, 10]
    _, _, _, info1 = env_w.step(6)
    assert info1["eat_outcome"] == "wrong" and abs(env_w.hp - 9.5) < 1e-5
    assert env_w.get_physical_signs()["body_color"] == "薄い灰色"

    env_w.block = [2, 2, 2, 10]
    _, _, _, info2 = env_w.step(6)
    assert info2["eat_outcome"] == "wrong" and abs(env_w.hp - 5.0) < 1e-5
    assert env_w.get_physical_signs()["body_color"] == "くすんだ灰色"
    assert not env_w.done
    print("[PASS] 3. New timeline frailty (hp 14.0->9.5->5.0), zero gauge leak, 3-need byte-identical obs.")


def test_v2b_presocial_and_social_step():
    t0 = time.time()
    assets = l1v2.build_presocial_assets()
    for mode in ("wm", "nowm"):
        sd_cpu, pre_buf, pre_stats = assets[mode]
        assert pre_stats["delayed_eval_eat_rate"] >= 85.0, f"{mode} delayed eat rate too low: {pre_stats}"
        if mode == "wm" and "wm_loss_early" in pre_stats:
            assert pre_stats["wm_loss_late"] < pre_stats["wm_loss_early"], "WM loss did not decrease!"

    sd_cpu, pre_buf, _ = assets["wm"]
    baby = l1v2.EmptyTransformerBabyV2(wm_coef=1.0, seed=42)
    baby.load_presocial_checkpoint(sd_cpu, pre_buf)
    assert str(baby.device) == "cpu"

    env = l1v2.EmbodiedVoxelWorldV2(np.random.default_rng(1))
    obs = env.reset(target_need=0)
    hist = [obs]
    trans = []
    for _ in range(10):
        sc = l1v2.make_seq(hist)
        a = baby.act(hist, eps=0.2)
        nobs, r, done, _ = env.step(a)
        hist.append(nobs)
        trans.append((sc, a, r, l1v2.make_seq(hist), nobs, done))
        if done:
            break
    baby.store_social_episode(trans)
    wl = baby.train_step(batch_size=32, use_social=True)
    assert wl is not None and np.isfinite(wl)
    print(f"[PASS] 4. Pre-social v2b ({time.time()-t0:.1f}s) & CPU social update OK (wm={wl:.5f}).")


if __name__ == "__main__":
    test_compile()
    test_balanced_need_seq_90()
    test_timeline_frailty_and_byte_indistinguishability()
    test_v2b_presocial_and_social_step()
    print("\nALL REVISED v2b UNIT TESTS PASSED!")
