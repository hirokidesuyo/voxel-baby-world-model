"""
Unit tests for Level 1 v3:
  1. py_compile
  2. Balanced 120-episode need sequence (40/40/40 overall, {0,1,2} in every triplet)
  3. EmbodiedVoxelWorldV3: unpenalized wrong block (reward >= 0, hp 14.0 -> 10.5 pale gray) + zero gauge leak + 3-need byte equality
  4. ParentObservationLedger: zero target_need reference, ignores expired/pending, records only visually observed outcomes, zero forbidden tokens
  5. Reused Pre-social v2b + EmptyTransformerBabyV3 (gamma=0.88, 85/15 social mix) update OK
"""
import collections
import inspect
import py_compile
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/voxel_baby_exp")

import level1_v3_coevolution as l1v3


def test_compile():
    py_compile.compile("D:/voxel_baby_exp/level1_v3_coevolution.py", doraise=True)
    print("[PASS] 1. level1_v3_coevolution.py compiles cleanly.")


def test_balanced_120():
    seq = l1v3.build_balanced_need_seq(120, seed=2026)
    cnt = collections.Counter(seq)
    assert len(seq) == 120 and cnt[0] == 40 and cnt[1] == 40 and cnt[2] == 40
    for b in range(0, 120, 3):
        assert set(seq[b:b + 3]) == {0, 1, 2}
    print("[PASS] 2. Balanced need_seq(120) -> 40/40/40 overall, {0,1,2} in every triplet.")


def test_v3_world_unpenalized_and_gauge_free():
    forbidden = ["hunger", "thirst", "warmth", "hp", "空腹", "渇き", "寒さ", "体力", "target_need", "4.2", "14.0", "18.0"]
    actions = [0, 4, 6, 7, 2, 5, 6, 3, 1, 7, 4, 0, 6, 5, 7]
    obs_by_need = {}
    for tn in (0, 1, 2):
        env = l1v3.EmbodiedVoxelWorldV3(np.random.default_rng(123))
        env.reset(target_need=tn)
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
    assert obs_by_need[0] == obs_by_need[1] == obs_by_need[2]

    # Wrong block contact: ZERO negative reward penalty, hp 14.0 -> 10.5 (薄い灰色)
    env_w = l1v3.EmbodiedVoxelWorldV3(np.random.default_rng(7))
    env_w.reset(target_need=0)
    env_w.x, env_w.y = 2, 2
    env_w.block = [2, 2, 1, 10]
    _, rew, done, info = env_w.step(6)
    assert info["eat_outcome"] == "wrong"
    assert rew >= 0.0, f"Wrong block should NOT have negative reward penalty, got {rew}"
    assert abs(env_w.hp - 10.5) < 1e-5, f"Expected hp=10.5, got {env_w.hp}"
    assert env_w.get_physical_signs()["body_color"] == "薄い灰色"
    assert not done
    # HP reaching 0: visible death event fires, but ZERO negative death reward penalty (prevents block avoidance)
    env_w.needs[0] = 0.0
    env_w.hp = 1.0
    _, rew_dead, done_dead, _ = env_w.step(5)
    assert done_dead and env_w.hp == 0.0 and rew_dead >= 0.0, f"Death should have no negative reward penalty, got {rew_dead}"
    assert any("動かなくなった" in ev for ev in env_w.world_events)
    print("[PASS] 3. Unpenalized wrong-block frailty & zero death penalty (rew>=0, hp 14.0->10.5), zero gauge leak, 3-need byte-identical obs.")


def test_ledger_leak_free():
    sig = inspect.signature(l1v3.ParentObservationLedger.record_from_world_observation)
    assert "target_need" not in sig.parameters
    led = l1v3.ParentObservationLedger()
    led.record_from_world_observation("jump", [
        {"color": 0, "outcome": "wrong"},
        {"color": 1, "outcome": "correct"},
    ])
    led.record_from_world_observation("jump", [
        {"color": 2, "outcome": "expired"},
        {"color": 0, "outcome": "pending"},
    ])
    assert led.cured_counts["jump"] == [0, 1, 0]
    assert led.wrong_counts["jump"] == [1, 0, 0]
    txt = led.format_for_prompt("jump")
    for bad in ("hunger", "thirst", "warmth", "hp", "空腹", "渇き", "寒さ", "体力", "target_need"):
        assert bad not in txt
    assert "ジャンプ" in txt and "青:1/1(100%)" in txt and "未検証優先" in txt
    # Once all 3 colors have >=2 trials, hint switches to 最高回復率 (rate-based, not raw count)
    led.record_from_world_observation("jump", [
        {"color": 0, "outcome": "wrong"},
        {"color": 1, "outcome": "wrong"},
        {"color": 2, "outcome": "correct"},
        {"color": 2, "outcome": "correct"},
    ])
    txt2 = led.format_for_prompt("jump")
    assert "最高回復率:黄(100%)" in txt2, f"Expected rate-based best color yellow, got: {txt2}"
    print("[PASS] 4. ParentObservationLedger ignores expired/pending, uses rate-based stats from visual outcomes only, zero leaks.")


def test_baby_v3_social_update():
    assets = l1v3.build_presocial_assets()
    sd_cpu, pre_buf, pre_stats = assets["wm"]
    assert pre_stats["delayed_eval_eat_rate"] >= 85.0
    baby = l1v3.EmptyTransformerBabyV3(wm_coef=1.0, seed=42, gamma=0.88)
    baby.load_presocial_checkpoint(sd_cpu, pre_buf)
    assert baby.gamma == 0.88 and str(baby.device) == "cpu"

    env = l1v3.EmbodiedVoxelWorldV3(np.random.default_rng(1))
    obs = env.reset(target_need=2)
    hist = [obs]
    trans = []
    for _ in range(10):
        sc = l1v3.make_seq(hist)
        a = baby.act(hist, eps=0.2)
        nobs, r, d, _ = env.step(a)
        hist.append(nobs)
        trans.append((sc, a, r, l1v3.make_seq(hist), nobs, d))
        if d:
            break
    baby.store_social_episode(trans)
    wl = baby.train_step(batch_size=32, use_social=True)
    assert wl is not None and np.isfinite(wl)
    print(f"[PASS] 5. EmptyTransformerBabyV3 (gamma=0.88, 50/50 mix) OK (wm={wl:.5f}).")


if __name__ == "__main__":
    test_compile()
    test_balanced_120()
    test_v3_world_unpenalized_and_gauge_free()
    test_ledger_leak_free()
    test_baby_v3_social_update()
    print("\nALL LEVEL 1 v3 UNIT TESTS PASSED!")
