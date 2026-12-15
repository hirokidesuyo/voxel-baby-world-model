"""
Unit tests for Level 1 Embodied Baby:
  1. py_compile
  2. Strict gauge-hiding check (no need/hp names or numbers in parent observation)
  3. Exact 3-need physical sign indistinguishability (byte-identical parent obs across target_need 0,1,2)
  4. Zero hardcoded dictionary & zero direct channel check
  5. Pre-social motor & world-model development speed and eat-rate check
"""
import py_compile
import sys
import time
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/voxel_baby_exp")

import level1_embodied_baby as l1


def test_compile():
    py_compile.compile("D:/voxel_baby_exp/level1_embodied_baby.py", doraise=True)
    print("[PASS] 1. level1_embodied_baby.py compiles cleanly.")


def test_gauge_hiding_and_indistinguishability():
    forbidden = ["hunger", "thirst", "warmth", "hp", "空腹", "渇き", "寒さ", "体力", "target_need", "3.5", "12.0", "18.0"]
    obs_by_need = {}
    actions = [0, 4, 6, 7, 2, 5, 6, 3, 1, 7, 4, 0, 6, 5, 7, 1, 2, 4, 6, 7]
    for tn in (0, 1, 2):
        env = l1.EmbodiedVoxelWorld(np.random.default_rng(123))
        env.reset(target_need=tn)
        # Force deterministic start position & RNG state across needs
        env.x, env.y = 2, 2
        env.rng = np.random.default_rng(999)
        texts = []
        for t, a in enumerate(actions, 1):
            env.step(a)
            if t % 4 == 0:
                txt = env.build_parent_observation(last_n=4)
                for bad in forbidden:
                    assert bad not in txt, f"Forbidden token '{bad}' leaked in parent observation: {txt}"
                texts.append(txt)
        obs_by_need[tn] = texts

    assert obs_by_need[0] == obs_by_need[1] == obs_by_need[2], (
        "Parent observation differs by target_need under identical actions!\n"
        f"0: {obs_by_need[0]}\n1: {obs_by_need[1]}\n2: {obs_by_need[2]}"
    )
    print("[PASS] 2&3. Parent observations contain zero gauge leaks and are byte-identical across all 3 needs.")


def test_no_hardcoded_dict_and_no_direct_channel():
    env = l1.EmbodiedVoxelWorld(np.random.default_rng(55))
    env.reset(target_need=1)
    for step in range(20):
        for act in range(l1.N_ACTIONS):
            env.step(act)
            assert env.block is None, "Block appeared without parent_drop_block — hardcoded dictionary detected!"
            if env.done:
                env.reset(target_need=1)
    print("[PASS] 4. Zero hardcoded behavior-to-block rule verified.")


def test_presocial_motor_dev():
    t0 = time.time()
    baby = l1.EmptyTransformerBaby(wm_coef=1.0, seed=42)
    stats = l1.run_presocial_motor_dev(baby, n_episodes=200, seed=101)
    dt = time.time() - t0
    print(f"[INFO] Pre-social dev ({dt:.2f}s): {stats}")
    assert dt < 45.0, f"Pre-social dev too slow: {dt:.2f}s"
    assert stats["late_eat_rate"] >= 60.0, f"Pre-social eat rate too low: {stats['late_eat_rate']}%"
    assert stats["wm_loss_late"] < stats["wm_loss_early"], "WM loss did not decrease during pre-social dev!"
    print(f"[PASS] 5. Pre-social motor dev converged in {dt:.2f}s (late_eat={stats['late_eat_rate']}%, wm_loss {stats['wm_loss_early']}->{stats['wm_loss_late']}).")


if __name__ == "__main__":
    test_compile()
    test_gauge_hiding_and_indistinguishability()
    test_no_hardcoded_dict_and_no_direct_channel()
    test_presocial_motor_dev()
    print("\nALL LEVEL 1 UNIT TESTS PASSED!")
