"""Unit tests for Level 2 Multi-Need Simultaneous Deficit & 2-Turn Compositional Dialog."""
import os
import py_compile
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import level2_multineed_dialog as l2


def test_compile():
    py_compile.compile(os.path.join(SCRIPT_DIR, "level2_multineed_dialog.py"), doraise=True)
    print("[PASS] 1. level2_multineed_dialog.py compiles cleanly.")


def test_balanced_pair_seq():
    seq = l2.build_balanced_pair_seq(36, seed=42)
    assert len(seq) == 36
    for i in range(0, 36, 6):
        assert set(seq[i:i + 6]) == set(l2.ORDERED_PAIRS_6)
    print("[PASS] 2. build_balanced_pair_seq(36) covers all 6 ordered pairs in every 6-block.")


def test_multineed_world_physics_and_zero_leak():
    # Byte-identical residual-deficit signs across different remaining colors (0 vs 2 after curing 1)
    obs_after_partial = []
    for pair in [(1, 0), (1, 2)]:
        env = l2.MultiNeedVoxelWorld(np.random.default_rng(77))
        obs = env.reset(target_needs=list(pair), max_drops=2)
        assert env.is_multi_need and len(env.remaining_needs) == 2
        assert np.all(obs[:200].reshape(5, 5, 8)[:, :, 3] == 0.0)
        # Drop and eat need=1 (shared first color) -> partial cure, NOT done!
        env.x, env.y = 2, 2
        env.block = [2, 2, 1, 10]
        _, rew1, done1, info1 = env.step(4)
        assert info1["eat_outcome"] == "correct_partial"
        assert not done1 and abs(rew1 - 1.51) < 1e-5
        assert len(env.remaining_needs) == 1 and env.remaining_needs[0] == pair[1]
        signs = env.get_physical_signs()
        assert signs["body_color"] == "ややくすんだ白"
        txt = env.build_parent_observation(last_n=5)
        for bad in ("オブジェ", "hunger", "thirst", "warmth", "hp", "空腹", "渇き", "寒さ", "体力"):
            assert bad not in txt
        obs_after_partial.append(txt)

        # Now eat the 2nd remaining need -> complete cure & done!
        env.block = [2, 2, pair[1], 10]
        _, rew2, done2, info2 = env.step(5)
        assert info2["eat_outcome"] == "correct_complete"
        assert done2 and env.survived and len(env.remaining_needs) == 0 and abs(rew2 - 3.51) < 1e-5

    assert obs_after_partial[0] == obs_after_partial[1], "Residual signs must be byte-identical regardless of WHICH need color remains!"
    print("[PASS] 3. MultiNeedVoxelWorld partial->complete physics, zero decor/gauge leak, and remaining-need byte-identical obs verified.")


if __name__ == "__main__":
    test_compile()
    test_balanced_pair_seq()
    test_multineed_world_physics_and_zero_leak()
    print("\nALL LEVEL 2 UNIT TESTS PASSED!")
