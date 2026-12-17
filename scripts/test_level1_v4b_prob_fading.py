"""Unit tests for Level 1 v4b (Probabilistic Scaffolding Fading + Mutual Exclusivity)."""
import inspect
import os
import py_compile
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import level1_v4b_prob_fading as v4b


def test_compile():
    py_compile.compile(os.path.join(SCRIPT_DIR, "level1_v4b_prob_fading.py"), doraise=True)
    print("[PASS] 1. level1_v4b_prob_fading.py compiles cleanly.")


def test_prob_fading_schedule():
    rng = np.random.default_rng(7)
    p1_mds = [v4b.get_v4b_schedule(ep, 240, rng)[1] for ep in range(1, 91)]
    p2_mds = [v4b.get_v4b_schedule(ep, 240, rng)[1] for ep in range(91, 181)]
    p3_mds = [v4b.get_v4b_schedule(ep, 240, rng)[1] for ep in range(181, 241)]
    assert all(m == 2 for m in p1_mds), "Phase 1 must be 100% 2-drop"
    assert 1 in p2_mds and 2 in p2_mds, "Phase 2 must mix 1-drop and 2-drop probabilistically"
    assert all(m == 1 for m in p3_mds), "Phase 3 must be 100% 1-drop"
    print(f"[PASS] 2. Probabilistic fading schedule OK (Phase2 1-drop count={p2_mds.count(1)}/90).")


def test_mutual_exclusivity_ledger():
    sig = inspect.signature(v4b.MutualExclusivityLedger.record_from_world_observation)
    assert "target_need" not in sig.parameters
    led = v4b.MutualExclusivityLedger(decay=1.0)
    # Create 2-color coverage collapse: jump->Y(75%), sound_high->B(80%), crouch->B(45%, weak)
    for _ in range(6):
        led.record_from_world_observation("jump", [{"color": 2, "outcome": "correct"}])
    for _ in range(2):
        led.record_from_world_observation("jump", [{"color": 2, "outcome": "wrong"}])
    for _ in range(8):
        led.record_from_world_observation("sound_high", [{"color": 1, "outcome": "correct"}])
    for _ in range(2):
        led.record_from_world_observation("sound_high", [{"color": 1, "outcome": "wrong"}])
    for _ in range(2):
        led.record_from_world_observation("crouch", [{"color": 1, "outcome": "correct"}])
    for _ in range(3):
        led.record_from_world_observation("crouch", [{"color": 1, "outcome": "wrong"}])

    assert led.get_unassigned_colors() == [0], f"Expected unassigned=[0], got {led.get_unassigned_colors()}"
    t_crouch = led.format_for_prompt("crouch", color_order=[2, 0, 1])
    t_sh = led.format_for_prompt("sound_high", color_order=[2, 0, 1])
    for bad in ("オブジェ", "hunger", "hp", "空腹", "体力", "target_need"):
        assert bad not in t_crouch and bad not in t_sh
    assert "未割当色アラート" in t_crouch and "赤" in t_crouch
    assert "未割当色アラート" not in t_sh and "58%以上の確立色があればそちらを優先" in t_sh

    # Once red becomes top on crouch (60%), unassigned disappears completely
    for _ in range(4):
        led.record_from_world_observation("crouch", [{"color": 0, "outcome": "correct"}])
    assert led.get_unassigned_colors() == []
    t_after = led.format_for_prompt("crouch", color_order=[0, 1, 2])
    assert "未割当色アラート" not in t_after and "ノート参考" not in t_after
    print("[PASS] 3. MutualExclusivityLedger detects unassigned colors without leak/dict, protects >=58% claims, clears when 3 colors covered.")


if __name__ == "__main__":
    test_compile()
    test_prob_fading_schedule()
    test_mutual_exclusivity_ledger()
    print("\nALL LEVEL 1 v4b UNIT TESTS PASSED!")
