"""Unit tests for Level 1 v3 Multi-Seed & 201-Episode verification."""
import inspect
import py_compile
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/voxel_baby_exp")

import level1_v3_multiseed_200ep as ms


def test_compile():
    py_compile.compile("D:/voxel_baby_exp/level1_v3_multiseed_200ep.py", doraise=True)
    print("[PASS] 1. level1_v3_multiseed_200ep.py compiles cleanly.")


def test_independent_balanced_201():
    seqs = []
    for s in ms.DEFAULT_SEEDS:
        seq = ms.build_balanced_need_seq(201, seed=3000 + s * 13)
        assert len(seq) == 201
        assert [seq.count(c) for c in (0, 1, 2)] == [67, 67, 67]
        for i in range(0, 201, 3):
            assert set(seq[i:i + 3]) == {0, 1, 2}
        seqs.append(tuple(seq))
    assert len(set(seqs)) == 3, "Need sequences must differ across seeds!"
    print("[PASS] 2. Independent 201-ep balanced sequences (67/67/67, all triplets balanced, 3 distinct seeds).")


def test_sliding_ledger_and_color_symmetry():
    sig = inspect.signature(ms.SlidingParentLedger.record_from_world_observation)
    assert "target_need" not in sig.parameters

    led = ms.SlidingParentLedger(window=5)
    # Expired/pending ignored
    led.record_from_world_observation("jump", [{"color": 0, "outcome": "expired"}, {"color": 1, "outcome": "pending"}])
    assert len(led.records) == 0

    # Push 5 early noisy records (red wrong), then 5 new records (yellow correct) -> old 5 evicted!
    for _ in range(5):
        led.record_from_world_observation("jump", [{"color": 0, "outcome": "wrong"}])
    for _ in range(5):
        led.record_from_world_observation("jump", [{"color": 2, "outcome": "correct"}])
    d = led.to_dict()
    assert d["active_records"] == 5
    assert d["wrong_counts"]["jump"] == [0, 0, 0], f"Old records should be evicted, got {d}"
    assert d["cured_counts"]["jump"] == [0, 0, 5]

    # Verify color_order randomization removes position bias completely
    led2 = ms.SlidingParentLedger(window=60)
    for c in (0, 1, 2):
        led2.record_from_world_observation("crouch", [{"color": c, "outcome": "correct"}, {"color": c, "outcome": "wrong"}])
    txt_ybr = led2.format_for_prompt("crouch", color_order=[2, 1, 0])
    txt_rby = led2.format_for_prompt("crouch", color_order=[0, 1, 2])
    for bad in ("hunger", "thirst", "warmth", "hp", "空腹", "渇き", "寒さ", "体力", "target_need"):
        assert bad not in txt_ybr and bad not in txt_rby
    assert "黄:1/2(50%), 青:1/2(50%), 赤:1/2(50%)" in txt_ybr
    assert "最高回復率:黄・青・赤(50%)" in txt_ybr
    assert "赤:1/2(50%), 青:1/2(50%), 黄:1/2(50%)" in txt_rby
    assert "最高回復率:赤・青・黄(50%)" in txt_rby
    print("[PASS] 3. SlidingParentLedger evicts stale noise, ignores expired/pending, zero gauge leak, 100% color-order symmetric.")


def test_summarize_and_aggregate():
    def make_mock_run(seed, hit_pattern):
        eps = []
        for i in range(30):
            tn = i % 3
            hit = hit_pattern[tn]
            c = tn if hit else (tn + 1) % 3
            eps.append({
                "ep": i + 1,
                "target_need": tn,
                "cured": hit,
                "survived_hp": hit,
                "steps": 7 if hit else 20,
                "drops": [{"t": 5, "color": c, "outcome": "correct" if hit else "wrong"}],
                "first_hit": hit,
                "corrected": False,
                "first_obs_feat": "jump",
                "dom_feat": "jump",
                "dom_feat_id": 3,
                "ep_history_text": [],
            })
        s = ms.summarize_slice(eps)
        return {
            "overall": s, "early_slice": s, "mid_slice": s, "late_slice": s, "final30_slice": s
        }

    by_seed = {
        "42": {
            "Cond1_WM_Ledger": make_mock_run(42, {0: True, 1: True, 2: True}),
            "Cond2_RandomSignal_Ledger": make_mock_run(42, {0: True, 1: False, 2: False}),
        },
        "1024": {
            "Cond1_WM_Ledger": make_mock_run(1024, {0: True, 1: True, 2: False}),
            "Cond2_RandomSignal_Ledger": make_mock_run(1024, {0: False, 1: True, 2: False}),
        },
    }
    agg = ms.aggregate_multiseed(by_seed)
    c1 = agg["by_condition"]["Cond1_WM_Ledger"]["late_slice"]
    assert c1["pooled_n"] == 60 and c1["pooled_first_hit_count"] == 50
    assert c1["seed_min_need_hits"] == [100.0, 0.0]
    pw = agg["pairwise_pooled_fisher"]["Cond1_WM_Ledger_vs_Cond2_RandomSignal_Ledger"]["late_slice"]
    assert pw["first_hit_diff_pt"] == 50.0 and pw["first_hit_fisher_p"] < 0.001
    print("[PASS] 4. summarize_slice & aggregate_multiseed (per-need, min_need, pooled Fisher) verified.")


if __name__ == "__main__":
    test_compile()
    test_independent_balanced_201()
    test_sliding_ledger_and_color_symmetry()
    test_summarize_and_aggregate()
    print("\nALL LEVEL 1 v3 MULTI-SEED UNIT TESTS PASSED!")
