"""Unit tests for Level 1 v4 (Zero-Prior Pure-Body + Scaffolding Fading)."""
import inspect
import os
import py_compile
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import level1_v4_zero_prior_fading as v4


def test_compile():
    py_compile.compile(os.path.join(SCRIPT_DIR, "level1_v4_zero_prior_fading.py"), doraise=True)
    print("[PASS] 1. level1_v4_zero_prior_fading.py compiles cleanly.")


def test_zero_decor_and_gauge_free():
    # Identical action traces across all 3 needs -> byte-identical parent obs, ZERO decor anywhere
    obs_texts = []
    for tn in (0, 1, 2):
        env = v4.EmbodiedVoxelWorldV4(np.random.default_rng(123))
        obs = env.reset(target_need=tn, max_drops=1)
        assert env.max_drops_per_ep == 1
        # Decor channel [3] in 5x5x8 grid must be strictly zero
        grid = obs[:200].reshape(5, 5, 8)
        assert np.all(grid[:, :, 3] == 0.0), "Decor channel must be strictly 0.0!"
        assert env._near_decor_color() is None
        for act in (0, 0, 4, 6, 7):  # move to north wall (where decor used to be) + jump + sounds
            o2, r, d, _ = env.step(act)
            assert np.all(o2[:200].reshape(5, 5, 8)[:, :, 3] == 0.0)
            assert env._near_decor_color() is None
        txt = env.build_parent_observation(last_n=5)
        for forbidden in ("オブジェ", "hunger", "thirst", "warmth", "hp", "空腹", "渇き", "寒さ", "体力", "target_need"):
            assert forbidden not in txt, f"Forbidden token {forbidden} leaked into parent obs: {txt}"
        feat = env.get_observable_dominant_feature(last_n=5)
        assert feat in set(v4.BODY_FEAT_NAMES) | {"none"}
        obs_texts.append(txt)
    assert obs_texts[0] == obs_texts[1] == obs_texts[2], "Parent obs must be byte-identical across 3 needs!"

    # Wrong-block frailty + zero death penalty preserved
    env_w = v4.EmbodiedVoxelWorldV4(np.random.default_rng(7))
    env_w.reset(target_need=0, max_drops=1)
    env_w.x, env_w.y = 2, 2
    env_w.block = [2, 2, 1, 10]
    _, rew, done, info = env_w.step(6)
    assert info["eat_outcome"] == "wrong" and rew >= 0.0 and abs(env_w.hp - 10.5) < 1e-5
    env_w.needs[0] = 0.0
    env_w.hp = 1.0
    _, rew_d, done_d, _ = env_w.step(5)
    assert done_d and env_w.hp == 0.0 and rew_d >= 0.0
    print("[PASS] 2. EmbodiedVoxelWorldV4 has ZERO decor, ZERO gauge leak, 3-need byte-identical obs, max_drops=1 & zero death penalty.")


def test_exponential_ledger():
    sig = inspect.signature(v4.ExponentialParentLedger.record_from_world_observation)
    assert "target_need" not in sig.parameters
    led = v4.ExponentialParentLedger(decay=0.5)
    # Expired/pending ignored
    led.record_from_world_observation("jump", [{"color": 0, "outcome": "expired"}, {"color": 1, "outcome": "pending"}])
    assert sum(led.cured_w["jump"]) == 0.0 and sum(led.wrong_w["jump"]) == 0.0
    # Old red wrong decays by 0.5 each episode
    led.record_from_world_observation("jump", [{"color": 0, "outcome": "wrong"}])
    led.record_from_world_observation("jump", [{"color": 2, "outcome": "correct"}])
    assert abs(led.wrong_w["jump"][0] - 0.5) < 1e-6
    assert abs(led.cured_w["jump"][2] - 1.0) < 1e-6

    # Color-order symmetry & zero decor/gauge text
    led2 = v4.ExponentialParentLedger(decay=1.0)
    for c in (0, 1, 2):
        led2.record_from_world_observation("crouch", [{"color": c, "outcome": "correct"}, {"color": c, "outcome": "wrong"}])
    t_ybr = led2.format_for_prompt("crouch", color_order=[2, 1, 0], min_explore_trials=1.5)
    t_rby = led2.format_for_prompt("crouch", color_order=[0, 1, 2], min_explore_trials=1.5)
    for bad in ("オブジェ", "hunger", "hp", "空腹", "体力", "target_need"):
        assert bad not in t_ybr and bad not in t_rby
    assert "最高回復率:黄・青・赤(50%)" in t_ybr
    assert "最高回復率:赤・青・黄(50%)" in t_rby
    print("[PASS] 3. ExponentialParentLedger decays accurately, ignores expired/pending, 100% color-order symmetric, zero decor/gauge.")


def test_v4_aggregate():
    def mock_run(hit_pat):
        eps = []
        for i in range(30):
            tn = i % 3
            hit = hit_pat[tn]
            c = tn if hit else (tn + 1) % 3
            eps.append({
                "ep": i + 1, "phase": "faded_1drop", "max_drops": 1,
                "target_need": tn, "cured": hit, "survived_hp": hit,
                "steps": 7 if hit else 20,
                "drops": [{"t": 5, "color": c, "outcome": "correct" if hit else "wrong"}],
                "first_hit": hit, "corrected": False,
                "first_obs_feat": "jump", "dom_feat": "jump", "dom_feat_id": 0,
                "ep_history_text": [],
            })
        s = v4.summarize_v4_slice(eps)
        return {"overall": s, "scaffold_phase": s, "faded_phase": s, "final45_slice": s}

    by_seed = {
        "42": {"Cond1_WM_Fade": mock_run({0: True, 1: True, 2: True}), "Cond2_RandomSignal_Fade": mock_run({0: True, 1: False, 2: False})},
        "1024": {"Cond1_WM_Fade": mock_run({0: True, 1: True, 2: False}), "Cond2_RandomSignal_Fade": mock_run({0: False, 1: True, 2: False})},
    }
    agg = v4.aggregate_v4_multiseed(by_seed)
    c1 = agg["by_condition"]["Cond1_WM_Fade"]["faded_phase"]
    assert c1["n_seeds_all3_above_50"] == 1
    assert c1["pooled_first_hit_count"] == 50
    pw = agg["pairwise_pooled_fisher"]["Cond1_WM_Fade_vs_Cond2_RandomSignal_Fade"]["faded_phase"]
    assert pw["first_hit_diff_pt"] == 50.0 and pw["cured_diff_pt"] == 50.0 and pw["first_hit_fisher_p"] < 0.001
    print("[PASS] 4. summarize_v4_slice & aggregate_v4_multiseed verified.")


if __name__ == "__main__":
    test_compile()
    test_zero_decor_and_gauge_free()
    test_exponential_ledger()
    test_v4_aggregate()
    print("\nALL LEVEL 1 v4 UNIT TESTS PASSED!")
