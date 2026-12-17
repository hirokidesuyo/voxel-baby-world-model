"""TDD Unit tests for Track 1 Phase 1: Turn-Invariant World & 3-Stage Reduced Parent Caregiver."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from level3_phoneme_first_words import (
    AUD_CUR_START,
    AUD_PREV_END,
    OBS_DIM_L3,
    VOCAL_SLOT_START,
    get_seed_phonetic_config,
)
from level3c_world_and_parents import (
    TurnInvariantPhonemeWorldL3c,
    ReducedLedgerCaregiverL3c,
)


def test_turn_step_invariant_across_turn1_and_partial_recovery():
    m2s, pwords = get_seed_phonetic_config(42)
    env = TurnInvariantPhonemeWorldL3c(
        np.random.default_rng(123), motor_to_syl=m2s, parent_words=pwords, deaf=False
    )
    obs0 = env.reset(target_needs=[0, 1], max_drops=2)
    assert len(obs0) == OBS_DIM_L3
    assert float(obs0[204]) == 0.0, f"Expected initial obs[204]=0.0, got {obs0[204]}"

    # Step 1, 2: baby vocalizes -> turn_step becomes 2
    obs1, _, _, _ = env.step(4)
    obs2, _, _, _ = env.step(5)
    assert abs(float(obs1[204]) - 1.0 / 6.0) < 1e-5
    assert abs(float(obs2[204]) - 2.0 / 6.0) < 1e-5

    # Parent drops correct block for need 0 -> baby eats and gets partial recovery
    env.parent_drop_block(0, spoken_word=pwords[0])
    for _ in range(12):
        if env.block is None:
            break
        bx, by, _, _ = env.block
        a = 3 if bx > env.x else (2 if bx < env.x else (1 if by > env.y else 0))
        env.step(a)

    assert env.remaining_needs == [1] and not env.done
    obs_after_partial = env.get_obs()
    # Critical: turn_step AND vocal_slot MUST reset to Turn-1 identical starting values!
    assert float(obs_after_partial[204]) == 0.0, f"Expected turn_step reset to 0.0, got {obs_after_partial[204]}"
    assert float(obs_after_partial[VOCAL_SLOT_START]) == 1.0
    assert float(obs_after_partial[VOCAL_SLOT_START + 1]) == 0.0

    # Stepping once after partial recovery matches Step 1 of Turn 1!
    obs_t2_s1, _, _, _ = env.step(6)
    assert abs(float(obs_t2_s1[204]) - 1.0 / 6.0) < 1e-5
    print("[PASS] test_turn_step_invariant_across_turn1_and_partial_recovery")


def test_byte_identical_signs_and_deaf_isolation():
    m2s, pwords = get_seed_phonetic_config(42)
    single_texts = []
    for tn in (0, 1, 2):
        env = TurnInvariantPhonemeWorldL3c(np.random.default_rng(77), motor_to_syl=m2s, parent_words=pwords, deaf=False)
        env.reset(target_needs=[tn], max_drops=2)
        for act in (0, 4, 5):
            env.step(act)
        single_texts.append(env.build_parent_observation(last_n=6))
    assert single_texts[0] == single_texts[1] == single_texts[2]

    rem_texts = []
    for rem in (1, 2):
        env = TurnInvariantPhonemeWorldL3c(np.random.default_rng(88), motor_to_syl=m2s, parent_words=pwords, deaf=False)
        env.reset(target_needs=[0, rem], max_drops=2)
        env.step(4)
        env.step(5)
        env.parent_drop_block(0, spoken_word=pwords[0])
        for _ in range(12):
            if env.block is None:
                break
            bx, by, _, _ = env.block
            a = 3 if bx > env.x else (2 if bx < env.x else (1 if by > env.y else 0))
            env.step(a)
        env.step(6)
        env.step(7)
        rem_texts.append(env.build_parent_observation(last_n=6))
    assert rem_texts[0] == rem_texts[1]

    env_d = TurnInvariantPhonemeWorldL3c(np.random.default_rng(99), motor_to_syl=m2s, parent_words=pwords, deaf=True)
    env_d.reset(target_needs=[0], max_drops=2)
    env_d.step(4)
    env_d.step(5)
    env_d.parent_drop_block(0, spoken_word=pwords[0])
    assert float(env_d.get_obs()[AUD_CUR_START:AUD_PREV_END].sum()) == 0.0
    assert "未成立" not in env_d.build_parent_observation(last_n=6)
    print("[PASS] test_byte_identical_signs_and_deaf_isolation")


def test_parent_3_stage_reduction_prompt_invariants():
    _, pwords = get_seed_phonetic_config(42)

    class _DummySrv:
        def chat(self, *args, **kwargs):
            return '{"action": "drop_red", "reason": "test"}'

    # Seed common history into P0, P1, P2 caregivers
    caregivers = {
        pm: ReducedLedgerCaregiverL3c(_DummySrv(), parent_words=pwords, parent_mode=pm, raw_window_len=12)
        for pm in ("P0", "P1", "P2")
    }
    for ep_idx in range(1, 16):
        utt = "pa-lo" if ep_idx % 2 == 0 else "nu-te"
        drops = [{"color": 0 if ep_idx % 2 == 0 else 2, "outcome": "correct", "t": 5}]
        raw_obs = f"観察(t=5): 位置=(2,2), 発声2音節=[{utt}], 体色=明るい白"
        for cg in caregivers.values():
            cg.record_episode(utt, drops, obs_text=raw_obs, ep_i=ep_idx, cured=True)

    # 1. P0 contains hints + explicit word-match note
    s0, u0 = caregivers["P0"].build_prompts("観察...", "pa-lo", [], [], max_drops=1, rng=np.random.default_rng(1))
    assert "親語彙「pa-lo」" in u0 and ("%" in u0 or "最高回復率" in u0 or "未検証優先" in u0)

    # 2. P1 strictly forbids %, hints, alerts, and explicit match tags!
    s1, u1 = caregivers["P1"].build_prompts("観察...", "pa-lo", [], [], max_drops=1, rng=np.random.default_rng(1))
    for forbidden in ("%", "最高回復率", "未検証優先", "未割当色アラート", "親語彙一致", "完全一致"):
        assert forbidden not in s1 and forbidden not in u1, f"P1 leaked forbidden hint '{forbidden}'!\ns={s1}\nu={u1}"
    assert "pa-lo" in u1 and ("回復" in u1 or "外れ" in u1)

    # 3. P2 strictly has NO structured ledger/counts at all and caps raw window at K=12!
    s2, u2 = caregivers["P2"].build_prompts("観察...", "pa-lo", [], [], max_drops=1, rng=np.random.default_rng(1))
    assert len(caregivers["P2"].raw_window) == 12
    assert "[Ep1]" not in u2 and "[Ep15]" in u2
    for forbidden in ("%", "最高回復率", "未検証優先", "未割当色アラート", "親語彙一致", "完全一致", "発声別", "観察ノート(指数"):
        assert forbidden not in s2 and forbidden not in u2, f"P2 leaked structured hint '{forbidden}'!"
    print("[PASS] test_parent_3_stage_reduction_prompt_invariants")


if __name__ == "__main__":
    test_turn_step_invariant_across_turn1_and_partial_recovery()
    test_byte_identical_signs_and_deaf_isolation()
    test_parent_3_stage_reduction_prompt_invariants()
    print("ALL TRACK 1 PHASE 1 UNIT TESTS PASSED.")
