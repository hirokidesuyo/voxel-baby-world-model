"""TDD Unit tests for Track 2 (Level 4) Phase 1: Compositional World (3x3), Variable-Length EOS, and P2 Caregiver."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from level4_compositional_world import (
    ACT_EOS_L4,
    ACT_NEED_END,
    ACT_NEED_START,
    ACT_VOCAL_START,
    AUD_CUR_END,
    AUD_CUR_START,
    AUD_PREV_END,
    AUD_SPK_END,
    EOS_TOK_L4,
    MAX_UTT_LEN_L4,
    N_ACTIONS_L4,
    N_MOVES,
    N_SYLLABLES_L4,
    OBJ_NEED_END,
    OBJ_NEED_START,
    OBS_DIM_L4,
    PROC_NAMES_EN,
    SYLLABLES_L4,
    VOCAB_SIZE_L4,
    VOCAL_ACTIVE_IDX,
    VOCAL_POS_END,
    VOCAL_POS_START,
    CompositionalVoxelWorldL4,
    UnstructuredWindowCaregiverL4,
    build_balanced_pair_seq_l4,
    get_seed_l4_config,
    parse_phrase_to_pair,
    phrase_tuple_to_str,
    split_seen7_holdout2,
)


def test_zero_gauge_and_action_leak_all_9_pairs():
    m2s, obj_w, act_w = get_seed_l4_config(42)
    texts = []
    for obj in (0, 1, 2):
        for act in (0, 1, 2):
            env = CompositionalVoxelWorldL4(
                np.random.default_rng(12345),
                motor_to_syl=m2s,
                obj_words=obj_w,
                act_words=act_w,
                deaf=False,
            )
            env.reset(target_obj=obj, target_act=act, max_drops=2)
            for a in (0, 4, 6, ACT_EOS_L4, 1):
                env.step(a)
            texts.append(env.build_parent_observation(last_n=6))
            obs = env.get_obs()
            assert obs.shape == (OBS_DIM_L4,)
            grid = obs[: 5 * 5 * 11].reshape(5, 5, 11)
            assert float(np.abs(grid[:, :, 3]).max()) == 0.0, "Decor channel [3] must be strictly zero!"

    assert len(set(texts)) == 1, f"Gauge/Action leak across 9 pairs:\n{texts}"
    print("[PASS] test_zero_gauge_and_action_leak_all_9_pairs")


def test_prefix_free_8syllable_lexicon_and_seen7_holdout2_split():
    for seed in (42, 1024, 2027):
        m2s, obj_w, act_w = get_seed_l4_config(seed)
        assert len(m2s) == N_SYLLABLES_L4 and sorted(m2s) == list(range(N_SYLLABLES_L4))
        assert m2s != list(range(N_SYLLABLES_L4)), "motor_to_syl must not be identity"

        all_words = obj_w + act_w
        assert len(all_words) == 6
        first_syls = [w[0] for w in all_words]
        assert len(set(first_syls)) == 6, f"Seed {seed} lexicon not prefix-free: {all_words}"
        assert sorted(len(w) for w in obj_w) == [1, 2, 2]
        assert sorted(len(w) for w in act_w) == [1, 2, 2]

        # All 9 phrases must have distribution {2: 1, 3: 4, 4: 4} and decode uniquely back to (obj, act)
        len_counts = {2: 0, 3: 0, 4: 0}
        seen_strs = set()
        for o in range(3):
            for a in range(3):
                phr = obj_w[o] + act_w[a]
                len_counts[len(phr)] += 1
                s = phrase_tuple_to_str(phr)
                assert s not in seen_strs
                seen_strs.add(s)
                assert parse_phrase_to_pair(phr, obj_w, act_w) == (o, a)
        assert len_counts == {2: 1, 3: 4, 4: 4}, f"Unexpected len_counts={len_counts}"

        seen7, holdout2 = split_seen7_holdout2(obj_w, act_w)
        assert len(seen7) == 7 and len(holdout2) == 2
        assert set(seen7).isdisjoint(set(holdout2))
        assert sorted(len(obj_w[o] + act_w[a]) for o, a in holdout2) == [3, 4], f"Holdout must include 3-syl & 4-syl pairs, got {holdout2}"

        # Every Object (0..2) and Action (0..2) appears >= 2 times in seen7
        for i in range(3):
            assert sum(1 for o, _ in seen7 if o == i) >= 2
            assert sum(1 for _, a in seen7 if a == i) >= 2

        # Both holdout actions appear in BOTH 1-syl object context and 2-syl object context inside seen7
        for _, ha in holdout2:
            obj_lens_with_ha = {len(obj_w[o]) for o, a in seen7 if a == ha}
            assert obj_lens_with_ha == {1, 2}, f"Holdout action {ha} lacks mixed object length context in seen7: {obj_lens_with_ha}"

        seq = build_balanced_pair_seq_l4(seen7, n_episodes=280, seed=100 + seed)
        assert len(seq) == 280
        assert all(tuple(p) not in set(holdout2) for p in seq), "Holdout pair leaked into training sequence!"

    print("[PASS] test_prefix_free_8syllable_lexicon_and_seen7_holdout2_split")


def test_variable_length_eos_vocal_and_physical_eating_causality():
    m2s, obj_w, act_w = get_seed_l4_config(42)

    # (a) Early termination via ACT_EOS_L4 after 2 syllables + Revision 1 physical defaults
    env = CompositionalVoxelWorldL4(np.random.default_rng(7), motor_to_syl=m2s, obj_words=obj_w, act_words=act_w, deaf=False)
    ob0 = env.reset(target_obj=1, target_act=2, max_drops=4)
    assert env.max_steps == 40 and env.hp == 16.0 and env.needs[1] == 5.5
    assert ob0[VOCAL_ACTIVE_IDX] == 1.0
    assert ob0[VOCAL_POS_START] == 1.0
    ob1, rew1, _, _ = env.step(4)
    assert rew1 == 0.0, f"Idle step reward must be 0.0 (no standing incentive), got {rew1}"
    assert ob1[AUD_CUR_START + m2s[0]] == 1.0
    assert ob1[VOCAL_POS_START + 1] == 1.0
    ob2, rew2, _, _ = env.step(5)
    assert rew2 == 0.0
    assert env.get_current_utterance() is None  # not finalized yet
    ob3, _, _, _ = env.step(ACT_EOS_L4)
    assert ob3[AUD_CUR_START + EOS_TOK_L4] == 1.0
    assert ob3[VOCAL_ACTIVE_IDX] == 0.0
    assert ob3[VOCAL_POS_START + 4] == 1.0
    assert env.get_current_utterance() == (m2s[0], m2s[1])
    assert env.should_query_parent() is True

    # (a2) Silence/unfinished utterance auto-triggers parent query at turn_step >= 5
    env.reset(target_obj=0, target_act=0, max_drops=4)
    for _ in range(5):
        env.step(0)
    assert env.turn_step == 5 and env.should_query_parent() is True

    # (b) Auto-finalization at MAX_UTT_LEN_L4 == 4 without EOS
    env.reset(target_obj=0, target_act=0, max_drops=2)
    for k in range(4):
        ob, _, _, _ = env.step(4 + k)
    assert ob[VOCAL_ACTIVE_IDX] == 0.0
    assert env.get_current_utterance() == tuple(m2s[k] for k in range(4))
    assert env.should_query_parent() is True

    # (c) Deaf isolation: vocalizes into world, but baby obs auditory dims 283..303 strictly zero
    env_deaf = CompositionalVoxelWorldL4(np.random.default_rng(7), motor_to_syl=m2s, obj_words=obj_w, act_words=act_w, deaf=True)
    env_deaf.reset(target_obj=0, target_act=0, max_drops=2)
    ob_d, _, _, _ = env_deaf.step(4)
    assert float(np.abs(ob_d[AUD_CUR_START:AUD_PREV_END]).max()) == 0.0
    assert env_deaf.aud_cur == m2s[0]  # parent can still hear it in world

    # (d) Physical processing causality: only exact (obj, act) recovers; wrong_action or wrong_object fails cleanly
    for drop_obj, drop_act, expected_outcome, expected_done in [
        (0, 1, "wrong", False),  # right color, wrong action
        (1, 0, "wrong", False),  # wrong color, right action
        (0, 0, "correct", True),  # exact match
    ]:
        env_p = CompositionalVoxelWorldL4(np.random.default_rng(11), motor_to_syl=m2s, obj_words=obj_w, act_words=act_w, deaf=False)
        env_p.reset(target_obj=0, target_act=0, max_drops=2)
        env_p.step(4)
        env_p.step(ACT_EOS_L4)
        # Parent drops 4-token spoken phrase (3 syl + EOS): eating cannot finish until parent finishes speaking
        phr = obj_w[drop_obj] + act_w[drop_act]
        env_p.parent_apply_action(drop_obj, drop_act, spoken_phrase=phr)
        bx, by = env_p.block[0], env_p.block[1]
        env_p.x, env_p.y = bx, by  # put baby adjacent/on block to observe speech completion + eat
        outcome = None
        for _ in range(len(phr) + 2):
            _, _, done, info = env_p.step(0 if env_p.y > 1 else 1)  # stay close
            env_p.x, env_p.y = bx, by
            if info["eat_outcome"] is not None:
                outcome = info["eat_outcome"]
                break
        assert outcome == expected_outcome, f"For ({drop_obj},{drop_act}) expected {expected_outcome}, got {outcome}"
        assert env_p.done == expected_done

    print("[PASS] test_variable_length_eos_vocal_and_physical_eating_causality")


def test_p2_unstructured_parent_prompts_and_context_budget():
    m2s, obj_w, act_w = get_seed_l4_config(42)
    class _DummySrv:
        def chat(self, sys_p, user_p, max_tokens=120, temperature=0.3):
            return '{"object": "red", "action": "crack", "reason": "発声一致"}'

    for win_len in (24, 12):
        cg = UnstructuredWindowCaregiverL4(_DummySrv(), obj_words=obj_w, act_words=act_w, window_len=win_len)
        for ep in range(1, 31):
            drops = [{"t": 4, "obj": ep % 3, "act": (ep + 1) % 3, "reason": "test", "outcome": "correct" if ep % 2 == 0 else "wrong"}]
            cg.record_episode(phrase_tuple_to_str(obj_w[ep % 3] + act_w[(ep + 1) % 3]), drops, ep_i=ep, cured=(ep % 2 == 0))
        assert len(cg.raw_window) == win_len

        env = CompositionalVoxelWorldL4(np.random.default_rng(3), motor_to_syl=m2s, obj_words=obj_w, act_words=act_w)
        env.reset(target_obj=0, target_act=1, max_drops=1)
        env.step(4)
        env.step(ACT_EOS_L4)
        sys_p, user_p = cg.build_prompts(
            env.build_parent_observation(),
            phrase_tuple_to_str(obj_w[0] + act_w[1]),
            ep_history=[],
            tried_pairs=[],
            max_drops=1,
            rng=np.random.default_rng(5),
        )
        full = sys_p + "\n" + user_p
        for forbidden in ("[最高回復率]", "未割当", "%", "回数メモ", "親語彙一致:", "悪化理由"):
            assert forbidden not in full, f"Forbidden structured/leak string '{forbidden}' found in P2 prompt!"
        assert "[Ep30]" in user_p
        if win_len == 24:
            assert "[Ep7]" in user_p and "[Ep6]" not in user_p
            assert len(full) < 6000, f"Prompt too long for -c 4096: {len(full)} chars"
        else:
            assert "[Ep19]" in user_p and "[Ep18]" not in user_p

    sys_4, _ = cg.build_prompts("obs", "pa-te", [], [], max_drops=4, rng=np.random.default_rng(9))
    assert "最大4回まで" in sys_4
    o_id, a_id, _ = cg.decide_action("obs", "pa-te", [], [], max_drops=1, rng=np.random.default_rng(9))
    assert (o_id, a_id) == (0, 1)

    class _BadSrv:
        def chat(self, *args, **kwargs):
            return "not json at all"
    cg_bad = UnstructuredWindowCaregiverL4(_BadSrv(), obj_words=obj_w, act_words=act_w, window_len=24)
    o_bad, a_bad, _ = cg_bad.decide_action("obs", "pa-te", [], [])
    assert (o_bad, a_bad) == (None, None) and cg_bad.parse_failures == 1
    print("[PASS] test_p2_unstructured_parent_prompts_and_context_budget")


if __name__ == "__main__":
    test_zero_gauge_and_action_leak_all_9_pairs()
    test_prefix_free_8syllable_lexicon_and_seen7_holdout2_split()
    test_variable_length_eos_vocal_and_physical_eating_causality()
    test_p2_unstructured_parent_prompts_and_context_budget()
    print("ALL TRACK 2 PHASE 1 UNIT TESTS PASSED.")
