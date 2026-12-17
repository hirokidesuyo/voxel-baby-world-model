"""Unit tests for Level 3a Auditory Phoneme Reception & Grounded First Words."""
import os
import sys
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from level3_phoneme_first_words import (
    AUD_CUR_END,
    AUD_CUR_START,
    AUD_PREV_START,
    AUD_PREV_END,
    AUD_SPK_START,
    AUD_SPK_END,
    N_ACTIONS_L3,
    OBS_DIM_L3,
    VOCAL_SLOT_START,
    DynamicVocalLedger,
    PhonemeVoxelWorldL3,
    VocalImaginationDQNBabyL3,
    extract_recovery_parent_audio,
    get_seed_phonetic_config,
    make_seq_l3,
    summarize_l3_slice,
)


def test_zero_gauge_leak_and_byte_identical_signs():
    m2s, pwords = get_seed_phonetic_config(42)
    texts = []
    for tn in (0, 1, 2):
        env = PhonemeVoxelWorldL3(np.random.default_rng(12345), motor_to_syl=m2s, parent_words=pwords, deaf=False)
        env.reset(target_need=tn, max_drops=2)
        for act in (0, 4, 5, 2, 7):
            env.step(act)
        texts.append(env.build_parent_observation(last_n=6))
    assert texts[0] == texts[1] == texts[2], f"Gauge leak across needs:\n{texts}"
    # Verify decor channels strictly 0.0
    obs = env.get_obs()
    grid = obs[:200].reshape(5, 5, 8)
    assert float(grid[:, :, 3].max()) == 0.0
    print("[PASS] test_zero_gauge_leak_and_byte_identical_signs")


def test_deaf_ablation_zeros_auditory_channels_but_emits_to_world():
    m2s, pwords = get_seed_phonetic_config(42)
    env = PhonemeVoxelWorldL3(np.random.default_rng(99), motor_to_syl=m2s, parent_words=pwords, deaf=True)
    env.reset(target_need=0, max_drops=2)
    nobs1, _, _, _ = env.step(4)
    nobs2, _, _, _ = env.step(5)
    assert float(nobs1[AUD_CUR_START:AUD_PREV_END].sum()) == 0.0
    assert float(nobs2[AUD_CUR_START:AUD_PREV_END].sum()) == 0.0
    env.parent_drop_block(0, spoken_word=pwords[0])
    dobs = env.get_obs()
    assert float(dobs[AUD_CUR_START:AUD_PREV_END].sum()) == 0.0
    obs_text = env.build_parent_observation(last_n=6)
    assert "未成立" not in obs_text and "発声2音節=[" in obs_text, f"Parent should still hear deaf baby's vocalization: {obs_text}"
    print("[PASS] test_deaf_ablation_zeros_auditory_channels_but_emits_to_world")


def test_seed_phonetics_and_parent_audio_extraction():
    m2s, pwords = get_seed_phonetic_config(42)
    assert m2s != list(range(6))
    assert len({x for w in pwords for x in w}) == 6

    for deaf_flag in (False, True):
        env = PhonemeVoxelWorldL3(np.random.default_rng(77), motor_to_syl=m2s, parent_words=pwords, deaf=deaf_flag)
        obs = env.reset(target_need=1, max_drops=2)
        hist = [obs]
        ep_trans = []
        # Step 1..3: baby vocalizes two random syllables, then triggers parent wrong drop on step 3
        for idx_s, act in enumerate((4, 5, 0)):
            sc = make_seq_l3(hist)
            no, r, d, _ = env.step(act)
            if idx_s == 2:
                env.parent_drop_block(0, spoken_word=pwords[0])
                no = env.get_obs()
            hist.append(no)
            ep_trans.append((sc, act, r, make_seq_l3(hist), no, d))

        for _ in range(10):
            if env.done or env.block is None:
                break
            bx, by, _, _ = env.block
            a = 3 if bx > env.x else (2 if bx < env.x else (1 if by > env.y else 0))
            sc = make_seq_l3(hist)
            no, r, d, _ = env.step(a)
            if env.block is None and not env.done:
                # Immediately after wrong block is eaten, parent drops correct block + speaks pwords[1]
                env.parent_drop_block(1, spoken_word=pwords[1])
                no = env.get_obs()
            hist.append(no)
            ep_trans.append((sc, a, r, make_seq_l3(hist), no, d))

        for _ in range(10):
            if env.done or env.block is None:
                break
            bx, by, _, _ = env.block
            a = 3 if bx > env.x else (2 if bx < env.x else (1 if by > env.y else 0))
            sc = make_seq_l3(hist)
            no, r, d, _ = env.step(a)
            hist.append(no)
            ep_trans.append((sc, a, r, make_seq_l3(hist), no, d))

        extracted = extract_recovery_parent_audio(ep_trans)
        if deaf_flag:
            assert extracted is None, f"Deaf trajectory should extract None, got {extracted}"
        else:
            assert extracted == pwords[1], f"Expected {pwords[1]}, got {extracted}"
    print("[PASS] test_seed_phonetics_and_parent_audio_extraction")


def test_model_10_actions_and_detached_rec_audio_gradients():
    baby = VocalImaginationDQNBabyL3(wm_coef=1.0, deaf=False, seed=42)
    baby.to_cpu()
    x = torch.randn(4, 8, OBS_DIM_L3)
    q, z = baby.online(x)
    assert q.shape == (4, N_ACTIONS_L3)
    nxt = baby.online.predict_next(z, torch.tensor([0, 4, 8, 9], dtype=torch.long))
    assert nxt.shape == (4, OBS_DIM_L3)

    # Confirm rec_audio_head NEVER passes gradients back into transformer or q_head
    baby.online.zero_grad()
    _, z2 = baby.online(x)
    logits = baby.online.predict_recovery_audio_logits(z2)
    loss = logits.sum()
    loss.backward()
    for n, p in baby.online.named_parameters():
        if n.startswith("rec_audio_head"):
            assert p.grad is not None and float(p.grad.abs().sum()) > 0.0
        else:
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0, f"Leak grad into {n}!"
    print("[PASS] test_model_10_actions_and_detached_rec_audio_gradients")


def test_dynamic_ledger_and_empty_mi_guard():
    led = DynamicVocalLedger(decay=0.985)
    for _ in range(6):
        led.record_from_world_observation("pa-mo", [{"color": 0, "outcome": "correct"}])
        led.record_from_world_observation("nu-te", [{"color": 1, "outcome": "correct"}])
    txt = led.format_for_prompt("lo-sa", color_order=[2, 1, 0])
    assert "未割当色アラート" in txt and "黄" in txt

    res = summarize_l3_slice([
        {
            "target_need": 0, "first_utt": "none", "exact_parent_word": False,
            "syl1_match": False, "syl2_match": False, "cured": False, "first_hit": False, "drops": [],
        }
    ], ["pa-mo", "nu-te", "lo-sa"])
    assert res["utt_need_mi_bits"] == 0.0 and res["utt_need_chi2_p"] == 1.0
    print("[PASS] test_dynamic_ledger_and_empty_mi_guard")


if __name__ == "__main__":
    test_zero_gauge_leak_and_byte_identical_signs()
    test_deaf_ablation_zeros_auditory_channels_but_emits_to_world()
    test_seed_phonetics_and_parent_audio_extraction()
    test_model_10_actions_and_detached_rec_audio_gradients()
    test_dynamic_ledger_and_empty_mi_guard()
    print("ALL LEVEL 3a UNIT TESTS PASSED.")
