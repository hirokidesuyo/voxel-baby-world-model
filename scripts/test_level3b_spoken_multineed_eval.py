"""Unit tests for Level 3b Frozen Zero-Shot Multi-Need Spoken-Word Dialog."""
import copy
import os
import sys
import tempfile
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from llm_server_utils import OUT_DIR
from level3_phoneme_first_words import (
    AUD_CUR_START,
    AUD_PREV_END,
    VOCAL_SLOT_START,
    DynamicVocalLedger,
    EmptyTransformerNetL3,
    get_seed_phonetic_config,
    make_seq_l3,
)
from level3b_spoken_multineed_eval import (
    FrozenMultineedBabyL3b,
    MultiNeedPhonemeWorldL3b,
    load_frozen_l3_agent,
    summarize_l3b_slice,
)


def test_partial_recovery_byte_identical_signs_and_utterance_reset():
    m2s, pwords = get_seed_phonetic_config(42)
    texts = []
    # Pair [0, rem] where color 0 is cured first, leaving rem in (1, 2)
    for rem in (1, 2):
        env = MultiNeedPhonemeWorldL3b(np.random.default_rng(777), motor_to_syl=m2s, parent_words=pwords, deaf=False)
        env.reset(target_needs=[0, rem], max_drops=2)
        env.step(4)
        env.step(5)
        assert env.get_current_utterance() is not None
        env.parent_drop_block(0, spoken_word=pwords[0])
        for _ in range(12):
            if env.block is None:
                break
            bx, by, _, _ = env.block
            a = 3 if bx > env.x else (2 if bx < env.x else (1 if by > env.y else 0))
            env.step(a)
        assert env.remaining_needs == [rem] and not env.done
        # Utterance & vocal slot must reset immediately for Turn 2
        assert env.get_current_utterance() is None
        ob = env.get_obs()
        assert float(ob[VOCAL_SLOT_START]) == 1.0 and float(ob[VOCAL_SLOT_START + 1]) == 0.0
        # Baby issues new Turn-2 vocalization and signs must be byte-identical across rem=1 and rem=2
        env.step(6)
        env.step(7)
        texts.append(env.build_parent_observation(last_n=6))
    assert texts[0] == texts[1], f"Gauge leak after partial recovery!\n{texts[0]}\nvs\n{texts[1]}"
    print("[PASS] test_partial_recovery_byte_identical_signs_and_utterance_reset")


def _resolve_or_make_l3_ckpt(tmpdir, filename, seed):
    cand = os.path.join(OUT_DIR, filename)
    if os.path.exists(cand):
        return cand
    torch.manual_seed(seed)
    net = EmptyTransformerNetL3()
    m2s, pwords = get_seed_phonetic_config(seed)
    ledger = DynamicVocalLedger(decay=0.985)
    ledger.record_from_world_observation("pa-mo", [{"color": 0, "outcome": "correct"}])
    ckpt_path = os.path.join(tmpdir, filename)
    torch.save(
        {
            "online": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            "motor_to_syl": m2s,
            "parent_words": pwords,
            "ledger": ledger.to_dict(),
            "ledger_cured_w": ledger.cured_w,
            "ledger_wrong_w": ledger.wrong_w,
            "ledger_raw_cured": ledger.raw_cured,
            "ledger_raw_wrong": ledger.raw_wrong,
            "ledger_total_cured": ledger.total_cured_observed,
        },
        ckpt_path,
    )
    return ckpt_path


def test_frozen_checkpoint_loading_and_wm_imagination():
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = _resolve_or_make_l3_ckpt(
            tmpdir, "level3_final_seed42_Cond1_WM_Auditory.pt", 42
        )
        baby, ledger, m2s, pwords = load_frozen_l3_agent(ckpt_path, "wm", False, 42)
    snap = copy.deepcopy(baby.online.state_dict())
    env = MultiNeedPhonemeWorldL3b(np.random.default_rng(5), motor_to_syl=m2s, parent_words=pwords, deaf=False)
    obs = env.reset(target_needs=[0, 1], max_drops=2)
    hist = [obs]
    for _ in range(5):
        a_pq = baby.act_frozen_imagined(hist, tau=0.05, beta_img=0.0)
        a_wi = baby.act_frozen_imagined(hist, tau=0.05, beta_img=1.0)
        assert 0 <= a_pq < 10 and 0 <= a_wi < 10
        no, _, _, _ = env.step(a_wi)
        hist.append(no)
    # Weights must remain strictly unchanged
    for k, v in baby.online.state_dict().items():
        assert torch.equal(snap[k], v), f"Frozen weight mutated on {k}!"
    assert ledger.total_cured_observed > 0
    print("[PASS] test_frozen_checkpoint_loading_and_wm_imagination")


def test_summary_and_deaf_frozen_isolation():
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = _resolve_or_make_l3_ckpt(
            tmpdir, "level3_final_seed42_Cond3_WM_Deaf.pt", 42
        )
        baby_d, _, m2s, pwords = load_frozen_l3_agent(ckpt_path, "deaf", True, 42)
    assert baby_d.deaf is True
    env = MultiNeedPhonemeWorldL3b(np.random.default_rng(11), motor_to_syl=m2s, parent_words=pwords, deaf=True)
    obs = env.reset(target_needs=[1, 2], max_drops=2)
    env.parent_drop_block(1, spoken_word=pwords[1])
    assert float(env.get_obs()[AUD_CUR_START:AUD_PREV_END].sum()) == 0.0

    res = summarize_l3b_slice([
        {"both_cured": True, "both_hit": True, "t1_hit": True, "t2_hit_cond": True,
         "t1_valid_word": True, "t2_valid_word": True, "both_turns_valid_words": True,
         "switched": True, "t2_utt": "lo-pa", "rem_need_after_t1": 2, "drops": [{"outcome": "correct_partial"}, {"outcome": "correct_complete"}]}
    ])
    assert res["both_turns_valid_words_rate"] == 100.0
    print("[PASS] test_summary_and_deaf_frozen_isolation")


if __name__ == "__main__":
    test_partial_recovery_byte_identical_signs_and_utterance_reset()
    test_frozen_checkpoint_loading_and_wm_imagination()
    test_summary_and_deaf_frozen_isolation()
    print("ALL LEVEL 3b UNIT TESTS PASSED.")
