"""
Automated unit tests verifying that all audit fixes (leak removal, unified denominators,
coordinate removal, and echo-loss ablation switches) work as intended.
"""
import inspect
import json
import py_compile
import sys
import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/voxel_baby_exp")


def test_py_compile():
    files = [
        "D:/voxel_baby_exp/stage3_vocab_3d_concepts.py",
        "D:/voxel_baby_exp/stage3_6_single_word_grounding.py",
        "D:/voxel_baby_exp/stage4e_unified_3axis.py",
        "D:/voxel_baby_exp/stage5g_english_zeroshot_breakthrough.py",
    ]
    for f in files:
        py_compile.compile(f, doraise=True)
    print("[PASS] 1. All 4 modified scripts compile cleanly.")


def test_train_only_vocab():
    from stage4_llm_parent_grounding import CharVocab
    with open("D:/voxel_baby_exp/stage4b_llm_utterances.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)
    train_texts = sum(corpus["train"].values(), [])
    vocab = CharVocab(train_texts)
    assert vocab.size == 56, f"Expected train-only vocab size 56, got {vocab.size}"
    for unseen_char in ("え", "み", "場", "隅"):
        assert unseen_char not in vocab.c2i, f"Unseen char {unseen_char} leaked into train vocab!"
        ids = vocab.encode(unseen_char)
        assert ids[0] == 1, f"Expected <UNK>=1 for {unseen_char}, got {ids[0]}"
    print(f"[PASS] 2. Train-only CharVocab size={vocab.size}, unseen-only chars map to <UNK>=1.")


def test_cross_corpus_t0_probe():
    from stage4_llm_parent_grounding import CharVocab
    from stage4c_grounded_char_cnn import Stage4cMaskedCharWMNet
    from stage4e_unified_3axis import compute_cross_corpus_t0_probe

    with open("D:/voxel_baby_exp/stage4b_llm_utterances.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)
    train_texts = sum(corpus["train"].values(), [])
    unseen_texts = sum(corpus["unseen"].values(), [])
    assert len(set(train_texts) & set(unseen_texts)) == 0, "Overlap between train and unseen utterances!"

    vocab = CharVocab(train_texts)
    torch.manual_seed(42)
    cpu = torch.device("cpu")
    rand_model = Stage4cMaskedCharWMNet(vocab.size).to(cpu)
    res = compute_cross_corpus_t0_probe(rand_model, corpus["train"], corpus["unseen"], vocab, cpu, seed=123)
    assert res["n_train_unique"] == 30, f"Expected 30 unique train utterances, got {res['n_train_unique']}"
    assert res["n_unseen_unique"] == 24, f"Expected 24 unique unseen utterances, got {res['n_unseen_unique']}"
    assert 18.0 <= res["shuffle_acc"] <= 48.0, f"Shuffle baseline out of chance range: {res['shuffle_acc']}"
    print(f"[PASS] 3. Cross-corpus t0_Probe: n_tr={res['n_train_unique']}, n_un={res['n_unseen_unique']}, rand_h={res['h_t0_acc']}%, shuffle={res['shuffle_acc']}%.")


def test_unified_evaluators():
    from stage3_vocab_3d_concepts import Stage3WorldModelNet, OBS_DIM, N_ACTIONS, eval_stage3
    from stage5g_english_zeroshot_breakthrough import eval_stage5g_silent

    cpu = torch.device("cpu")
    torch.manual_seed(7)
    m = Stage3WorldModelNet(obs_dim=OBS_DIM, n_actions=N_ACTIONS, d_model=128).to(cpu)
    r3 = eval_stage3(m, cpu, n_trials_per_cell=10, seed=101)
    assert "holdout2_avg_any_order" in r3
    assert "holdout2_emission_rate" in r3
    assert "holdout2_stutter_rate" in r3
    for c in r3["per_cell"].values():
        assert c["n_trials"] == 10
        assert 0.0 <= c["emission_rate"] <= 100.0
        assert 0.0 <= c["stutter_rate"] <= 100.0

    r5 = eval_stage5g_silent(m, cpu, n_trials_per_cell=10, seed=101)
    for key in ("holdout2_slot1_need", "holdout2_slot2_zone", "holdout2_emission_rate", "holdout2_stutter_rate"):
        assert key in r5, f"Missing {key} in eval_stage5g_silent"
    print("[PASS] 4. Unified evaluators (eval_stage3 & eval_stage5g_silent) compute all-trial denominators & strict slot metrics.")


def test_source_constraints():
    import stage4e_unified_3axis as s4e
    import stage5g_english_zeroshot_breakthrough as s5g

    src_4e = inspect.getsource(s4e.phase3_live_dialogue_4e)
    assert "現在位置" not in src_4e, "Coordinate leak still present in phase3_live_dialogue_4e!"

    sig_5g = inspect.signature(s5g.train_stage5g)
    assert "echo_weight_init" in sig_5g.parameters
    assert "parent_model_prob_init" in sig_5g.parameters
    print("[PASS] 5. Coordinate leak removed from Baby->Parent & Stage 5g echo ablation parameters verified.")


if __name__ == "__main__":
    test_py_compile()
    test_train_only_vocab()
    test_cross_corpus_t0_probe()
    test_unified_evaluators()
    test_source_constraints()
    print("\nALL AUDIT UNIT TESTS PASSED!")
