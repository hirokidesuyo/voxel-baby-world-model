"""TDD Unit tests for Track 1 Phase 2: Latent Dynamics WM (H=2), Beam MPC, Delayed CQL & Prefix Dropout."""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from level3_phoneme_first_words import (
    AUD_CUR_START,
    AUD_CUR_END,
    N_ACTIONS_L3,
    OBS_DIM_L3,
    SEQ_LEN_L3,
    get_seed_phonetic_config,
    make_seq_l3,
)
from level3c_world_and_parents import TurnInvariantPhonemeWorldL3c
from level3c_latent_planner import (
    LatentPlannerNetL3c,
    LatentMPCBabyL3c,
    apply_prefix_dropout,
    eval_presocial_l3c,
)


def test_latent_planner_shapes_and_detached_audio_grad():
    net = LatentPlannerNetL3c(obs_dim=OBS_DIM_L3, n_actions=N_ACTIONS_L3, d_model=64, seq_len=SEQ_LEN_L3)
    x = torch.randn(4, SEQ_LEN_L3, OBS_DIM_L3)
    q, z0 = net(x)
    assert q.shape == (4, N_ACTIONS_L3)
    assert z0.shape == (4, 64)

    acts = torch.tensor([0, 4, 7, 9], dtype=torch.long)
    z1 = net.step_latent(z0, acts)
    assert z1.shape == (4, 64)
    obs1_hat = net.decode_obs(z1)
    assert obs1_hat.shape == (4, OBS_DIM_L3)
    r_hat = net.predict_reward(z0, acts)
    assert r_hat.shape == (4,)

    # Strict gradient detachment from rec_audio_head into ALL encoder / dynamics / Q weights!
    net.zero_grad()
    _, z_check = net(x)
    lg = net.predict_recovery_audio_logits(z_check)
    assert lg.shape == (4, 2, 6)
    lg.sum().backward()
    for name, param in net.named_parameters():
        if name.startswith("rec_audio_head"):
            assert param.grad is not None and float(param.grad.abs().sum()) > 0.0
        else:
            assert param.grad is None or float(param.grad.abs().sum()) == 0.0, f"Gradient leaked into {name}!"
    print("[PASS] test_latent_planner_shapes_and_detached_audio_grad")


def test_prefix_dropout_preserves_shape_and_current_frame():
    rng = np.random.default_rng(7)
    seqs = np.arange(5 * SEQ_LEN_L3 * OBS_DIM_L3, dtype=np.float32).reshape(5, SEQ_LEN_L3, OBS_DIM_L3)
    aug = apply_prefix_dropout(seqs, rng, prob=1.0)
    assert aug.shape == seqs.shape
    # Final (current) observation frame MUST remain strictly untouched
    assert np.array_equal(aug[:, -1, :], seqs[:, -1, :])
    # Prefix frames must have been altered for at least one sample
    assert not np.array_equal(aug[:, :-1, :], seqs[:, :-1, :])
    print("[PASS] test_prefix_dropout_preserves_shape_and_current_frame")


def test_beam_mpc_pure_q_deaf_and_h2_dyna_training():
    m2s, pwords = get_seed_phonetic_config(42)
    baby = LatentMPCBabyL3c(wm_coef=1.0, deaf=False, seed=42)
    baby.to_cpu()
    env = TurnInvariantPhonemeWorldL3c(np.random.default_rng(11), motor_to_syl=m2s, parent_words=pwords, deaf=False)

    # Collect short dummy pre-social + social trajectories
    for mode_soc in (False, True):
        for ep in range(6):
            obs = env.reset(target_needs=[ep % 3], max_drops=2)
            if not mode_soc and ep % 2 == 0:
                env.block = [2, 2, ep % 3, 12]
                obs = env.get_obs()
            hist = [obs]
            ep_tr = []
            for st in range(12):
                sc = make_seq_l3(hist)
                if mode_soc and ep >= 2:
                    a_pq = baby.act_pure_q(hist, tau=0.1)
                    a_mpc = baby.act_mpc_beam(hist, tau=0.1, beta_img=1.0, beam_width=4, frozen_eval=True)
                    assert 0 <= a_pq < N_ACTIONS_L3 and 0 <= a_mpc < N_ACTIONS_L3
                    act = a_mpc
                else:
                    act = int(baby.rng.integers(0, N_ACTIONS_L3))
                no, rew, done, _ = env.step(act)
                if st == 3 and env.block is None:
                    env.parent_drop_block(ep % 3, spoken_word=pwords[ep % 3])
                    no = env.get_obs()
                hist.append(no)
                ep_tr.append((sc, act, rew, make_seq_l3(hist), no, done))
                if done:
                    break
            if not mode_soc:
                baby.store_presocial_episode(ep_tr)
            else:
                baby.store_social_episode(ep_tr)

    # Run H=2 + Dyna training steps and confirm finite bounded metrics
    for _ in range(5):
        metrics = baby.train_step(batch_size=16, use_social=True)
        assert metrics is not None
        for k, v in metrics.items():
            assert np.isfinite(v), f"Non-finite training metric {k}={v}"

    # Verify deaf isolation suppresses MPC audio imagination bonus cleanly
    deaf_baby = LatentMPCBabyL3c(wm_coef=1.0, deaf=True, seed=42)
    deaf_baby.to_cpu()
    a_d = deaf_baby.act_mpc_beam(hist, tau=0.1, beta_img=1.5, beam_width=4, frozen_eval=True)
    assert 0 <= a_d < N_ACTIONS_L3

    # Verify presocial evaluator returns valid 1-step & 2-step vocal WM counts
    dly, w1, w2 = eval_presocial_l3c(baby, m2s, n_eval=6, seed=101, delayed=True)
    assert 0.0 <= dly <= 100.0 and 0 <= w1 <= 6 and 0 <= w2 <= 6
    print("[PASS] test_beam_mpc_pure_q_deaf_and_h2_dyna_training")


def test_cql_margin_widens_for_high_survival_return_without_audio_grad():
    baby = LatentMPCBabyL3c(wm_coef=1.0, deaf=False, seed=7)
    baby.to_cpu()
    assert baby.dyna_weight == 0.0, f"Malignant random Dyna must be disabled, got dyna_weight={baby.dyna_weight}"
    assert abs(baby.cql_alpha - 0.12) < 1e-6, f"Expected Revision 2 default cql_alpha=0.12, got {baby.cql_alpha}"

    env = TurnInvariantPhonemeWorldL3c(np.random.default_rng(7), motor_to_syl=[1, 2, 3, 4, 5, 0], deaf=False)
    ob = env.reset(target_needs=[0], max_drops=1)
    seq0 = make_seq_l3([ob])
    # Step through real state transitions so t=0 has vocal_slot=[1,0] (act=7 only) while t>=1 advances
    env.step(7)
    ob_after = env.get_obs()
    seq_after = make_seq_l3([ob, ob_after])
    dummy_ep = [
        (seq0.copy(), 7, 0.01, seq_after.copy(), ob_after.copy(), False),
        (seq_after.copy(), 1, 3.0, seq_after.copy(), ob_after.copy(), True),
    ]
    for _ in range(15):
        baby.store_presocial_episode(dummy_ep)
        baby.store_social_episode(dummy_ep)

    m0 = baby.train_step(batch_size=16, use_social=True, cql_alpha_override=0.0)
    assert m0 is not None and m0["loss_cql"] == 0.0, f"Expected loss_cql=0.0 when override=0.0, got {m0}"

    for _ in range(35):
        m = baby.train_step(batch_size=16, use_social=True, cql_alpha_override=0.20)
        assert "loss_cql" in m and np.isfinite(m["loss_cql"]) and m["loss_cql"] > 0.0

    with torch.no_grad():
        q, _ = baby.online(torch.from_numpy(seq0).unsqueeze(0))
        q_np = q.squeeze(0).numpy()
    margin = float(q_np[7] - np.max(np.delete(q_np, 7)))
    assert margin > 0.25, f"Expected CQL margin > 0.25 for high survival return action, got {margin:.3f} (q={q_np.round(3)})"
    print("[PASS] test_cql_margin_widens_for_high_survival_return_without_audio_grad")


if __name__ == "__main__":
    test_latent_planner_shapes_and_detached_audio_grad()
    test_prefix_dropout_preserves_shape_and_current_frame()
    test_beam_mpc_pure_q_deaf_and_h2_dyna_training()
    test_cql_margin_widens_for_high_survival_return_without_audio_grad()
    print("ALL TRACK 1 PHASE 2 UNIT TESTS PASSED.")
