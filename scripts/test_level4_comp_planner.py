"""TDD Unit tests for Track 2 (Level 4) Phase 2: Factorized AR Audio WM, VarLen Beam MPC & Delayed CQL."""
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from level4_compositional_world import (
    ACT_EOS_L4,
    ACT_NEED_END,
    ACT_NEED_START,
    ACT_VOCAL_START,
    AUD_CUR_END,
    AUD_CUR_START,
    EOS_TOK_L4,
    N_ACTIONS_L4,
    N_SYLLABLES_L4,
    OBJ_NEED_END,
    OBJ_NEED_START,
    OBS_DIM_L4,
    SEQ_LEN_L4,
    VOCAB_SIZE_L4,
    CompositionalVoxelWorldL4,
    get_seed_l4_config,
    make_seq_l4,
    split_seen7_holdout2,
)
from level4_comp_planner import (
    BOS_TOK_L4,
    LatentCompMPCBabyL4,
    LatentCompPlannerNetL4,
    eval_presocial_l4,
    extract_recovery_parent_phrase_l4,
    filter_block_present_transitions_l4,
    filter_vocal_babbling_transitions_l4,
)


def test_planner_shapes_and_zero_grad_from_ar_audio_head():
    net = LatentCompPlannerNetL4(obs_dim=OBS_DIM_L4, n_actions=N_ACTIONS_L4, d_model=64, seq_len=SEQ_LEN_L4)
    obs_seq = torch.randn(4, SEQ_LEN_L4, OBS_DIM_L4)
    q, z = net(obs_seq)
    assert q.shape == (4, N_ACTIONS_L4)
    assert z.shape == (4, 64)

    act = torch.tensor([0, 4, 9, ACT_EOS_L4], dtype=torch.long)
    zn = net.step_latent(z, act)
    assert zn.shape == (4, 64)
    dec = net.decode_obs(zn)
    assert dec.shape == (4, OBS_DIM_L4)
    rew = net.predict_reward(z, act)
    assert rew.shape == (4,)

    # Strict gradient isolation: AR audio supervision NEVER touches backbone or Q parameters
    net.zero_grad()
    obj_body = obs_seq[:, -1, OBJ_NEED_START:OBJ_NEED_END]
    act_body = obs_seq[:, -1, ACT_NEED_START:ACT_NEED_END]
    tok_in = torch.tensor([[BOS_TOK_L4, 0, 3], [BOS_TOK_L4, 1, 2], [BOS_TOK_L4, 4, 5], [BOS_TOK_L4, 6, 7]], dtype=torch.long)
    tgt = torch.tensor([[0, 3, EOS_TOK_L4], [1, 2, EOS_TOK_L4], [4, 5, EOS_TOK_L4], [6, 7, EOS_TOK_L4]], dtype=torch.long)
    logits = net.ar_audio_head(obj_body, act_body, tok_in)
    assert logits.shape == (4, 3, VOCAB_SIZE_L4)
    loss_ar = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE_L4), tgt.reshape(-1))
    loss_ar.backward()

    backbone_modules = (net.obs_enc, net.transformer, net.z_norm, net.dyn_mlp, net.obs_dec, net.r_head, net.q_head)
    backbone_grad_norm = sum(
        float(p.grad.abs().sum().item())
        for mod in backbone_modules
        for p in mod.parameters()
        if p.grad is not None
    )
    assert backbone_grad_norm == 0.0, f"Gradient leaked from ar_audio_head into backbone/Q: {backbone_grad_norm}"
    ar_grad_norm = sum(float(p.grad.abs().sum().item()) for p in net.ar_audio_head.parameters() if p.grad is not None)
    assert ar_grad_norm > 0.0
    print("[PASS] test_planner_shapes_and_zero_grad_from_ar_audio_head")


def test_ar_audio_head_zeroshot_compositional_generalization_across_length_shift():
    """
    Core compositional generalization gate BEFORE running LLM:
    Train FactorizedARAudioDecoder ONLY on seen 7 pairs (with realistic noisy hunger values)
    and verify 2/2 greedy zero-shot phrase synthesis (including exact EOS position) on unseen
    holdout 2 pairs (one 3-syl and one 4-syl) across all 3 seeds (42, 1024, 2027).
    """
    for seed in (42, 1024, 2027):
        torch.manual_seed(seed)
        np_rng = np.random.default_rng(seed)
        _, obj_w, act_w = get_seed_l4_config(seed)
        seen7, holdout2 = split_seen7_holdout2(obj_w, act_w)

        baby = LatentCompMPCBabyL4(wm_coef=1.0, deaf=False, seed=seed)
        baby.to_cpu()
        dec = baby.online.ar_audio_head

        # Build 7 seen examples simulating realistic world states at drop time
        for step in range(420):
            dec.train()
            ob_list, ac_list, ph_list = [], [], []
            for _ in range(16):
                o_id, a_id = seen7[int(np_rng.integers(0, len(seen7)))]
                ob_v = np.full(3, 1.0, dtype=np.float32)
                ob_v[o_id] = float(np_rng.uniform(0.05, 0.25))  # deficient object gauge
                ac_v = np.zeros(3, dtype=np.float32)
                ac_v[a_id] = 1.0
                ob_list.append(ob_v)
                ac_list.append(ac_v)
                ph_list.append(list(obj_w[o_id] + act_w[a_id]) + [EOS_TOK_L4])

            max_t = 5  # up to 4 syl + EOS
            tok_in = torch.full((16, max_t), EOS_TOK_L4, dtype=torch.long)
            tgt = torch.full((16, max_t), -100, dtype=torch.long)
            for b, ph in enumerate(ph_list):
                tok_in[b, 0] = BOS_TOK_L4
                for j, tk in enumerate(ph):
                    tgt[b, j] = tk
                    if j + 1 < max_t:
                        tok_in[b, j + 1] = tk

            loss = dec.compute_loss(torch.from_numpy(np.stack(ob_list)), torch.from_numpy(np.stack(ac_list)), tok_in, tgt)
            baby.rec_aud_opt.zero_grad()
            loss.backward()
            baby.rec_aud_opt.step()

        # Greedy Zero-Shot decode on unseen holdout2 pairs (3-syl H2 and 4-syl H1)
        dec.eval()
        hits = 0
        for ho_o, ho_a in holdout2:
            ob_v = np.full((1, 3), 1.0, dtype=np.float32)
            ob_v[0, ho_o] = 0.12
            ac_v = np.zeros((1, 3), dtype=np.float32)
            ac_v[0, ho_a] = 1.0
            gen = dec.greedy_decode(torch.from_numpy(ob_v), torch.from_numpy(ac_v), max_steps=5)[0]
            expected = list(obj_w[ho_o] + act_w[ho_a]) + [EOS_TOK_L4]
            if gen == expected:
                hits += 1
        assert hits == 2, f"Seed {seed}: Expected 2/2 Zero-Shot holdout compositional decode, got {hits}/2"

    print("[PASS] test_ar_audio_head_zeroshot_compositional_generalization_across_length_shift")


def test_varlen_beam_mpc_pure_q_deaf_and_delayed_cql():
    m2s, obj_w, act_w = get_seed_l4_config(42)
    baby = LatentCompMPCBabyL4(wm_coef=1.0, deaf=False, seed=42)
    baby.to_cpu()
    env = CompositionalVoxelWorldL4(np.random.default_rng(10), motor_to_syl=m2s, obj_words=obj_w, act_words=act_w, deaf=False)
    ob0 = env.reset(target_obj=1, target_act=2, max_drops=2)
    hist = [ob0]

    # Simulate real parent-drop step (record nobs right after parent_apply_action) & recovery
    phr = obj_w[1] + act_w[2]
    env_tmp = CompositionalVoxelWorldL4(np.random.default_rng(10), motor_to_syl=m2s, obj_words=obj_w, act_words=act_w, deaf=False)
    o_t0 = env_tmp.reset(target_obj=1, target_act=2, max_drops=2)
    ep_tr = []
    h_tmp = [o_t0]
    dropped = False
    for a in [4, ACT_EOS_L4] + [0] * (len(phr) + 3):
        s_c = make_seq_l4(h_tmp)
        nobs, rew, done, _ = env_tmp.step(a)
        if not dropped and env_tmp.should_query_parent():
            env_tmp.parent_apply_action(1, 2, spoken_phrase=phr)
            bx, by = env_tmp.block[0], env_tmp.block[1]
            env_tmp.x, env_tmp.y = bx, by
            nobs = env_tmp.get_obs()
            dropped = True
        elif dropped and env_tmp.block is not None:
            env_tmp.x, env_tmp.y = env_tmp.block[0], env_tmp.block[1]
        h_tmp.append(nobs)
        ep_tr.append((s_c, a, rew, make_seq_l4(h_tmp), nobs, done))
        if done:
            break
    extracted = extract_recovery_parent_phrase_l4(ep_tr)
    assert extracted == tuple(phr), f"Expected extracted phrase {phr}, got {extracted}"

    a_mpc = baby.act_mpc_beam_varlen(hist, tau=0.05, beta_img=1.5, beam_width=5, frozen_eval=True)
    a_pureq = baby.act_pure_q(hist, tau=0.05)
    assert 0 <= a_mpc < N_ACTIONS_L4 and 0 <= a_pureq < N_ACTIONS_L4

    # Deaf isolation check
    deaf_baby = LatentCompMPCBabyL4(wm_coef=1.0, deaf=True, seed=42)
    deaf_baby.to_cpu()
    assert 0 <= deaf_baby.act_mpc_beam_varlen(hist, tau=0.05, beta_img=1.5, beam_width=5, frozen_eval=True) < N_ACTIONS_L4

    # Delayed CQL check: override=0.0 -> loss_cql == 0.0; positive override widens high-return margin
    env_cql = CompositionalVoxelWorldL4(np.random.default_rng(7), motor_to_syl=m2s, obj_words=obj_w, act_words=act_w, deaf=False)
    o_c0 = env_cql.reset(target_obj=0, target_act=0, max_drops=1)
    s_c0 = make_seq_l4([o_c0])
    o_c1, _, _, _ = env_cql.step(7)
    s_c1 = make_seq_l4([o_c0, o_c1])
    dummy_ep = [(s_c0.copy(), 7, 0.01, s_c1.copy(), o_c1.copy(), False), (s_c1.copy(), 1, 3.0, s_c1.copy(), o_c1.copy(), True)]
    for _ in range(15):
        baby.store_presocial_episode(dummy_ep)
        baby.store_social_episode(dummy_ep)
    m0 = baby.train_step(batch_size=16, use_social=True, cql_alpha_override=0.0)
    assert m0 is not None and m0["loss_cql"] == 0.0
    for _ in range(35):
        m = baby.train_step(batch_size=16, use_social=True, cql_alpha_override=0.20)
        assert "loss_cql" in m and np.isfinite(m["loss_cql"]) and m["loss_cql"] > 0.0
    with torch.no_grad():
        q_c, _ = baby.online(torch.from_numpy(s_c0).unsqueeze(0))
        q_np = q_c.squeeze(0).numpy()
    margin = float(q_np[7] - np.max(np.delete(q_np, 7)))
    assert margin > 0.25, f"Expected CQL margin > 0.25, got {margin:.3f}"
    print("[PASS] test_varlen_beam_mpc_pure_q_deaf_and_delayed_cql")


def test_eval_presocial_l4_metrics():
    m2s, obj_w, act_w = get_seed_l4_config(42)
    baby = LatentCompMPCBabyL4(wm_coef=1.0, deaf=False, seed=42)
    baby.to_cpu()
    dly_eat, v1_acc, eos_acc = eval_presocial_l4(baby, m2s, obj_w, act_w, n_eval=9, seed=101, delayed=True)
    assert 0.0 <= dly_eat <= 100.0
    assert 0.0 <= v1_acc <= 100.0
    assert 0.0 <= eos_acc <= 100.0
    print("[PASS] test_eval_presocial_l4_metrics")


def _eval_ar_rollout_and_no_revisit(ar_head, oi, ai, obj_w, act_w, seed, split_name, require_obj_first=False):
    ob_v = np.full((1, 3), 0.90, dtype=np.float32)
    ob_v[0, oi] = 0.20
    ac_v = np.zeros((1, 3), dtype=np.float32)
    ac_v[0, ai] = 1.0
    ob_t = torch.from_numpy(ob_v)
    ac_t = torch.from_numpy(ac_v)

    tok_seq = torch.tensor([[BOS_TOK_L4]], dtype=torch.long)
    expert_trace = []
    gen = []
    for _ in range(5):
        lg, g = ar_head(ob_t, ac_t, tok_seq, return_attn=True)
        exp_id = int(torch.argmax(g[0, -1, :]).item())
        expert_trace.append(exp_id)
        nxt = int(torch.argmax(lg[0, -1, :]).item())
        gen.append(nxt)
        if nxt == EOS_TOK_L4:
            break
        tok_seq = torch.cat([tok_seq, torch.tensor([[nxt]], dtype=torch.long)], dim=1)

    if require_obj_first:
        assert expert_trace[0] == 0, f"Seed {seed} {split_name} ({oi},{ai}) 1st token did not use Obj-Expert (0): {expert_trace}"

    seen_finished = set()
    prev_e = expert_trace[0]
    for e_id in expert_trace[1:]:
        assert e_id not in seen_finished, f"Seed {seed} {split_name} ({oi},{ai}) revisited expert {e_id}: {expert_trace}"
        if e_id != prev_e:
            seen_finished.add(prev_e)
            prev_e = e_id

    expected = list(obj_w[oi] + act_w[ai]) + [EOS_TOK_L4]
    return gen == expected


def test_imbalanced_fewshot_ar_no_revisit_and_3seed_holdout():
    """
    Verify bucket-balanced sampling + No-Revisit loss inside LatentCompMPCBabyL4.train_step()
    overcome skewed few-shot recovery counts (2..15 per seen pair) and achieve 2/2 zero-shot
    holdout decode with contiguous (no-revisit) expert routing across all 3 seeds (42, 1024, 2027).
    """
    skew_counts = [2, 15, 2, 12, 3, 14, 8]
    for seed in (42, 1024, 2027):
        m2s, obj_w, act_w = get_seed_l4_config(seed)
        seen7, holdout2 = split_seen7_holdout2(obj_w, act_w)
        baby = LatentCompMPCBabyL4(wm_coef=1.0, deaf=False, seed=seed)
        baby.to_cpu()

        env = CompositionalVoxelWorldL4(np.random.default_rng(seed), motor_to_syl=m2s, obj_words=obj_w, act_words=act_w)
        # Provide minimal replay buffers so train_step(use_social=True) runs end-to-end
        obs0 = env.reset(target_obj=0, target_act=0, max_drops=1)
        obs1, _, _, _ = env.step(4)
        ep_dummy = [(make_seq_l4([obs0]), 4, 0.0, make_seq_l4([obs0, obs1]), obs1, False)]
        for _ in range(70):
            baby.store_presocial_episode(ep_dummy)
            baby.store_social_episode(ep_dummy)

        rng = np.random.default_rng(900 + seed)
        for (oi, ai), cnt in zip(seen7, skew_counts):
            phr = tuple(obj_w[oi] + act_w[ai])
            for _ in range(cnt):
                ob_b = np.full(3, 0.90, dtype=np.float32)
                ob_b[oi] = float(rng.uniform(0.10, 0.28))
                ac_b = np.zeros(3, dtype=np.float32)
                ac_b[ai] = 1.0
                baby.rec_audio_replay.append((ob_b, ac_b, phr))

        for _ in range(420):
            m = baby.train_step(batch_size=32, use_social=True, cql_alpha_override=0.0)
            assert m is not None and m["loss_ar"] > 0.0

        baby.online.ar_audio_head.eval()
        hits = 0
        with torch.no_grad():
            for split_name, pairs in [("seen7", seen7), ("holdout2", holdout2)]:
                for oi, ai in pairs:
                    exact = _eval_ar_rollout_and_no_revisit(
                        baby.online.ar_audio_head, oi, ai, obj_w, act_w, seed, split_name
                    )
                    if split_name == "holdout2" and exact:
                        hits += 1
        assert hits == 2, f"Seed {seed}: Expected 2/2 skewed holdout decode, got {hits}/2"

    print("[PASS] test_imbalanced_fewshot_ar_no_revisit_and_3seed_holdout")


def test_wm_vocal_replay_prevents_forgetting_and_sharpened_beam_mpc():
    """
    Verify wm_vocal_replay preserves 8-syllable + EOS forward WM accuracy under strongly biased
    single-syllable social updates, and sharpened Beam MPC selects the expected target syllable.
    """
    m2s, obj_w, act_w = get_seed_l4_config(42)
    baby = LatentCompMPCBabyL4(wm_coef=1.0, deaf=False, seed=42, prefix_drop_p=0.0)
    baby.to_cpu()

    env = CompositionalVoxelWorldL4(np.random.default_rng(55), motor_to_syl=m2s, obj_words=obj_w, act_words=act_w, deaf=False)
    pre_transitions = []
    # Rich vocal babbling (all 8 syllables + EOS) + 1 block-present transition
    for k in range(N_SYLLABLES_L4 + 1):
        act = ACT_VOCAL_START + k
        for _ in range(12):
            ob0 = env.reset(target_obj=k % 3, target_act=(k // 3) % 3, max_drops=4)
            s0 = make_seq_l4([ob0])
            no, r, d, _ = env.step(act)
            pre_transitions.append((s0, act, r, make_seq_l4([ob0, no]), no, d))

    # Also add sequential 4-step vocal episodes (pos=0..3) so latent WM learns multi-step depth 1..4
    for ep_k in range(32):
        ob_r = env.reset(target_obj=ep_k % 3, target_act=(ep_k // 3) % 3, max_drops=4)
        hist_r = [ob_r]
        for st in range(4):
            s_cur = make_seq_l4(hist_r)
            if st == 3 and (ep_k % 2 == 0):
                act = ACT_EOS_L4
            else:
                act = ACT_VOCAL_START + ((ep_k + st * 3) % N_SYLLABLES_L4)
            no_r, r_r, d_r, _ = env.step(act)
            hist_r.append(no_r)
            pre_transitions.append((s_cur, act, r_r, make_seq_l4(hist_r), no_r, d_r))

    # Add block-present transitions so presocial_replay is non-empty after filtering
    for _ in range(12):
        ob0 = env.reset(target_obj=0, target_act=0, max_drops=4)
        env.block = [env.x, env.y, 0, 0, 14]
        ob_blk = env.get_obs()
        no, r, d, _ = env.step(0)
        pre_transitions.append((make_seq_l4([ob_blk]), 0, r, make_seq_l4([ob_blk, no]), no, d))

    expected_vocal_n = (N_SYLLABLES_L4 + 1) * 12 + 32 * 4
    assert len(filter_vocal_babbling_transitions_l4(pre_transitions)) == expected_vocal_n
    assert len(filter_block_present_transitions_l4(pre_transitions)) == 12

    # Train Pre-social WM on CPU until all 8 syllables + EOS reach >= 88.8% before testing retention
    for tr in pre_transitions:
        baby.presocial_replay.append(tr)
    for _ in range(80):
        baby.train_step(batch_size=32, use_social=False)
    wm_opt = torch.optim.Adam(
        list(baby.online.dyn_mlp.parameters()) + list(baby.online.obs_dec.parameters()), lr=4e-3
    )
    rng_wm = np.random.default_rng(77)
    s_all = torch.from_numpy(np.stack([t[0] for t in pre_transitions], axis=0))
    a_all = torch.tensor([t[1] for t in pre_transitions], dtype=torch.long)
    no_all = torch.from_numpy(np.stack([t[4] for t in pre_transitions], axis=0))
    with torch.no_grad():
        _, z0_fixed = baby.online(s_all)
    for _ in range(280):
        idx = rng_wm.integers(0, len(pre_transitions), size=64)
        z1p = baby.online.step_latent(z0_fixed[idx], a_all[idx])
        pred_o = baby.online.decode_obs(z1p)
        loss_w = (
            F.mse_loss(pred_o, no_all[idx])
            + 5.0 * F.mse_loss(pred_o[:, AUD_CUR_START:AUD_CUR_END], no_all[idx, AUD_CUR_START:AUD_CUR_END])
        )
        wm_opt.zero_grad()
        loss_w.backward()
        wm_opt.step()
    baby.sync_target()

    _, v8_init, eos_init = eval_presocial_l4(baby, m2s, obj_w, act_w, n_eval=3, seed=99, delayed=True)
    v9_init = (v8_init * 8 + eos_init) / 9.0
    assert v9_init >= 88.8, f"Pre-social setup failed to reach >=88.8% before social retention check: {v9_init:.1f}%"

    sd_cpu = {k: v.detach().cpu().clone() for k, v in baby.online.state_dict().items()}
    baby.load_presocial_checkpoint(sd_cpu, pre_transitions)
    assert len(baby.wm_vocal_replay) == expected_vocal_n
    assert len(baby.presocial_replay) == 12

    # Feed 40 biased social episodes using ONLY action ACT_VOCAL_START (single syllable)
    ob_b = env.reset(target_obj=0, target_act=0, max_drops=1)
    no_b, _, _, _ = env.step(ACT_VOCAL_START)
    biased_ep = [(make_seq_l4([ob_b]), ACT_VOCAL_START, 0.0, make_seq_l4([ob_b, no_b]), no_b, False)]
    for _ in range(40):
        baby.store_social_episode(biased_ep)

    # Train AR audio head under Revision 2 >=4-bucket gate + sleep consolidation (with (0, 0) included)
    seen7, _ = split_seen7_holdout2(obj_w, act_w)
    four_buckets = [(0, 0)] + [p for p in seen7 if p != (0, 0)][:3]
    for oi, ai in four_buckets:
        phr_p = tuple(obj_w[oi] + act_w[ai])
        ob_n = np.full(3, 0.90, dtype=np.float32); ob_n[oi] = 0.25
        ac_n = np.zeros(3, dtype=np.float32); ac_n[ai] = 1.0
        for _ in range(10):
            baby.rec_audio_replay.append((ob_n, ac_n, phr_p))
    ce_init, replaced_init = baby.consolidate_ar_audio_head(n_steps=360, n_candidates=2)
    assert replaced_init and ce_init < 0.15, f"Expected AR consolidation on 4 buckets, got replaced={replaced_init}, ce={ce_init:.3f}"
    phr_00 = tuple(obj_w[0] + act_w[0])

    for _ in range(80):
        baby.train_step(batch_size=16, use_social=True, cql_alpha_override=0.0)

    # Verify step_latent + decode_obs retained >= 8/9 (8 syl + EOS) despite biased social updates!
    _, v8_post, eos_post = eval_presocial_l4(baby, m2s, obj_w, act_w, n_eval=3, seed=99, delayed=True)
    v9_post = (v8_post * 8 + eos_post) / 9.0
    assert v9_post >= 88.8, f"Latent WM forgot vocal kinematics under biased social replay: 8syl={v8_post}%, eos={eos_post}%"

    # Zero out q_head so act_mpc_beam_varlen chooses purely via sharpened WM + AR audio planning
    with torch.no_grad():
        baby.online.q_head.weight.zero_()
        baby.online.q_head.bias.zero_()
    ob_test = env.reset(target_obj=0, target_act=0, max_drops=1)
    chosen_act = baby.act_mpc_beam_varlen([ob_test], tau=0.03, beta_img=2.0, beam_width=5, frozen_eval=True)
    expected_syl = phr_00[0]
    expected_motor = ACT_VOCAL_START + m2s.index(expected_syl)
    assert chosen_act == expected_motor, f"Expected sharpened Beam MPC to choose motor {expected_motor} (syl={expected_syl}), got {chosen_act}"
    print(f"[PASS] test_wm_vocal_replay_prevents_forgetting_and_sharpened_beam_mpc (v9_post={v9_post:.1f}%)")


def test_collinear_diagonal_start_no_axis_swap_3seeds():
    """
    Verify that starting social recovery exclusively on 3 collinear diagonal pairs [(0,2), (1,0), (2,1)]
    stays gated at n_buckets==3 (loss_ar==0.0), and once remaining off-diagonal seen7 pairs arrive
    milestone-by-milestone (4 -> 5 -> 6 -> 7) with consolidate_ar_audio_head, all 3 seeds
    avoid swapped-axis local minima: eval_ce < 0.08, Seen7 7/7, Holdout2 2/2, zero revisit, Obj-Expert 1st.
    """
    diag3 = [(0, 2), (1, 0), (2, 1)]
    for seed in (42, 1024, 2027):
        m2s, obj_w, act_w = get_seed_l4_config(seed)
        seen7, holdout2 = split_seen7_holdout2(obj_w, act_w)
        assert all(p in seen7 for p in diag3), f"Seed {seed}: diag3 not subset of seen7={seen7}"
        baby = LatentCompMPCBabyL4(wm_coef=1.0, deaf=False, seed=seed)
        baby.to_cpu()

        env = CompositionalVoxelWorldL4(np.random.default_rng(seed), motor_to_syl=m2s, obj_words=obj_w, act_words=act_w)
        obs0 = env.reset(target_obj=0, target_act=0, max_drops=1)
        obs1, _, _, _ = env.step(4)
        ep_dummy = [(make_seq_l4([obs0]), 4, 0.0, make_seq_l4([obs0, obs1]), obs1, False)]
        for _ in range(70):
            baby.store_presocial_episode(ep_dummy)
            baby.store_social_episode(ep_dummy)

        rng = np.random.default_rng(1200 + seed)
        def _add_pair_items(oi, ai, count):
            phr = tuple(obj_w[oi] + act_w[ai])
            for _ in range(count):
                ob_b = np.full(3, 0.90, dtype=np.float32)
                ob_b[oi] = float(rng.uniform(0.10, 0.28))
                ac_b = np.zeros(3, dtype=np.float32)
                ac_b[ai] = 1.0
                baby.rec_audio_replay.append((ob_b, ac_b, phr))

        # Stage 1: collinear 3 diagonal pairs only -> gate must block AR training & consolidation
        for oi, ai in diag3:
            _add_pair_items(oi, ai, 8)
        assert len(baby._get_rec_audio_buckets()) == 3
        ce3, rep3 = baby.consolidate_ar_audio_head(n_steps=360, n_candidates=2)
        assert ce3 == float("inf") and not rep3
        for _ in range(25):
            m = baby.train_step(batch_size=32, use_social=True, cql_alpha_override=0.0)
            assert m is not None and m["loss_ar"] == 0.0

        # Stage 2: add off-diagonal seen7 pairs one milestone at a time (4 -> 5 -> 6 -> 7)
        off_diag = [p for p in seen7 if p not in set(diag3)]
        assert len(off_diag) == 4
        for idx, (oi, ai) in enumerate(off_diag, start=4):
            _add_pair_items(oi, ai, 6)
            assert len(baby._get_rec_audio_buckets()) == idx
            baby.consolidate_ar_audio_head(n_steps=360, n_candidates=2)
            for _ in range(20):
                m = baby.train_step(batch_size=32, use_social=True, cql_alpha_override=0.0)
                assert m is not None and m["loss_ar"] > 0.0

        buckets = baby._get_rec_audio_buckets()
        eval_ce = baby._eval_ar_buckets_ce(baby.online.ar_audio_head, buckets)
        assert eval_ce < 0.08, f"Seed {seed}: expected eval_ce < 0.08 after milestone 7, got {eval_ce:.4f}"

        baby.online.ar_audio_head.eval()
        seen_hits = 0
        holdout_hits = 0
        with torch.no_grad():
            for oi, ai in seen7:
                if _eval_ar_rollout_and_no_revisit(
                    baby.online.ar_audio_head, oi, ai, obj_w, act_w, seed, "seen7", require_obj_first=True
                ):
                    seen_hits += 1
            for oi, ai in holdout2:
                if _eval_ar_rollout_and_no_revisit(
                    baby.online.ar_audio_head, oi, ai, obj_w, act_w, seed, "holdout2", require_obj_first=True
                ):
                    holdout_hits += 1
        assert seen_hits == 7, f"Seed {seed}: Expected Seen7 7/7, got {seen_hits}/7"
        assert holdout_hits == 2, f"Seed {seed}: Expected Holdout2 2/2, got {holdout_hits}/2"

    print("[PASS] test_collinear_diagonal_start_no_axis_swap_3seeds")


if __name__ == "__main__":
    test_planner_shapes_and_zero_grad_from_ar_audio_head()
    test_ar_audio_head_zeroshot_compositional_generalization_across_length_shift()
    test_varlen_beam_mpc_pure_q_deaf_and_delayed_cql()
    test_eval_presocial_l4_metrics()
    test_imbalanced_fewshot_ar_no_revisit_and_3seed_holdout()
    test_wm_vocal_replay_prevents_forgetting_and_sharpened_beam_mpc()
    test_collinear_diagonal_start_no_axis_swap_3seeds()
    print("ALL TRACK 2 PHASE 2 UNIT TESTS PASSED.")
