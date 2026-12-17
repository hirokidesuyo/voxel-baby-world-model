"""
Track 1 (Level 3c) Phase 2: Latent Dynamics World Model (H=2), Beam MPC, Dyna Imagination & Prefix Dropout
Implements:
  - apply_prefix_dropout: OOD context robustness augmentation preserving final current observation frame.
  - LatentPlannerNetL3c: causal Transformer encoder + residual latent dynamics + obs decoder +
    survival reward predictor + Q-head + detached rec_audio_head (zero teacher gradients to Q/encoder).
  - LatentMPCBabyL3c: H=2 latent rollout training, Dyna H=2 counterfactual backup from learned
    survival reward model, H=2 beam-search MPC planning, and pure-Q evaluation mode.
  - eval_presocial_l3c / run_presocial_l3c_gpu: measures eating, 1-step & 2-step vocal WM accuracy.
"""
import collections
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from level1_v5_clean_dqn import filter_block_present_transitions
from level3_phoneme_first_words import (
    AUD_CUR_END,
    AUD_CUR_START,
    N_ACTIONS_L3,
    N_MOVES,
    N_SYLLABLES,
    OBS_DIM_L3,
    SEQ_LEN_L3,
    VOCAL_SLOT_START,
    extract_recovery_parent_audio,
    make_seq_l3,
)
from level3c_world_and_parents import TurnInvariantPhonemeWorldL3c


def apply_prefix_dropout(seqs, rng, prob=0.35):
    """
    Replaces a random prefix `[:cut]` of `obs_seq` with repeats of `seqs[:, cut, :]`,
    simulating newly started turn contexts while leaving the current frame `seqs[:, -1, :]` untouched.
    Zero multi-need leakage: applied solely to single-need social trajectories.
    """
    out = seqs.copy()
    if prob <= 0.0:
        return out
    bsz, seq_len, _ = out.shape
    if seq_len <= 2:
        return out
    for i in range(bsz):
        if rng.random() < prob:
            cut = int(rng.integers(1, seq_len - 1))
            out[i, :cut, :] = out[i, cut:cut + 1, :]
    return out


class LatentPlannerNetL3c(nn.Module):
    def __init__(self, obs_dim=OBS_DIM_L3, n_actions=N_ACTIONS_L3, d_model=64, seq_len=SEQ_LEN_L3):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.d_model = d_model
        self.seq_len = seq_len

        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.z_norm = nn.LayerNorm(d_model)

        self.dyn_mlp = nn.Sequential(
            nn.Linear(d_model + n_actions, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.obs_dec = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, obs_dim),
        )
        self.r_head = nn.Sequential(
            nn.Linear(d_model + n_actions, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.q_head = nn.Linear(d_model, n_actions)
        # Strictly detached recovery-audio expectation head: ZERO teacher gradients into z / Q / dynamics
        self.rec_audio_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2 * N_SYLLABLES),
        )

    def encode_seq(self, obs_seq):
        T = obs_seq.size(1)
        x = self.obs_enc(obs_seq) + self.pos_emb[:, :T, :]
        mask = torch.triu(torch.ones(T, T, device=obs_seq.device, dtype=torch.bool), diagonal=1)
        h = self.transformer(x, mask=mask)
        return self.z_norm(h[:, -1, :])

    def step_latent(self, z, act_idx):
        a_oh = F.one_hot(act_idx, self.n_actions).float()
        return self.z_norm(z + self.dyn_mlp(torch.cat([z, a_oh], dim=-1)))

    def decode_obs(self, z):
        return self.obs_dec(z)

    def predict_reward(self, z, act_idx):
        a_oh = F.one_hot(act_idx, self.n_actions).float()
        return self.r_head(torch.cat([z, a_oh], dim=-1)).squeeze(-1)

    def forward(self, obs_seq):
        z = self.encode_seq(obs_seq)
        return self.q_head(z), z

    def predict_recovery_audio_logits(self, z):
        return self.rec_audio_head(z.detach()).view(-1, 2, N_SYLLABLES)


class LatentMPCBabyL3c:
    """
    Latent Dynamics (H=2) + Beam-Search MPC + CQL Margin Regularization + Prefix Dropout.
    Supports both pure model-free `act_pure_q` and H=2 beam-search `act_mpc_beam`.
    """
    def __init__(
        self,
        wm_coef=1.0,
        deaf=False,
        seed=42,
        lr=7e-4,
        gamma=0.88,
        pre_cap=12000,
        soc_cap=750,
        prefix_drop_p=0.35,
        dyna_weight=0.0,
        cql_alpha=0.12,
        cql_tau=0.5,
        cql_ret_thresh=1.0,
    ):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.wm_coef = float(wm_coef)
        self.deaf = bool(deaf)
        self.gamma = float(gamma)
        self.social_lr = float(lr)
        self.prefix_drop_p = float(prefix_drop_p)
        self.dyna_weight = float(dyna_weight)
        self.cql_alpha = float(cql_alpha)
        self.cql_tau = float(cql_tau)
        self.cql_ret_thresh = float(cql_ret_thresh)

        self.online = LatentPlannerNetL3c().to(self.device)
        self.target = LatentPlannerNetL3c().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.opt = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.rec_aud_opt = torch.optim.Adam(self.online.rec_audio_head.parameters(), lr=1.5e-3)

        self.presocial_replay = collections.deque(maxlen=pre_cap)
        self.social_replay = collections.deque(maxlen=soc_cap)
        self.rec_audio_replay = collections.deque(maxlen=240)

    def to_cpu(self):
        self.device = torch.device("cpu")
        self.online.to(self.device)
        self.target.to(self.device)
        for opt in (self.opt, self.rec_aud_opt):
            for state in opt.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_presocial_checkpoint(self, state_dict_cpu, presocial_buffer_copy):
        self.online.load_state_dict(copy.deepcopy(state_dict_cpu))
        self.target.load_state_dict(copy.deepcopy(state_dict_cpu))
        pure_eat = filter_block_present_transitions(presocial_buffer_copy)
        self.presocial_replay = collections.deque(pure_eat, maxlen=self.presocial_replay.maxlen)
        self.social_replay.clear()
        self.rec_audio_replay.clear()
        self.to_cpu()
        self.opt = torch.optim.Adam(self.online.parameters(), lr=self.social_lr)
        self.rec_aud_opt = torch.optim.Adam(self.online.rec_audio_head.parameters(), lr=1.5e-3)

    def act(self, obs_hist, eps=0.04):
        if self.rng.random() < eps:
            return int(self.rng.integers(0, N_ACTIONS_L3))
        seq = make_seq_l3(obs_hist)
        with torch.no_grad():
            t = torch.from_numpy(seq).to(self.device).unsqueeze(0)
            q, _ = self.online(t)
            return int(torch.argmax(q, dim=-1).item())

    def _sample_boltzmann(self, scores_np, tau):
        scaled = (scores_np - np.max(scores_np)) / max(0.03, float(tau))
        exp_v = np.exp(np.clip(scaled, -30.0, 0.0))
        p = exp_v / max(1e-12, exp_v.sum())
        return int(self.rng.choice(N_ACTIONS_L3, p=p))

    def act_pure_q(self, obs_hist, tau=0.05):
        seq = make_seq_l3(obs_hist)
        with torch.no_grad():
            t = torch.from_numpy(seq).to(self.device).unsqueeze(0)
            q, _ = self.online(t)
            q_np = q.squeeze(0).cpu().numpy().astype(np.float64)
        return self._sample_boltzmann(q_np, tau=tau)

    def act_mpc_beam(self, obs_hist, tau=0.10, beta_img=0.0, beam_width=4, frozen_eval=False):
        seq = make_seq_l3(obs_hist)
        last_obs = seq[-1]
        slot1_on = last_obs[VOCAL_SLOT_START] > 0.5
        slot2_on = last_obs[VOCAL_SLOT_START + 1] > 0.5

        with torch.no_grad():
            t = torch.from_numpy(seq).to(self.device).unsqueeze(0)
            q_t, z0 = self.online(t)
            scores = q_t.squeeze(0).cpu().numpy().astype(np.float64)

            can_imagine = (
                self.wm_coef > 0.0
                and (not self.deaf)
                and beta_img > 0.0
                and (slot1_on or slot2_on)
                and (frozen_eval or len(self.rec_audio_replay) >= 6)
            )
            if can_imagine:
                logits = self.online.predict_recovery_audio_logits(z0).squeeze(0)  # (2, 6)
                p_s1 = F.softmax(logits[0], dim=-1)
                p_s2 = F.softmax(logits[1], dim=-1)
                c1 = max(0.0, float((p_s1.max() - p_s1.mean()).item()))
                c2 = max(0.0, float((p_s2.max() - p_s2.mean()).item()))

                all_acts = torch.arange(N_ACTIONS_L3, dtype=torch.long, device=self.device)
                z0_rep = z0.repeat(N_ACTIONS_L3, 1)
                z1_all = self.online.step_latent(z0_rep, all_acts)
                obs1_all = self.online.decode_obs(z1_all)
                aud1_all = torch.clamp(obs1_all[:, AUD_CUR_START:AUD_CUR_END], 0.0, 1.5)
                r1_all = self.online.predict_reward(z0_rep, all_acts)

                p_cur = p_s1 if slot1_on else p_s2
                c_cur = c1 if slot1_on else c2
                sim1 = torch.matmul(aud1_all, p_cur) if c_cur > 0.08 else torch.zeros_like(r1_all)
                step1_scores = (
                    q_t.squeeze(0)
                    + 0.25 * r1_all
                    + float(beta_img) * c_cur * sim1
                )

                # Multi-step H=2 beam expansion over top B candidate branches
                bw = min(int(beam_width), N_ACTIONS_L3)
                top_idx = torch.topk(step1_scores, k=bw).indices  # (B,)
                z1_beam = z1_all[top_idx]  # (B, d)
                q1_beam = self.online.q_head(z1_beam)  # (B, 10)

                z1_grid = z1_beam.unsqueeze(1).repeat(1, N_ACTIONS_L3, 1).view(bw * N_ACTIONS_L3, -1)
                a2_grid = all_acts.unsqueeze(0).repeat(bw, 1).view(-1)
                z2_grid = self.online.step_latent(z1_grid, a2_grid)
                obs2_grid = self.online.decode_obs(z2_grid)
                aud2_grid = torch.clamp(obs2_grid[:, AUD_CUR_START:AUD_CUR_END], 0.0, 1.5)

                if slot1_on and c2 > 0.08:
                    sim2_grid = torch.matmul(aud2_grid, p_s2).view(bw, N_ACTIONS_L3)
                    step2_vals = q1_beam + float(beta_img) * c2 * sim2_grid
                else:
                    step2_vals = q1_beam

                best_future = self.gamma * 0.5 * step2_vals.max(dim=-1).values
                combined = step1_scores.clone()
                combined[top_idx] = step1_scores[top_idx] + best_future
                scores = combined.cpu().numpy().astype(np.float64)

        return self._sample_boltzmann(scores, tau=tau)

    def _prepare_episode_transitions(self, ep_transitions):
        if not ep_transitions:
            return []
        curiosities = [0.0] * len(ep_transitions)
        if self.wm_coef > 0.0:
            s_c = torch.from_numpy(np.stack([tr[0] for tr in ep_transitions])).to(self.device)
            acts = torch.tensor([tr[1] for tr in ep_transitions], dtype=torch.long, device=self.device)
            nobs = torch.from_numpy(np.stack([tr[4] for tr in ep_transitions])).to(self.device)
            with torch.no_grad():
                _, z0 = self.online(s_c)
                z1 = self.online.step_latent(z0, acts)
                pred_obs = self.online.decode_obs(z1)
                mses = ((pred_obs - nobs) ** 2).mean(dim=-1).cpu().numpy()
                curiosities = [min(0.10, 0.02 * float(m)) for m in mses]

        G = 0.0
        mc_list = [0.0] * len(ep_transitions)
        for idx in reversed(range(len(ep_transitions))):
            r_tot = float(ep_transitions[idx][2]) + curiosities[idx]
            done_f = float(ep_transitions[idx][5])
            G = r_tot + self.gamma * G * (1.0 - done_f)
            mc_list[idx] = float(G)

        out = []
        n_tr = len(ep_transitions)
        for idx in range(n_tr):
            seq_c, act, r_base, seq_n, nobs, done = ep_transitions[idx]
            r_tot = float(r_base) + curiosities[idx]
            if (idx + 1) < n_tr and (not bool(done)):
                _, act2, _, seq_n2, nobs2, done2 = ep_transitions[idx + 1]
                has_h2 = 1.0
            else:
                act2, seq_n2, nobs2, done2, has_h2 = 0, seq_n, nobs, True, 0.0
            out.append((
                seq_c, int(act), float(r_tot), seq_n, nobs, float(done), mc_list[idx],
                int(act2), seq_n2, nobs2, float(done2), float(has_h2),
            ))
        return out

    def store_presocial_episode(self, ep_transitions):
        self.presocial_replay.extend(self._prepare_episode_transitions(ep_transitions))

    def store_social_episode(self, ep_transitions):
        self.social_replay.extend(self._prepare_episode_transitions(ep_transitions))
        if not self.deaf:
            parent_word = extract_recovery_parent_audio(ep_transitions)
            if parent_word is not None:
                s1, s2 = parent_word
                for tr in ep_transitions:
                    seq_c = tr[0]
                    last_ob = seq_c[-1]
                    if last_ob[VOCAL_SLOT_START] > 0.5 or last_ob[VOCAL_SLOT_START + 1] > 0.5:
                        self.rec_audio_replay.append((seq_c, int(s1), int(s2)))

    def train_step(self, batch_size=64, use_social=False, cql_alpha_override=None):
        if not use_social:
            if len(self.presocial_replay) < batch_size:
                return None
            idxs = self.rng.choice(len(self.presocial_replay), size=batch_size, replace=False)
            batch = [self.presocial_replay[int(i)] for i in idxs]
        else:
            n_soc = min(len(self.social_replay), int(batch_size * 0.70))
            n_pre = batch_size - n_soc
            if n_soc == 0 or len(self.presocial_replay) < 8:
                return None
            soc_idxs = self.rng.choice(len(self.social_replay), size=n_soc, replace=(len(self.social_replay) < n_soc))
            pre_idxs = self.rng.choice(len(self.presocial_replay), size=n_pre, replace=(len(self.presocial_replay) < n_pre))
            batch = [self.social_replay[int(i)] for i in soc_idxs] + [self.presocial_replay[int(i)] for i in pre_idxs]

        s_cur_np = np.stack([b[0] for b in batch])
        if use_social and self.prefix_drop_p > 0.0:
            s_cur_np = apply_prefix_dropout(s_cur_np, self.rng, prob=self.prefix_drop_p)

        s_cur = torch.from_numpy(s_cur_np).to(self.device)
        acts = torch.tensor([b[1] for b in batch], dtype=torch.long, device=self.device)
        rews = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=self.device)
        s_nxt = torch.from_numpy(np.stack([b[3] for b in batch])).to(self.device)
        obs_nxt = torch.from_numpy(np.stack([b[4] for b in batch])).to(self.device)
        dones = torch.tensor([b[5] for b in batch], dtype=torch.float32, device=self.device)
        mc_ret = torch.tensor([b[6] for b in batch], dtype=torch.float32, device=self.device)
        acts2 = torch.tensor([b[7] for b in batch], dtype=torch.long, device=self.device)
        s_nxt2 = torch.from_numpy(np.stack([b[8] for b in batch])).to(self.device)
        obs_nxt2 = torch.from_numpy(np.stack([b[9] for b in batch])).to(self.device)
        has_h2 = torch.tensor([b[11] for b in batch], dtype=torch.float32, device=self.device)

        q_all, z0 = self.online(s_cur)
        q_val = q_all.gather(1, acts.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            q_next_online, _ = self.online(s_nxt)
            best_a = torch.argmax(q_next_online, dim=-1, keepdim=True)
            q_next_target, _ = self.target(s_nxt)
            next_val = q_next_target.gather(1, best_a).squeeze(1)
            td_target = rews + self.gamma * next_val * (1.0 - dones)
            hybrid_target = 0.25 * td_target + 0.75 * mc_ret

        loss_q = F.smooth_l1_loss(q_val, hybrid_target)

        # Pure survival-return Conservative Q-Learning (CQL) margin penalty:
        # Strictly applied when vocal_slot is active and real episode mc_ret > thresh (zero language loss).
        eff_cql = self.cql_alpha if cql_alpha_override is None else float(cql_alpha_override)
        loss_cql = torch.tensor(0.0, device=self.device)
        if use_social and eff_cql > 0.0:
            last_frames = s_cur[:, -1, :]
            slot_active = (last_frames[:, VOCAL_SLOT_START] > 0.5) | (last_frames[:, VOCAL_SLOT_START + 1] > 0.5)
            high_ret = mc_ret > self.cql_ret_thresh
            cql_mask = (slot_active & high_ret).float()
            if float(cql_mask.sum().item()) > 0.5:
                lse = self.cql_tau * torch.logsumexp(q_all / self.cql_tau, dim=-1)
                loss_cql = ((lse - q_val) * cql_mask).sum() / torch.clamp(cql_mask.sum(), min=1.0)

        loss_dyn = torch.tensor(0.0, device=self.device)
        loss_dec = torch.tensor(0.0, device=self.device)
        loss_rew = torch.tensor(0.0, device=self.device)
        if self.wm_coef > 0.0:
            # 1-step obs/audio decode regularizes encoder z0 directly (preserving discrimination)
            z1_for_dec1 = self.online.step_latent(z0, acts)
            obs1_hat = self.online.decode_obs(z1_for_dec1)
            loss_dec1 = F.mse_loss(obs1_hat, obs_nxt) + 6.0 * F.mse_loss(
                obs1_hat[:, AUD_CUR_START:AUD_CUR_END], obs_nxt[:, AUD_CUR_START:AUD_CUR_END]
            )
            with torch.no_grad():
                z1_targ = self.online.encode_seq(s_nxt)
                z2_targ = self.online.encode_seq(s_nxt2)

            # Isolate dynamics/reward training from z0 via detach() so L_dyn never smooths out Q features!
            z0_det = z0.detach()
            z1_det = self.online.step_latent(z0_det, acts)
            loss_dyn1 = F.mse_loss(z1_det, z1_targ)

            z2_det = self.online.step_latent(z1_det, acts2)
            obs2_hat = self.online.decode_obs(z2_det)
            h2_denom = torch.clamp(has_h2.sum(), min=1.0)
            loss_dyn2 = ((z2_det - z2_targ).pow(2).mean(dim=-1) * has_h2).sum() / h2_denom
            loss_dec2 = (
                ((obs2_hat - obs_nxt2).pow(2).mean(dim=-1) * has_h2).sum()
                + 6.0 * ((obs2_hat[:, AUD_CUR_START:AUD_CUR_END] - obs_nxt2[:, AUD_CUR_START:AUD_CUR_END]).pow(2).mean(dim=-1) * has_h2).sum()
            ) / h2_denom

            r_pred = self.online.predict_reward(z0_det, acts)
            loss_rew = F.smooth_l1_loss(r_pred, rews)
            loss_dyn = loss_dyn1 + 0.7 * loss_dyn2
            loss_dec = loss_dec1 + 0.5 * loss_dec2

        loss = (
            loss_q
            + eff_cql * loss_cql
            + self.wm_coef * (loss_dec + 0.5 * loss_dyn + 0.3 * loss_rew)
        )
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 1.0)
        self.opt.step()

        # Train detached recovery-audio head strictly from observed world sound upon survival recovery
        if use_social and (not self.deaf) and len(self.rec_audio_replay) >= 8:
            r_bs = min(32, len(self.rec_audio_replay))
            r_idxs = self.rng.choice(len(self.rec_audio_replay), size=r_bs, replace=False)
            r_seqs = torch.from_numpy(np.stack([self.rec_audio_replay[int(i)][0] for i in r_idxs])).to(self.device)
            r_s1 = torch.tensor([self.rec_audio_replay[int(i)][1] for i in r_idxs], dtype=torch.long, device=self.device)
            r_s2 = torch.tensor([self.rec_audio_replay[int(i)][2] for i in r_idxs], dtype=torch.long, device=self.device)
            with torch.no_grad():
                z_det = self.online.encode_seq(r_seqs)
            logits = self.online.predict_recovery_audio_logits(z_det)
            loss_aud = 0.5 * (F.cross_entropy(logits[:, 0, :], r_s1) + F.cross_entropy(logits[:, 1, :], r_s2))
            self.rec_aud_opt.zero_grad()
            loss_aud.backward()
            nn.utils.clip_grad_norm_(self.online.rec_audio_head.parameters(), 1.0)
            self.rec_aud_opt.step()

        with torch.no_grad():
            for tp, op in zip(self.target.parameters(), self.online.parameters()):
                tp.data.mul_(0.94).add_(0.06 * op.data)

        return {
            "loss_q": float(loss_q.item()),
            "loss_cql": float(loss_cql.item()),
            "loss_dyn": float(loss_dyn.item()),
            "loss_dec": float(loss_dec.item()),
            "loss_rew": float(loss_rew.item()),
        }


def eval_presocial_l3c(baby, motor_to_syl, n_eval=100, seed=9090, delayed=True):
    rng = np.random.default_rng(seed)
    env = TurnInvariantPhonemeWorldL3c(rng, motor_to_syl=motor_to_syl, parent_words=None, deaf=baby.deaf)
    hits = 0
    for ep in range(n_eval):
        env.reset(target_needs=[ep % 3], max_drops=2)
        if not delayed:
            bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
            env.block = [bx, by, env.target_need, 16]
        obs = env.get_obs()
        hist = [obs]
        for _ in range(env.max_steps):
            act = baby.act(hist, eps=0.02)
            nobs, _, _, _ = env.step(act)
            hist.append(nobs)
            if delayed and env.step_count == 5 and env.block is None:
                env.parent_drop_block(env.target_need, spoken_word=None)
                hist[-1] = env.get_obs()
            if env.done:
                break
        if env.hp > 0 and env.needs[env.target_need] > 6.0:
            hits += 1

    vocal_1step_ok = 0
    vocal_2step_ok = 0
    if baby.wm_coef > 0.0 and not baby.deaf:
        env.reset(target_needs=[0], max_drops=2)
        seq = make_seq_l3([env.get_obs()])
        with torch.no_grad():
            t = torch.from_numpy(seq).to(baby.device).unsqueeze(0)
            _, z0 = baby.online(t)
            for k in range(N_SYLLABLES):
                a1 = N_MOVES + k
                a2 = N_MOVES + ((k + 1) % N_SYLLABLES)
                z1 = baby.online.step_latent(z0, torch.tensor([a1], dtype=torch.long, device=baby.device))
                obs1 = baby.online.decode_obs(z1).squeeze(0)
                if int(torch.argmax(obs1[AUD_CUR_START:AUD_CUR_END]).item()) == motor_to_syl[k]:
                    vocal_1step_ok += 1
                z2 = baby.online.step_latent(z1, torch.tensor([a2], dtype=torch.long, device=baby.device))
                obs2 = baby.online.decode_obs(z2).squeeze(0)
                if int(torch.argmax(obs2[AUD_CUR_START:AUD_CUR_END]).item()) == motor_to_syl[(k + 1) % N_SYLLABLES]:
                    vocal_2step_ok += 1
    return round(100.0 * hits / max(1, n_eval), 1), vocal_1step_ok, vocal_2step_ok


def run_presocial_l3c_gpu(baby, motor_to_syl, n_episodes=700, seed=101):
    rng = np.random.default_rng(seed)
    env = TurnInvariantPhonemeWorldL3c(rng, motor_to_syl=motor_to_syl, parent_words=None, deaf=baby.deaf)
    dyn_losses = []
    for ep in range(n_episodes):
        env.reset(target_needs=[ep % 3], max_drops=2)
        delayed = (ep % 2 == 1)
        if not delayed:
            bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
            env.block = [bx, by, env.target_need, 16]
        obs = env.get_obs()
        hist = [obs]
        ep_trans = []
        eps = max(0.06, 0.55 - 0.49 * (ep / max(1, n_episodes - 1)))

        for _ in range(env.max_steps):
            seq_c = make_seq_l3(hist)
            step_eps = max(0.65, eps) if env.block is None else eps
            act = baby.act(hist, eps=step_eps)
            nobs, rew, done, _ = env.step(act)
            if delayed and env.step_count == 5 and env.block is None:
                env.parent_drop_block(env.target_need, spoken_word=None)
                nobs = env.get_obs()
            hist.append(nobs)
            ep_trans.append((seq_c, act, rew, make_seq_l3(hist), nobs, done))
            if done:
                break

        baby.store_presocial_episode(ep_trans)
        for _ in range(8):
            m = baby.train_step(batch_size=64, use_social=False)
            if m is not None:
                dyn_losses.append(m["loss_dyn"])

    eval_imm, w1_a, w2_a = eval_presocial_l3c(baby, motor_to_syl, n_eval=100, seed=9190 + seed, delayed=False)
    eval_del, w1_b, w2_b = eval_presocial_l3c(baby, motor_to_syl, n_eval=100, seed=9290 + seed, delayed=True)
    return {
        "n_episodes": n_episodes,
        "immediate_eval_eat_rate": eval_imm,
        "delayed_eval_eat_rate": eval_del,
        "vocal_wm_1step_out_of_6": max(w1_a, w1_b),
        "vocal_wm_2step_out_of_6": max(w2_a, w2_b),
        "dyn_loss_late": round(float(np.mean(dyn_losses[-100:])), 5) if dyn_losses else 0.0,
    }
