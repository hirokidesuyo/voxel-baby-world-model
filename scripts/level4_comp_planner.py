"""
Track 2 (Level 4) Phase 2:
  - FactorizedARAudioDecoder: Cross-Attention over factorized [obj_slots, act_slots, eos_slot]
    with content-independent slot keys so compositional routing generalizes across unseen
    length shifts (3-syl H2 and 4-syl H1) without memorizing training phrase co-occurrences.
  - LatentCompPlannerNetL4: Causal Transformer + Residual Latent Dynamics + Obs Decoder + Reward Head +
    Q-Head + STRICTLY isolated ar_audio_head (zero gradients into backbone/Q).
  - LatentCompMPCBabyL4: Length-normalized variable-length Beam MPC (H=1..4 + EOS), PureQ mode,
    prefix dropout, and delayed conservative Q-learning (CQL).
  - eval_presocial_l4 / run_presocial_l4_gpu: Pre-social development for 3x3 physical eating + 8+EOS WM.
"""
import collections
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from level4_compositional_world import (
    ACT_EOS_L4,
    ACT_NEED_END,
    ACT_NEED_START,
    ACT_VOCAL_START,
    AUD_CUR_END,
    AUD_CUR_START,
    AUD_SPK_END,
    AUD_SPK_START,
    EOS_TOK_L4,
    MAX_UTT_LEN_L4,
    N_ACTIONS_L4,
    N_MOVES,
    N_SYLLABLES_L4,
    OBJ_NEED_END,
    OBJ_NEED_START,
    OBS_DIM_L4,
    SEQ_LEN_L4,
    VOCAB_SIZE_L4,
    VOCAL_ACTIVE_IDX,
    VOCAL_POS_END,
    VOCAL_POS_START,
    CompositionalVoxelWorldL4,
    make_seq_l4,
)

BOS_TOK_L4 = VOCAB_SIZE_L4  # 9 (0..7 syllables, 8 EOS, 9 BOS)
DECODE_VOCAB_SIZE_L4 = VOCAB_SIZE_L4 + 1  # 10


def filter_block_present_transitions_l4(transitions):
    """Filter Pre-social transitions to steps where physical block is present or terminal reward > 1.5."""
    kept = []
    for tr in transitions:
        obs_seq, act, rew, next_seq, nobs, done = tr
        grid = obs_seq[-1, : 5 * 5 * 11].reshape(5, 5, 11)
        blk_present = float(grid[:, :, 7].max()) > 0.5
        if blk_present or float(rew) > 1.5:
            kept.append(tr)
    return kept


def filter_vocal_babbling_transitions_l4(transitions):
    """Extract pre-drop vocal/EOS babbling transitions so Latent WM keeps 9/9 vocal accuracy."""
    kept = []
    for tr in transitions:
        obs_seq, act, rew, next_seq, nobs, done = tr
        grid = obs_seq[-1, : 5 * 5 * 11].reshape(5, 5, 11)
        blk_present = float(grid[:, :, 7].max()) > 0.5
        if (not blk_present) and (ACT_VOCAL_START <= int(act) <= ACT_EOS_L4):
            kept.append(tr)
    return kept


def apply_prefix_dropout_l4(seqs, rng, prob=0.30):
    out = seqs.copy()
    if prob <= 0.0:
        return out
    bsz, seq_len, _ = out.shape
    if seq_len <= 2:
        return out
    for i in range(bsz):
        if rng.random() < prob:
            cut = int(rng.integers(1, seq_len - 1))
            out[i, :cut, :] = out[i, cut : cut + 1, :]
    return out


def extract_recovery_parent_phrase_l4(ep_trans):
    """
    Strictly from baby's OWN observed trajectory `ep_trans` (NEVER reading parent variables):
    If recovery (reward > 1.5) occurred, inspect `nobs` up to recovery step and extract parent tokens
    (`aud_speaker == [0, 1]`) up to `EOS_TOK_L4`. Returns tuple of syllable IDs or None.
    """
    rec_idx = None
    for idx, tr in enumerate(ep_trans):
        if float(tr[2]) > 1.5:
            rec_idx = idx
    if rec_idx is None:
        return None

    cur_heard = []
    last_completed = None
    for idx in range(rec_idx + 1):
        ob = ep_trans[idx][4]
        spk = ob[AUD_SPK_START:AUD_SPK_END]
        if spk[1] > 0.5:
            aud = ob[AUD_CUR_START:AUD_CUR_END]
            if aud.sum() > 0.5:
                tok = int(np.argmax(aud))
                if tok == EOS_TOK_L4:
                    if cur_heard:
                        last_completed = tuple(cur_heard[:MAX_UTT_LEN_L4])
                        cur_heard = []
                else:
                    cur_heard.append(tok)
    chosen = last_completed if last_completed is not None else (tuple(cur_heard[:MAX_UTT_LEN_L4]) if cur_heard else None)
    if chosen is None or len(chosen) < 2:
        return None
    return chosen


class FactorizedARAudioDecoder(nn.Module):
    """
    Coverage-Gated Mixture of 3 Factorized Experts:
      - Syntactic phase GRU predicts 3-way soft source gate g = [g_obj, g_act, g_eos].
      - Differentiable cumulative usage (`cov`) tracks position within each expert independently
        of prior word lengths (c_act always starts at 0.0 regardless of 1-syl vs 2-syl object).
      - Three strictly isolated bias-free experts prevent ANY cross-component memorization or leakage:
          * Obj-Expert: depends ONLY on (obj_sig, c_obj)
          * Act-Expert: depends ONLY on (act_sig, c_act)
          * EOS-Expert: depends ONLY on learned eos_logits
    """

    def __init__(self, d_ar=32, vocab_size=VOCAB_SIZE_L4, dropout=0.0):
        super().__init__()
        self.d_ar = d_ar
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(DECODE_VOCAB_SIZE_L4, d_ar)
        self.tok_drop = nn.Dropout(dropout)
        self.gru = nn.GRU(d_ar, d_ar, batch_first=True)
        self.gate_head = nn.Linear(d_ar, 3)

        self.w_o1 = nn.Linear(3, vocab_size, bias=False)
        self.w_o2 = nn.Linear(3, vocab_size, bias=False)
        self.w_a1 = nn.Linear(3, vocab_size, bias=False)
        self.w_a2 = nn.Linear(3, vocab_size, bias=False)
        p_eos_init = torch.zeros(1, 1, vocab_size)
        p_eos_init[0, 0, EOS_TOK_L4] = 1.0
        self.register_buffer("p_eos_fixed", p_eos_init)
        eos_mask = torch.zeros(1, 1, vocab_size, dtype=torch.bool)
        eos_mask[0, 0, EOS_TOK_L4] = True
        self.register_buffer("eos_mask", eos_mask)

    def _get_signals(self, obj_body, act_body):
        obj_def = torch.clamp(1.0 - obj_body.detach(), min=0.0)
        obj_sig = obj_def / torch.clamp(obj_def.sum(dim=-1, keepdim=True), min=1e-4)
        act_sig = act_body.detach()
        if self.training:
            obj_sig = obj_sig + torch.randn_like(obj_sig) * 0.02
            act_sig = act_sig + torch.randn_like(act_sig) * 0.02
        return obj_sig, act_sig

    def forward(self, obj_body, act_body, tok_in, return_attn=False):
        obj_sig, act_sig = self._get_signals(obj_body, act_body)
        emb = self.tok_drop(self.tok_emb(tok_in))
        h, _ = self.gru(emb)  # (B, T, d_ar)
        gate_logits = 4.0 * torch.tanh(self.gate_head(h) / 4.0)
        g = F.softmax(gate_logits, dim=-1)  # (B, T, 3): [g_obj, g_act, g_eos]
        g_eff = (0.96 * g + (0.04 / 3.0)) if self.training else g

        # Differentiable shifted cumulative usage coverage (0.0 -> 1st syl, 1.0 -> 2nd syl)
        g_pad = F.pad(g_eff[:, :-1, :], (0, 0, 1, 0), value=0.0)
        cov = torch.cumsum(g_pad, dim=1)  # (B, T, 3)
        c_obj = torch.clamp(cov[:, :, 0:1], 0.0, 1.0)
        c_act = torch.clamp(cov[:, :, 1:2], 0.0, 1.0)

        lg_obj = self.w_o1(obj_sig).unsqueeze(1) * (1.0 - c_obj) + self.w_o2(obj_sig).unsqueeze(1) * c_obj
        lg_obj = lg_obj.masked_fill(self.eos_mask, -20.0)
        p_obj = F.softmax(lg_obj, dim=-1)

        lg_act = self.w_a1(act_sig).unsqueeze(1) * (1.0 - c_act) + self.w_a2(act_sig).unsqueeze(1) * c_act
        lg_act = lg_act.masked_fill(self.eos_mask, -20.0)
        p_act = F.softmax(lg_act, dim=-1)

        p_eos = self.p_eos_fixed.expand_as(p_obj)

        p_mix = g_eff[:, :, 0:1] * p_obj + g_eff[:, :, 1:2] * p_act + g_eff[:, :, 2:3] * p_eos
        log_p = torch.log(p_mix.clamp(min=1e-7))
        if return_attn:
            return log_p, g
        return log_p

    def compute_loss(self, obj_body, act_body, tok_in, tgt, bal_weight=0.5, revisit_weight=2.0):
        """
        Symmetric MoE Load-Balancing + No-Revisit + Cross-Entropy loss:
        keeps Obj-Expert and Act-Expert average usage balanced without hardcoding word order,
        while penalizing non-contiguous expert oscillation (e.g., Obj -> Act -> Obj).
        """
        log_p, g = self.forward(obj_body, act_body, tok_in, return_attn=True)
        ce = F.cross_entropy(log_p.reshape(-1, self.vocab_size), tgt.reshape(-1), ignore_index=-100)
        valid_mask = (tgt >= 0).float()
        denom = torch.clamp(valid_mask.sum(), min=1.0)
        mean_g_obj = (g[:, :, 0] * valid_mask).sum() / denom
        mean_g_act = (g[:, :, 1] * valid_mask).sum() / denom
        loss_bal = (mean_g_obj - mean_g_act).pow(2)

        revisit_loss = torch.tensor(0.0, device=g.device)
        if g.size(1) > 1:
            for k in (0, 1):
                gk = g[:, :, k] * valid_mask
                cum_max = torch.cummax(gk, dim=1).values
                drop_so_far = torch.cummax(cum_max - gk, dim=1).values
                rise = F.relu(gk[:, 1:] - gk[:, :-1]) * valid_mask[:, 1:]
                revisit_loss = revisit_loss + (rise * drop_so_far[:, :-1]).mean()
        return ce + float(bal_weight) * loss_bal + float(revisit_weight) * revisit_loss

    @torch.no_grad()
    def greedy_decode(self, obj_body, act_body, max_steps=5):
        was_train = self.training
        self.eval()
        bsz = obj_body.size(0)
        device = obj_body.device
        tok_seq = torch.full((bsz, 1), BOS_TOK_L4, dtype=torch.long, device=device)
        out_seqs = [[] for _ in range(bsz)]
        finished = [False] * bsz
        for _ in range(max_steps):
            logits = self.forward(obj_body, act_body, tok_seq)
            nxt = torch.argmax(logits[:, -1, :], dim=-1)
            for b in range(bsz):
                if not finished[b]:
                    tk = int(nxt[b].item())
                    out_seqs[b].append(tk)
                    if tk == EOS_TOK_L4:
                        finished[b] = True
            tok_seq = torch.cat([tok_seq, nxt.unsqueeze(1)], dim=1)
        if was_train:
            self.train()
        return out_seqs


class LatentCompPlannerNetL4(nn.Module):
    def __init__(self, obs_dim=OBS_DIM_L4, n_actions=N_ACTIONS_L4, d_model=64, seq_len=SEQ_LEN_L4):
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
        # Strictly detached autoregressive audio expectation head (isolated from backbone & Q)
        self.ar_audio_head = FactorizedARAudioDecoder(d_ar=32, vocab_size=VOCAB_SIZE_L4, dropout=0.10)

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

    def predict_next(self, z, act_idx):
        return self.decode_obs(self.step_latent(z, act_idx))

    def predict_reward(self, z, act_idx):
        a_oh = F.one_hot(act_idx, self.n_actions).float()
        return self.r_head(torch.cat([z, a_oh], dim=-1)).squeeze(-1)

    def forward(self, obs_seq):
        z = self.encode_seq(obs_seq)
        return self.q_head(z), z


class LatentCompMPCBabyL4:
    """
    Latent Dynamics (H=1..4) + Length-Normalized Variable-Length Beam MPC + Delayed Weak CQL.
    """

    def __init__(
        self,
        wm_coef=1.0,
        deaf=False,
        seed=42,
        lr=7e-4,
        gamma=0.88,
        pre_cap=16000,
        soc_cap=900,
        prefix_drop_p=0.30,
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
        self.cql_alpha = float(cql_alpha)
        self.cql_tau = float(cql_tau)
        self.cql_ret_thresh = float(cql_ret_thresh)

        self.online = LatentCompPlannerNetL4().to(self.device)
        self.target = LatentCompPlannerNetL4().to(self.device)
        self.target.load_state_dict(self.online.state_dict())

        self.backbone_params = [p for n, p in self.online.named_parameters() if not n.startswith("ar_audio_head.")]
        self.ar_params = list(self.online.ar_audio_head.parameters())
        self.opt = torch.optim.Adam(self.backbone_params, lr=lr)
        self.rec_aud_opt = torch.optim.AdamW(self.ar_params, lr=5e-3, weight_decay=1e-4)

        self.presocial_replay = collections.deque(maxlen=pre_cap)
        self.wm_vocal_replay = collections.deque(maxlen=4000)
        self.social_replay = collections.deque(maxlen=soc_cap)
        self.rec_audio_replay = collections.deque(maxlen=360)
        self._ar_consolidated_buckets = 0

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
        pure_eat = filter_block_present_transitions_l4(presocial_buffer_copy)
        vocal_wm = filter_vocal_babbling_transitions_l4(presocial_buffer_copy)
        self.presocial_replay = collections.deque(pure_eat, maxlen=self.presocial_replay.maxlen)
        self.wm_vocal_replay = collections.deque(vocal_wm, maxlen=self.wm_vocal_replay.maxlen)
        self.social_replay.clear()
        self.rec_audio_replay.clear()
        self._ar_consolidated_buckets = 0
        self.to_cpu()
        self.backbone_params = [p for n, p in self.online.named_parameters() if not n.startswith("ar_audio_head.")]
        self.ar_params = list(self.online.ar_audio_head.parameters())
        self.opt = torch.optim.Adam(self.backbone_params, lr=self.social_lr)
        self.rec_aud_opt = torch.optim.AdamW(self.ar_params, lr=5e-3, weight_decay=1e-4)

    def act(self, obs_hist, eps=0.04):
        if self.rng.random() < eps:
            return int(self.rng.integers(0, N_ACTIONS_L4))
        seq = make_seq_l4(obs_hist)
        with torch.no_grad():
            t = torch.from_numpy(seq).to(self.device).unsqueeze(0)
            q, _ = self.online(t)
            return int(torch.argmax(q, dim=-1).item())

    def _sample_boltzmann(self, scores_np, tau):
        if not np.all(np.isfinite(scores_np)):
            bad_p = [n for n, p in self.online.named_parameters() if not torch.isfinite(p).all()]
            raise RuntimeError(f"Non-finite action scores {scores_np} (bad_params={bad_p})")
        scaled = (scores_np - np.max(scores_np)) / max(0.03, float(tau))
        exp_v = np.exp(np.clip(scaled, -30.0, 0.0))
        p = exp_v / max(1e-12, exp_v.sum())
        p = p / p.sum()
        return int(self.rng.choice(N_ACTIONS_L4, p=p))

    def act_pure_q(self, obs_hist, tau=0.05):
        seq = make_seq_l4(obs_hist)
        with torch.no_grad():
            t = torch.from_numpy(seq).to(self.device).unsqueeze(0)
            q, _ = self.online(t)
            q_np = q.squeeze(0).cpu().numpy().astype(np.float64)
        return self._sample_boltzmann(q_np, tau=tau)

    def _extract_uttered_prefix_from_obs(self, obs_hist):
        last_obs = obs_hist[-1]
        cur_pos = int(np.argmax(last_obs[VOCAL_POS_START:VOCAL_POS_END]))
        if cur_pos >= 4 or cur_pos == 0:
            return []
        collected = []
        for ob in reversed(obs_hist[:-1] if len(obs_hist) > 1 else []):
            # Actually the latest syllable emitted at step t appears in obs_hist[-1]
            break
        for ob in reversed(obs_hist):
            spk = ob[AUD_SPK_START:AUD_SPK_END]
            aud = ob[AUD_CUR_START:AUD_CUR_END]
            if spk[0] > 0.5 and aud.sum() > 0.5:
                tk = int(np.argmax(aud))
                if 0 <= tk < N_SYLLABLES_L4:
                    collected.append(tk)
                    if len(collected) >= cur_pos:
                        break
        collected.reverse()
        return collected[-cur_pos:]

    def act_mpc_beam_varlen(self, obs_hist, tau=0.08, beta_img=1.4, beam_width=5, frozen_eval=False):
        seq = make_seq_l4(obs_hist)
        last_obs = seq[-1]
        vocal_active = last_obs[VOCAL_ACTIVE_IDX] > 0.5
        cur_pos = int(np.argmax(last_obs[VOCAL_POS_START:VOCAL_POS_END]))

        with torch.no_grad():
            t = torch.from_numpy(seq).to(self.device).unsqueeze(0)
            q_t, z0 = self.online(t)
            scores = q_t.squeeze(0).cpu().numpy().astype(np.float64)

            can_imagine = (
                self.wm_coef > 0.0
                and (not self.deaf)
                and beta_img > 0.0
                and vocal_active
                and cur_pos < MAX_UTT_LEN_L4
                and (frozen_eval or len(self._get_rec_audio_buckets()) >= 4)
            )
            if can_imagine:
                was_train = self.online.ar_audio_head.training
                self.online.ar_audio_head.eval()
                obj_body = t[:, -1, OBJ_NEED_START:OBJ_NEED_END]
                act_body = t[:, -1, ACT_NEED_START:ACT_NEED_END]
                uttered_so_far = self._extract_uttered_prefix_from_obs(obs_hist)
                cur_len = len(uttered_so_far)

                # Candidate first actions: 8 vocal commands + (EOS only if >= 2 syllables already emitted)
                first_acts = list(range(ACT_VOCAL_START, ACT_EOS_L4))
                if cur_len >= 2:
                    first_acts.append(ACT_EOS_L4)

                # Beam elements: (first_act, z_latent, emitted_toks, cum_logp, n_terms, is_finished)
                finished_best = {}
                active_beams = []

                a_first_t = torch.tensor(first_acts, dtype=torch.long, device=self.device)
                z_rep = z0.expand(len(first_acts), -1)
                z_next_1 = self.online.step_latent(z_rep, a_first_t)
                p_aud_1 = F.softmax(self.online.decode_obs(z_next_1)[:, AUD_CUR_START:AUD_CUR_END] * 8.0, dim=-1)
                prefix_tok = torch.tensor(
                    [[BOS_TOK_L4] + uttered_so_far] * len(first_acts),
                    dtype=torch.long,
                    device=self.device,
                )
                ar_logits_1 = self.online.ar_audio_head(obj_body.expand(len(first_acts), -1), act_body.expand(len(first_acts), -1), prefix_tok)
                log_p_ar_1 = torch.clamp(F.log_softmax(ar_logits_1[:, -1, :], dim=-1), min=-6.0)
                step_lp_1 = (p_aud_1 * log_p_ar_1).sum(dim=-1)

                for i, a0 in enumerate(first_acts):
                    lp = float(step_lp_1[i].item())
                    if a0 == ACT_EOS_L4:
                        finished_best[a0] = lp
                    else:
                        pred_syl = int(torch.argmax(p_aud_1[i, :N_SYLLABLES_L4]).item())
                        new_toks = uttered_so_far + [pred_syl]
                        if len(new_toks) >= MAX_UTT_LEN_L4:
                            # Auto-finalizes at length 4: add implicit EOS log-prob so lengths compare fairly
                            tok_fin = torch.tensor([[BOS_TOK_L4] + new_toks], dtype=torch.long, device=self.device)
                            lg_eos = self.online.ar_audio_head(obj_body, act_body, tok_fin)
                            lp_eos = float(torch.clamp(F.log_softmax(lg_eos[:, -1, :], dim=-1), min=-6.0)[0, EOS_TOK_L4].item())
                            finished_best[a0] = (lp + lp_eos) / 2.0
                        else:
                            active_beams.append((a0, z_next_1[i], new_toks, lp, 1))

                # Roll out up to remaining depth (max 3 more transitions to reach len=4 + implicit EOS)
                for _depth in range(MAX_UTT_LEN_L4 - cur_len):
                    if not active_beams:
                        break
                    # Keep top-beam_width active beams globally + guarantee diversity across first_act
                    active_beams.sort(key=lambda x: x[3] / max(1, x[4]), reverse=True)
                    kept = active_beams[: max(beam_width * 2, 10)]
                    next_active = []

                    # Vectorize next-step expansion for kept beams
                    z_b = torch.stack([b[1] for b in kept], dim=0)
                    cand_acts = list(range(ACT_VOCAL_START, ACT_EOS_L4 + 1))
                    n_k, n_ca = len(kept), len(cand_acts)
                    z_exp = z_b.unsqueeze(1).expand(n_k, n_ca, -1).reshape(n_k * n_ca, -1)
                    a_exp = torch.tensor(cand_acts * n_k, dtype=torch.long, device=self.device)
                    z_nx = self.online.step_latent(z_exp, a_exp)
                    p_aud = F.softmax(self.online.decode_obs(z_nx)[:, AUD_CUR_START:AUD_CUR_END] * 8.0, dim=-1)

                    max_pfx_len = max(1 + len(b[2]) for b in kept)
                    pfx_batch = torch.full((n_k, max_pfx_len), EOS_TOK_L4, dtype=torch.long, device=self.device)
                    for bi, b in enumerate(kept):
                        seq_b = [BOS_TOK_L4] + b[2]
                        pfx_batch[bi, : len(seq_b)] = torch.tensor(seq_b, dtype=torch.long, device=self.device)
                    ar_lg = self.online.ar_audio_head(obj_body.expand(n_k, -1), act_body.expand(n_k, -1), pfx_batch)
                    log_p_next = torch.stack(
                        [torch.clamp(F.log_softmax(ar_lg[bi, len(kept[bi][2]), :], dim=-1), min=-6.0) for bi in range(n_k)],
                        dim=0,
                    )  # (n_k, VOCAB_SIZE_L4)
                    log_p_exp = log_p_next.unsqueeze(1).expand(n_k, n_ca, -1).reshape(n_k * n_ca, -1)
                    step_lps = (p_aud * log_p_exp).sum(dim=-1).view(n_k, n_ca)

                    for bi, (a0, _zc, toks, cum_lp, n_t) in enumerate(kept):
                        for ci, ac in enumerate(cand_acts):
                            new_lp = cum_lp + float(step_lps[bi, ci].item())
                            new_nt = n_t + 1
                            if ac == ACT_EOS_L4:
                                if len(toks) >= 2:
                                    norm_s = new_lp / float(new_nt)
                                    if a0 not in finished_best or norm_s > finished_best[a0]:
                                        finished_best[a0] = norm_s
                            else:
                                pred_syl = int(torch.argmax(p_aud[bi * n_ca + ci, :N_SYLLABLES_L4]).item())
                                new_toks = toks + [pred_syl]
                                if len(new_toks) >= MAX_UTT_LEN_L4:
                                    tok_fin = torch.tensor([[BOS_TOK_L4] + new_toks], dtype=torch.long, device=self.device)
                                    lg_eos = self.online.ar_audio_head(obj_body, act_body, tok_fin)
                                    lp_eos = float(torch.clamp(F.log_softmax(lg_eos[:, -1, :], dim=-1), min=-6.0)[0, EOS_TOK_L4].item())
                                    norm_s = (new_lp + lp_eos) / float(new_nt + 1)
                                    if a0 not in finished_best or norm_s > finished_best[a0]:
                                        finished_best[a0] = norm_s
                                else:
                                    next_active.append((a0, z_nx[bi * n_ca + ci], new_toks, new_lp, new_nt))
                    active_beams = next_active

                if was_train:
                    self.online.ar_audio_head.train()

                if finished_best:
                    for a0, val in finished_best.items():
                        geom_prob = math.exp(max(-6.0, min(0.0, float(val))))
                        scores[a0] += float(beta_img) * geom_prob

        return self._sample_boltzmann(scores, tau=tau)

    def store_presocial_episode(self, ep_trans):
        for tr in ep_trans:
            self.presocial_replay.append(tr)

    def _get_rec_audio_buckets(self):
        buckets = collections.defaultdict(list)
        for item in self.rec_audio_replay:
            key = (int(np.argmin(item[0])), int(np.argmax(item[1])))
            buckets[key].append(item)
        return buckets

    def _encode_ar_items(self, items):
        bsz = len(items)
        ob_b = torch.from_numpy(np.stack([x[0] for x in items], axis=0)).to(self.device)
        ac_b = torch.from_numpy(np.stack([x[1] for x in items], axis=0)).to(self.device)
        max_t = MAX_UTT_LEN_L4 + 1  # max 4 syllables + EOS
        tok_in = torch.full((bsz, max_t), EOS_TOK_L4, dtype=torch.long, device=self.device)
        tgt = torch.full((bsz, max_t), -100, dtype=torch.long, device=self.device)
        for bi, item in enumerate(items):
            ph = list(item[2]) + [EOS_TOK_L4]
            tok_in[bi, 0] = BOS_TOK_L4
            for j, tk in enumerate(ph[:max_t]):
                tgt[bi, j] = tk
                if j + 1 < max_t:
                    tok_in[bi, j + 1] = tk
        return ob_b, ac_b, tok_in, tgt

    def _sample_ar_bucket_batch(self, buckets, batch_size, rng=None):
        rng = self.rng if rng is None else rng
        b_keys = sorted(buckets.keys())
        chosen_keys = [b_keys[int(i)] for i in rng.integers(0, len(b_keys), size=batch_size)]
        a_items = [buckets[k][int(rng.integers(0, len(buckets[k])))] for k in chosen_keys]
        return self._encode_ar_items(a_items)

    @torch.no_grad()
    def _eval_ar_buckets_ce(self, ar_module, buckets):
        if not buckets:
            return float("inf")
        was_train = ar_module.training
        ar_module.eval()
        ce_sum = 0.0
        for k in sorted(buckets.keys()):
            ob_b, ac_b, tok_in, tgt = self._encode_ar_items(buckets[k])
            log_p = ar_module(ob_b, ac_b, tok_in)
            ce_k = F.cross_entropy(
                log_p.reshape(-1, ar_module.vocab_size),
                tgt.reshape(-1),
                ignore_index=-100,
            )
            ce_sum += float(ce_k.item())
        if was_train:
            ar_module.train()
        return ce_sum / float(len(buckets))

    def consolidate_ar_audio_head(self, n_steps=360, n_candidates=2):
        """
        Sleep-replay multi-candidate scratch consolidation on rec_audio_replay once >= 4 distinct
        interoceptive buckets exist (pigeonhole identifiability on 3x3 grid), avoiding swapped-axis traps.
        """
        buckets = self._get_rec_audio_buckets()
        n_b = len(buckets)
        if self.deaf or n_b < 4:
            return float("inf"), False

        best_state = copy.deepcopy(self.online.ar_audio_head.state_dict())
        best_ce = self._eval_ar_buckets_ce(self.online.ar_audio_head, buckets)
        replaced = False

        b_keys = sorted(buckets.keys())
        enc_buckets = [self._encode_ar_items(buckets[k]) for k in b_keys]

        devices = [self.device] if self.device.type == "cuda" else []
        for cand_i in range(int(n_candidates)):
            cand_seed = self.seed + 1000 * n_b + 97 * cand_i
            cand_rng = np.random.default_rng(cand_seed)
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(cand_seed)
                cand = FactorizedARAudioDecoder(
                    d_ar=32, vocab_size=VOCAB_SIZE_L4, dropout=0.10
                ).to(self.device)
                cand_opt = torch.optim.AdamW(cand.parameters(), lr=1.5e-2, weight_decay=1e-4)
                cand.train()
                for _ in range(int(n_steps)):
                    ks = cand_rng.integers(0, n_b, size=24)
                    obs_l, acs_l, tins_l, tgts_l = [], [], [], []
                    for ki in ks:
                        ob_k, ac_k, ti_k, tg_k = enc_buckets[int(ki)]
                        j = int(cand_rng.integers(0, ob_k.size(0)))
                        obs_l.append(ob_k[j])
                        acs_l.append(ac_k[j])
                        tins_l.append(ti_k[j])
                        tgts_l.append(tg_k[j])
                    ob_b = torch.stack(obs_l, dim=0)
                    ac_b = torch.stack(acs_l, dim=0)
                    tok_in = torch.stack(tins_l, dim=0)
                    tgt = torch.stack(tgts_l, dim=0)
                    loss_ar = cand.compute_loss(ob_b, ac_b, tok_in, tgt)
                    cand_opt.zero_grad(set_to_none=True)
                    loss_ar.backward()
                    gn_ar = nn.utils.clip_grad_norm_(cand.parameters(), 2.0)
                    if torch.isfinite(loss_ar) and torch.isfinite(gn_ar):
                        cand_opt.step()
                cand_ce = self._eval_ar_buckets_ce(cand, buckets)
                if cand_ce + 1e-4 < best_ce:
                    best_ce = cand_ce
                    best_state = copy.deepcopy(cand.state_dict())
                    replaced = True

        if replaced:
            self.online.ar_audio_head.load_state_dict(best_state)
            self.target.ar_audio_head.load_state_dict(best_state)
            self.ar_params = list(self.online.ar_audio_head.parameters())
            self.rec_aud_opt = torch.optim.AdamW(self.ar_params, lr=5e-3, weight_decay=1e-4)
        self._ar_consolidated_buckets = n_b
        return float(best_ce), bool(replaced)

    def store_social_episode(self, ep_trans):
        if not ep_trans:
            return
        R = 0.0
        rets = [0.0] * len(ep_trans)
        for i in range(len(ep_trans) - 1, -1, -1):
            R = float(ep_trans[i][2]) + self.gamma * R
            rets[i] = R
        for tr, mc_ret in zip(ep_trans, rets):
            self.social_replay.append((*tr, float(mc_ret)))

        phr = extract_recovery_parent_phrase_l4(ep_trans)
        if phr is not None and not self.deaf:
            for tr in ep_trans:
                if float(tr[2]) > 1.5:
                    ob_last = tr[0][-1]  # observation right before eating / or at drop
                    obj_b = ob_last[OBJ_NEED_START:OBJ_NEED_END].copy()
                    act_b = ob_last[ACT_NEED_START:ACT_NEED_END].copy()
                    self.rec_audio_replay.append((obj_b, act_b, tuple(phr)))
                    break
            n_b = len(self._get_rec_audio_buckets())
            if n_b >= 4 and n_b > self._ar_consolidated_buckets:
                self.consolidate_ar_audio_head(n_steps=360, n_candidates=2)

    def train_step(self, batch_size=64, use_social=False, cql_alpha_override=None):
        if use_social:
            if len(self.social_replay) < batch_size:
                return None
            n_soc = int(batch_size * 0.70)
            n_pre = batch_size - n_soc
            pre_pool = self.presocial_replay if len(self.presocial_replay) >= n_pre else None
            soc_idxs = self.rng.integers(0, len(self.social_replay), size=n_soc if pre_pool is not None else batch_size)
            batch = [self.social_replay[i] for i in soc_idxs]
            if pre_pool is not None and n_pre > 0:
                pre_idxs = self.rng.integers(0, len(pre_pool), size=n_pre)
                batch = batch + [(*pre_pool[i], float(pre_pool[i][2])) for i in pre_idxs]
        else:
            if len(self.presocial_replay) < batch_size:
                return None
            idxs = self.rng.integers(0, len(self.presocial_replay), size=batch_size)
            batch = [(*self.presocial_replay[i], float(self.presocial_replay[i][2])) for i in idxs]

        s_np = np.stack([b[0] for b in batch], axis=0)
        if use_social and self.prefix_drop_p > 0.0:
            s_np = apply_prefix_dropout_l4(s_np, self.rng, prob=self.prefix_drop_p)

        s_cur = torch.from_numpy(s_np).to(self.device)
        acts = torch.tensor([b[1] for b in batch], dtype=torch.long, device=self.device)
        rews = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=self.device)
        s_nxt = torch.from_numpy(np.stack([b[3] for b in batch], axis=0)).to(self.device)
        nobs = torch.from_numpy(np.stack([b[4] for b in batch], axis=0)).to(self.device)
        dones = torch.tensor([1.0 if b[5] else 0.0 for b in batch], dtype=torch.float32, device=self.device)
        mc_ret = torch.tensor([b[6] for b in batch], dtype=torch.float32, device=self.device)

        q_all, z0 = self.online(s_cur)
        q_val = q_all.gather(1, acts.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            q_nxt_online, _ = self.online(s_nxt)
            best_nxt = torch.argmax(q_nxt_online, dim=-1, keepdim=True)
            q_nxt_tgt, _ = self.target(s_nxt)
            nxt_val = q_nxt_tgt.gather(1, best_nxt).squeeze(1)
            td_tgt = rews + (1.0 - dones) * self.gamma * nxt_val

        loss_q = F.smooth_l1_loss(q_val, td_tgt)

        eff_cql = self.cql_alpha if cql_alpha_override is None else float(cql_alpha_override)
        loss_cql = torch.tensor(0.0, device=self.device)
        if use_social and eff_cql > 0.0:
            last_frames = s_cur[:, -1, :]
            vocal_on = last_frames[:, VOCAL_ACTIVE_IDX] > 0.5
            high_ret = mc_ret > self.cql_ret_thresh
            cql_mask = (vocal_on & high_ret).float()
            if float(cql_mask.sum().item()) > 0.5:
                lse = self.cql_tau * torch.logsumexp(q_all / self.cql_tau, dim=-1)
                loss_cql = ((lse - q_val) * cql_mask).sum() / torch.clamp(cql_mask.sum(), min=1.0)

        # Latent world model losses detached at z0 boundary so WM never distorts Q-head representations
        z0_d = z0.detach()
        z1_pred = self.online.step_latent(z0_d, acts)
        pred_obs = self.online.decode_obs(z1_pred)
        loss_dec = (
            F.mse_loss(pred_obs, nobs)
            + 3.0 * F.mse_loss(pred_obs[:, AUD_CUR_START:AUD_CUR_END], nobs[:, AUD_CUR_START:AUD_CUR_END])
        )
        with torch.no_grad():
            _, z1_true = self.online(s_nxt)
        loss_dyn = F.mse_loss(z1_pred, z1_true)
        loss_rew = F.smooth_l1_loss(self.online.predict_reward(z0_d, acts), rews)

        loss = loss_q + eff_cql * loss_cql + self.wm_coef * (loss_dec + 0.5 * loss_dyn + 0.3 * loss_rew)
        if use_social and self.wm_coef > 0.0 and len(self.wm_vocal_replay) >= 16:
            v_idxs = self.rng.integers(0, len(self.wm_vocal_replay), size=32)
            v_items = [self.wm_vocal_replay[int(i)] for i in v_idxs]
            s_v = torch.from_numpy(np.stack([x[0] for x in v_items], axis=0)).to(self.device)
            a_v = torch.tensor([x[1] for x in v_items], dtype=torch.long, device=self.device)
            sn_v = torch.from_numpy(np.stack([x[3] for x in v_items], axis=0)).to(self.device)
            no_v = torch.from_numpy(np.stack([x[4] for x in v_items], axis=0)).to(self.device)
            with torch.no_grad():
                _, z0_v = self.online(s_v)
                _, z1_v_true = self.online(sn_v)
            z1_v_pred = self.online.step_latent(z0_v, a_v)
            pred_obs_v = self.online.decode_obs(z1_v_pred)
            loss_dec_v = (
                F.mse_loss(pred_obs_v, no_v)
                + 4.0 * F.mse_loss(pred_obs_v[:, AUD_CUR_START:AUD_CUR_END], no_v[:, AUD_CUR_START:AUD_CUR_END])
            )
            loss_dyn_v = F.mse_loss(z1_v_pred, z1_v_true)
            loss = loss + self.wm_coef * (loss_dec_v + 0.5 * loss_dyn_v)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(self.backbone_params, 2.0)
        if torch.isfinite(loss) and torch.isfinite(gn):
            self.opt.step()
        else:
            print(
                f"  [WARN-L4] Skipped non-finite backbone step: loss={loss.item()} gn={gn} "
                f"(q={loss_q.item()}, cql={loss_cql.item()}, dec={loss_dec.item()}, dyn={loss_dyn.item()})",
                flush=True,
            )
            self.opt.zero_grad(set_to_none=True)

        loss_ar_val = 0.0
        buckets = self._get_rec_audio_buckets() if (use_social and not self.deaf) else {}
        if use_social and not self.deaf and len(buckets) >= 4:
            ob_b, ac_b, tok_in, tgt = self._sample_ar_bucket_batch(buckets, batch_size=24)

            self.online.ar_audio_head.train()
            loss_ar = self.online.ar_audio_head.compute_loss(ob_b, ac_b, tok_in, tgt)
            self.rec_aud_opt.zero_grad(set_to_none=True)
            loss_ar.backward()
            gn_ar = nn.utils.clip_grad_norm_(self.ar_params, 2.0)
            if torch.isfinite(loss_ar) and torch.isfinite(gn_ar):
                self.rec_aud_opt.step()
                loss_ar_val = float(loss_ar.item())
            else:
                print(f"  [WARN-L4] Skipped non-finite ar_audio_head step: loss_ar={loss_ar.item()} gn={gn_ar}", flush=True)
            self.rec_aud_opt.zero_grad(set_to_none=True)

        return {
            "loss_q": float(loss_q.item()),
            "loss_cql": float(loss_cql.item()),
            "loss_dec": float(loss_dec.item()),
            "loss_dyn": float(loss_dyn.item()),
            "loss_ar": loss_ar_val,
        }

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())


def eval_presocial_l4(baby, motor_to_syl, obj_words, act_words, n_eval=54, seed=9090, delayed=True):
    rng = np.random.default_rng(seed)
    env = CompositionalVoxelWorldL4(
        rng, motor_to_syl=motor_to_syl, obj_words=obj_words, act_words=act_words, deaf=baby.deaf
    )
    hits = 0
    for ep in range(n_eval):
        t_obj = (ep // 3) % 3
        t_act = ep % 3
        env.reset(target_obj=t_obj, target_act=t_act, max_drops=2)
        if not delayed:
            bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
            env.block = [bx, by, t_obj, t_act, 16]
        obs = env.get_obs()
        hist = [obs]
        for _ in range(env.max_steps):
            act = baby.act(hist, eps=0.02)
            nobs, _, done, _ = env.step(act)
            hist.append(nobs)
            if delayed and env.step_count == 5 and env.block is None:
                env.parent_apply_action(t_obj, t_act, spoken_phrase=None)
                hist[-1] = env.get_obs()
            if done:
                break
        if env.survived:
            hits += 1

    vocal_correct = 0
    eos_correct = 0
    if baby.wm_coef > 0.0 and not baby.deaf:
        env.reset(target_obj=0, target_act=0, max_drops=2)
        seq = make_seq_l4([env.get_obs()])
        with torch.no_grad():
            t = torch.from_numpy(seq).to(baby.device).unsqueeze(0)
            _, z = baby.online(t)
            for k in range(N_SYLLABLES_L4):
                pred = baby.online.predict_next(z, torch.tensor([ACT_VOCAL_START + k], dtype=torch.long, device=baby.device)).squeeze(0)
                if int(torch.argmax(pred[AUD_CUR_START:AUD_CUR_END]).item()) == motor_to_syl[k]:
                    vocal_correct += 1
            pred_eos = baby.online.predict_next(z, torch.tensor([ACT_EOS_L4], dtype=torch.long, device=baby.device)).squeeze(0)
            if int(torch.argmax(pred_eos[AUD_CUR_START:AUD_CUR_END]).item()) == EOS_TOK_L4:
                eos_correct = 1

    vocal_acc = round(100.0 * vocal_correct / N_SYLLABLES_L4, 1)
    eos_acc = 100.0 * eos_correct
    return round(100.0 * hits / max(1, n_eval), 1), vocal_acc, eos_acc


def run_presocial_l4_gpu(motor_to_syl, obj_words, act_words, wm_coef=1.0, deaf=False, seed=42, n_episodes=900):
    rng = np.random.default_rng(70000 + int(seed) * 101 + (1000 if deaf else (2000 if wm_coef == 0.0 else 0)))
    env = CompositionalVoxelWorldL4(
        rng, motor_to_syl=motor_to_syl, obj_words=obj_words, act_words=act_words, deaf=deaf
    )
    baby = LatentCompMPCBabyL4(wm_coef=wm_coef, deaf=deaf, seed=seed, lr=7e-4, gamma=0.88)

    for ep in range(1, n_episodes + 1):
        t_obj = (ep // 3) % 3
        t_act = ep % 3
        obs = env.reset(target_obj=t_obj, target_act=t_act, max_drops=2)
        hist = [obs]
        ep_trans = []
        delayed_mode = (ep > 220 and (ep % 2 == 0))
        if not delayed_mode:
            # 90% matching block, 10% random so baby learns exact discrimination without block avoidance
            if rng.random() < 0.90:
                b_obj, b_act = t_obj, t_act
            else:
                b_obj, b_act = int(rng.integers(0, 3)), int(rng.integers(0, 3))
            bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
            env.block = [bx, by, b_obj, b_act, 14]
            obs = env.get_obs()
            hist[-1] = obs

        drop_t = int(rng.integers(3, 8))
        eps = max(0.08, 0.55 - 0.45 * (ep / n_episodes))
        for _ in range(env.max_steps):
            seq_c = make_seq_l4(hist)
            # Encourage rich exploration of all 8 vocal phonemes + EOS during pre-social motor babbling
            if env.block is None and rng.random() < 0.55:
                act = int(rng.integers(ACT_VOCAL_START, N_ACTIONS_L4))
            else:
                act = baby.act(hist, eps=eps)
            nobs, rew, done, _ = env.step(act)
            if delayed_mode and env.step_count == drop_t and env.block is None:
                b_obj, b_act = (t_obj, t_act) if rng.random() < 0.90 else (int(rng.integers(0, 3)), int(rng.integers(0, 3)))
                # 50% random nonce speech (ZERO native lexicon leak!) so baby learns waiting for speech queue
                dummy_phr = (
                    [int(x) for x in rng.integers(0, N_SYLLABLES_L4, size=int(rng.integers(2, 5)))]
                    if rng.random() < 0.50
                    else None
                )
                env.parent_apply_action(b_obj, b_act, spoken_phrase=dummy_phr)
                nobs = env.get_obs()
            hist.append(nobs)
            ep_trans.append((seq_c, act, rew, make_seq_l4(hist), nobs, done))
            if done:
                break

        baby.store_presocial_episode(ep_trans)
        for _ in range(5):
            baby.train_step(batch_size=64, use_social=False)
        if ep % 12 == 0:
            baby.sync_target()

    imm_eat, v1_acc, eos_acc = eval_presocial_l4(baby, motor_to_syl, obj_words, act_words, n_eval=54, seed=9100 + seed, delayed=False)
    dly_eat, _, _ = eval_presocial_l4(baby, motor_to_syl, obj_words, act_words, n_eval=54, seed=9200 + seed, delayed=True)
    # Unified 9-command (8 syllables + EOS) 1-step vocal WM accuracy
    vocal_9_acc = round((v1_acc * N_SYLLABLES_L4 + eos_acc) / float(N_SYLLABLES_L4 + 1), 1)
    sd_cpu = {k: v.detach().cpu().clone() for k, v in baby.online.state_dict().items()}
    buf_copy = list(baby.presocial_replay)
    baby.to_cpu()
    del baby
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    stats = {
        "n_episodes": n_episodes,
        "immediate_eval_eat_rate": imm_eat,
        "delayed_eval_eat_rate": dly_eat,
        "vocal_8syl_acc": v1_acc,
        "eos_1step_acc": eos_acc,
        "vocal_1step_acc": vocal_9_acc,
        "seed": seed,
        "rehearsal_len": len(buf_copy),
    }
    return sd_cpu, buf_copy, stats
