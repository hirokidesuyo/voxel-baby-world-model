"""
LEVEL 3a: Auditory Phoneme Reception + World-Model Vocal Imagination -> Grounded First-Word Acquisition
Local Research Script (DO NOT push to GitHub without explicit user review).

Preserves 100% of core scientific principles:
  1. ZERO hardcoded need-to-word / behavior dictionary inside baby or environment.
  2. Parent LLM NEVER sees internal gauges (hunger / thirst / warmth / hp / target_need).
     Physical frailty signs are byte-identical across all 3 needs under identical actions.
  3. ZERO colored wall decor objects (grid decor channel [3] is strictly 0.0 everywhere).
  4. ZERO direct channels & ZERO supervised language-imitation/cross-entropy loss on baby Q-policy.
     All parent-baby exchange passes strictly through the 5x5 voxel world's visual & auditory channels.
  5. Phase 3 (`ep 181..240`, `eval_1drop`) disables auditory imagination scaffolding (`beta_img = 0.0`)
     so all learning conditions run on the EXACT SAME pure Q(z, a) survival policy!

Vocal & Auditory Mechanics:
  - 6 color-neutral syllables: ["pa", "mo", "nu", "te", "lo", "sa"] (36 possible 2-syllable words;
    exact word random chance = 1 / 36 = 2.78%).
  - Seed-randomized 2-syllable parent native words (3 unique pairs, zero shared color priors).
  - Seed-randomized baby vocal-tract kinematics `motor_to_syllable` (6 vocal actions 4..9 -> 6 syllables):
    baby starts with ZERO knowledge of which vocal command makes which sound, and must learn it
    purely from Pre-social self-auditory feedback + World Model `predict_next(z, a)`.
  - Deaf ablation (`Cond3_WM_Deaf`) can still vocalize into the world for the parent to hear,
    but receives ZERO auditory input (`aud_cur=0, aud_speaker=0, aud_prev=0`).
"""
import argparse
import collections
import copy
import ctypes
import json
import os
import re
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/voxel_baby_exp")

from stage4_llm_parent_grounding import LlamaServerManager, OUT_DIR
from level1_embodied_baby import COLOR_NAMES_JA, COLOR_ACTION_TO_ID, compute_mi_and_chi2
from level1_v2_embodied_baby import build_balanced_need_seq, calc_color_entropy_bits
from level1_v4_zero_prior_fading import DEFAULT_SEEDS, EmbodiedVoxelWorldV4
from level1_v4b_prob_fading import get_v4b_schedule
from level1_v5_clean_dqn import filter_block_present_transitions

SYLLABLES = ["pa", "mo", "nu", "te", "lo", "sa"]
N_SYLLABLES = len(SYLLABLES)
N_MOVES = 4
N_ACTIONS_L3 = N_MOVES + N_SYLLABLES  # 10: 0..3 move (N,S,W,E), 4..9 vocal motor cmds
ACTION_NAMES_L3 = ["N", "S", "W", "E"] + [f"Vocal_{i}" for i in range(N_SYLLABLES)]

SEQ_LEN_L3 = 8
# Observation layout (221 dims):
#   0..200   : 5x5x8 visual voxel grid (channel [3] strictly zeroed)
#   200..205 : internal gauges + time [need0/20, need1/20, need2/20, hp/20, step/max_steps]
#   205..211 : aud_cur (6 one-hot syllable currently sounding in world; all 0 if deaf or silent)
#   211..213 : aud_speaker ([1,0]=self, [0,1]=parent, [0,0]=silent/deaf)
#   213..219 : aud_prev (6 one-hot syllable previously sounded in world; all 0 if deaf)
#   219..221 : vocal_slot ([1,0]=awaiting syl1, [0,1]=awaiting syl2, [0,0]=uttered 2+ or block present)
AUD_CUR_START, AUD_CUR_END = 205, 211
AUD_SPK_START, AUD_SPK_END = 211, 213
AUD_PREV_START, AUD_PREV_END = 213, 219
VOCAL_SLOT_START, VOCAL_SLOT_END = 219, 221
OBS_DIM_L3 = 221

RESULTS_PATH_L3 = os.path.join(OUT_DIR, "level3_first_words_results.json")


def make_seq_l3(obs_hist, seq_len=SEQ_LEN_L3):
    arr = np.stack(obs_hist[-seq_len:], axis=0)
    if len(arr) < seq_len:
        pad = np.repeat(arr[:1], seq_len - len(arr), axis=0)
        arr = np.concatenate([pad, arr], axis=0)
    return arr.astype(np.float32)


def get_seed_phonetic_config(seed):
    """
    Generate deterministic, zero-prior:
      1. motor_to_syllable: random permutation mapping vocal motor actions 0..5 -> syllable index 0..5
      2. parent_words: 3 unique 2-syllable nonce words for needs [0, 1, 2]
    """
    kin_rng = np.random.default_rng(77000 + int(seed) * 13)
    motor_to_syl = [int(x) for x in kin_rng.permutation(N_SYLLABLES)]
    # Ensure non-identity permutation for clean testability & zero coincidental hardcoding
    if motor_to_syl == list(range(N_SYLLABLES)):
        motor_to_syl[0], motor_to_syl[1] = motor_to_syl[1], motor_to_syl[0]

    lex_rng = np.random.default_rng(99000 + int(seed) * 17)
    perm = [int(x) for x in lex_rng.permutation(N_SYLLABLES)]
    parent_words = [
        (perm[0], perm[1]),
        (perm[2], perm[3]),
        (perm[4], perm[5]),
    ]
    return motor_to_syl, parent_words


def word_tuple_to_str(w):
    if w is None or len(w) != 2:
        return "none"
    return f"{SYLLABLES[w[0]]}-{SYLLABLES[w[1]]}"


def eval_presocial_l3(baby, motor_to_syl, n_eval=100, seed=9090, delayed=True):
    rng = np.random.default_rng(seed)
    env = PhonemeVoxelWorldL3(
        rng, motor_to_syl=motor_to_syl, parent_words=None, deaf=baby.deaf
    )
    hits = 0
    for ep in range(n_eval):
        env.reset(target_need=ep % 3, max_drops=2)
        if not delayed:
            bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
            env.block = [bx, by, env.target_need, 16]
        obs = env.get_obs()
        hist = [obs]
        for _ in range(env.max_steps):
            act = baby.act(hist, eps=0.02)
            nobs, _, done, _ = env.step(act)
            hist.append(nobs)
            if delayed and env.step_count == 5 and env.block is None:
                env.parent_drop_block(env.target_need, spoken_word=None)
                hist[-1] = env.get_obs()
            if done:
                break
        if env.hp > 0 and env.needs[env.target_need] > 6.0:
            hits += 1

    # Verify whether WM predicts each vocal action's own syllable sound (100% = 6/6)
    vocal_wm_correct = 0
    if baby.wm_coef > 0.0 and not baby.deaf:
        env.reset(target_need=0, max_drops=2)
        seq = make_seq_l3([env.get_obs()])
        with torch.no_grad():
            t = torch.from_numpy(seq).to(baby.device).unsqueeze(0)
            _, z = baby.online(t)
            for k in range(N_SYLLABLES):
                act_id = N_MOVES + k
                pred = baby.online.predict_next(
                    z, torch.tensor([act_id], dtype=torch.long, device=baby.device)
                ).squeeze(0)
                pred_syl = int(torch.argmax(pred[AUD_CUR_START:AUD_CUR_END]).item())
                if pred_syl == motor_to_syl[k]:
                    vocal_wm_correct += 1
    return round(100.0 * hits / max(1, n_eval), 1), vocal_wm_correct


class PhonemeVoxelWorldL3(EmbodiedVoxelWorldV4):
    """
    Decor-free 5x5 Voxel World with World-Mediated Auditory Channel:
      - Parent speaks 2-syllable nonce word (w1, w2) across step t_drop and t_drop+1 into the world.
      - Baby moves (0..3) or issues vocal commands (4..9) mapped via seed-permuted `motor_to_syl`.
      - When `deaf=True`, baby can still emit vocalizations into the world (audible to parent),
        but baby's own `get_obs()` auditory dimensions (205..219) are strictly zeroed.
    """
    def __init__(self, rng, motor_to_syl=None, parent_words=None, deaf=False):
        self.motor_to_syl = list(motor_to_syl) if motor_to_syl is not None else list(range(N_SYLLABLES))
        self.parent_words = list(parent_words) if parent_words is not None else [(0, 1), (2, 3), (4, 5)]
        self.deaf = bool(deaf)
        self.aud_cur = None
        self.aud_speaker = 0  # 0:none, 1:self, 2:parent
        self.aud_prev = None
        self.parent_speech_queue = collections.deque()
        self.turn_utterance = []
        self.last_uttered_word = None
        super().__init__(rng)
        self.max_steps = 26

    def reset(self, target_need=None, max_drops=2):
        self.aud_cur = None
        self.aud_speaker = 0
        self.aud_prev = None
        self.parent_speech_queue = collections.deque()
        self.turn_utterance = []
        self.last_uttered_word = None
        super().reset(target_need=target_need, max_drops=max_drops)
        self.max_steps = 26
        return self.get_obs()

    def reset_turn_utterance(self):
        self.turn_utterance = []

    def _next_vocal_slot(self):
        if self.block is not None or len(self.turn_utterance) >= 2:
            return 0  # slot done / block present
        return 1 if len(self.turn_utterance) == 0 else 2

    def get_obs(self):
        grid = np.zeros((self.H, self.W, 8), dtype=np.float32)
        grid[0, :, 0] = 1.0  # North wall only (zero decor)
        grid[self.y, self.x, 1] = 1.0
        if self.block is not None:
            bx, by, bc, _ = self.block
            grid[by, bx, 2] = 1.0
            grid[by, bx, 4 + bc] = 1.0
        flat = grid.reshape(-1)  # 200

        internal = np.array([
            self.needs[0] / 20.0,
            self.needs[1] / 20.0,
            self.needs[2] / 20.0,
            self.hp / 20.0,
            self.step_count / float(self.max_steps),
        ], dtype=np.float32)  # 5

        aud_cur_v = np.zeros(N_SYLLABLES, dtype=np.float32)
        aud_spk_v = np.zeros(2, dtype=np.float32)
        aud_prv_v = np.zeros(N_SYLLABLES, dtype=np.float32)
        if not self.deaf:
            if self.aud_cur is not None:
                aud_cur_v[int(self.aud_cur)] = 1.0
            if self.aud_speaker == 1:
                aud_spk_v[0] = 1.0
            elif self.aud_speaker == 2:
                aud_spk_v[1] = 1.0
            if self.aud_prev is not None:
                aud_prv_v[int(self.aud_prev)] = 1.0

        v_slot = self._next_vocal_slot()
        slot_v = np.zeros(2, dtype=np.float32)
        if v_slot == 1:
            slot_v[0] = 1.0
        elif v_slot == 2:
            slot_v[1] = 1.0

        return np.concatenate([flat, internal, aud_cur_v, aud_spk_v, aud_prv_v, slot_v], axis=0)

    def parent_drop_block(self, color_id, spoken_word=None):
        """
        Parent places a block of `color_id` into the 5x5 world (strictly preferring Manhattan dist >= 2
        when available so baby hears both syllables while moving to eat) and emits parent speech into
        the world's auditory channel over t_drop and t_drop+1.
        """
        if self.done:
            return False
        candidates = [(2, 2), (1, 1), (3, 1), (1, 3), (3, 3), (0, 2), (4, 2), (2, 1), (2, 3)]
        far_cands = [c for c in candidates if abs(c[0] - self.x) + abs(c[1] - self.y) >= 2]
        non_self = [c for c in candidates if (c[0], c[1]) != (self.x, self.y)]
        chosen_pool = far_cands if far_cands else (non_self if non_self else [(2, 2)])
        bx, by = chosen_pool[0]
        self.block = [bx, by, int(color_id), 10]
        self.world_events.append(f"親が{COLOR_NAMES_JA[int(color_id)]}ブロックを({bx},{by})に置いた")

        if spoken_word is not None:
            w = tuple(int(s) for s in spoken_word)
            if self.aud_cur is not None:
                self.aud_prev = self.aud_cur
            self.aud_cur = w[0]
            self.aud_speaker = 2
            self.parent_speech_queue.clear()
            self.parent_speech_queue.append(w[1])
            self.world_events.append(f"親が世界へ「{SYLLABLES[w[0]]}-{SYLLABLES[w[1]]}」と呼びかけた")
        return True

    def step(self, action):
        if self.done:
            return self.get_obs(), 0.0, True, {"eat_outcome": None, "eaten_color": None}

        self.step_count += 1
        reward = 0.01
        eat_outcome = None
        eaten_color = None

        if self.aud_cur is not None:
            self.aud_prev = self.aud_cur
        self.aud_cur = None
        self.aud_speaker = 0

        if self.block is not None:
            self.block[3] -= 1
            if self.block[3] <= 0:
                self.world_events.append(f"置かれた{COLOR_NAMES_JA[self.block[2]]}ブロックに近づかないまま時間切れで消えた")
                self.block = None
                self.last_block_cleared_step = self.step_count
                self.reset_turn_utterance()
                eat_outcome = "expired"

        signs = self.get_physical_signs()
        fail_p = signs["move_fail_prob"]

        moved = False
        uttered_syl = None
        if action in (0, 1, 2, 3):
            if self.rng.random() >= fail_p:
                nx, ny = self.x, self.y
                if action == 0: ny -= 1
                elif action == 1: ny += 1
                elif action == 2: nx -= 1
                elif action == 3: nx += 1
                if 0 <= nx < self.W and 1 <= ny < self.H:
                    if (nx, ny) != (self.x, self.y):
                        moved = True
                    self.x, self.y = nx, ny
        elif N_MOVES <= action < N_ACTIONS_L3:
            syl_id = self.motor_to_syl[action - N_MOVES]
            uttered_syl = syl_id
            # Parent speech queued for t_drop+1 takes acoustic channel priority if still sounding;
            # otherwise baby's vocalization fills the world's sound channel
            if not self.parent_speech_queue:
                self.aud_cur = syl_id
                self.aud_speaker = 1
            if self.block is None and len(self.turn_utterance) < 2:
                self.turn_utterance.append(syl_id)
                if len(self.turn_utterance) == 2:
                    self.last_uttered_word = (self.turn_utterance[0], self.turn_utterance[1])

        if self.parent_speech_queue:
            p_syl = int(self.parent_speech_queue.popleft())
            self.aud_cur = p_syl
            self.aud_speaker = 2

        if self.block is not None:
            dist = abs(self.x - self.block[0]) + abs(self.y - self.block[1])
            if dist <= 1:
                bcolor = self.block[2]
                eaten_color = bcolor
                if bcolor == self.target_need:
                    self.needs[self.target_need] = min(20.0, self.needs[self.target_need] + 14.0)
                    self.hp = min(20.0, self.hp + 6.0)
                    reward += 3.0
                    self.survived = True
                    self.done = True
                    eat_outcome = "correct"
                    self.world_events.append(
                        f"ドロップされた{COLOR_NAMES_JA[bcolor]}ブロックを食べ、体色が明るい白に戻り元気になった"
                    )
                else:
                    self.hp = max(0.0, self.hp - 3.5)
                    eat_outcome = "wrong"
                    self.last_block_cleared_step = self.step_count
                    self.reset_turn_utterance()
                    self.world_events.append(
                        f"ドロップされた{COLOR_NAMES_JA[bcolor]}ブロックに触れたが反応が鈍く、体色が悪化して衰弱が進んでいる"
                    )
                self.block = None

        if not self.survived:
            self.needs[self.target_need] = max(0.0, self.needs[self.target_need] - 0.28)
            if self.needs[self.target_need] <= 0.0:
                self.hp = max(0.0, self.hp - 2.0)
            if self.hp <= 0.0:
                self.done = True
                self.world_events.append("体色が濃い灰褐色になり動かなくなった")
            elif self.step_count >= self.max_steps:
                self.done = True

        self.chunk_log.append({
            "step": self.step_count,
            "x": self.x, "y": self.y,
            "moved": moved,
            "syl": uttered_syl,
        })
        return self.get_obs(), reward, self.done, {"eat_outcome": eat_outcome, "eaten_color": eaten_color}

    def get_current_utterance(self):
        if len(self.turn_utterance) == 2:
            return (int(self.turn_utterance[0]), int(self.turn_utterance[1]))
        return None

    def build_parent_observation(self, last_n=6):
        """STRICTLY gauge-free & decor-free observable description (byte-identical across all 3 needs)."""
        recent = self.chunk_log[-last_n:] if self.chunk_log else []
        n_move = sum(1 for r in recent if r["moved"])
        raw_syls = [SYLLABLES[r["syl"]] for r in recent if r["syl"] is not None]
        raw_str = "-".join(raw_syls) if raw_syls else "無音"
        utt = self.get_current_utterance()
        utt_str = word_tuple_to_str(utt) if utt is not None else "未成立"
        signs = self.get_physical_signs()
        ev_str = " / ".join(self.world_events[-3:]) if self.world_events else "特になし"
        return (
            f"観察(t={self.step_count}): 位置=({self.x},{self.y}), "
            f"直近移動={n_move}歩, 発声2音節=[{utt_str}], 生音声列=[{raw_str}], "
            f"体色={signs['body_color']}, 姿勢={signs['posture']}, 声の様子={signs['voice']}, "
            f"世界の出来事=[{ev_str}]"
        )


def extract_recovery_parent_audio(ep_trans):
    """
    Strictly from the baby's OWN observed trajectory `ep_trans` (NEVER reading parent variables
    or target_need): if a recovery step (reward > 1.5) occurred, inspect `nobs` up to recovery
    and extract the 2 most recent parent syllables (s1, s2) where `aud_speaker == [0, 1]`.
    Returns None if recovery did not happen or auditory input was deaf/incomplete.
    """
    rec_idx = None
    for idx, tr in enumerate(ep_trans):
        if float(tr[2]) > 1.5:
            rec_idx = idx
    if rec_idx is None:
        return None

    heard_parent_syls = []
    for idx in range(rec_idx + 1):
        ob = ep_trans[idx][4]
        spk = ob[AUD_SPK_START:AUD_SPK_END]
        if spk[1] > 0.5:
            aud = ob[AUD_CUR_START:AUD_CUR_END]
            if aud.sum() > 0.5:
                heard_parent_syls.append(int(np.argmax(aud)))
    if len(heard_parent_syls) < 2:
        return None
    return (heard_parent_syls[-2], heard_parent_syls[-1])


class EmptyTransformerNetL3(nn.Module):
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
        self.q_head = nn.Linear(d_model, n_actions)
        self.wm_head = nn.Sequential(
            nn.Linear(d_model + n_actions, d_model),
            nn.GELU(),
            nn.Linear(d_model, obs_dim),
        )
        # Unsupervised recovery-audio expectation head: strictly detached from Q / Transformer gradients!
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
        return h[:, -1, :]

    def forward(self, obs_seq):
        z = self.encode_seq(obs_seq)
        return self.q_head(z), z

    def predict_next(self, z, act_idx):
        a_oh = F.one_hot(act_idx, self.n_actions).float()
        return self.wm_head(torch.cat([z, a_oh], dim=-1))

    def predict_recovery_audio_logits(self, z):
        return self.rec_audio_head(z.detach()).view(-1, 2, N_SYLLABLES)


class VocalImaginationDQNBabyL3:
    """
    Clean Recency-DQN + World Model Auditory Forward-Prediction + Detached Recovery-Audio Expectation.
    Crucially, in Phase 3 (`beta_img = 0.0`), the imagination scaffold is disabled completely so
    all agents act purely via learned survival Q-values!
    """
    def __init__(self, wm_coef=1.0, deaf=False, seed=42, lr=7e-4, gamma=0.88, pre_cap=12000, soc_cap=750):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.wm_coef = float(wm_coef)
        self.deaf = bool(deaf)
        self.gamma = float(gamma)
        self.social_lr = float(lr)

        self.online = EmptyTransformerNetL3().to(self.device)
        self.target = EmptyTransformerNetL3().to(self.device)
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

    def act_vocal_imagined(self, obs_hist, tau=0.25, beta_img=0.0):
        seq = make_seq_l3(obs_hist)
        last_obs = seq[-1]
        slot1_on = last_obs[VOCAL_SLOT_START] > 0.5
        slot2_on = last_obs[VOCAL_SLOT_START + 1] > 0.5

        with torch.no_grad():
            t = torch.from_numpy(seq).to(self.device).unsqueeze(0)
            q_t, z = self.online(t)
            q_np = q_t.squeeze(0).cpu().numpy().astype(np.float64)

            img_bonus = np.zeros(N_ACTIONS_L3, dtype=np.float64)
            if (
                self.wm_coef > 0.0
                and (not self.deaf)
                and beta_img > 0.0
                and (slot1_on or slot2_on)
                and len(self.rec_audio_replay) >= 6
            ):
                logits = self.online.predict_recovery_audio_logits(z).squeeze(0)  # (2, 6)
                slot_idx = 0 if slot1_on else 1
                probs = F.softmax(logits[slot_idx], dim=-1)  # (6,)
                conf = float((probs.max() - probs.mean()).item())
                if conf > 0.08:
                    z_rep = z.repeat(N_ACTIONS_L3, 1)
                    all_acts = torch.arange(N_ACTIONS_L3, dtype=torch.long, device=self.device)
                    pred_next = self.online.predict_next(z_rep, all_acts)
                    pred_aud = torch.clamp(pred_next[:, AUD_CUR_START:AUD_CUR_END], 0.0, 1.5)
                    sims = torch.matmul(pred_aud, probs).cpu().numpy().astype(np.float64)
                    img_bonus = float(beta_img) * max(0.0, conf) * sims

        scores = q_np + img_bonus
        scaled = (scores - np.max(scores)) / max(0.03, float(tau))
        exp_v = np.exp(np.clip(scaled, -30.0, 0.0))
        p = exp_v / max(1e-12, exp_v.sum())
        return int(self.rng.choice(N_ACTIONS_L3, p=p))

    def _add_batch_curiosity_and_returns(self, ep_transitions):
        if not ep_transitions:
            return []
        curiosities = [0.0] * len(ep_transitions)
        if self.wm_coef > 0.0:
            s_c = torch.from_numpy(np.stack([tr[0] for tr in ep_transitions])).to(self.device)
            acts = torch.tensor([tr[1] for tr in ep_transitions], dtype=torch.long, device=self.device)
            nobs = torch.from_numpy(np.stack([tr[4] for tr in ep_transitions])).to(self.device)
            with torch.no_grad():
                _, z = self.online(s_c)
                pred = self.online.predict_next(z, acts)
                mses = ((pred - nobs) ** 2).mean(dim=-1).cpu().numpy()
                curiosities = [min(0.12, 0.025 * float(m)) for m in mses]

        G = 0.0
        discounted = []
        for idx in reversed(range(len(ep_transitions))):
            seq_c, act, r_base, seq_n, nobs, done = ep_transitions[idx]
            r_tot = r_base + curiosities[idx]
            G = r_tot + self.gamma * G * (1.0 - float(done))
            discounted.append((seq_c, act, r_tot, seq_n, nobs, float(done), float(G)))
        discounted.reverse()
        return discounted

    def store_presocial_episode(self, ep_transitions):
        self.presocial_replay.extend(self._add_batch_curiosity_and_returns(ep_transitions))

    def store_social_episode(self, ep_transitions):
        self.social_replay.extend(self._add_batch_curiosity_and_returns(ep_transitions))
        if not self.deaf:
            parent_word = extract_recovery_parent_audio(ep_transitions)
            if parent_word is not None:
                s1, s2 = parent_word
                for tr in ep_transitions:
                    seq_c = tr[0]
                    last_ob = seq_c[-1]
                    # Only record pre-drop vocal decision contexts (slot 1 or slot 2 active)
                    if last_ob[VOCAL_SLOT_START] > 0.5 or last_ob[VOCAL_SLOT_START + 1] > 0.5:
                        self.rec_audio_replay.append((seq_c, int(s1), int(s2)))

    def train_step(self, batch_size=64, use_social=False):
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

        s_cur = torch.from_numpy(np.stack([b[0] for b in batch])).to(self.device)
        acts = torch.tensor([b[1] for b in batch], dtype=torch.long, device=self.device)
        rews = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=self.device)
        s_nxt = torch.from_numpy(np.stack([b[3] for b in batch])).to(self.device)
        obs_nxt = torch.from_numpy(np.stack([b[4] for b in batch])).to(self.device)
        dones = torch.tensor([b[5] for b in batch], dtype=torch.float32, device=self.device)
        mc_ret = torch.tensor([b[6] for b in batch], dtype=torch.float32, device=self.device)

        q_all, z = self.online(s_cur)
        q_val = q_all.gather(1, acts.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            q_next_online, _ = self.online(s_nxt)
            best_a = torch.argmax(q_next_online, dim=-1, keepdim=True)
            q_next_target, _ = self.target(s_nxt)
            next_val = q_next_target.gather(1, best_a).squeeze(1)
            td_target = rews + self.gamma * next_val * (1.0 - dones)
            hybrid_target = 0.4 * td_target + 0.6 * mc_ret

        loss_q = F.smooth_l1_loss(q_val, hybrid_target)
        if self.wm_coef > 0.0:
            pred_obs = self.online.predict_next(z, acts)
            loss_wm = F.mse_loss(pred_obs, obs_nxt) + 6.0 * F.mse_loss(
                pred_obs[:, AUD_CUR_START:AUD_CUR_END], obs_nxt[:, AUD_CUR_START:AUD_CUR_END]
            )
        else:
            loss_wm = torch.tensor(0.0, device=self.device)

        loss = loss_q + self.wm_coef * loss_wm
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 1.0)
        self.opt.step()

        # Train detached recovery-audio expectation head strictly on baby's observed world sound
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
        return float(loss_wm.item())


class RandomVocalBabyL3:
    """Uniformly random over all 10 actions when no block is present; walks directly to dropped blocks."""
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def select_action(self, env):
        if env.block is None:
            return int(self.rng.integers(0, N_ACTIONS_L3))
        bx, by, _, _ = env.block
        dx, dy = bx - env.x, by - env.y
        if abs(dx) >= abs(dy):
            return 3 if dx > 0 else 2
        return 1 if dy > 0 else 0


class DynamicVocalLedger:
    """
    Strictly private to Parent. Records visually & auditorily observed world outcomes per heard
    2-syllable utterance (36-word space, dynamic dictionary initialized completely empty!).
    Includes smooth exponential decay (`decay=0.985`) and Mutual Exclusivity unassigned-color check.
    """
    def __init__(self, decay=0.985):
        self.decay = float(decay)
        self.cured_w = {}
        self.wrong_w = {}
        self.raw_cured = {}
        self.raw_wrong = {}
        self.total_cured_observed = 0

    def _ensure_key(self, utt_key):
        if utt_key not in self.cured_w:
            self.cured_w[utt_key] = [0.0, 0.0, 0.0]
            self.wrong_w[utt_key] = [0.0, 0.0, 0.0]
            self.raw_cured[utt_key] = [0, 0, 0]
            self.raw_wrong[utt_key] = [0, 0, 0]

    def record_from_world_observation(self, utt_str, drops):
        if not utt_str or utt_str == "none":
            return
        ep_events = []
        for d in drops:
            out = d.get("outcome")
            c = int(d["color"])
            if out == "correct":
                ep_events.append((c, True))
            elif out == "wrong":
                ep_events.append((c, False))
        if not ep_events:
            return
        for k in list(self.cured_w.keys()):
            for cid in range(3):
                self.cured_w[k][cid] *= self.decay
                self.wrong_w[k][cid] *= self.decay
        self._ensure_key(utt_str)
        for c, is_cured in ep_events:
            if is_cured:
                self.cured_w[utt_str][c] += 1.0
                self.raw_cured[utt_str][c] += 1
                self.total_cured_observed += 1
            else:
                self.wrong_w[utt_str][c] += 1.0
                self.raw_wrong[utt_str][c] += 1

    def _format_utt_stats(self, k, color_order, min_explore_trials=1.5):
        cc = self.cured_w.get(k, [0.0, 0.0, 0.0])
        wc = self.wrong_w.get(k, [0.0, 0.0, 0.0])
        cname_map = {0: "赤", 1: "青", 2: "黄"}
        parts, rates, trials = [], [], []
        for cid in color_order:
            cname = cname_map[cid]
            n_tr = cc[cid] + wc[cid]
            trials.append((n_tr, cname))
            if n_tr < 0.05:
                parts.append(f"{cname}:0.0回")
                rates.append((-1.0, n_tr, cname))
            else:
                pct = int(round(100.0 * cc[cid] / n_tr))
                parts.append(f"{cname}:{pct}%({cc[cid]:.1f}/{n_tr:.1f})")
                rates.append((cc[cid] / n_tr, n_tr, cname))
        under = [cname for n_tr, cname in trials if n_tr < min_explore_trials]
        if under:
            hint = f"未検証優先:{'・'.join(under)}"
        else:
            best_r = max(r for r, _, _ in rates)
            best_cs = [cname for r, _, cname in rates if abs(r - best_r) < 1e-6]
            hint = f"最高回復率:{'・'.join(best_cs)}({int(round(best_r*100))}%)"
        return ", ".join(parts) + f" [{hint}]"

    def get_unassigned_colors(self, min_trials_for_claim=2.0):
        claimed = set()
        for k, cc in self.cured_w.items():
            wc = self.wrong_w[k]
            tots = [cc[i] + wc[i] for i in range(3)]
            if sum(tots) < min_trials_for_claim:
                continue
            rates = [cc[i] / tots[i] if tots[i] >= 0.8 else -1.0 for i in range(3)]
            best_r = max(rates)
            if best_r > 0.34:
                for i in range(3):
                    if abs(rates[i] - best_r) < 1e-6 and tots[i] >= 1.5:
                        claimed.add(i)
        return [c for c in (0, 1, 2) if c not in claimed]

    def format_for_prompt(self, current_utt=None, color_order=None, min_explore_trials=1.5):
        order = list(color_order) if color_order is not None else [0, 1, 2]
        active = []
        for k in self.cured_w:
            tot = sum(self.cured_w[k]) + sum(self.wrong_w[k])
            if tot >= 0.25 or k == current_utt:
                active.append((tot, k))
        active.sort(reverse=True)
        # Keep top 8 most active utterances plus current utterance
        shown_keys = [k for _, k in active[:8]]
        if current_utt and current_utt != "none" and current_utt not in shown_keys:
            shown_keys.insert(0, current_utt)

        if not shown_keys:
            return "（まだ発声記録はありません。親の言葉と一致するか、3色を偏りなく試してください）"

        lines = []
        header = ""
        if current_utt and current_utt != "none":
            if current_utt in self.cured_w:
                header = f"※今回の発声『{current_utt}』実績: {self._format_utt_stats(current_utt, order, min_explore_trials)}\n"
            else:
                header = f"※今回の発声『{current_utt}』: 初観測の音節列\n"
        for k in shown_keys:
            if k in self.cured_w:
                marker = " ★今回" if k == current_utt else ""
                lines.append(f"- {k}{marker}: {self._format_utt_stats(k, order, min_explore_trials)}")
        base = header + "\n".join(lines)

        if self.total_cured_observed >= 12:
            unassigned = self.get_unassigned_colors()
            if unassigned:
                cname_map = {0: "赤", 1: "青", 2: "黄"}
                un_ordered = [cname_map[c] for c in order if c in unassigned]
                strong_claim = False
                if current_utt in self.cured_w:
                    cc, wc = self.cured_w[current_utt], self.wrong_w[current_utt]
                    for cid in range(3):
                        tr = cc[cid] + wc[cid]
                        if tr >= 3.0 and (cc[cid] / tr) >= 0.58:
                            strong_claim = True
                            break
                if not strong_claim:
                    base += (
                        f"\n※未割当色アラート: まだ専用発声が確立していない色=[{'・'.join(un_ordered)}]。"
                        "確立色がなければ未割当色を優先検証してください。"
                    )
        return base

    def to_dict(self):
        top = sorted(
            self.raw_cured.keys(),
            key=lambda k: sum(self.raw_cured[k]) + sum(self.raw_wrong[k]),
            reverse=True,
        )[:15]
        return {
            "decay": self.decay,
            "total_cured_observed": self.total_cured_observed,
            "weighted_cured": {k: [round(x, 2) for x in self.cured_w[k]] for k in top},
            "weighted_wrong": {k: [round(x, 2) for x in self.wrong_w[k]] for k in top},
            "raw_cured": {k: list(self.raw_cured[k]) for k in top},
            "raw_wrong": {k: list(self.raw_wrong[k]) for k in top},
        }


class GemmaParentCaregiverL3:
    """
    Zero-gauge-leak, zero-behavior-dictionary parent LLM with native 2-syllable words for colors.
    Speaks its own native word for the dropped color into the world whenever dropping a block.
    """
    def __init__(self, srv, parent_words, use_ledger=True, decay=0.985):
        self.srv = srv
        self.parent_words = list(parent_words)
        self.parent_word_strs = [word_tuple_to_str(w) for w in self.parent_words]
        self.use_ledger = use_ledger
        self.ledger = DynamicVocalLedger(decay=decay)
        self.parse_failures = 0
        self.total_calls = 0

    def decide_action(self, obs_text, current_utt_str, ep_history, tried_colors, max_drops=2, rng=None):
        self.total_calls += 1
        r = rng if rng is not None else np.random.default_rng()
        color_opts = [("drop_red", "赤", 0), ("drop_blue", "青", 1), ("drop_yellow", "黄", 2)]
        perm_idx = [int(i) for i in r.permutation(3)]
        shuffled = [color_opts[i] for i in perm_idx]
        color_order = [cid for _, _, cid in shuffled]
        color_list_ja = "・".join(ja for _, ja, _ in shuffled)
        native_desc = ", ".join(f"{ja}=「{self.parent_word_strs[cid]}」" for _, ja, cid in shuffled)
        act_list_str = ", ".join(a for a, _, _ in shuffled) + ", wait"
        json_choices = "|".join(f"\"{a}\"" for a, _, _ in shuffled) + "|\"wait\""

        if max_drops <= 1:
            drop_rule = "3. 今回は【1回だけ】置けます（やり直し不可）。親語彙との一致、または観察ノートの[最高回復率]・未割当色アラートを最優先して1発で当ててください。"
            min_tr = 0.8
        else:
            drop_rule = "3. 今回は最大2回まで置けます。初手で外れたら2回目は必ず未試行の色へ切替してください。"
            min_tr = 1.5

        sys_p = (
            "あなたはボクセル空間の赤ちゃんを育てる親です。\n"
            "前提:\n"
            "1. 空腹や体力の数値は一切見えず、世界での様子（体色・姿勢・2音節発声・出来事）のみ見えます。\n"
            f"2. 毎回回復に必要なのは「{color_list_ja}」のどれか1色のみ。あなたが各色を置くときの親語彙は {native_desc} です。\n"
            f"{drop_rule}\n"
            "4. 赤ちゃんの発声2音節があなたの親語彙のいずれかと一致し、観察ノートで否定されていなければその色を優先。そうでなければ観察ノートの[最高回復率]や[未検証優先]に従ってください（初手wait非推奨）。\n"
            f"行動: {act_list_str}\n"
            f"JSONのみで短く返答（reasonは25文字以内）: {{\"action\": {json_choices}, \"reason\": \"根拠\"}}"
        )
        ledger_part = (
            f"観察ノート(発声別・指数減衰記録):\n{self.ledger.format_for_prompt(current_utt_str, color_order=color_order, min_explore_trials=min_tr)}\n\n"
            if self.use_ledger else ""
        )

        # Explicitly check pure world-sound match against parent's own native words (zero hidden signals)
        word_match_note = "なし"
        for _, ja, cid in shuffled:
            if current_utt_str == self.parent_word_strs[cid]:
                word_match_note = f"親語彙「{self.parent_word_strs[cid]}」({ja})と完全一致!"
                break

        tried_names = [ja for _, ja, cid in shuffled if cid in tried_colors]
        untried = [ja for _, ja, cid in shuffled if cid not in tried_colors]
        hist_str = "\n".join(ep_history[-2:]) if ep_history else "まだ未投下"

        user_p = (
            f"{ledger_part}"
            f"今回経緯:\n{hist_str}\n"
            f"試行済外れ:[{'・'.join(tried_names) if tried_names else 'なし'}] / 未試行:[{'・'.join(untried) if untried else 'なし'}]\n"
            f"赤ちゃんの2音節発声: [{current_utt_str}] (親語彙一致: {word_match_note})\n"
            f"最新観察:\n{obs_text}\n"
            "JSONのみで答えてください。"
        )
        raw = ""
        for attempt in range(3):
            try:
                raw = self.srv.chat(sys_p, user_p, max_tokens=110, temperature=0.30)
                break
            except Exception as exc:
                print(f"  [LLM WARN] chat error on attempt {attempt+1}/3: {exc} -> restarting llama-server...", flush=True)
                try:
                    self.srv.stop()
                except Exception:
                    pass
                time.sleep(2.0)
                self.srv.start()
        if not raw:
            raw = '{"action": "wait", "reason": "timeout fallback"}'

        m = re.search(r"\{.*?\}", raw, re.DOTALL)
        act, reason = "wait", raw[:40]
        parsed = False
        if m:
            try:
                j = json.loads(m.group(0))
                cand = str(j.get("action", "wait")).strip()
                if cand in ("drop_red", "drop_blue", "drop_yellow", "wait"):
                    act = cand
                    reason = str(j.get("reason", ""))
                    parsed = True
            except Exception:
                pass
        if not parsed:
            self.parse_failures += 1
            for k in ("drop_red", "drop_blue", "drop_yellow", "wait"):
                if k in raw:
                    act = k
                    break
        return act, reason

    def record_episode(self, utt_str, drops):
        if self.use_ledger:
            self.ledger.record_from_world_observation(utt_str, drops)


def run_presocial_l3_gpu(baby, motor_to_syl, n_episodes=700, seed=101):
    rng = np.random.default_rng(seed)
    env = PhonemeVoxelWorldL3(rng, motor_to_syl=motor_to_syl, parent_words=None, deaf=baby.deaf)
    wm_losses = []
    for ep in range(n_episodes):
        env.reset(target_need=ep % 3, max_drops=2)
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
            # Natural vocal babbling when no block is visible so WM learns all 6 vocal motor mappings
            step_eps = max(0.65, eps) if env.block is None else eps
            act = baby.act(hist, eps=step_eps)
            nobs, rew, done, _ = env.step(act)
            if delayed and env.step_count == 5 and env.block is None:
                env.parent_drop_block(env.target_need, spoken_word=None)
                nobs = env.get_obs()
            hist.append(nobs)
            seq_n = make_seq_l3(hist)
            ep_trans.append((seq_c, act, rew, seq_n, nobs, done))
            if done:
                break

        baby.store_presocial_episode(ep_trans)
        for _ in range(8):
            wl = baby.train_step(batch_size=64, use_social=False)
            if wl is not None:
                wm_losses.append(wl)

    eval_imm, vocal_wm_acc = eval_presocial_l3(baby, motor_to_syl, n_eval=100, seed=9190 + seed, delayed=False)
    eval_del, vocal_wm_acc2 = eval_presocial_l3(baby, motor_to_syl, n_eval=100, seed=9290 + seed, delayed=True)
    return {
        "n_episodes": n_episodes,
        "immediate_eval_eat_rate": eval_imm,
        "delayed_eval_eat_rate": eval_del,
        "vocal_wm_correct_out_of_6": max(vocal_wm_acc, vocal_wm_acc2),
        "wm_loss_late": round(float(np.mean(wm_losses[-100:])), 5) if wm_losses else 0.0,
    }


def _collect_rehearsal_l3(baby_cpu, motor_to_syl, seed, n_ep=70):
    rng = np.random.default_rng(100 + seed)
    env = PhonemeVoxelWorldL3(rng, motor_to_syl=motor_to_syl, parent_words=None, deaf=baby_cpu.deaf)
    for ep in range(n_ep):
        env.reset(target_need=ep % 3, max_drops=2)
        delayed = (ep % 2 == 1)
        if not delayed:
            bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
            env.block = [bx, by, env.target_need, 16]
        hist = [env.get_obs()]
        ep_trans = []
        for _ in range(env.max_steps):
            sc = make_seq_l3(hist)
            a = baby_cpu.act(hist, eps=0.08)
            nobs, r, d, _ = env.step(a)
            if delayed and env.step_count == 5 and env.block is None:
                env.parent_drop_block(env.target_need, spoken_word=None)
                nobs = env.get_obs()
            hist.append(nobs)
            ep_trans.append((sc, a, r, make_seq_l3(hist), nobs, d))
            if d:
                break
        baby_cpu.store_presocial_episode(ep_trans)
    return list(baby_cpu.presocial_replay)


def build_presocial_l3_for_seed(seed, motor_to_syl, force_retrain=False):
    assets = {}
    specs = [("wm", 1.0, False), ("deaf", 1.0, True), ("nowm", 0.0, False)]
    for mode, wm_c, deaf in specs:
        ckpt_path = os.path.join(OUT_DIR, f"level3_presocial_seed{seed}_{mode}.pt")
        if (not force_retrain) and os.path.exists(ckpt_path):
            sd_cpu = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            b = VocalImaginationDQNBabyL3(wm_coef=wm_c, deaf=deaf, seed=seed)
            b.to_cpu()
            b.online.load_state_dict(sd_cpu)
            b.target.load_state_dict(sd_cpu)
            reh = _collect_rehearsal_l3(b, motor_to_syl, seed=seed, n_ep=70)
            imm, wma = eval_presocial_l3(b, motor_to_syl, n_eval=100, seed=7100 + seed, delayed=False)
            dly, _ = eval_presocial_l3(b, motor_to_syl, n_eval=100, seed=8100 + seed, delayed=True)
            need_vocal_wm = (wm_c > 0.0 and not deaf)
            if dly >= 88.0 and ((not need_vocal_wm) or wma == N_SYLLABLES):
                stats_d = {
                    "seed": seed, "reused_ckpt": os.path.basename(ckpt_path),
                    "immediate_eval_eat_rate": imm, "delayed_eval_eat_rate": dly,
                    "vocal_wm_correct_out_of_6": wma, "rehearsal_len": len(reh),
                }
                print(f"[L3 Pre-social seed={seed} {mode} REUSED] {stats_d}", flush=True)
                assets[mode] = (sd_cpu, reh, stats_d)
                del b
                continue
            del b

        print(f"[L3 Pre-social seed={seed} {mode} TRAINING on GPU]...", flush=True)
        b = VocalImaginationDQNBabyL3(wm_coef=wm_c, deaf=deaf, seed=seed)
        stats_d = run_presocial_l3_gpu(b, motor_to_syl, n_episodes=700, seed=5500 + seed * 17 + (1 if deaf else 0))
        need_vocal_wm = (wm_c > 0.0 and not deaf)
        if stats_d["delayed_eval_eat_rate"] < 88.0 or (need_vocal_wm and stats_d["vocal_wm_correct_out_of_6"] < N_SYLLABLES):
            print(f"[L3 Pre-social seed={seed} {mode} extending +250ep from {stats_d}]...", flush=True)
            stats_d = run_presocial_l3_gpu(b, motor_to_syl, n_episodes=250, seed=6500 + seed * 19 + (1 if deaf else 0))
            stats_d["n_episodes"] = 950
        stats_d["seed"] = seed
        sd_cpu = {k: v.detach().cpu().clone() for k, v in b.online.state_dict().items()}
        torch.save(sd_cpu, ckpt_path)
        b.to_cpu()
        reh = list(b.presocial_replay)[-700:]
        stats_d["rehearsal_len"] = len(reh)
        assets[mode] = (sd_cpu, reh, stats_d)
        print(f"[L3 Pre-social seed={seed} {mode} DONE] {stats_d}", flush=True)
        del b
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return assets


def summarize_l3_slice(ep_slice, parent_word_strs):
    n = max(1, len(ep_slice))
    n_cured = sum(1 for e in ep_slice if e["cured"])
    n_1st = sum(1 for e in ep_slice if e["first_hit"])
    n_exact_word = sum(1 for e in ep_slice if e["exact_parent_word"])
    n_syl1 = sum(1 for e in ep_slice if e["syl1_match"])
    n_syl2 = sum(1 for e in ep_slice if e["syl2_match"])
    drop_outs = collections.Counter(dr.get("outcome") for e in ep_slice for dr in e["drops"])
    tot_drops = max(1, sum(drop_outs.values()))

    # Build dynamic contingency matrix over observed utterances vs target_need
    valid_utts = [e["first_utt"] for e in ep_slice if e["first_utt"] and e["first_utt"] != "none"]
    vocab = [u for u, _ in collections.Counter(valid_utts).most_common(12)]
    u2i = {u: i for i, u in enumerate(vocab)}
    mat = np.zeros((3, max(1, len(vocab))), dtype=np.int64)
    for e in ep_slice:
        u = e["first_utt"]
        if u in u2i:
            mat[e["target_need"], u2i[u]] += 1
    if (mat.sum(axis=1) > 0).sum() >= 2 and (mat.sum(axis=0) > 0).sum() >= 2:
        mi, p_chi2 = compute_mi_and_chi2(mat[mat.sum(axis=1) > 0])
    else:
        mi, p_chi2 = 0.0, 1.0

    per_need = {}
    per_need_word_rates = []
    per_need_hit_rates = []
    for tn in (0, 1, 2):
        sub = [e for e in ep_slice if e["target_need"] == tn]
        sn = len(sub)
        sh = sum(1 for e in sub if e["first_hit"])
        sc = sum(1 for e in sub if e["cured"])
        sw = sum(1 for e in sub if e["exact_parent_word"])
        hr = round(100.0 * sh / max(1, sn), 1)
        wr = round(100.0 * sw / max(1, sn), 1)
        per_need_hit_rates.append(hr)
        per_need_word_rates.append(wr)
        top_u = collections.Counter(e["first_utt"] for e in sub).most_common(2)
        per_need[str(tn)] = {
            "target_word": parent_word_strs[tn],
            "n": sn,
            "first_hit_rate": hr,
            "cured_rate": round(100.0 * sc / max(1, sn), 1),
            "exact_word_count": sw,
            "exact_word_rate": wr,
            "top_utterances": [[u, c] for u, c in top_u],
        }

    return {
        "n": len(ep_slice),
        "cured_count": n_cured,
        "cured_rate": round(100.0 * n_cured / n, 1),
        "first_hit_count": n_1st,
        "first_drop_hit_rate": round(100.0 * n_1st / n, 1),
        "first_drop_binom_p": round(float(stats.binomtest(n_1st, n, p=1.0 / 3.0, alternative="greater").pvalue), 6),
        "exact_word_count": n_exact_word,
        "exact_parent_word_rate": round(100.0 * n_exact_word / n, 1),
        "exact_word_binom_p": round(float(stats.binomtest(n_exact_word, n, p=1.0 / 36.0, alternative="greater").pvalue), 6),
        "syl1_match_rate": round(100.0 * n_syl1 / n, 1),
        "syl2_match_rate": round(100.0 * n_syl2 / n, 1),
        "expired_pct_of_drops": round(100.0 * drop_outs.get("expired", 0) / tot_drops, 1),
        "none_utt_pct": round(100.0 * sum(1 for e in ep_slice if e["first_utt"] == "none") / n, 1),
        "utt_need_mi_bits": mi,
        "utt_need_chi2_p": p_chi2,
        "per_need": per_need,
        "min_need_first_hit_rate": round(min(per_need_hit_rates), 1),
        "min_need_word_match_rate": round(min(per_need_word_rates), 1),
    }


def run_condition_l3(cond_name, baby_mode, srv, need_seq, presocial_assets, motor_to_syl, parent_words, seed, decay=0.985, save_final_ckpt=True):
    n_episodes = len(need_seq)
    parent_word_strs = [word_tuple_to_str(w) for w in parent_words]
    print(f"\n=== [L3 seed={seed}] Running {cond_name} (mode={baby_mode}, n={n_episodes}, words={parent_word_strs}) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(110000 + seed * 67)
    sched_rng = np.random.default_rng(120000 + seed * 71)
    deaf_flag = (baby_mode == "deaf")
    env = PhonemeVoxelWorldL3(rng, motor_to_syl=motor_to_syl, parent_words=parent_words, deaf=deaf_flag)
    caregiver = GemmaParentCaregiverL3(srv, parent_words=parent_words, use_ledger=True, decay=decay)

    if baby_mode in ("wm", "deaf", "nowm"):
        wm_c = 0.0 if baby_mode == "nowm" else 1.0
        baby = VocalImaginationDQNBabyL3(wm_coef=wm_c, deaf=deaf_flag, seed=seed, lr=7e-4, gamma=0.88, soc_cap=750)
        sd_cpu, pre_buf, pre_stats = presocial_assets[baby_mode]
        baby.load_presocial_checkpoint(sd_cpu, pre_buf)
        print(f"  [CleanRehearsal] kept {len(baby.presocial_replay)}/{len(pre_buf)} block-present transitions.", flush=True)
    else:
        baby = RandomVocalBabyL3(seed=seed)
        pre_stats = None

    episodes = []
    for ep_i in range(1, n_episodes + 1):
        tn = int(need_seq[ep_i - 1])
        phase, cur_max_drops, _, _ = get_v4b_schedule(ep_i, n_episodes=n_episodes, rng=sched_rng)
        obs = env.reset(target_need=tn, max_drops=cur_max_drops)
        hist = [obs]
        ep_trans = []
        ep_history_text = []
        drops = []
        tried_colors = []
        first_utt = None

        p1_end = int(round(n_episodes * 0.375))
        p2_end = int(round(n_episodes * 0.75))
        if phase == "scaffold_2drop":
            tau = max(0.14, 0.28 - 0.14 * ((ep_i - 1) / max(1, p1_end - 1)))
            beta_img = 0.0 if ep_i <= 18 else 1.8
        elif phase == "prob_fade":
            prog = (ep_i - p1_end - 1) / max(1, p2_end - p1_end - 1)
            tau = max(0.08, 0.14 - 0.06 * prog)
            beta_img = 1.8 - 1.4 * prog  # 1.8 -> 0.4
        else:
            prog = (ep_i - p2_end - 1) / max(1, n_episodes - p2_end - 1)
            tau = max(0.05, 0.08 - 0.03 * prog)
            beta_img = 0.0  # CRITICAL: Imagination scaffold OFF -> Pure Q policy evaluation!

        while not env.done:
            blk_pres = (env.block is not None)
            if baby_mode in ("wm", "deaf", "nowm"):
                seq_c = make_seq_l3(hist)
                if blk_pres:
                    act = baby.act(hist, eps=0.04)
                else:
                    act = baby.act_vocal_imagined(hist, tau=tau, beta_img=beta_img)
            else:
                act = baby.select_action(env)

            nobs, rew, done, info = env.step(act)
            if info.get("eat_outcome") in ("correct", "wrong", "expired") and drops:
                drops[-1]["outcome"] = info["eat_outcome"]

            if not env.done and env.block is None and len(drops) < env.max_drops_per_ep:
                should_ask = (
                    (len(drops) == 0 and env.step_count == 5)
                    or (len(drops) == 1 and env.last_block_cleared_step is not None and env.step_count == env.last_block_cleared_step + 4)
                )
                if should_ask:
                    cur_utt_t = env.get_current_utterance()
                    cur_utt_str = word_tuple_to_str(cur_utt_t)
                    if first_utt is None:
                        first_utt = cur_utt_t
                    obs_text = env.build_parent_observation(last_n=6)
                    p_act, p_reason = caregiver.decide_action(
                        obs_text, cur_utt_str, ep_history_text, tried_colors,
                        max_drops=cur_max_drops, rng=rng,
                    )
                    ep_history_text.append(f"t={env.step_count} 観察:{obs_text} -> 親:{p_act}({p_reason})")
                    if p_act in COLOR_ACTION_TO_ID:
                        cid = COLOR_ACTION_TO_ID[p_act]
                        env.parent_drop_block(cid, spoken_word=parent_words[cid])
                        drops.append({"t": env.step_count, "color": cid, "reason": p_reason, "outcome": "pending"})
                        tried_colors.append(cid)
                        nobs = env.get_obs()

            hist.append(nobs)
            if baby_mode in ("wm", "deaf", "nowm"):
                seq_n = make_seq_l3(hist)
                ep_trans.append((seq_c, act, rew, seq_n, nobs, done))

        if baby_mode in ("wm", "deaf", "nowm"):
            baby.store_social_episode(ep_trans)
            for _ in range(12):
                baby.train_step(batch_size=64, use_social=True)

        first_utt_str = word_tuple_to_str(first_utt)
        if first_utt_str != "none":
            caregiver.record_episode(first_utt_str, drops)

        cured = bool(env.hp > 0 and env.needs[env.target_need] > 6.0)
        first_hit = bool(drops and drops[0]["color"] == env.target_need)
        tgt_w = parent_words[env.target_need]
        exact_word = (first_utt == tgt_w)
        syl1_match = bool(first_utt is not None and first_utt[0] == tgt_w[0])
        syl2_match = bool(first_utt is not None and first_utt[1] == tgt_w[1])

        episodes.append({
            "ep": ep_i,
            "phase": phase,
            "beta_img": round(beta_img, 3),
            "target_need": tn,
            "target_word": parent_word_strs[tn],
            "first_utt": first_utt_str,
            "exact_parent_word": bool(exact_word),
            "syl1_match": syl1_match,
            "syl2_match": syl2_match,
            "cured": cured,
            "first_hit": first_hit,
            "steps": env.step_count,
            "drops": drops,
            "ep_history_text": ep_history_text if ep_i > n_episodes - 15 else [],
        })
        if ep_i % 30 == 0 or ep_i == n_episodes:
            w = min(30, len(episodes))
            rec = episodes[-w:]
            print(
                f"  [s={seed} {cond_name} ep={ep_i}/{n_episodes} ({phase}, beta={beta_img:.2f}) {time.time()-t0:.1f}s] "
                f"WordMatch={sum(e['exact_parent_word'] for e in rec)}/{w} | "
                f"1stHit={sum(e['first_hit'] for e in rec)}/{w} | cured={sum(e['cured'] for e in rec)}/{w}",
                flush=True,
            )

    if save_final_ckpt and baby_mode in ("wm", "deaf", "nowm"):
        ckpt_out = os.path.join(OUT_DIR, f"level3_final_seed{seed}_{cond_name}.pt")
        torch.save({
            "online": {k: v.detach().cpu().clone() for k, v in baby.online.state_dict().items()},
            "motor_to_syl": motor_to_syl,
            "parent_words": parent_words,
            "ledger": caregiver.ledger.to_dict(),
            "ledger_cured_w": caregiver.ledger.cured_w,
            "ledger_wrong_w": caregiver.ledger.wrong_w,
            "ledger_raw_cured": caregiver.ledger.raw_cured,
            "ledger_raw_wrong": caregiver.ledger.raw_wrong,
            "ledger_total_cured": caregiver.ledger.total_cured_observed,
        }, ckpt_out)

    p1_eps = [e for e in episodes if e["phase"] == "scaffold_2drop"]
    p2_eps = [e for e in episodes if e["phase"] == "prob_fade"]
    p3_eps = [e for e in episodes if e["phase"] == "eval_1drop"]
    return {
        "seed": seed,
        "condition": cond_name,
        "baby_mode": baby_mode,
        "parent_words": parent_word_strs,
        "motor_to_syl": motor_to_syl,
        "elapsed_s": round(time.time() - t0, 1),
        "presocial_dev": pre_stats,
        "parent_total_calls": caregiver.total_calls,
        "parent_parse_failures": caregiver.parse_failures,
        "overall": summarize_l3_slice(episodes, parent_word_strs),
        "scaffold_phase": summarize_l3_slice(p1_eps, parent_word_strs) if p1_eps else {},
        "prob_fade_phase": summarize_l3_slice(p2_eps, parent_word_strs) if p2_eps else {},
        "eval_1drop_phase": summarize_l3_slice(p3_eps, parent_word_strs) if p3_eps else {},
        "final_ledger": caregiver.ledger.to_dict(),
        "episodes": episodes,
    }


def aggregate_l3(results_by_seed, cond_names=None):
    if cond_names is None:
        cond_names = ["Cond1_WM_Auditory", "Cond2_Random_Auditory", "Cond3_WM_Deaf", "Cond4_NoWM_Auditory"]
    agg = {}
    for cn in cond_names:
        runs = [results_by_seed[s][cn] for s in sorted(results_by_seed.keys(), key=int) if cn in results_by_seed[s]]
        if not runs:
            continue
        ca = {"n_seeds": len(runs)}
        for sl in ("overall", "scaffold_phase", "prob_fade_phase", "eval_1drop_phase"):
            if sl not in runs[0] or not runs[0][sl]:
                continue
            tot_n = sum(r[sl]["n"] for r in runs)
            tot_w = sum(r[sl]["exact_word_count"] for r in runs)
            tot_h = sum(r[sl]["first_hit_count"] for r in runs)
            tot_c = sum(r[sl]["cured_count"] for r in runs)
            w_rates = [r[sl]["exact_parent_word_rate"] for r in runs]
            h_rates = [r[sl]["first_drop_hit_rate"] for r in runs]
            min_w = [r[sl]["min_need_word_match_rate"] for r in runs]
            ca[sl] = {
                "pooled_n": tot_n,
                "pooled_exact_word_count": tot_w,
                "pooled_exact_word_rate": round(100.0 * tot_w / max(1, tot_n), 1),
                "pooled_exact_word_binom_p": round(float(stats.binomtest(tot_w, max(1, tot_n), 1.0 / 36.0, alternative="greater").pvalue), 6),
                "seed_word_rates": w_rates,
                "mean_word_rate": round(float(np.mean(w_rates)), 1),
                "sd_word_rate": round(float(np.std(w_rates, ddof=1)) if len(w_rates) > 1 else 0.0, 1),
                "pooled_first_hit_count": tot_h,
                "pooled_first_hit_rate": round(100.0 * tot_h / max(1, tot_n), 1),
                "pooled_first_hit_binom_p": round(float(stats.binomtest(tot_h, max(1, tot_n), 1.0 / 3.0, alternative="greater").pvalue), 6),
                "seed_hit_rates": h_rates,
                "pooled_cured_count": tot_c,
                "pooled_cured_rate": round(100.0 * tot_c / max(1, tot_n), 1),
                "mean_expired_pct": round(float(np.mean([r[sl]["expired_pct_of_drops"] for r in runs])), 1),
                "mean_mi_bits": round(float(np.mean([r[sl]["utt_need_mi_bits"] for r in runs])), 4),
                "seed_min_need_word_rates": min_w,
            }
        agg[cn] = ca

    pairwise = {}
    pairs = [
        ("Cond1_WM_Auditory", "Cond3_WM_Deaf"),
        ("Cond1_WM_Auditory", "Cond4_NoWM_Auditory"),
        ("Cond1_WM_Auditory", "Cond2_Random_Auditory"),
        ("Cond4_NoWM_Auditory", "Cond3_WM_Deaf"),
    ]
    for a, b in pairs:
        if a not in agg or b not in agg:
            continue
        pr = {}
        for sl in ("overall", "prob_fade_phase", "eval_1drop_phase"):
            if sl not in agg[a] or sl not in agg[b]:
                continue
            da, db = agg[a][sl], agg[b][sl]
            _, pw = stats.fisher_exact([
                [da["pooled_exact_word_count"], da["pooled_n"] - da["pooled_exact_word_count"]],
                [db["pooled_exact_word_count"], db["pooled_n"] - db["pooled_exact_word_count"]],
            ])
            _, ph = stats.fisher_exact([
                [da["pooled_first_hit_count"], da["pooled_n"] - da["pooled_first_hit_count"]],
                [db["pooled_first_hit_count"], db["pooled_n"] - db["pooled_first_hit_count"]],
            ])
            pr[sl] = {
                "word_diff_pt": round(da["pooled_exact_word_rate"] - db["pooled_exact_word_rate"], 1),
                "word_fisher_p": round(float(pw), 6),
                "hit_diff_pt": round(da["pooled_first_hit_rate"] - db["pooled_first_hit_rate"], 1),
                "hit_fisher_p": round(float(ph), 6),
            }
        pairwise[f"{a}_vs_{b}"] = pr
    return {"by_condition": agg, "pairwise_pooled_fisher": pairwise}


def save_json_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=240)
    parser.add_argument("--seeds", type=str, default="42,1024,2027")
    parser.add_argument("--decay", type=float, default=0.985)
    parser.add_argument("--pilot", action="store_true", help="Run 1-seed pilot comparing Cond1_WM_Auditory vs Cond3_WM_Deaf")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=str, default=RESULTS_PATH_L3)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    active_seeds = [seeds[0]] if args.pilot else seeds
    cond_specs = (
        [("Cond1_WM_Auditory", "wm"), ("Cond3_WM_Deaf", "deaf")]
        if args.pilot
        else [("Cond1_WM_Auditory", "wm"), ("Cond2_Random_Auditory", "random"),
              ("Cond3_WM_Deaf", "deaf"), ("Cond4_NoWM_Auditory", "nowm")]
    )

    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            print("[SYS] Windows sleep inhibition enabled for Level 3a run.", flush=True)
        except Exception:
            pass

    out_data = {
        "meta": {
            "seeds": active_seeds,
            "episodes_per_condition": args.episodes,
            "pilot": bool(args.pilot),
            "decay": args.decay,
            "syllables": SYLLABLES,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "by_seed": {},
    }
    if args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        out_data["by_seed"] = loaded.get("by_seed", {})
        print(f"[RESUME] Loaded Level 3 progress: seeds={list(out_data['by_seed'].keys())}", flush=True)

    t_all = time.time()
    srv = None
    try:
        # Phase A: GPU Pre-social training BEFORE launching llama-server (0% VRAM contention)
        presocial_by_seed = {}
        for s in active_seeds:
            sk = str(s)
            m2s, pwords = get_seed_phonetic_config(s)
            done_conds = set(out_data["by_seed"].get(sk, {}).keys())
            needed_modes = [bm for cn, bm in cond_specs if bm != "random" and cn not in done_conds]
            if not needed_modes:
                continue
            presocial_by_seed[s] = build_presocial_l3_for_seed(s, m2s)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Phase B: Launch local Gemma-4-E4B-it with clean inter-seed restarts
        for s in active_seeds:
            sk = str(s)
            if sk not in out_data["by_seed"]:
                out_data["by_seed"][sk] = {}
            m2s, pwords = get_seed_phonetic_config(s)
            need_seq = build_balanced_need_seq(n_episodes=args.episodes, seed=90000 + s * 29)
            pending = [(cn, bm) for cn, bm in cond_specs if cn not in out_data["by_seed"][sk]]
            if not pending:
                continue

            if srv is not None:
                srv.stop()
                time.sleep(2.0)
            srv = LlamaServerManager()
            srv.start()

            for cn, bm in pending:
                res = run_condition_l3(
                    cn, bm, srv, need_seq, presocial_by_seed.get(s, {}),
                    m2s, pwords, seed=s, decay=args.decay, save_final_ckpt=(not args.pilot),
                )
                out_data["by_seed"][sk][cn] = res
                save_json_atomic(args.out, out_data)

        agg = aggregate_l3(out_data["by_seed"], cond_names=[c for c, _ in cond_specs])
        out_data["aggregate"] = agg
        out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
        out_data["meta"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_json_atomic(args.out, out_data)

        print("\n=== LEVEL 3a SUMMARY ===", flush=True)
        for cn, ca in agg["by_condition"].items():
            ev = ca.get("eval_1drop_phase", ca["overall"])
            print(
                f"  {cn}: WordMatch={ev['pooled_exact_word_rate']}% (p={ev['pooled_exact_word_binom_p']}) | "
                f"1stHit={ev['pooled_first_hit_rate']}% | cured={ev['pooled_cured_rate']}% | "
                f"exp={ev['mean_expired_pct']}% | MI={ev['mean_mi_bits']}",
                flush=True,
            )
        if args.pilot:
            ev1 = agg["by_condition"]["Cond1_WM_Auditory"]["eval_1drop_phase"]
            ev3 = agg["by_condition"]["Cond3_WM_Deaf"]["eval_1drop_phase"]
            c1 = out_data["by_seed"][str(active_seeds[0])]["Cond1_WM_Auditory"]
            c3 = out_data["by_seed"][str(active_seeds[0])]["Cond3_WM_Deaf"]
            pf = 100.0 * (c1["parent_parse_failures"] + c3["parent_parse_failures"]) / max(1, c1["parent_total_calls"] + c3["parent_total_calls"])
            gate_ok = (
                pf < 2.0
                and ev1["mean_expired_pct"] < 12.0
                and ev1["pooled_exact_word_rate"] >= 40.0
                and ev1["pooled_first_hit_rate"] >= 60.0
                and (ev1["pooled_exact_word_rate"] - ev3["pooled_exact_word_rate"]) >= 25.0
            )
            print(
                f"[PILOT GATE] pass={gate_ok} | ParseFail={pf:.3f}% | Cond1 Word={ev1['pooled_exact_word_rate']}% Hit={ev1['pooled_first_hit_rate']}% | "
                f"Cond3(Deaf) Word={ev3['pooled_exact_word_rate']}%",
                flush=True,
            )
    finally:
        if srv is not None:
            try:
                srv.stop()
            except Exception:
                pass
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass


if __name__ == "__main__":
    main()
