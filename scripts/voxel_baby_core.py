"""
Shared decor-free 5x5 embodied voxel environment base, scratch Causal Transformer baby
classes, baselines, and statistical helpers used across Level 1 v4/v5 -> Level 3c.
"""
import collections
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

N_ACTIONS = 8
ACTION_NAMES = ["N", "S", "W", "E", "Jump", "Crouch", "Sound_Low", "Sound_High"]
COLOR_NAMES_JA = {0: "赤", 1: "青", 2: "黄"}
COLOR_ACTION_TO_ID = {"drop_red": 0, "drop_blue": 1, "drop_yellow": 2}

OBS_DIM = 72 + 4 + 5  # 81
OBS_DIM_V2 = 200 + 4 + 5  # 209
SEQ_LEN = 8


class EmbodiedVoxelWorldBase:
    """
    Decor-free, zero-dictionary, gauge-hidden 5x5 voxel world base:
      - No colored decor objects anywhere on walls or floor.
      - Wrong block contact causes immediate visible frailty (hp -= 3.5) with ZERO negative
        extrinsic penalty; only recovery yields +3.0 while physical death stays visible (hp == 0).
      - Physical frailty signs are byte-identical across all 3 needs under identical actions.
    """

    def __init__(self, rng):
        self.rng = rng
        self.W, self.H = 5, 5
        self.max_steps = 24
        self.max_drops_per_ep = 2
        self.reset(target_need=0)

    def reset(self, target_need=None):
        if target_need is None:
            self.target_need = int(self.rng.integers(0, 3))
        else:
            self.target_need = int(target_need)

        self.max_steps = 24
        self.max_drops_per_ep = 2
        self.needs = [18.0, 18.0, 18.0]
        self.needs[self.target_need] = 4.2
        self.hp = 14.0

        self.x = int(self.rng.integers(1, 4))
        self.y = int(self.rng.integers(2, 4))
        self.last_sound = 0  # 0:none, 1:low, 2:high
        self.last_posture_act = "none"
        self.block = None  # [bx, by, color_id, ttl]
        self.step_count = 0
        self.done = False
        self.survived = False
        self.chunk_log = []
        self.world_events = []
        self.last_block_cleared_step = None
        return self.get_obs()

    def get_physical_signs(self):
        """Shared physical frailty signs across ALL 3 needs (NO need-type or numeric gauge leakage)."""
        min_need = min(self.needs)
        if self.hp >= 12.0:
            posture = "落ち着きなく動いている" if min_need < 3.6 else "立っている"
            return {
                "body_color": "明るい白",
                "posture": posture,
                "move_fail_prob": 0.0,
                "voice": "はっきり",
            }
        elif self.hp >= 7.0:
            return {
                "body_color": "薄い灰色",
                "posture": "ときどきよろける",
                "move_fail_prob": 0.10,
                "voice": "少しかすれた",
            }
        elif self.hp >= 3.0:
            return {
                "body_color": "くすんだ灰色",
                "posture": "低くうずくまりがち",
                "move_fail_prob": 0.25,
                "voice": "弱々しい",
            }
        else:
            return {
                "body_color": "濃い灰褐色",
                "posture": "ぐったり横たわっている",
                "move_fail_prob": 0.50,
                "voice": "かすかな",
            }

    def parent_drop_block(self, color_id):
        """Parent places a colored block into the 5x5 world (strictly world-mediated)."""
        if self.done:
            return False
        candidates = [(2, 2), (2, 3), (1, 2), (3, 2), (2, 1)]
        bx, by = 2, 2
        for cx, cy in candidates:
            if (cx, cy) != (self.x, self.y):
                bx, by = cx, cy
                break
        self.block = [bx, by, int(color_id), 10]
        self.world_events.append(f"親が{COLOR_NAMES_JA[int(color_id)]}ブロックを({bx},{by})に置いた")
        return True

    def get_obs(self):
        """Decor-free full 5x5 visual observation (OBS_DIM_V2 = 209; decor channel [3] is always 0.0)."""
        grid = np.zeros((self.H, self.W, 8), dtype=np.float32)
        grid[0, :, 0] = 1.0  # North wall only
        grid[self.y, self.x, 1] = 1.0
        if self.block is not None:
            bx, by, bc, _ = self.block
            grid[by, bx, 2] = 1.0
            grid[by, bx, 4 + bc] = 1.0
        flat = grid.reshape(-1)
        internal = np.array(
            [
                self.needs[0] / 20.0,
                self.needs[1] / 20.0,
                self.needs[2] / 20.0,
                self.hp / 20.0,
                float(self.last_sound == 1),
                float(self.last_sound == 2),
                float(self.last_posture_act == "jump"),
                float(self.last_posture_act == "crouch"),
                self.step_count / float(self.max_steps),
            ],
            dtype=np.float32,
        )
        return np.concatenate([flat, internal], axis=0)

    def step(self, action):
        if self.done:
            return self.get_obs(), 0.0, True, {"eat_outcome": None}

        self.step_count += 1
        reward = 0.01
        eat_outcome = None

        if self.block is not None:
            self.block[3] -= 1
            if self.block[3] <= 0:
                self.world_events.append(
                    f"置かれた{COLOR_NAMES_JA[self.block[2]]}ブロックに近づかないまま時間切れで消えた"
                )
                self.block = None
                self.last_block_cleared_step = self.step_count
                eat_outcome = "expired"

        signs = self.get_physical_signs()
        fail_p = signs["move_fail_prob"]

        moved = False
        jumped = False
        crouched = False
        sound_out = 0

        if action in (0, 1, 2, 3):
            if self.rng.random() >= fail_p:
                nx, ny = self.x, self.y
                if action == 0:
                    ny -= 1
                elif action == 1:
                    ny += 1
                elif action == 2:
                    nx -= 1
                elif action == 3:
                    nx += 1
                if 0 <= nx < self.W and 1 <= ny < self.H:
                    if (nx, ny) != (self.x, self.y):
                        moved = True
                    self.x, self.y = nx, ny
        elif action == 4:
            if self.rng.random() >= fail_p * 0.8:
                jumped = True
                self.last_posture_act = "jump"
        elif action == 5:
            crouched = True
            self.last_posture_act = "crouch"
        elif action == 6:
            sound_out = 1
        elif action == 7:
            sound_out = 2

        self.last_sound = sound_out

        if self.block is not None:
            dist = abs(self.x - self.block[0]) + abs(self.y - self.block[1])
            if dist <= 1:
                bcolor = self.block[2]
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
                    # Zero extrinsic negative penalty (prevents block avoidance); visible frailty only.
                    self.hp = max(0.0, self.hp - 3.5)
                    eat_outcome = "wrong"
                    self.last_block_cleared_step = self.step_count
                    self.world_events.append(
                        f"ドロップされた{COLOR_NAMES_JA[bcolor]}ブロックに触れたが回復せず、体色が悪化して衰弱が進んでいる"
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

        self.chunk_log.append(
            {
                "step": self.step_count,
                "x": self.x,
                "y": self.y,
                "moved": moved,
                "jumped": jumped,
                "crouched": crouched,
                "sound": sound_out,
            }
        )
        return self.get_obs(), reward, self.done, {"eat_outcome": eat_outcome}


class EmptyTransformerNet(nn.Module):
    """Zero-pretraining 2-layer causal Transformer + single-step forward World Model."""

    def __init__(self, obs_dim=OBS_DIM, n_actions=N_ACTIONS, d_model=64, seq_len=SEQ_LEN):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=128,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.q_head = nn.Linear(d_model, n_actions)
        self.wm_head = nn.Sequential(
            nn.Linear(d_model + n_actions, d_model),
            nn.GELU(),
            nn.Linear(d_model, obs_dim),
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
        a_oh = F.one_hot(act_idx, N_ACTIONS).float()
        return self.wm_head(torch.cat([z, a_oh], dim=-1))


def make_seq(hist):
    """Build fixed SEQ_LEN context sequence with front-padding if needed."""
    seq = np.stack(hist[-SEQ_LEN:], axis=0)
    if len(seq) < SEQ_LEN:
        pad = np.repeat(seq[:1], SEQ_LEN - len(seq), axis=0)
        seq = np.concatenate([pad, seq], axis=0)
    return seq.astype(np.float32)


class EmptyTransformerBabyV2:
    """
    2-layer Causal Transformer + World Model:
      - Separated buffers (social_replay + presocial_replay)
      - 0.5*TD + 0.5*MC hybrid Q-learning updates
    """

    def __init__(self, wm_coef=1.0, seed=42, lr=1e-3, pre_cap=12000, soc_cap=8000, device=None):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.wm_coef = wm_coef
        self.gamma = 0.95
        self.online = EmptyTransformerNet(obs_dim=OBS_DIM_V2).to(self.device)
        self.target = EmptyTransformerNet(obs_dim=OBS_DIM_V2).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.opt = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.presocial_replay = collections.deque(maxlen=pre_cap)
        self.social_replay = collections.deque(maxlen=soc_cap)

    def to_cpu(self):
        self.device = torch.device("cpu")
        self.online.to(self.device)
        self.target.to(self.device)
        for state in self.opt.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_presocial_checkpoint(self, state_dict_cpu, presocial_buffer_copy):
        self.online.load_state_dict(copy.deepcopy(state_dict_cpu))
        self.target.load_state_dict(copy.deepcopy(state_dict_cpu))
        self.presocial_replay = collections.deque(
            presocial_buffer_copy, maxlen=self.presocial_replay.maxlen
        )
        self.social_replay.clear()
        self.to_cpu()
        self.opt = torch.optim.Adam(self.online.parameters(), lr=8e-4)

    def act(self, obs_hist, eps=0.10):
        if self.rng.random() < eps:
            return int(self.rng.integers(0, N_ACTIONS))
        seq = make_seq(obs_hist)
        with torch.no_grad():
            t = torch.from_numpy(seq).to(self.device).unsqueeze(0)
            q, _ = self.online(t)
            return int(torch.argmax(q, dim=-1).item())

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
                curiosities = [min(0.15, 0.03 * float(m)) for m in mses]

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

    def train_step(self, batch_size=64, use_social=False):
        if not use_social:
            if len(self.presocial_replay) < batch_size:
                return None
            idxs = self.rng.choice(len(self.presocial_replay), size=batch_size, replace=False)
            batch = [self.presocial_replay[i] for i in idxs]
        else:
            n_soc = min(len(self.social_replay), int(batch_size * 0.80))
            n_pre = batch_size - n_soc
            if n_soc == 0 or len(self.presocial_replay) < n_pre:
                return None
            soc_idxs = self.rng.choice(
                len(self.social_replay), size=n_soc, replace=(len(self.social_replay) < n_soc)
            )
            pre_idxs = self.rng.choice(len(self.presocial_replay), size=n_pre, replace=False)
            batch = [self.social_replay[i] for i in soc_idxs] + [
                self.presocial_replay[i] for i in pre_idxs
            ]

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
            hybrid_target = 0.5 * td_target + 0.5 * mc_ret

        loss_q = F.smooth_l1_loss(q_val, hybrid_target)
        if self.wm_coef > 0.0:
            pred_obs = self.online.predict_next(z, acts)
            loss_wm = F.mse_loss(pred_obs, obs_nxt)
        else:
            loss_wm = torch.tensor(0.0, device=self.device)

        loss = loss_q + self.wm_coef * loss_wm
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 1.0)
        self.opt.step()

        with torch.no_grad():
            for tp, op in zip(self.target.parameters(), self.online.parameters()):
                tp.data.mul_(0.95).add_(0.05 * op.data)
        return float(loss_wm.item())


class EmptyTransformerBabyV3(EmptyTransformerBabyV2):
    """Stronger temporal discounting (gamma=0.88) + 50% social / 50% pre-social replay mix."""

    def __init__(self, wm_coef=1.0, seed=42, lr=5e-4, gamma=0.88, device=None):
        super().__init__(wm_coef=wm_coef, seed=seed, lr=lr, device=device)
        self.gamma = gamma

    def train_step(self, batch_size=64, use_social=False):
        if not use_social:
            return super().train_step(batch_size=batch_size, use_social=False)
        n_soc = min(len(self.social_replay), batch_size // 2)
        n_pre = batch_size - n_soc
        if n_soc == 0 or len(self.presocial_replay) < n_pre:
            return None
        soc_idxs = self.rng.choice(
            len(self.social_replay), size=n_soc, replace=(len(self.social_replay) < n_soc)
        )
        pre_idxs = self.rng.choice(len(self.presocial_replay), size=n_pre, replace=False)
        batch = [self.social_replay[i] for i in soc_idxs] + [
            self.presocial_replay[i] for i in pre_idxs
        ]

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
            hybrid_target = 0.5 * td_target + 0.5 * mc_ret

        loss_q = F.smooth_l1_loss(q_val, hybrid_target)
        if self.wm_coef > 0.0:
            pred_obs = self.online.predict_next(z, acts)
            loss_wm = F.mse_loss(pred_obs, obs_nxt)
        else:
            loss_wm = torch.tensor(0.0, device=self.device)

        loss = loss_q + self.wm_coef * loss_wm
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 1.0)
        self.opt.step()

        with torch.no_grad():
            for tp, op in zip(self.target.parameters(), self.online.parameters()):
                tp.data.mul_(0.95).add_(0.05 * op.data)
        return float(loss_wm.item())


class RandomSignalBaby:
    """
    Baseline against Parent Confabulation:
    Acts uniformly randomly over all 8 actions when NO block is present,
    but walks toward and eats a dropped block when one exists.
    """

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def select_action(self, env):
        if env.block is None:
            return int(self.rng.integers(0, N_ACTIONS))
        bx, by, _, _ = env.block
        dx, dy = bx - env.x, by - env.y
        if abs(dx) + abs(dy) <= 1:
            return 5
        if abs(dx) >= abs(dy):
            return 3 if dx > 0 else 2
        return 1 if dy > 0 else 0


def build_balanced_need_seq(n_episodes=120, seed=2026):
    """Returns a sequence of n_episodes needs formed by shuffled [0, 1, 2] triplets."""
    assert n_episodes % 3 == 0, "n_episodes must be a multiple of 3"
    rng = np.random.default_rng(seed)
    seq = []
    for _ in range(n_episodes // 3):
        perm = rng.permutation(3).tolist()
        seq.extend([int(x) for x in perm])
    return seq


def calc_color_entropy_bits(counts_dict):
    tot = sum(counts_dict.values())
    if tot == 0:
        return 0.0
    ent = 0.0
    for c in (0, 1, 2):
        n = counts_dict.get(c, 0)
        if n > 0:
            p = n / tot
            ent -= p * math.log2(p)
    return round(float(ent), 4)


def compute_mi_and_chi2(mat):
    tot = mat.sum()
    if tot == 0:
        return 0.0, 1.0
    p_xy = mat / tot
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    mi = 0.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if p_xy[i, j] > 0:
                mi += float(p_xy[i, j] * math.log2(p_xy[i, j] / (p_x[i, 0] * p_y[0, j])))
    nz = mat.sum(axis=0) > 0
    if nz.sum() >= 2:
        _, p_val, _, _ = stats.chi2_contingency(mat[:, nz])
    else:
        p_val = 1.0
    return round(mi, 4), round(float(p_val), 4)
