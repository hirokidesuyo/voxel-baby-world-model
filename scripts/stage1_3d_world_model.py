"""
STAGE 1: True 3D Voxel World (5x5x3) + Sensory-Motor World Model (PyTorch CUDA)
  - Minimal 2-sound vocal channel ("ピッ", "ウー") + bidirectional unified auditory slot (ready for Stage 2-4)
  - ZERO language rewards: pure homeostasis (hunger/thirst/warmth/hp) + 1-step raw 3D sensory prediction
  - Genuine 3D features:
      * 5x5x3 voxel grid (x=0..4, y=0..4, z=0..2)
      * Gravity + Jump/Climb onto elevated z=1 platform/shelf
      * Occluding center pillar (2,2,z=0..1) + real 3D line-of-sight occlusion masking in 3x3x3 ego-vision
  - Scientific Probes (World Model vs Pure RL vs Untrained):
      1. 3D Survival & Emergent Signal MI (with ZERO language reward)
      2. Multi-channel 3D Prediction Error (3D RGB, Gravity/Pos, Interoception, Audio)
      3. Object Permanence Linear Probe (decoding hidden block color while OCCLUDED behind wall!)
      4. 3D Latent Disentanglement Probes (Height z, XY Pos, Lowest Need, Block Color)
"""
import sys
import time
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")

# Voxel types
V_EMPTY = 0
V_WALL = 1      # solid wall / occluding pillar
V_STEP = 2      # climbable z=0 solid block (baby can stand on top at z=1)
V_RED = 3       # food (hunger)
V_BLUE = 4      # water (thirst)
V_YELLOW = 5    # warmth

VOXEL_RGB = np.array([
    [0.08, 0.08, 0.10],  # 0: empty air
    [0.42, 0.42, 0.45],  # 1: wall / pillar
    [0.58, 0.45, 0.30],  # 2: wooden step / shelf support
    [0.95, 0.15, 0.15],  # 3: red
    [0.15, 0.35, 0.95],  # 4: blue
    [0.95, 0.85, 0.15],  # 5: yellow
], dtype=np.float32)
OCCLUDED_RGB = np.array([0.0, 0.0, 0.0], dtype=np.float32)

N_ACTIONS = 9  # 0:N, 1:S, 2:W, 3:E, 4:Jump/Climb, 5:Eat, 6:Stay, 7:Pi, 8:Uu
N_AUD = 3      # 0:silence, 1:Pi, 2:Uu
OBS_DIM = 81 + 4 + 4 + 3  # 92-dim raw 3D multimodal sensory input


class Voxel3DWorld:
    """
    True 5x5x3 Voxel World:
      - Solid occluding pillar at (2, 2, z=0) and (2, 2, z=1) -> blocks line-of-sight!
      - Climbable wooden step at (1, 1, z=0) and shelf base at (2, 0, z=0) -> baby can climb to z=1!
      - Supply spots:
          * Floor spot: (3, 1, z=0)
          * Elevated shelf spot: (2, 0, z=1) (requires climbing onto z=1 via step/jump!)
      - Gravity: if z > 0 and cell below (x, y, z-1) is air, baby falls down by 1.
    """
    def __init__(self, rng):
        self.rng = rng
        self.GX, self.GY, self.GZ = 5, 5, 3
        self.static_grid = np.zeros((self.GX, self.GY, self.GZ), dtype=np.int32)
        # Central occluding pillar (blocks vision across center of room!)
        self.static_grid[2, 2, 0] = V_WALL
        self.static_grid[2, 2, 1] = V_WALL
        # Climbable step + elevated shelf base (standing on top puts baby at z=1)
        self.static_grid[1, 0, 0] = V_STEP
        self.static_grid[2, 0, 0] = V_STEP
        self.reset()

    def reset(self):
        # Start on floor in south half so baby moves around pillar & climbs
        self.x, self.y, self.z = 2, 3, 0
        self.hunger = float(self.rng.uniform(8.0, 17.0))
        self.thirst = float(self.rng.uniform(8.0, 17.0))
        self.warmth = float(self.rng.uniform(8.0, 17.0))
        self.hp = 20.0
        self.block = None  # None or [bx, by, bz, color_id(0/1/2), ttl]
        self.parent_cd = 0
        self.last_heard = 0
        self.recent_sounds = []
        self.step_count = 0
        self.last_block_visible = False
        return self.get_obs()

    def _is_solid(self, x, y, z):
        if x < 0 or x >= self.GX or y < 0 or y >= self.GY or z < 0 or z >= self.GZ:
            return True
        return self.static_grid[x, y, z] in (V_WALL, V_STEP)

    def _is_occluded(self, tx, ty, tz):
        """3D Bresenham-style ray check from baby eye (x,y,z) to target (tx,ty,tz)."""
        dx, dy, dz = tx - self.x, ty - self.y, tz - self.z
        steps = max(abs(dx), abs(dy), abs(dz))
        if steps <= 1:
            return False
        for s in range(1, steps):
            mx = int(round(self.x + dx * s / steps))
            my = int(round(self.y + dy * s / steps))
            mz = int(round(self.z + dz * s / steps))
            if self._is_solid(mx, my, mz):
                return True
        return False

    def get_obs(self):
        # 3x3x3 local 3D RGB volume with real line-of-sight occlusion masking (81-dim)
        vol = np.zeros((3, 3, 3, 3), dtype=np.float32)
        block_vis = False
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny, nz = self.x + dx, self.y + dy, self.z + dz
                    if nx < 0 or nx >= self.GX or ny < 0 or ny >= self.GY or nz < 0 or nz >= self.GZ:
                        vol[dz + 1, dy + 1, dx + 1] = VOXEL_RGB[V_WALL]
                    elif self._is_occluded(nx, ny, nz):
                        vol[dz + 1, dy + 1, dx + 1] = OCCLUDED_RGB
                    elif self.block is not None and (nx, ny, nz) == (self.block[0], self.block[1], self.block[2]):
                        vol[dz + 1, dy + 1, dx + 1] = VOXEL_RGB[V_RED + self.block[3]]
                        block_vis = True
                    else:
                        vol[dz + 1, dy + 1, dx + 1] = VOXEL_RGB[self.static_grid[nx, ny, nz]]
        self.last_block_visible = block_vis

        intero = np.array([
            self.hunger / 20.0,
            self.thirst / 20.0,
            self.warmth / 20.0,
            self.hp / 20.0,
        ], dtype=np.float32)

        on_ground = 1.0 if (self.z == 0 or self._is_solid(self.x, self.y, self.z - 1)) else 0.0
        proprio = np.array([
            self.x / 4.0,
            self.y / 4.0,
            self.z / 2.0,
            on_ground,
        ], dtype=np.float32)

        aud = np.zeros(N_AUD, dtype=np.float32)
        aud[self.last_heard] = 1.0
        return np.concatenate([vol.reshape(-1), intero, proprio, aud], axis=0)  # 92-dim

    def lowest_need(self):
        return int(np.argmin([self.hunger, self.thirst, self.warmth]))

    def step(self, action):
        self.step_count += 1
        reward = 0.04  # pure survival tick (ZERO language reward!)

        if self.block is not None:
            self.block[4] -= 1
            if self.block[4] <= 0:
                self.block = None

        # 1. 3D Movement & Gravity
        nx, ny, nz = self.x, self.y, self.z
        if action == 0:   ny -= 1
        elif action == 1: ny += 1
        elif action == 2: nx -= 1
        elif action == 3: nx += 1

        if action in (0, 1, 2, 3):
            if 0 <= nx < self.GX and 0 <= ny < self.GY:
                if not self._is_solid(nx, ny, nz):
                    self.x, self.y = nx, ny
                elif nz + 1 < self.GZ and not self._is_solid(nx, ny, nz + 1):
                    # Auto-step up 1 voxel onto climbable wooden step!
                    if self.static_grid[nx, ny, nz] == V_STEP:
                        self.x, self.y, self.z = nx, ny, nz + 1
        elif action == 4:  # Jump (+z)
            reward -= 0.01
            if self.z + 1 < self.GZ and not self._is_solid(self.x, self.y, self.z + 1):
                self.z += 1
        elif action == 5:  # Eat / Interact in 3D
            if self.block is not None:
                dist3d = abs(self.x - self.block[0]) + abs(self.y - self.block[1]) + abs(self.z - self.block[2])
                if dist3d <= 1:
                    c = self.block[3]
                    if c == 0:
                        gain = min(20.0, self.hunger + 12.0) - self.hunger
                        self.hunger = min(20.0, self.hunger + 12.0)
                    elif c == 1:
                        gain = min(20.0, self.thirst + 12.0) - self.thirst
                        self.thirst = min(20.0, self.thirst + 12.0)
                    else:
                        gain = min(20.0, self.warmth + 12.0) - self.warmth
                        self.warmth = min(20.0, self.warmth + 12.0)
                    # Pure homeostatic recovery reward ONLY!
                    reward += 1.0 * (gain / 12.0)
                    self.block = None

        # Apply gravity (unless just jumped this step)
        if action != 4 and self.z > 0 and not self._is_solid(self.x, self.y, self.z - 1):
            self.z -= 1

        # 2. Minimal 2-sound vocalization (zero direct reward; tiny energy cost)
        sound = 0
        if action == 7:
            sound = 1  # ピッ
            reward -= 0.015
        elif action == 8:
            sound = 2  # ウー
            reward -= 0.015

        if sound != 0:
            self.recent_sounds.append(sound)
            if len(self.recent_sounds) > 2:
                self.recent_sounds.pop(0)

        # 3. Caregiving Parent (responds to 2-sound pattern -> drops block in 3D!)
        if self.parent_cd > 0:
            self.parent_cd -= 1
        parent_sound = 0
        if self.parent_cd == 0 and self.block is None and len(self.recent_sounds) == 2:
            pair = tuple(self.recent_sounds)
            drop_color = None
            if pair == (1, 1):   drop_color = 0  # ピッ・ピッ -> Red
            elif pair == (2, 2): drop_color = 1  # ウー・ウー -> Blue
            elif pair == (1, 2): drop_color = 2  # ピッ・ウー -> Yellow
            if drop_color is not None:
                # Alternate between elevated shelf (2,0,1) and floor spot (3,1,0)
                if self.rng.random() < 0.5:
                    self.block = [2, 0, 1, drop_color, 12]  # elevated z=1 shelf!
                else:
                    self.block = [3, 1, 0, drop_color, 12]  # floor z=0!
                self.parent_cd = 5
                self.recent_sounds.clear()

        # Unified auditory channel (bidirectional-ready)
        self.last_heard = parent_sound if parent_sound != 0 else sound

        # 4. Homeostasis decay
        self.hunger = max(0.0, self.hunger - 0.25)
        self.thirst = max(0.0, self.thirst - 0.25)
        self.warmth = max(0.0, self.warmth - 0.25)
        zeros = (self.hunger <= 0.0) + (self.thirst <= 0.0) + (self.warmth <= 0.0)
        if zeros > 0:
            self.hp = max(0.0, self.hp - 1.0 * zeros)
            reward -= 0.4 * zeros
        done = (self.hp <= 0.0) or (self.step_count >= 120)
        if self.hp <= 0.0:
            reward -= 2.5
        return self.get_obs(), reward, done


class WorldModel3DNet(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, d_model=128, n_heads=4, n_layers=2, seq_len=12):
        super().__init__()
        self.obs_dim = obs_dim
        self.d_model = d_model
        self.seq_len = seq_len
        self.in_proj = nn.Linear(obs_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.tf = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.pi_head = nn.Linear(d_model, N_ACTIONS)
        self.val_head = nn.Linear(d_model, 1)
        self.wm_net = nn.Sequential(
            nn.Linear(d_model + N_ACTIONS, 192),
            nn.GELU(),
            nn.Linear(192, 192),
            nn.GELU(),
            nn.Linear(192, obs_dim),
        )

    def forward(self, seq):
        B, T, _ = seq.shape
        x = self.in_proj(seq) + self.pos_emb[:, :T, :]
        mask = torch.triu(torch.ones(T, T, device=seq.device), diagonal=1).bool()
        h = self.ln_f(self.tf(x, mask=mask))[:, -1, :]
        return self.pi_head(h), self.val_head(h).squeeze(-1), h


def compute_mi(mat):
    tot = mat.sum()
    if tot == 0:
        return 0.0
    p = mat / tot
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    mi = 0.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if p[i, j] > 0:
                mi += p[i, j] * math.log2(p[i, j] / (px[i, 0] * py[0, j] + 1e-12))
    return float(mi)


def fit_linear_probe(X_train, y_train, X_test, y_test, n_classes, device, steps=200):
    """Simple linear probe on frozen hidden states h_t to test latent disentanglement & object permanence."""
    if len(X_train) < 20 or len(X_test) < 10:
        return 0.0
    clf = nn.Linear(X_train.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=3e-2, weight_decay=1e-4)
    Xt = torch.from_numpy(X_train).float().to(device)
    yt = torch.from_numpy(y_train).long().to(device)
    Xe = torch.from_numpy(X_test).float().to(device)
    ye = torch.from_numpy(y_test).long().to(device)
    for _ in range(steps):
        loss = F.cross_entropy(clf(Xt), yt)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (clf(Xe).argmax(dim=-1) == ye).float().mean().item()
    return round(100.0 * acc, 1)


@torch.no_grad()
def evaluate_and_probe(model, device, n_episodes=50, seed=999):
    rng = np.random.default_rng(seed)
    env = Voxel3DWorld(rng)
    surv = 0
    total_steps = 0
    climbs_to_z1 = 0
    mat = np.zeros((3, 4), dtype=np.int64)

    # Collect hidden states + ground-truth 3D state + next-obs prediction errors
    H_all, y_need, y_z, y_zone, y_blk_occ = [], [], [], [], []
    H_occ = []
    mse_vis, mse_intero, mse_prop, mse_aud = [], [], [], []

    for ep in range(n_episodes):
        obs = env.reset()
        hist = np.zeros((model.seq_len, OBS_DIM), dtype=np.float32)
        hist[-1] = obs
        snd_buf = []
        seen_block_before = False
        prev_blk_color = -1

        for t in range(120):
            seq_t = torch.from_numpy(hist[None, :, :]).to(device)
            logits, _, h = model(seq_t)
            probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
            act = int(rng.choice(N_ACTIONS, p=probs))
            ln = env.lowest_need()

            # World model prediction
            a_oh = F.one_hot(torch.tensor([act], device=device), N_ACTIONS).float()
            pred_nxt = model.wm_net(torch.cat([h, a_oh], dim=-1))[0].cpu().numpy()

            # Track object permanence state BEFORE step
            blk_exists = (env.block is not None)
            if blk_exists and env.last_block_visible:
                seen_block_before = True
                prev_blk_color = env.block[3]
            elif not blk_exists:
                seen_block_before = False
                prev_blk_color = -1

            h_np = h[0].cpu().numpy()
            H_all.append(h_np)
            y_need.append(ln)
            y_z.append(1 if env.z >= 1 else 0)
            y_zone.append(0 if env.y <= 1 else (1 if env.y == 2 else 2))

            # Object permanence sample: block exists, was seen earlier, and is CURRENTLY OCCLUDED!
            if blk_exists and (not env.last_block_visible) and seen_block_before:
                H_occ.append(h_np)
                y_blk_occ.append(env.block[3])

            nobs, _, done = env.step(act)
            err = (pred_nxt - nobs) ** 2
            mse_vis.append(float(err[:81].mean()))
            mse_intero.append(float(err[81:85].mean()))
            mse_prop.append(float(err[85:89].mean()))
            mse_aud.append(float(err[89:92].mean()))

            if env.z >= 1:
                climbs_to_z1 += 1
            if act in (7, 8):
                snd_buf.append(1 if act == 7 else 2)
                if len(snd_buf) == 2:
                    p_idx = {(1, 1): 0, (2, 2): 1, (1, 2): 2, (2, 1): 3}[tuple(snd_buf)]
                    mat[ln, p_idx] += 1
                    snd_buf.clear()

            hist[:-1] = hist[1:]
            hist[-1] = nobs
            if done:
                break
        total_steps += env.step_count
        if env.hp > 0:
            surv += 1

    # Linear probes (80/20 split)
    H_all = np.array(H_all, dtype=np.float32)
    y_need = np.array(y_need); y_z = np.array(y_z); y_zone = np.array(y_zone)
    sp = int(len(H_all) * 0.8)
    with torch.enable_grad():
        p_need = fit_linear_probe(H_all[:sp], y_need[:sp], H_all[sp:], y_need[sp:], 3, device)
        p_z = fit_linear_probe(H_all[:sp], y_z[:sp], H_all[sp:], y_z[sp:], 2, device)
        p_zone = fit_linear_probe(H_all[:sp], y_zone[:sp], H_all[sp:], y_zone[sp:], 3, device)
        if len(H_occ) >= 40:
            H_occ_arr = np.array(H_occ, dtype=np.float32)
            y_occ_arr = np.array(y_blk_occ)
            spo = int(len(H_occ_arr) * 0.8)
            p_occ = fit_linear_probe(H_occ_arr[:spo], y_occ_arr[:spo], H_occ_arr[spo:], y_occ_arr[spo:], 3, device)
        else:
            p_occ = -1.0

    sig_acc = round(100.0 * (mat[0, 0] + mat[1, 1] + mat[2, 2]) / max(1, mat.sum()), 1)
    return {
        "surv_rate": round(100.0 * surv / n_episodes, 1),
        "avg_steps": round(total_steps / n_episodes, 1),
        "z1_steps_per_ep": round(climbs_to_z1 / n_episodes, 1),
        "signal_acc": sig_acc,
        "mi_bits": round(compute_mi(mat), 4),
        "mat": mat.tolist(),
        "wm_mse": {
            "vision_3d": round(float(np.mean(mse_vis)), 5),
            "intero": round(float(np.mean(mse_intero)), 5),
            "proprio_3d": round(float(np.mean(mse_prop)), 5),
            "audio": round(float(np.mean(mse_aud)), 5),
        },
        "probes": {
            "need_acc": p_need,
            "height_z_acc": p_z,
            "zone_y_acc": p_zone,
            "occluded_block_color_acc": p_occ,
            "occluded_samples": len(H_occ),
        },
    }


def train_condition(name, wm_coef, device, n_updates=280, seed=42):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_envs = 96
    rollout_len = 24
    gamma = 0.96
    seq_len = 12

    envs = [Voxel3DWorld(np.random.default_rng(seed * 1000 + i)) for i in range(n_envs)]
    model = WorldModel3DNet(obs_dim=OBS_DIM, d_model=128, n_heads=4, n_layers=2, seq_len=seq_len).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=1.2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_updates, eta_min=1.5e-4)

    hists = np.zeros((n_envs, seq_len, OBS_DIM), dtype=np.float32)
    for i, e in enumerate(envs):
        hists[i, -1] = e.reset()

    history = []
    for u in range(1, n_updates + 1):
        frac = u / n_updates
        ent_c = max(0.01, 0.03 * (1.0 - 0.65 * frac))

        seq_buf = np.zeros((rollout_len, n_envs, seq_len, OBS_DIM), dtype=np.float32)
        act_buf = np.zeros((rollout_len, n_envs), dtype=np.int64)
        rew_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
        done_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
        nxt_buf = np.zeros((rollout_len, n_envs, OBS_DIM), dtype=np.float32)

        with torch.no_grad():
            for st in range(rollout_len):
                seq_buf[st] = hists
                logits, _, _ = model(torch.from_numpy(hists).to(device))
                acts = torch.distributions.Categorical(logits=logits).sample().cpu().numpy()
                act_buf[st] = acts
                for i in range(n_envs):
                    nobs, r, done = envs[i].step(int(acts[i]))
                    rew_buf[st, i] = r
                    done_buf[st, i] = 1.0 if done else 0.0
                    nxt_buf[st, i] = nobs
                    if done:
                        hists[i] = 0.0
                        hists[i, -1] = envs[i].reset()
                    else:
                        hists[i, :-1] = hists[i, 1:]
                        hists[i, -1] = nobs
            _, last_v, _ = model(torch.from_numpy(hists).to(device))
            R = last_v.cpu().numpy()

        ret_buf = np.zeros_like(rew_buf)
        for st in reversed(range(rollout_len)):
            R = rew_buf[st] + gamma * R * (1.0 - done_buf[st])
            ret_buf[st] = R

        B = rollout_len * n_envs
        seq_t = torch.from_numpy(seq_buf.reshape(B, seq_len, OBS_DIM)).to(device)
        act_t = torch.from_numpy(act_buf.reshape(B)).to(device)
        ret_t = torch.from_numpy(ret_buf.reshape(B)).to(device)
        nxt_t = torch.from_numpy(nxt_buf.reshape(B, OBS_DIM)).to(device)

        logits, val, h = model(seq_t)
        adv = ret_t - val.detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        dist = torch.distributions.Categorical(logits=logits)
        loss_pi = -(dist.log_prob(act_t) * adv).mean()
        loss_ent = -ent_c * dist.entropy().mean()
        loss_v = 0.5 * F.mse_loss(val, ret_t)

        if wm_coef > 0.0:
            a_oh = F.one_hot(act_t, N_ACTIONS).float()
            pred_nxt = model.wm_net(torch.cat([h, a_oh], dim=-1))
            loss_wm = wm_coef * F.mse_loss(pred_nxt, nxt_t)
        else:
            loss_wm = torch.tensor(0.0, device=device)

        loss = loss_pi + loss_ent + loss_v + loss_wm
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if n_updates >= 400 and u % 200 == 0 and u < n_updates:
            mid = evaluate_and_probe(model, device, n_episodes=30, seed=777)
            rec = {
                "update": u,
                "elapsed_sec": round(time.time() - t0, 1),
                "surv_rate": mid["surv_rate"],
                "avg_steps": mid["avg_steps"],
                "z1_steps_per_ep": mid["z1_steps_per_ep"],
                "signal_acc": mid["signal_acc"],
                "mi_bits": mid["mi_bits"],
                "occluded_acc": mid["probes"].get("occluded_block_color"),
                "wm_vis_mse": mid["wm_mse"].get("vis"),
            }
            history.append(rec)
            print(f"  [{name} u={u}/{n_updates} {rec['elapsed_sec']}s] Surv={rec['surv_rate']}% Steps={rec['avg_steps']} z1={rec['z1_steps_per_ep']} | SigAcc={rec['signal_acc']}% MI={rec['mi_bits']} | Occ={rec['occluded_acc']} | VisMSE={rec['wm_vis_mse']}", flush=True)

    res = evaluate_and_probe(model, device, n_episodes=60, seed=999)
    res["elapsed_sec"] = round(time.time() - t0, 1)
    res["n_params"] = n_params
    res["history"] = history
    print(f"\n[{name}] ({res['elapsed_sec']}s) Surv={res['surv_rate']}% Steps={res['avg_steps']} z1={res['z1_steps_per_ep']} | SigAcc={res['signal_acc']}% MI={res['mi_bits']} bits", flush=True)
    print(f"  WM MSE: {res['wm_mse']}", flush=True)
    print(f"  Probes: {res['probes']}", flush=True)
    print(f"  Mat: {res['mat']}", flush=True)
    suffix = f"_{n_updates}u" if n_updates != 280 else ""
    if wm_coef > 0:
        torch.save(model.state_dict(), f"D:/voxel_baby_exp/stage1_3d_wm_baby{suffix}.pt")
    else:
        torch.save(model.state_dict(), f"D:/voxel_baby_exp/stage1_3d_rl_baby{suffix}.pt")
    return res


def main():
    import sys
    n_updates = int(sys.argv[1]) if len(sys.argv) > 1 else 280
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 1 3D Voxel World Model Experiment (n_updates={n_updates}) | Device: {device} | OBS_DIM={OBS_DIM}", flush=True)

    # 1. Untrained random baseline probe
    torch.manual_seed(42)
    rand_model = WorldModel3DNet().to(device)
    res_rand = evaluate_and_probe(rand_model, device, n_episodes=40, seed=999)
    print(f"\n[Untrained Random] Surv={res_rand['surv_rate']}% | Probes={res_rand['probes']} | WM_MSE={res_rand['wm_mse']}", flush=True)

    # 2. Pure RL (no World Model)
    res_rl = train_condition("Pure_RL_3D (wm=0)", wm_coef=0.0, device=device, n_updates=n_updates, seed=42)

    # 3. 3D Sensory-Motor World Model (wm=1.5)
    res_wm = train_condition("WorldModel_3D (wm=1.5)", wm_coef=1.5, device=device, n_updates=n_updates, seed=42)

    out = {"n_updates": n_updates, "untrained": res_rand, "pure_rl_3d": res_rl, "world_model_3d": res_wm}
    suffix = f"_{n_updates}u" if n_updates != 280 else ""
    with open(f"D:/voxel_baby_exp/stage1_3d_results{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nSTAGE 1 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
