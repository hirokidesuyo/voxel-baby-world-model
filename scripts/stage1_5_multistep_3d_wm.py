"""
STAGE 1.5: Recurrent 3D World Model with Multi-Step Imagination Rollout (H=4)
Fixes the 3 exact weaknesses diagnosed in Stage 1 Dissection:
  1. True Recurrent Memory (GRU, no raw 12-frame sliding window cheat) -> uncheatable Object Permanence test
  2. Multi-Step Action-Conditioned Latent Rollout (H=4) -> forces retention of 3D geometry & occluded objects
  3. 4-Quadrant 3D Supply Spots around Central Pillar -> eliminates "z=1 high-ground camping" shortcut

3-Way Controlled Ablation (ZERO language rewards, 650 updates each on RTX 3060):
  - Untrained GRU Baseline
  - Pure_RL_GRU (wm=0)
  - WM_1step_GRU (H=1, wm=1.5)
  - WM_4step_GRU (H=4, wm=1.5)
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

V_EMPTY = 0
V_WALL = 1
V_STEP = 2
V_RED = 3
V_BLUE = 4
V_YELLOW = 5

VOXEL_RGB = np.array([
    [0.08, 0.08, 0.10],
    [0.42, 0.42, 0.45],
    [0.58, 0.45, 0.30],
    [0.95, 0.15, 0.15],
    [0.15, 0.35, 0.95],
    [0.95, 0.85, 0.15],
], dtype=np.float32)
OCCLUDED_RGB = np.array([0.0, 0.0, 0.0], dtype=np.float32)

N_ACTIONS = 9  # 0:N, 1:S, 2:W, 3:E, 4:Jump, 5:Eat, 6:Stay, 7:Pi, 8:Uu
N_AUD = 3      # 0:silence, 1:Pi, 2:Uu
OBS_DIM = 81 + 4 + 4 + 3  # 92-dim

# 4-quadrant 3D supply spots around central pillar (2,2, z=0..1)
SUPPLY_SPOTS = [
    (2, 0, 1),  # North elevated shelf (z=1)
    (4, 2, 0),  # East floor (occluded from West by pillar)
    (0, 2, 0),  # West floor (occluded from East by pillar)
    (2, 4, 0),  # South floor (occluded from North by pillar)
]


class Voxel3DWorldV2:
    def __init__(self, rng):
        self.rng = rng
        self.GX, self.GY, self.GZ = 5, 5, 3
        self.static_grid = np.zeros((self.GX, self.GY, self.GZ), dtype=np.int32)
        # Central occluding pillar (2,2, z=0..1)
        self.static_grid[2, 2, 0] = V_WALL
        self.static_grid[2, 2, 1] = V_WALL
        # Climbable wooden step + elevated shelf base
        self.static_grid[1, 0, 0] = V_STEP
        self.static_grid[2, 0, 0] = V_STEP
        self.reset()

    def reset(self):
        # Random floor start away from pillar & step to prevent spawn-spot camping
        starts = [(2, 3, 0), (1, 2, 0), (3, 2, 0), (2, 1, 0), (1, 3, 0), (3, 3, 0)]
        sx, sy, sz = starts[int(self.rng.integers(0, len(starts)))]
        self.x, self.y, self.z = sx, sy, sz
        self.hunger = float(self.rng.uniform(8.0, 17.0))
        self.thirst = float(self.rng.uniform(8.0, 17.0))
        self.warmth = float(self.rng.uniform(8.0, 17.0))
        self.hp = 20.0
        self.block = None  # [bx, by, bz, color_id, ttl]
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

        intero = np.array([self.hunger / 20.0, self.thirst / 20.0, self.warmth / 20.0, self.hp / 20.0], dtype=np.float32)
        on_ground = 1.0 if (self.z == 0 or self._is_solid(self.x, self.y, self.z - 1)) else 0.0
        proprio = np.array([self.x / 4.0, self.y / 4.0, self.z / 2.0, on_ground], dtype=np.float32)
        aud = np.zeros(N_AUD, dtype=np.float32)
        aud[self.last_heard] = 1.0
        return np.concatenate([vol.reshape(-1), intero, proprio, aud], axis=0)

    def lowest_need(self):
        return int(np.argmin([self.hunger, self.thirst, self.warmth]))

    def step(self, action):
        self.step_count += 1
        reward = 0.04  # pure survival tick (ZERO language reward!)

        if self.block is not None:
            self.block[4] -= 1
            if self.block[4] <= 0:
                self.block = None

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
                    if self.static_grid[nx, ny, nz] == V_STEP:
                        self.x, self.y, self.z = nx, ny, nz + 1
        elif action == 4:  # Jump
            reward -= 0.01
            if self.z + 1 < self.GZ and not self._is_solid(self.x, self.y, self.z + 1):
                self.z += 1
        elif action == 5:  # Eat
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
                    reward += 1.0 * (gain / 12.0)
                    self.block = None

        if action != 4 and self.z > 0 and not self._is_solid(self.x, self.y, self.z - 1):
            self.z -= 1

        sound = 0
        if action == 7:
            sound = 1
            reward -= 0.015
        elif action == 8:
            sound = 2
            reward -= 0.015

        if sound != 0:
            self.recent_sounds.append(sound)
            if len(self.recent_sounds) > 2:
                self.recent_sounds.pop(0)

        if self.parent_cd > 0:
            self.parent_cd -= 1
        if self.parent_cd == 0 and self.block is None and len(self.recent_sounds) == 2:
            pair = tuple(self.recent_sounds)
            drop_color = None
            if pair == (1, 1):   drop_color = 0
            elif pair == (2, 2): drop_color = 1
            elif pair == (1, 2): drop_color = 2
            if drop_color is not None:
                bx, by, bz = SUPPLY_SPOTS[int(self.rng.integers(0, len(SUPPLY_SPOTS)))]
                self.block = [bx, by, bz, drop_color, 26]
                self.parent_cd = 6
                self.recent_sounds.clear()

        # Occasional parent supply drop if baby is critically low and no block exists (keeps early exploration alive)
        if self.block is None and self.parent_cd == 0 and min(self.hunger, self.thirst, self.warmth) < 4.5 and self.rng.random() < 0.08:
            bx, by, bz = SUPPLY_SPOTS[int(self.rng.integers(0, len(SUPPLY_SPOTS)))]
            self.block = [bx, by, bz, self.lowest_need(), 26]
            self.parent_cd = 10

        self.last_heard = sound

        self.hunger = max(0.0, self.hunger - 0.20)
        self.thirst = max(0.0, self.thirst - 0.22)
        self.warmth = max(0.0, self.warmth - 0.18)

        if self.hunger <= 0.0: self.hp -= 1.0
        if self.thirst <= 0.0: self.hp -= 1.0
        if self.warmth <= 0.0: self.hp -= 1.0
        if self.hunger > 4.0 and self.thirst > 4.0 and self.warmth > 4.0:
            self.hp = min(20.0, self.hp + 0.15)

        done = (self.hp <= 0.0) or (self.step_count >= 120)
        if self.hp <= 0.0:
            reward -= 2.5
        return self.get_obs(), reward, done


class RecurrentWorldModel3DNet(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, d_model=128):
        super().__init__()
        self.d_model = d_model
        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=False)
        self.pi_head = nn.Linear(d_model, N_ACTIONS)
        self.v_head = nn.Linear(d_model, 1)

        # Action-conditioned latent imagination dynamics: z_{k} = LayerNorm(z_{k-1} + dyn([z_{k-1}, a]))
        self.dyn_net = nn.Sequential(
            nn.Linear(d_model + N_ACTIONS, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.dyn_ln = nn.LayerNorm(d_model)
        # Observation decoder from latent state z_k -> raw 92-dim 3D sensory obs
        self.obs_dec = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, obs_dim),
        )

    def step_gru(self, obs_b, h_prev):
        # obs_b: (B, obs_dim), h_prev: (1, B, d_model)
        e = self.obs_enc(obs_b).unsqueeze(0)
        out, h_new = self.gru(e, h_prev)
        h = out.squeeze(0)
        return self.pi_head(h), self.v_head(h).squeeze(-1), h, h_new

    def imagine_step(self, z, act_oh):
        dz = self.dyn_net(torch.cat([z, act_oh], dim=-1))
        z_next = self.dyn_ln(z + dz)
        pred_obs = self.obs_dec(z_next)
        return z_next, pred_obs


def compute_mi(mat):
    tot = mat.sum()
    if tot == 0:
        return 0.0
    p_xy = mat / tot
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    mi = 0.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if p_xy[i, j] > 0:
                mi += p_xy[i, j] * math.log2(p_xy[i, j] / (p_x[i, 0] * p_y[0, j]))
    return float(mi)


def fit_linear_probe(Xtr, ytr, Xte, yte, n_cls, device, steps=300):
    Xtr_t = torch.from_numpy(Xtr).to(device)
    ytr_t = torch.from_numpy(ytr).long().to(device)
    Xte_t = torch.from_numpy(Xte).to(device)
    yte_t = torch.from_numpy(yte).long().to(device)
    clf = nn.Linear(Xtr.shape[1], n_cls).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(clf(Xtr_t), ytr_t).backward()
        opt.step()
    with torch.no_grad():
        acc = round(100.0 * (clf(Xte_t).argmax(-1) == yte_t).float().mean().item(), 1)
        W = clf.weight.detach().cpu().numpy()
    return acc, W


def evaluate_policy(model, device, n_episodes=60, seed=999):
    model.eval()
    rng = np.random.default_rng(seed)
    env = Voxel3DWorldV2(np.random.default_rng(seed + 1))
    surv, total_steps, climbs_z1 = 0, 0, 0
    mat = np.zeros((3, 4), dtype=np.int64)
    for _ in range(n_episodes):
        obs = env.reset()
        h = torch.zeros(1, 1, model.d_model, device=device)
        snd_buf = []
        for _ in range(120):
            with torch.no_grad():
                logits, _, _, h = model.step_gru(torch.from_numpy(obs[None, :]).to(device), h)
                probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
            act = int(rng.choice(N_ACTIONS, p=probs))
            ln = env.lowest_need()
            obs, _, done = env.step(act)
            if env.z >= 1:
                climbs_z1 += 1
            if act in (7, 8):
                snd_buf.append(1 if act == 7 else 2)
                if len(snd_buf) == 2:
                    p_idx = {(1, 1): 0, (2, 2): 1, (1, 2): 2, (2, 1): 3}[tuple(snd_buf)]
                    mat[ln, p_idx] += 1
                    snd_buf.clear()
            if done:
                break
        total_steps += env.step_count
        if env.hp > 0:
            surv += 1
    sig_acc = round(100.0 * (mat[0, 0] + mat[1, 1] + mat[2, 2]) / max(1, mat.sum()), 1)
    return {
        "surv_rate": round(100.0 * surv / n_episodes, 1),
        "avg_steps": round(total_steps / n_episodes, 1),
        "z1_steps_per_ep": round(climbs_z1 / n_episodes, 1),
        "signal_acc": sig_acc,
        "mi_bits": round(compute_mi(mat), 4),
        "mat": mat.tolist(),
    }


def dissect_recurrent_model(model, device, seed=2026):
    """
    Uncheatable GRU Dissection:
      1. Controlled Object Permanence over k=1,2,3,5,8 occluded steps (NO raw sliding window!)
      2. Multi-step Imagination Rollout MSE (k=1,2,3,4 open-loop steps ahead)
      3. 3D Physics Transition MSE (Climb, Gravity Fall, Pillar Bump, Eat Recovery)
      4. Latent Geometry (Effective Dim PR, Probes, Subspace Cosine Orthogonality)
    """
    model.eval()
    rng = np.random.default_rng(seed)

    # --- 1. Controlled Object Permanence (n=600 trials) ---
    lags = [1, 2, 3, 5, 8]
    H_lag = {k: [] for k in lags}
    y_col = {k: [] for k in lags}
    y_spt = {k: [] for k in lags}
    # Start at (2,1,0) seeing both (2,0,1) shelf & (3,1,0) floor?
    # Let's place block at (2,0,1) [spot 0] or (4,2,0)? No, from (2,1,0), (2,0,1) is visible and (3,1,0) is visible.
    # Better: use 2 of the actual SUPPLY_SPOTS: (2,0,1) and (0,2,0), start baby at (1,1,0) where BOTH (2,0,1) and (0,2,0) are visible!
    # Wait: from (1,1,0): dx=+1,dy=-1,dz=+1 -> (2,0,1) dist=1, visible! dx=-1,dy=+1,dz=0 -> (0,2,0) dist=1, visible!
    # Then walk E->(2,1,0) [sees (2,0,1), not (0,2,0)], or walk S->(1,2,0), S->(1,3,0), E->(2,3,0), E->(3,3,0), E->(4,3,0), S->(4,4,0), W->(3,4,0), W->(2,4,0)
    # Wait: at (1,2,0), (0,2,0) is STILL visible (dx=-1,dy=0)!
    # So start at (2,1,0) with block at (2,0,1) [shelf] or (3,1,0) [floor], then walk W->(1,1,0) [neither is visible! (2,0,1) is dx=+1,dy=-1,dz=+1 -> STILL visible at (1,1,0)!]
    # Let's check exact coordinates so BOTH spots are visible at t=0,1 and NEITHER is visible for t=2..9:
    # Start at (3,1,0), block at (2,0,1) [dx=-1,dy=-1,dz=+1 -> visible!] or (4,2,0) [dx=+1,dy=+1,dz=0 -> visible!].
    # At t=2: move S->(3,2,0)? (4,2,0) still visible. Move W->(2,1,0)? (2,0,1) still visible.
    # Simplest & cleanest: test Object Permanence on Color (Red/Blue/Yellow) at (2,0,1) [North Shelf], starting at (2,1,0) [visible!],
    # walking W->(1,1,0), S->(1,2,0) [dy=-2 -> OUT OF VIEW!], S->(1,3,0), E->(2,3,0) [behind pillar!], E->(3,3,0), S->(3,4,0), W->(2,4,0), W->(1,4,0), N->(1,3,0), E->(2,3,0).
    # AND randomize the walk path after occlusion so the GRU can't rely on a constant trajectory!
    script_prefix = [6, 2, 1]  # (2,1,0) stay [vis] -> W(1,1,0) [vis] -> S(1,2,0) [occ_step=1]
    south_moves = [1, 2, 3, 6]  # random walk in south half (y >= 2, always out of sight of (2,0,1)!)

    for tr in range(600):
        env = Voxel3DWorldV2(np.random.default_rng(seed * 10 + tr))
        env.reset()
        env.x, env.y, env.z = 2, 1, 0
        env.hunger = float(rng.uniform(8.0, 18.0))
        env.thirst = float(rng.uniform(8.0, 18.0))
        env.warmth = float(rng.uniform(8.0, 18.0))
        color = int(tr % 3)
        env.block = [2, 0, 1, color, 50]
        obs = env.get_obs()
        h = torch.zeros(1, 1, model.d_model, device=device)
        with torch.no_grad():
            _, _, h_vec, h = model.step_gru(torch.from_numpy(obs[None, :]).to(device), h)

        occ = 0
        for step_i in range(12):
            if step_i < len(script_prefix):
                act = script_prefix[step_i]
            else:
                # Random walk constrained to y >= 2 so block at (2,0,1) stays strictly occluded!
                cand = [a for a in south_moves if not (a == 0)]
                act = int(rng.choice(cand))
                if env.y == 2 and act == 0:
                    act = 1
            obs, _, _ = env.step(act)
            if env.block is not None:
                env.block[4] = 50
            with torch.no_grad():
                _, _, h_vec, h = model.step_gru(torch.from_numpy(obs[None, :]).to(device), h)
            if not env.last_block_visible:
                occ += 1
                if occ in lags:
                    H_lag[occ].append(h_vec[0].cpu().numpy())
                    y_col[occ].append(color)

    color_acc = {}
    with torch.enable_grad():
        for k in lags:
            H = np.array(H_lag[k], dtype=np.float32)
            yc = np.array(y_col[k])
            sp = int(len(H) * 0.8)
            acc, _ = fit_linear_probe(H[:sp], yc[:sp], H[sp:], yc[sp:], 3, device, steps=300)
            color_acc[str(k)] = acc

    # --- 2, 3, 4. Multi-step Rollout MSE + Physics MSE + Geometry on unified exploration ---
    H_all, y_need, y_z, y_x, y_y, y_aud = [], [], [], [], [], []
    phys_errs = {"climb_z0_to_z1": [], "gravity_fall": [], "pillar_bump": [], "eat_recovery": []}
    roll_mse = {k: [] for k in (1, 2, 3, 4)}

    for ep in range(60):
        env = Voxel3DWorldV2(np.random.default_rng(seed * 100 + ep))
        obs = env.reset()
        h = torch.zeros(1, 1, model.d_model, device=device)

        ep_h, ep_act, ep_obs = [], [], []
        for t in range(80):
            if env.block is not None and (abs(env.x - env.block[0]) + abs(env.y - env.block[1]) + abs(env.z - env.block[2])) <= 1 and rng.random() < 0.7:
                act = 5
            else:
                act = int(rng.integers(0, N_ACTIONS))

            px, py, pz = env.x, env.y, env.z
            had_block = (env.block is not None)
            ln, la = env.lowest_need(), env.last_heard

            with torch.no_grad():
                _, _, h_vec, h = model.step_gru(torch.from_numpy(obs[None, :]).to(device), h)
                a_oh = F.one_hot(torch.tensor([act], device=device), N_ACTIONS).float()
                _, pred1 = model.imagine_step(h_vec, a_oh)
                pred1_np = pred1[0].cpu().numpy()

            ep_h.append(h_vec)
            ep_act.append(act)
            H_all.append(h_vec[0].cpu().numpy())
            y_need.append(ln); y_z.append(1 if pz >= 1 else 0); y_x.append(px); y_y.append(py); y_aud.append(la)

            nobs, _, done = env.step(act)
            ep_obs.append(nobs)

            mse_all = float(np.mean((pred1_np - nobs) ** 2))
            mse_prop = float(np.mean((pred1_np[85:89] - nobs[85:89]) ** 2))
            mse_intero = float(np.mean((pred1_np[81:85] - nobs[81:85]) ** 2))
            if pz == 0 and env.z == 1:
                phys_errs["climb_z0_to_z1"].append(mse_prop)
            elif pz == 1 and env.z == 0:
                phys_errs["gravity_fall"].append(mse_prop)
            elif act in (0, 1, 2, 3) and (env.x, env.y, env.z) == (px, py, pz):
                phys_errs["pillar_bump"].append(mse_all)
            if act == 5 and had_block and env.block is None:
                phys_errs["eat_recovery"].append(mse_intero)

            obs = nobs
            if done:
                break

        # Open-loop multi-step rollout error (k=1..4)
        with torch.no_grad():
            T = len(ep_obs)
            for t in range(0, T - 4, 2):
                z = ep_h[t]
                for k in range(1, 5):
                    a_oh = F.one_hot(torch.tensor([ep_act[t + k - 1]], device=device), N_ACTIONS).float()
                    z, pred_k = model.imagine_step(z, a_oh)
                    err_k = float(np.mean((pred_k[0].cpu().numpy() - ep_obs[t + k - 1]) ** 2))
                    roll_mse[k].append(err_k)

    H = np.array(H_all, dtype=np.float32)
    Hc = H - H.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Hc, full_matrices=False)
    eig = s ** 2
    eig_norm = eig / (eig.sum() + 1e-12)
    pr = float(1.0 / np.sum(eig_norm ** 2))

    sp = int(len(H) * 0.8)
    with torch.enable_grad():
        acc_need, W_need = fit_linear_probe(H[:sp], np.array(y_need[:sp]), H[sp:], np.array(y_need[sp:]), 3, device)
        acc_z, W_z = fit_linear_probe(H[:sp], np.array(y_z[:sp]), H[sp:], np.array(y_z[sp:]), 2, device)
        acc_x, W_x = fit_linear_probe(H[:sp], np.array(y_x[:sp]), H[sp:], np.array(y_x[sp:]), 5, device)
        acc_y, W_y = fit_linear_probe(H[:sp], np.array(y_y[:sp]), H[sp:], np.array(y_y[sp:]), 5, device)
        acc_aud, W_aud = fit_linear_probe(H[:sp], np.array(y_aud[:sp]), H[sp:], np.array(y_aud[sp:]), 3, device)

    def scos(W1, W2):
        W1n = W1 / (np.linalg.norm(W1, axis=1, keepdims=True) + 1e-8)
        W2n = W2 / (np.linalg.norm(W2, axis=1, keepdims=True) + 1e-8)
        return round(float(np.mean(np.abs(W1n @ W2n.T))), 4)

    return {
        "object_permanence_color_acc": color_acc,
        "imagination_mse": {f"k={k}": round(float(np.mean(roll_mse[k])), 5) for k in (1, 2, 3, 4)},
        "physics_mse": {k: (round(float(np.mean(v)), 5) if len(v) > 0 else -1.0) for k, v in phys_errs.items()},
        "probes": {"need": acc_need, "z": acc_z, "x": acc_x, "y": acc_y, "aud": acc_aud},
        "geometry": {
            "effective_dim_PR": round(pr, 2),
            "top3_var_pct": round(float(np.sum(eig_norm[:3]) * 100.0), 1),
            "top10_var_pct": round(float(np.sum(eig_norm[:10]) * 100.0), 1),
            "cos_need_vs_z": scos(W_need, W_z),
            "cos_z_vs_aud": scos(W_z, W_aud),
        },
    }


def train_condition(name, wm_coef, rollout_horizon, device, n_updates=650, seed=42):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_envs = 96
    rollout_len = 24
    gamma = 0.96

    envs = [Voxel3DWorldV2(np.random.default_rng(seed * 1000 + i)) for i in range(n_envs)]
    model = RecurrentWorldModel3DNet(obs_dim=OBS_DIM, d_model=128).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=1.2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_updates, eta_min=1.5e-4)

    obs_cur = np.stack([e.reset() for e in envs], axis=0)  # (N, OBS_DIM)
    h_cur = torch.zeros(1, n_envs, model.d_model, device=device)

    for u in range(1, n_updates + 1):
        model.train()
        frac = u / n_updates
        ent_c = max(0.01, 0.03 * (1.0 - 0.65 * frac))

        obs_buf = np.zeros((rollout_len, n_envs, OBS_DIM), dtype=np.float32)
        act_buf = np.zeros((rollout_len, n_envs), dtype=np.int64)
        rew_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
        done_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
        nxt_buf = np.zeros((rollout_len, n_envs, OBS_DIM), dtype=np.float32)
        h_init = h_cur.detach().clone()

        with torch.no_grad():
            for st in range(rollout_len):
                obs_buf[st] = obs_cur
                logits, _, _, h_cur = model.step_gru(torch.from_numpy(obs_cur).to(device), h_cur)
                acts = torch.distributions.Categorical(logits=logits).sample().cpu().numpy()
                act_buf[st] = acts
                for i in range(n_envs):
                    nobs, r, done = envs[i].step(int(acts[i]))
                    rew_buf[st, i] = r
                    done_buf[st, i] = 1.0 if done else 0.0
                    nxt_buf[st, i] = nobs
                    if done:
                        obs_cur[i] = envs[i].reset()
                        h_cur[0, i].zero_()
                    else:
                        obs_cur[i] = nobs
            _, last_v, _, _ = model.step_gru(torch.from_numpy(obs_cur).to(device), h_cur)
            R = last_v.cpu().numpy()

        ret_buf = np.zeros_like(rew_buf)
        for st in reversed(range(rollout_len)):
            R = rew_buf[st] + gamma * R * (1.0 - done_buf[st])
            ret_buf[st] = R

        # Replay GRU with exact done resets for clean BPTT
        obs_t = torch.from_numpy(obs_buf).to(device)   # (T, N, OBS_DIM)
        act_t = torch.from_numpy(act_buf).to(device)   # (T, N)
        ret_t = torch.from_numpy(ret_buf).to(device)   # (T, N)
        done_t = torch.from_numpy(done_buf).to(device) # (T, N)
        nxt_t = torch.from_numpy(nxt_buf).to(device)   # (T, N, OBS_DIM)

        h = h_init
        logits_list, val_list, h_list = [], [], []
        for st in range(rollout_len):
            lg, vl, hv, h_next = model.step_gru(obs_t[st], h)
            logits_list.append(lg)
            val_list.append(vl)
            h_list.append(hv)
            mask = (1.0 - done_t[st]).view(1, n_envs, 1)
            h = h_next * mask

        logits_all = torch.stack(logits_list, dim=0)  # (T, N, A)
        val_all = torch.stack(val_list, dim=0)        # (T, N)
        h_all = torch.stack(h_list, dim=0)            # (T, N, D)

        adv = ret_t - val_all.detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        dist = torch.distributions.Categorical(logits=logits_all)
        loss_pi = -(dist.log_prob(act_t) * adv).mean()
        loss_ent = -ent_c * dist.entropy().mean()
        loss_v = 0.5 * F.mse_loss(val_all, ret_t)

        if wm_coef > 0.0 and rollout_horizon >= 1:
            # Multi-step open-loop latent rollout loss (k=1..H)
            wm_losses = []
            max_start = rollout_len - rollout_horizon
            z = h_all[:max_start].reshape(-1, model.d_model)
            alive = torch.ones(max_start, n_envs, device=device)
            for k in range(rollout_horizon):
                a_k = F.one_hot(act_t[k:max_start + k], N_ACTIONS).float().reshape(-1, N_ACTIONS)
                z, pred_k = model.imagine_step(z, a_k)
                target_k = nxt_t[k:max_start + k].reshape(-1, OBS_DIM)
                m = alive.reshape(-1, 1)
                mse_k = (((pred_k - target_k) ** 2) * m).sum() / (m.sum() * OBS_DIM + 1e-6)
                wm_losses.append(mse_k)
                alive = alive * (1.0 - done_t[k:max_start + k])
            loss_wm = wm_coef * sum(wm_losses) / len(wm_losses)
        else:
            loss_wm = torch.tensor(0.0, device=device)

        loss = loss_pi + loss_ent + loss_v + loss_wm
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if u % 200 == 0:
            pe = evaluate_policy(model, device, n_episodes=30, seed=777)
            print(f"  [{name} u={u}/{n_updates} {round(time.time()-t0,1)}s] Surv={pe['surv_rate']}% Steps={pe['avg_steps']} z1={pe['z1_steps_per_ep']} | SigAcc={pe['signal_acc']}% MI={pe['mi_bits']}", flush=True)

    pol = evaluate_policy(model, device, n_episodes=60, seed=999)
    dis = dissect_recurrent_model(model, device, seed=2026)
    res = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_params": n_params,
        "policy": pol,
        "dissection": dis,
    }
    print(f"\n[{name}] ({res['elapsed_sec']}s) Surv={pol['surv_rate']}% z1={pol['z1_steps_per_ep']} | SigAcc={pol['signal_acc']}% MI={pol['mi_bits']} bits", flush=True)
    print(f"  Mat: {pol['mat']}", flush=True)
    print(f"  Object Permanence (Color Acc): {dis['object_permanence_color_acc']}", flush=True)
    print(f"  Imagination MSE: {dis['imagination_mse']}", flush=True)
    print(f"  Physics MSE: {dis['physics_mse']}", flush=True)
    print(f"  Probes: {dis['probes']} | Geometry: {dis['geometry']}", flush=True)
    tag = name.split()[0].lower()
    torch.save(model.state_dict(), f"D:/voxel_baby_exp/stage1_5_{tag}.pt")
    return res


def main():
    n_updates = int(sys.argv[1]) if len(sys.argv) > 1 else 650
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 1.5 Recurrent Multi-Step 3D World Model (n_updates={n_updates}) | Device: {device}", flush=True)

    torch.manual_seed(42)
    rand_m = RecurrentWorldModel3DNet().to(device)
    rand_dis = dissect_recurrent_model(rand_m, device, seed=2026)
    print(f"\n[Untrained GRU] OP={rand_dis['object_permanence_color_acc']} | PR={rand_dis['geometry']['effective_dim_PR']} | Phys={rand_dis['physics_mse']}", flush=True)

    res_rl = train_condition("Pure_RL_GRU (wm=0)", wm_coef=0.0, rollout_horizon=0, device=device, n_updates=n_updates, seed=42)
    res_h1 = train_condition("WM_1step_GRU (H=1)", wm_coef=1.5, rollout_horizon=1, device=device, n_updates=n_updates, seed=42)
    res_h4 = train_condition("WM_4step_GRU (H=4)", wm_coef=1.5, rollout_horizon=4, device=device, n_updates=n_updates, seed=42)

    out = {
        "n_updates": n_updates,
        "untrained": rand_dis,
        "pure_rl_gru": res_rl,
        "wm_1step_gru": res_h1,
        "wm_4step_gru": res_h4,
    }
    with open("D:/voxel_baby_exp/stage1_5_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nSTAGE 1.5 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
