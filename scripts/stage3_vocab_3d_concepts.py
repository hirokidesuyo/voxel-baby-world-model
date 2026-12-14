"""
STAGE 3: 6-Symbol (2-Slot) Behavioral Mapping & Combinatorial Generalization in a Fixed-Rule Parent 3D World
  - NOTE: The environment uses a hardcoded 2-slot rule table (NOT open-ended language emergence):
      * Slot 1 (Need / Color):  1=ピ(Hunger/Red), 2=ウ(Thirst/Blue), 3=マ(Warmth/Yellow)
      * Slot 2 (3D Zone):       4=カ(North Shelf z=1), 5=ト(SW Floor z=0), 6=ソ(SE Floor z=0)
  - 36 possible 2-sound pairs -> random chance = 1/36 = 2.78%!
  - Training set: 7 of 9 combinations (ピ・カ, ピ・ト, ピ・ソ, ウ・カ, ウ・ト, マ・カ, マ・ソ)
  - 2 STRICT ZERO-SHOT HOLDOUTS (0 TRAINING EXPOSURES EACH):
      * Holdout A: (Thirst, SE Floor) -> ウ・ソ (2, 6)
      * Holdout B: (Warmth, SW Floor) -> マ・ト (3, 5)
  - Warm-starts 3D visual/intero/proprio & GRU weights from Stage 1.5 pretrained checkpoints,
    with fresh vocal/auditory heads (verified ~2.8% chance at u=0).
  - Compares Pure_RL_Stage3 (wm=0) vs WM_4step_Stage3 (H=4, wm=1.5).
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

# Actions: 0:N, 1:S, 2:W, 3:E, 4:Jump, 5:Eat, 6:Stay, 7:ピ, 8:ウ, 9:マ, 10:カ, 11:ト, 12:ソ
N_ACTIONS = 13
N_AUD = 7  # 0:silence, 1:ピ, 2:ウ, 3:マ, 4:カ, 5:ト, 6:ソ
OBS_DIM = 81 + 4 + 4 + N_AUD  # 96-dim

TOK_NAMES = ["_", "ピ", "ウ", "マ", "カ", "ト", "ソ"]
ZONE_SPOTS = [
    (2, 0, 1),  # Zone 0: North Elevated Shelf (z=1) -> カ(4)
    (0, 4, 0),  # Zone 1: South-West Floor (z=0)     -> ト(5)
    (4, 4, 0),  # Zone 2: South-East Floor (z=0)     -> ソ(6)
]

# 9 cells: cell_id = need * 3 + zone
# Held-out cells (STRICT 0 training exposures):
#   cell 5 = (Thirst=1, SE=2) -> ウ・ソ (2, 6)
#   cell 7 = (Warmth=2, SW=1) -> マ・ト (3, 5)
TRAIN_CELLS = (0, 1, 2, 3, 4, 6, 8)
HOLDOUT_CELLS = (5, 7)


class Voxel3DStage3World:
    def __init__(self, rng, allowed_cells=TRAIN_CELLS):
        self.rng = rng
        self.allowed_cells = tuple(allowed_cells)
        self.GX, self.GY, self.GZ = 5, 5, 3
        self.static_grid = np.zeros((self.GX, self.GY, self.GZ), dtype=np.int32)
        # Wall at y=2 separating North Shelf zone from South zones
        for x in range(self.GX):
            self.static_grid[x, 2, 0] = V_WALL
            self.static_grid[x, 2, 1] = V_WALL
        # Wall at x=2 (y=3..4) separating South-West and South-East zones
        for y in (3, 4):
            self.static_grid[2, y, 0] = V_WALL
            self.static_grid[2, y, 1] = V_WALL
        # Climbable wooden step + elevated shelf base in North zone
        self.static_grid[1, 0, 0] = V_STEP
        self.static_grid[2, 0, 0] = V_STEP
        self.reset()

    def reset(self, force_cell=None):
        if force_cell is None:
            cell = int(self.allowed_cells[int(self.rng.integers(0, len(self.allowed_cells)))])
        else:
            cell = int(force_cell)
        self.cell = cell
        self.target_need = cell // 3  # 0:Hunger(Red), 1:Thirst(Blue), 2:Warmth(Yellow)
        self.target_zone = cell % 3   # 0:North Shelf, 1:SW Floor, 2:SE Floor

        if self.target_zone == 0:
            starts = [(1, 0, 1), (2, 0, 1), (1, 1, 0), (2, 1, 0), (3, 1, 0)]
        elif self.target_zone == 1:
            starts = [(0, 3, 0), (1, 3, 0), (1, 4, 0)]
        else:
            starts = [(3, 3, 0), (4, 3, 0), (3, 4, 0)]
        self.x, self.y, self.z = starts[int(self.rng.integers(0, len(starts)))]

        self.hunger = float(self.rng.uniform(4.5, 8.5)) if self.target_need == 0 else float(self.rng.uniform(16.0, 20.0))
        self.thirst = float(self.rng.uniform(4.5, 8.5)) if self.target_need == 1 else float(self.rng.uniform(16.0, 20.0))
        self.warmth = float(self.rng.uniform(4.5, 8.5)) if self.target_need == 2 else float(self.rng.uniform(16.0, 20.0))
        self.hp = 20.0
        self.block = None
        self.parent_cd = 0
        self.last_heard = 0
        self.recent_sounds = []
        self.step_count = 0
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
                    else:
                        vol[dz + 1, dy + 1, dx + 1] = VOXEL_RGB[self.static_grid[nx, ny, nz]]

        intero = np.array([self.hunger / 20.0, self.thirst / 20.0, self.warmth / 20.0, self.hp / 20.0], dtype=np.float32)
        on_ground = 1.0 if (self.z == 0 or self._is_solid(self.x, self.y, self.z - 1)) else 0.0
        proprio = np.array([self.x / 4.0, self.y / 4.0, self.z / 2.0, on_ground], dtype=np.float32)
        aud = np.zeros(N_AUD, dtype=np.float32)
        aud[self.last_heard] = 1.0
        return np.concatenate([vol.reshape(-1), intero, proprio, aud], axis=0)

    def step(self, action):
        self.step_count += 1
        reward = 0.03  # pure survival tick (ZERO language reward!)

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
        elif action == 4:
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
                    reward += 1.2 * (gain / 12.0)
                    self.block = None

        if action != 4 and self.z > 0 and not self._is_solid(self.x, self.y, self.z - 1):
            self.z -= 1

        sound = 0
        if action >= 7:
            sound = action - 6  # 1..6 (ピ, ウ, マ, カ, ト, ソ)
            reward -= 0.012

        if sound != 0:
            self.recent_sounds.append(sound)
            if len(self.recent_sounds) > 2:
                self.recent_sounds.pop(0)

        if self.parent_cd > 0:
            self.parent_cd -= 1

        # Compositional Parent (ZERO language reward! Drops block ONLY if s1 in {1,2,3} and s2 in {4,5,6}):
        if self.parent_cd == 0 and self.block is None and len(self.recent_sounds) == 2:
            s1, s2 = self.recent_sounds[0], self.recent_sounds[1]
            if s1 in (1, 2, 3) and s2 in (4, 5, 6):
                drop_color = s1 - 1
                bx, by, bz = ZONE_SPOTS[s2 - 4]
                self.block = [bx, by, bz, drop_color, 18]
                self.parent_cd = 6
                self.recent_sounds.clear()

        self.last_heard = sound

        # Drain ONLY the episode's active need (guarantees 0 accidental exposures to held-out cells!)
        if self.target_need == 0:
            self.hunger = max(0.0, self.hunger - 0.30)
            self.thirst = max(15.0, self.thirst); self.warmth = max(15.0, self.warmth)
        elif self.target_need == 1:
            self.thirst = max(0.0, self.thirst - 0.30)
            self.hunger = max(15.0, self.hunger); self.warmth = max(15.0, self.warmth)
        else:
            self.warmth = max(0.0, self.warmth - 0.30)
            self.hunger = max(15.0, self.hunger); self.thirst = max(15.0, self.thirst)

        if self.hunger <= 0.0 or self.thirst <= 0.0 or self.warmth <= 0.0:
            self.hp -= 1.5
        if self.hunger > 4.0 and self.thirst > 4.0 and self.warmth > 4.0:
            self.hp = min(20.0, self.hp + 0.15)

        done = (self.hp <= 0.0) or (self.step_count >= 90)
        if self.hp <= 0.0:
            reward -= 2.5
        return self.get_obs(), reward, done


class Stage3WorldModelNet(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_actions=N_ACTIONS, d_model=128):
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
        self.pi_head = nn.Linear(d_model, n_actions)
        self.v_head = nn.Linear(d_model, 1)
        self.dyn_net = nn.Sequential(
            nn.Linear(d_model + n_actions, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.dyn_ln = nn.LayerNorm(d_model)
        self.obs_dec = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, obs_dim),
        )

    def warm_start_from_stage1_5(self, ckpt_path, device):
        """Transfer 3D visual/intero/proprio encoder, GRU, and 3D physical decoders; fresh vocal/auditory dims."""
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        with torch.no_grad():
            # obs_enc.0: (128, 96) <- (128, 92) for first 89 visual+intero+proprio dims
            self.obs_enc[0].weight[:, :89].copy_(sd["obs_enc.0.weight"][:, :89])
            self.obs_enc[0].bias.copy_(sd["obs_enc.0.bias"])
            for k in ("obs_enc.1.weight", "obs_enc.1.bias", "obs_enc.3.weight", "obs_enc.3.bias", "obs_enc.4.weight", "obs_enc.4.bias"):
                self.state_dict()[k].copy_(sd[k])
            for k in ("gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0"):
                self.state_dict()[k].copy_(sd[k])
            # dyn_net: copy latent & first 7 physical action columns
            self.dyn_net[0].weight[:, :self.d_model + 7].copy_(sd["dyn_net.0.weight"][:, :self.d_model + 7])
            self.dyn_net[0].bias.copy_(sd["dyn_net.0.bias"])
            self.dyn_net[2].weight.copy_(sd["dyn_net.2.weight"])
            self.dyn_net[2].bias.copy_(sd["dyn_net.2.bias"])
            self.dyn_ln.weight.copy_(sd["dyn_ln.weight"])
            self.dyn_ln.bias.copy_(sd["dyn_ln.bias"])
            # obs_dec: copy first 89 visual+intero+proprio output rows
            self.obs_dec[0].weight.copy_(sd["obs_dec.0.weight"])
            self.obs_dec[0].bias.copy_(sd["obs_dec.0.bias"])
            self.obs_dec[2].weight[:89].copy_(sd["obs_dec.2.weight"][:89])
            self.obs_dec[2].bias[:89].copy_(sd["obs_dec.2.bias"][:89])
            # Fresh policy & value heads -> ZERO vocal bias!
            nn.init.orthogonal_(self.pi_head.weight, gain=0.01)
            nn.init.zeros_(self.pi_head.bias)
            nn.init.orthogonal_(self.v_head.weight, gain=1.0)
            nn.init.zeros_(self.v_head.bias)

    def step_gru(self, obs_b, h_prev):
        e = self.obs_enc(obs_b).unsqueeze(0)
        out, h_new = self.gru(e, h_prev)
        h = out.squeeze(0)
        return self.pi_head(h), self.v_head(h).squeeze(-1), h, h_new

    def imagine_step(self, z, act_oh):
        dz = self.dyn_net(torch.cat([z, act_oh], dim=-1))
        z_next = self.dyn_ln(z + dz)
        return z_next, self.obs_dec(z_next)


def eval_stage3(model, device, n_trials_per_cell=150, seed=7070, mute_self_audio=False):
    """
    Rigorous silent evaluation using ALL trials (n_trials_per_cell) as denominator:
      - exact: p == (need+1, zone+4)
      - any_order: p in {(need+1, zone+4), (zone+4, need+1)}
      - need: strict slot-1 match (p[0] == need+1)
      - zone: strict slot-2 match (p[1] == zone+4)
      - emission_rate: % of trials emitting >= 2 sounds within horizon
      - stutter_rate: % of 2-sound emissions with identical symbols (p[0] == p[1])
    """
    model.eval()
    rng = np.random.default_rng(seed)
    results = {}
    train_accs, hold_accs = [], []
    train_any_accs, hold_any_accs = [], []
    hold_need_accs, hold_zone_accs = [], []
    hold_emit_rates, hold_stutter_rates = [], []

    for cell in range(9):
        need = cell // 3
        zone = cell % 3
        target_pair = (need + 1, zone + 4)
        rev_pair = (zone + 4, need + 1)
        exact, any_ord, need_ok, zone_ok, emitted, stutter = 0, 0, 0, 0, 0, 0
        counts = {}
        for tr in range(n_trials_per_cell):
            env = Voxel3DStage3World(np.random.default_rng(seed * 100 + cell * 1000 + tr), allowed_cells=(cell,))
            obs = env.reset(force_cell=cell)
            h = torch.zeros(1, 1, model.d_model, device=device)
            snd_buf = []
            for _ in range(35):
                with torch.no_grad():
                    logits, _, _, h = model.step_gru(torch.from_numpy(obs[None, :]).to(device), h)
                    probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
                act = int(rng.choice(N_ACTIONS, p=probs))
                if act >= 7:
                    snd_buf.append(act - 6)
                    if len(snd_buf) == 2:
                        p = (snd_buf[0], snd_buf[1])
                        emitted += 1
                        if p[0] == p[1]:
                            stutter += 1
                        if p == target_pair:
                            exact += 1
                        if p in (target_pair, rev_pair):
                            any_ord += 1
                        if p[0] == target_pair[0]:  # strict slot-1 match
                            need_ok += 1
                        if p[1] == target_pair[1]:  # strict slot-2 match
                            zone_ok += 1
                        lbl = TOK_NAMES[p[0]] + TOK_NAMES[p[1]]
                        counts[lbl] = counts.get(lbl, 0) + 1
                        break
                obs, _, done = env.step(act)
                if mute_self_audio:
                    obs[89:96] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                if done:
                    break
        denom = max(1, n_trials_per_cell)
        ex_pct = round(100.0 * exact / denom, 1)
        any_pct = round(100.0 * any_ord / denom, 1)
        nd_pct = round(100.0 * need_ok / denom, 1)
        zn_pct = round(100.0 * zone_ok / denom, 1)
        emit_pct = round(100.0 * emitted / denom, 1)
        stut_pct = round(100.0 * stutter / max(1, emitted), 1)
        top3 = sorted(counts.items(), key=lambda x: -x[1])[:3]
        key = f"cell{cell}_{TOK_NAMES[target_pair[0]]}{TOK_NAMES[target_pair[1]]}{'_HOLDOUT' if cell in HOLDOUT_CELLS else ''}"
        results[key] = {
            "exact": ex_pct,
            "any_order": any_pct,
            "need": nd_pct,
            "zone": zn_pct,
            "emitted": emitted,
            "n_trials": n_trials_per_cell,
            "emission_rate": emit_pct,
            "stutter_rate": stut_pct,
            "top3": top3,
        }
        if cell in TRAIN_CELLS:
            train_accs.append(ex_pct)
            train_any_accs.append(any_pct)
        else:
            hold_accs.append(ex_pct)
            hold_any_accs.append(any_pct)
            hold_need_accs.append(nd_pct)
            hold_zone_accs.append(zn_pct)
            hold_emit_rates.append(emit_pct)
            hold_stutter_rates.append(stut_pct)

    return {
        "train7_avg_exact": round(float(np.mean(train_accs)), 1),
        "train7_avg_any_order": round(float(np.mean(train_any_accs)), 1),
        "holdout2_avg_exact": round(float(np.mean(hold_accs)), 1),
        "holdout2_avg_any_order": round(float(np.mean(hold_any_accs)), 1),
        "holdout2_need_acc": round(float(np.mean(hold_need_accs)), 1),
        "holdout2_zone_acc": round(float(np.mean(hold_zone_accs)), 1),
        "holdout2_emission_rate": round(float(np.mean(hold_emit_rates)), 1),
        "holdout2_stutter_rate": round(float(np.mean(hold_stutter_rates)), 1),
        "per_cell": results,
    }


def train_stage3(name, ckpt_path, wm_coef, rollout_horizon, device, n_updates=750, seed=88):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_envs = 96
    rollout_len = 24
    gamma = 0.96

    envs = [Voxel3DStage3World(np.random.default_rng(seed * 1000 + i), allowed_cells=TRAIN_CELLS) for i in range(n_envs)]
    model = Stage3WorldModelNet(obs_dim=OBS_DIM, n_actions=N_ACTIONS, d_model=128).to(device)
    model.warm_start_from_stage1_5(ckpt_path, device)

    ev0 = eval_stage3(model, device, n_trials_per_cell=60, seed=7070)
    print(f"  [{name} u=0 ZERO-LEAKAGE] Train7={ev0['train7_avg_exact']}% | Holdout2={ev0['holdout2_avg_exact']}% (chance=2.8%)", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_updates, eta_min=1.5e-4)

    obs_cur = np.stack([e.reset() for e in envs], axis=0)
    h_cur = torch.zeros(1, n_envs, model.d_model, device=device)

    history = []
    for u in range(1, n_updates + 1):
        model.train()
        frac = u / n_updates
        ent_c = max(0.012, 0.032 * (1.0 - 0.62 * frac))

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

        obs_t = torch.from_numpy(obs_buf).to(device)
        act_t = torch.from_numpy(act_buf).to(device)
        ret_t = torch.from_numpy(ret_buf).to(device)
        done_t = torch.from_numpy(done_buf).to(device)
        nxt_t = torch.from_numpy(nxt_buf).to(device)

        h = h_init
        logits_list, val_list, h_list = [], [], []
        for st in range(rollout_len):
            lg, vl, hv, h_next = model.step_gru(obs_t[st], h)
            logits_list.append(lg); val_list.append(vl); h_list.append(hv)
            h = h_next * (1.0 - done_t[st]).view(1, n_envs, 1)

        logits_all = torch.stack(logits_list, dim=0)
        val_all = torch.stack(val_list, dim=0)
        h_all = torch.stack(h_list, dim=0)

        adv = ret_t - val_all.detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        dist = torch.distributions.Categorical(logits=logits_all)
        loss_pi = -(dist.log_prob(act_t) * adv).mean()
        loss_ent = -ent_c * dist.entropy().mean()
        loss_v = 0.5 * F.mse_loss(val_all, ret_t)

        if wm_coef > 0.0 and rollout_horizon >= 1:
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

        if u in (250, 500):
            mid = eval_stage3(model, device, n_trials_per_cell=80, seed=7070)
            rec = {"u": u, "sec": round(time.time() - t0, 1), "train7": mid["train7_avg_exact"], "holdout2": mid["holdout2_avg_exact"], "need": mid["holdout2_need_acc"], "zone": mid["holdout2_zone_acc"]}
            history.append(rec)
            print(f"  [{name} u={u}/{n_updates} {rec['sec']}s] Train7={rec['train7']}% | ZERO-SHOT Holdout2={rec['holdout2']}% (Need={rec['need']}% Zone={rec['zone']}%)", flush=True)

    final_intact = eval_stage3(model, device, n_trials_per_cell=150, seed=8080, mute_self_audio=False)
    final_muted = eval_stage3(model, device, n_trials_per_cell=150, seed=8080, mute_self_audio=True)

    res = {
        "elapsed_sec": round(time.time() - t0, 1),
        "u0_check": ev0,
        "history": history,
        "final_intact": final_intact,
        "final_muted": final_muted,
    }
    print(f"\n[{name}] ({res['elapsed_sec']}s) Train7={final_intact['train7_avg_exact']}% | ZERO-SHOT Holdout2={final_intact['holdout2_avg_exact']}% (Need={final_intact['holdout2_need_acc']}% Zone={final_intact['holdout2_zone_acc']}%)", flush=True)
    print(f"  Muted Self-Audio -> Train7={final_muted['train7_avg_exact']}% | Holdout2={final_muted['holdout2_avg_exact']}%", flush=True)
    for k, v in final_intact["per_cell"].items():
        if "HOLDOUT" in k:
            print(f"  {k}: Exact={v['exact']}% (Need={v['need']}% Zone={v['zone']}%) top3={v['top3']}", flush=True)
    tag = name.split()[0].lower()
    torch.save(model.state_dict(), f"D:/voxel_baby_exp/stage3_{tag}.pt")
    return res


def main():
    n_updates = int(sys.argv[1]) if len(sys.argv) > 1 else 750
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 3 Vocabulary & 3D Concept Expansion (6 proto-words, 3x3=9, chance=2.8%, n_updates={n_updates}) | Device: {device}", flush=True)

    res_rl = train_stage3("Pure_RL_Stage3 (wm=0)", "D:/voxel_baby_exp/stage1_5_pure_rl_gru.pt", wm_coef=0.0, rollout_horizon=0, device=device, n_updates=n_updates, seed=88)
    res_wm = train_stage3("WM_4step_Stage3 (H=4)", "D:/voxel_baby_exp/stage1_5_wm_4step_gru.pt", wm_coef=1.5, rollout_horizon=4, device=device, n_updates=n_updates, seed=88)

    out = {"n_updates": n_updates, "pure_rl_stage3": res_rl, "wm_4step_stage3": res_wm}
    with open("D:/voxel_baby_exp/stage3_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nSTAGE 3 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
