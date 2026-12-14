"""
STAGE 3.6: Single-Symbol 3D Location Grounding via Context A (30% Universal Treat) in a Fixed-Rule Parent World
Mechanistic design:
  - Why did Stage 3 / 3.5b stutter ウウ/ママ (4.0-8.3% zero-shot)?
    Because location symbols (カ/ト/ソ) had no standalone payoff in the fixed-rule environment.
  - Stage 3.6 mixes 30% Context A (Single-Symbol 3D Location Grounding) with 70% Context C (Train-7 2-symbol):
      * Context A (30%, Location-Only): All 3 needs are symmetric (7.0-9.5).
        Emitting a SINGLE 3D-zone symbol (カ/ト/ソ) drops a universal treat (+6 to all needs) at that 3D zone,
        individually anchoring カ=North Shelf(z=1), ト=SW Floor, ソ=SE Floor without exposing Holdout pairs.
      * Context C (70%, Full 2-Symbol): ONLY the 7 training cells (0 exposures to ウ・ソ and マ・ト!).
        Emitting [Need(ピ/ウ/マ)] + [Zone(カ/ト/ソ)] drops that color block at that 3D zone via the hardcoded rule table.
  - No extrinsic language reward (homeostatic/survival reward only), 0 exposures to Holdout A (ウ・ソ) and Holdout B (マ・ト),
    evaluated on the 100%-silent-parent eval_stage3 (random pair chance = 1/36 = 2.78%).
"""
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/voxel_baby_exp")
from stage3_vocab_3d_concepts import (
    Voxel3DStage3World, Stage3WorldModelNet, OBS_DIM, N_ACTIONS,
    TOK_NAMES, ZONE_SPOTS, TRAIN_CELLS, HOLDOUT_CELLS, eval_stage3,
    V_WALL, V_STEP, VOXEL_RGB, OCCLUDED_RGB, N_AUD
)

TREAT_RGB = np.array([0.20, 0.90, 0.45], dtype=np.float32)  # Universal green treat for single-word zone grounding


class Voxel3DStage36World(Voxel3DStage3World):
    """3-zone 3D world supporting both Context A (30% single-word 3D zone grounding) and Context C (70% 2-word on 7 train cells)."""
    def __init__(self, rng, allowed_cells=TRAIN_CELLS, single_word_prob=0.30):
        self.single_word_prob = single_word_prob
        super().__init__(rng, allowed_cells=allowed_cells)

    def reset(self, force_cell=None):
        self.is_zone_only = (force_cell is None) and (self.rng.random() < self.single_word_prob)
        if self.is_zone_only:
            # Context A: all 3 needs symmetric (8.0) -> ZERO leakage of (Thirst, SE) or (Warmth, SW)!
            self.target_need = -1
            self.target_zone = int(self.rng.integers(0, 3))
            self.cell = -1
        else:
            cell = int(self.allowed_cells[int(self.rng.integers(0, len(self.allowed_cells)))]) if force_cell is None else int(force_cell)
            self.cell = cell
            self.target_need = cell // 3
            self.target_zone = cell % 3

        if self.target_zone == 0:
            starts = [(1, 0, 1), (2, 0, 1), (1, 1, 0), (2, 1, 0), (3, 1, 0)]
        elif self.target_zone == 1:
            starts = [(0, 3, 0), (1, 3, 0), (1, 4, 0)]
        else:
            starts = [(3, 3, 0), (4, 3, 0), (3, 4, 0)]
        self.x, self.y, self.z = starts[int(self.rng.integers(0, len(starts)))]

        if self.is_zone_only:
            v = float(self.rng.uniform(7.0, 9.5))
            self.hunger = v; self.thirst = v; self.warmth = v
        else:
            self.hunger = float(self.rng.uniform(4.5, 8.5)) if self.target_need == 0 else float(self.rng.uniform(16.0, 20.0))
            self.thirst = float(self.rng.uniform(4.5, 8.5)) if self.target_need == 1 else float(self.rng.uniform(16.0, 20.0))
            self.warmth = float(self.rng.uniform(4.5, 8.5)) if self.target_need == 2 else float(self.rng.uniform(16.0, 20.0))

        self.hp = 20.0
        self.block = None  # [bx, by, bz, color_id(0/1/2 or 3=treat), ttl]
        self.parent_cd = 0
        self.last_heard = 0
        self.recent_sounds = []
        self.pending_need = 0
        self.pending_ttl = 0
        self.step_count = 0
        return self.get_obs()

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
                        vol[dz + 1, dy + 1, dx + 1] = TREAT_RGB if self.block[3] == 3 else VOXEL_RGB[3 + self.block[3]]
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
        if self.pending_ttl > 0:
            self.pending_ttl -= 1
            if self.pending_ttl == 0:
                self.pending_need = 0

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
                    if c == 3:  # Universal treat (Context A)
                        g = (min(20.0, self.hunger + 6.0) - self.hunger +
                             min(20.0, self.thirst + 6.0) - self.thirst +
                             min(20.0, self.warmth + 6.0) - self.warmth) / 18.0
                        self.hunger = min(20.0, self.hunger + 6.0)
                        self.thirst = min(20.0, self.thirst + 6.0)
                        self.warmth = min(20.0, self.warmth + 6.0)
                        reward += 1.2 * g
                    elif c == 0:
                        gain = min(20.0, self.hunger + 12.0) - self.hunger
                        self.hunger = min(20.0, self.hunger + 12.0)
                        reward += 1.2 * (gain / 12.0)
                    elif c == 1:
                        gain = min(20.0, self.thirst + 12.0) - self.thirst
                        self.thirst = min(20.0, self.thirst + 12.0)
                        reward += 1.2 * (gain / 12.0)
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

        if self.parent_cd > 0:
            self.parent_cd -= 1

        # Natural grounded parent response (ZERO language reward!):
        if self.parent_cd == 0 and self.block is None and sound != 0:
            if self.is_zone_only:
                # Context A: SINGLE zone word (カ/ト/ソ) drops universal treat at that 3D zone!
                if sound in (4, 5, 6):
                    bx, by, bz = ZONE_SPOTS[sound - 4]
                    self.block = [bx, by, bz, 3, 18]
                    self.parent_cd = 6
            else:
                # Context C (7 train cells): Need word sets color, Zone word drops that color at that zone!
                if sound in (1, 2, 3):
                    self.pending_need = sound
                    self.pending_ttl = 5
                elif sound in (4, 5, 6) and self.pending_need in (1, 2, 3):
                    drop_color = self.pending_need - 1
                    bx, by, bz = ZONE_SPOTS[sound - 4]
                    self.block = [bx, by, bz, drop_color, 18]
                    self.parent_cd = 6
                    self.pending_need = 0
                    self.pending_ttl = 0

        self.last_heard = sound

        if self.is_zone_only:
            self.hunger = max(0.0, self.hunger - 0.18)
            self.thirst = max(0.0, self.thirst - 0.18)
            self.warmth = max(0.0, self.warmth - 0.18)
        elif self.target_need == 0:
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


def train_stage36(name, ckpt_path, wm_coef, rollout_horizon, device, n_updates=750, seed=88):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_envs = 96
    rollout_len = 24
    gamma = 0.96

    envs = [Voxel3DStage36World(np.random.default_rng(seed * 1000 + i), allowed_cells=TRAIN_CELLS, single_word_prob=0.30) for i in range(n_envs)]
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
            print(f"  [{name} u={u}/{n_updates} {rec['sec']}s] SILENT-TEST Train7={rec['train7']}% | ZERO-SHOT Holdout2={rec['holdout2']}% (Need={rec['need']}% Zone={rec['zone']}%)", flush=True)

    final_intact = eval_stage3(model, device, n_trials_per_cell=150, seed=8080, mute_self_audio=False)
    final_muted = eval_stage3(model, device, n_trials_per_cell=150, seed=8080, mute_self_audio=True)

    res = {"elapsed_sec": round(time.time() - t0, 1), "u0_check": ev0, "history": history, "final_intact": final_intact, "final_muted": final_muted}
    print(f"\n[{name}] ({res['elapsed_sec']}s) SILENT-TEST Train7={final_intact['train7_avg_exact']}% | ZERO-SHOT Holdout2={final_intact['holdout2_avg_exact']}% (Need={final_intact['holdout2_need_acc']}% Zone={final_intact['holdout2_zone_acc']}%)", flush=True)
    print(f"  Muted Self-Audio -> Train7={final_muted['train7_avg_exact']}% | Holdout2={final_muted['holdout2_avg_exact']}%", flush=True)
    for k, v in final_intact["per_cell"].items():
        if "HOLDOUT" in k:
            print(f"  {k}: Exact={v['exact']}% (Need={v['need']}% Zone={v['zone']}%) top3={v['top3']}", flush=True)
    tag = name.split()[0].lower()
    torch.save(model.state_dict(), f"D:/voxel_baby_exp/stage3_6_{tag}.pt")
    return res


def main():
    n_updates = int(sys.argv[1]) if len(sys.argv) > 1 else 750
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 3.6 Single-Word 3D Grounding (6 proto-words, chance=2.8%, n_updates={n_updates}) | Device: {device}", flush=True)

    res_rl = train_stage36("Pure_RL_Stage36 (wm=0)", "D:/voxel_baby_exp/stage1_5_pure_rl_gru.pt", wm_coef=0.0, rollout_horizon=0, device=device, n_updates=n_updates, seed=88)
    res_wm = train_stage36("WM_4step_Stage36 (H=4)", "D:/voxel_baby_exp/stage1_5_wm_4step_gru.pt", wm_coef=1.5, rollout_horizon=4, device=device, n_updates=n_updates, seed=88)

    out = {"n_updates": n_updates, "pure_rl_stage36": res_rl, "wm_4step_stage36": res_wm}
    with open("D:/voxel_baby_exp/stage3_6_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nSTAGE 3.6 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
