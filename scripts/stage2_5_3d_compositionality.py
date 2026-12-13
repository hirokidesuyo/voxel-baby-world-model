"""
STAGE 2.5: Strict Zero-Shot 3D Compositionality Test in Minimal 2-Sound Space ("ピッ"/"ウー")
  - Compositional Structure (2x2 = 4 cells, ZERO natural language, ZERO language rewards):
      * 1st sound = Internal Need:      ピッ(1) = Thirst(Blue),   ウー(2) = Hunger(Red)
      * 2nd sound = 3D Level/Location:  ピッ(1) = Shelf(z=1, N),  ウー(2) = Floor(z=0, S)
  - Training cells (ONLY 3 of 4):
      * (Thirst, Shelf z=1) -> ピッ・ピッ (1,1)
      * (Thirst, Floor z=0) -> ピッ・ウー (1,2)
      * (Hunger, Shelf z=1) -> ウー・ピッ (2,1)
  - STRICT ZERO-SHOT HOLDOUT (0 TRAINING EXPOSURES):
      * (Hunger, Floor z=0) -> ウー・ウー (2,2)
  - Zero-Leakage Guarantee:
      * Loads Stage 1.5 pretrained 3D backbone (Pure_RL_GRU vs WM_4step_GRU)
      * Re-initializes pi_head & v_head fresh (verified uniform ~25% at u=0)
      * Need-to-sound mapping flipped from Stage 1.5/2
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
sys.path.insert(0, "D:/voxel_baby_exp")
from stage1_5_multistep_3d_wm import (
    Voxel3DWorldV2, RecurrentWorldModel3DNet, OBS_DIM, N_ACTIONS,
    V_WALL, V_STEP, compute_mi
)


class Voxel3DCompWorld(Voxel3DWorldV2):
    """
    3D Voxel World with a divider wall at y=2 separating:
      - North Elevated Shelf zone (y<=1, climbable wooden step to z=1, supply at (2,0,1))
      - South Floor zone (y>=3, flat z=0 floor, supply at (2,4,0))
    """
    def __init__(self, rng, allowed_cells=(0, 1, 2)):
        self.allowed_cells = tuple(allowed_cells)
        super().__init__(rng)
        # Add divider wall at y=2 (z=0..1) so North Shelf and South Floor are physically separated
        for x in range(self.GX):
            self.static_grid[x, 2, 0] = V_WALL
            self.static_grid[x, 2, 1] = V_WALL
        self.reset()

    def reset(self, force_cell=None):
        # Cell encoding:
        #   0: (Thirst, Shelf z=1) -> (1,1)
        #   1: (Thirst, Floor z=0) -> (1,2)
        #   2: (Hunger, Shelf z=1) -> (2,1)
        #   3: (Hunger, Floor z=0) -> (2,2) [HELD OUT!]
        if force_cell is None:
            cell = int(self.allowed_cells[int(self.rng.integers(0, len(self.allowed_cells)))])
        else:
            cell = int(force_cell)
        self.cell = cell
        self.target_need = 1 if cell in (0, 1) else 0  # 1=Thirst(Blue), 0=Hunger(Red)
        self.target_loc = 0 if cell in (0, 2) else 1   # 0=Shelf(z=1), 1=Floor(z=0)

        if self.target_loc == 0:
            # North Shelf zone
            starts = [(1, 0, 1), (2, 0, 1), (1, 1, 0), (2, 1, 0), (3, 1, 0)]
        else:
            # South Floor zone
            starts = [(1, 3, 0), (2, 3, 0), (3, 3, 0), (1, 4, 0), (3, 4, 0)]
        self.x, self.y, self.z = starts[int(self.rng.integers(0, len(starts)))]

        if self.target_need == 1:  # Thirst low
            self.thirst = float(self.rng.uniform(4.5, 8.5))
            self.hunger = float(self.rng.uniform(16.0, 20.0))
        else:                      # Hunger low
            self.hunger = float(self.rng.uniform(4.5, 8.5))
            self.thirst = float(self.rng.uniform(16.0, 20.0))
        self.warmth = 18.0
        self.hp = 20.0
        self.block = None
        self.parent_cd = 0
        self.last_heard = 0
        self.recent_sounds = []
        self.step_count = 0
        self.last_block_visible = False
        return self.get_obs()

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
                    if c == 0:  # Red -> Hunger
                        gain = min(20.0, self.hunger + 12.0) - self.hunger
                        self.hunger = min(20.0, self.hunger + 12.0)
                    else:       # Blue -> Thirst
                        gain = min(20.0, self.thirst + 12.0) - self.thirst
                        self.thirst = min(20.0, self.thirst + 12.0)
                    reward += 1.2 * (gain / 12.0)
                    self.block = None

        if action != 4 and self.z > 0 and not self._is_solid(self.x, self.y, self.z - 1):
            self.z -= 1

        sound = 0
        if action == 7:
            sound = 1  # ピッ
            reward -= 0.012
        elif action == 8:
            sound = 2  # ウー
            reward -= 0.012

        if sound != 0:
            self.recent_sounds.append(sound)
            if len(self.recent_sounds) > 2:
                self.recent_sounds.pop(0)

        if self.parent_cd > 0:
            self.parent_cd -= 1

        # Compositional Parent: 1st sound -> Color (1=Blue/Thirst, 2=Red/Hunger), 2nd sound -> 3D Spot (1=Shelf, 2=Floor)
        if self.parent_cd == 0 and self.block is None and len(self.recent_sounds) == 2:
            s1, s2 = self.recent_sounds[0], self.recent_sounds[1]
            drop_color = 1 if s1 == 1 else 0  # 1=Blue(Thirst), 0=Red(Hunger)
            bx, by, bz = (2, 0, 1) if s2 == 1 else (2, 4, 0)
            self.block = [bx, by, bz, drop_color, 18]
            self.parent_cd = 6
            self.recent_sounds.clear()

        self.last_heard = sound

        # Drain ONLY the episode's active need so training NEVER accidentally drifts into the held-out cell!
        if self.target_need == 1:
            self.thirst = max(0.0, self.thirst - 0.30)
            self.hunger = min(20.0, max(15.0, self.hunger))
        else:
            self.hunger = max(0.0, self.hunger - 0.30)
            self.thirst = min(20.0, max(15.0, self.thirst))

        if self.hunger <= 0.0: self.hp -= 1.5
        if self.thirst <= 0.0: self.hp -= 1.5
        if self.hunger > 4.0 and self.thirst > 4.0:
            self.hp = min(20.0, self.hp + 0.15)

        done = (self.hp <= 0.0) or (self.step_count >= 90)
        if self.hp <= 0.0:
            reward -= 2.5
        return self.get_obs(), reward, done


def eval_zeroshot_comp(model, device, n_trials_per_cell=200, seed=5050):
    """
    Evaluate all 4 cells (3 trained + 1 STRICT ZERO-SHOT HOLDOUT) in silent-parent trials.
    Records the FIRST complete 2-sound pair emitted in each trial.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    pair_to_idx = {(1, 1): 0, (1, 2): 1, (2, 1): 2, (2, 2): 3}
    mat = np.zeros((4, 4), dtype=np.int64)
    emitted = np.zeros(4, dtype=np.int64)

    for cell in range(4):
        for tr in range(n_trials_per_cell):
            env = Voxel3DCompWorld(np.random.default_rng(seed * 100 + cell * 1000 + tr), allowed_cells=(cell,))
            obs = env.reset(force_cell=cell)
            h = torch.zeros(1, 1, model.d_model, device=device)
            snd_buf = []
            for _ in range(35):
                with torch.no_grad():
                    logits, _, _, h = model.step_gru(torch.from_numpy(obs[None, :]).to(device), h)
                    probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
                act = int(rng.choice(N_ACTIONS, p=probs))
                if act in (7, 8):
                    snd_buf.append(1 if act == 7 else 2)
                    if len(snd_buf) == 2:
                        mat[cell, pair_to_idx[tuple(snd_buf)]] += 1
                        emitted[cell] += 1
                        break
                obs, _, done = env.step(act)
                if done:
                    break

    cell_names = ["Thirst×Shelf(ピッピッ)", "Thirst×Floor(ピッウー)", "Hunger×Shelf(ウーピッ)", "HOLDOUT:Hunger×Floor(ウーウー)"]
    per_cell = {}
    for c in range(4):
        tot = max(1, int(mat[c].sum()))
        exact = round(100.0 * mat[c, c] / tot, 1)
        # Need slot (1st sound): c in (0,1)->col in (0,1); c in (2,3)->col in (2,3)
        need_ok = mat[c, 0] + mat[c, 1] if c in (0, 1) else mat[c, 2] + mat[c, 3]
        # Loc slot (2nd sound): c in (0,2)->col in (0,2); c in (1,3)->col in (1,3)
        loc_ok = mat[c, 0] + mat[c, 2] if c in (0, 2) else mat[c, 1] + mat[c, 3]
        per_cell[cell_names[c]] = {
            "exact_acc": exact,
            "need_slot_acc": round(100.0 * need_ok / tot, 1),
            "loc_slot_acc": round(100.0 * loc_ok / tot, 1),
            "dist": mat[c].tolist(),
            "n_emitted": int(mat[c].sum()),
        }
    train_avg = round(float(np.mean([per_cell[cell_names[c]]["exact_acc"] for c in (0, 1, 2)])), 1)
    holdout_exact = per_cell[cell_names[3]]["exact_acc"]
    return {
        "train3_avg_exact": train_avg,
        "holdout_exact": holdout_exact,
        "holdout_need_acc": per_cell[cell_names[3]]["need_slot_acc"],
        "holdout_loc_acc": per_cell[cell_names[3]]["loc_slot_acc"],
        "holdout_dist": mat[3].tolist(),
        "mi_4x4": round(compute_mi(mat), 4),
        "per_cell": per_cell,
        "mat_4x4": mat.tolist(),
    }


def train_stage2_5(name, ckpt_path, wm_coef, rollout_horizon, device, n_updates=550, seed=77):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_envs = 96
    rollout_len = 24
    gamma = 0.96

    # STRICT: ONLY cells (0, 1, 2) during training! Cell 3 has 0 exposures!
    envs = [Voxel3DCompWorld(np.random.default_rng(seed * 1000 + i), allowed_cells=(0, 1, 2)) for i in range(n_envs)]
    model = RecurrentWorldModel3DNet(obs_dim=OBS_DIM, d_model=128).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    # Re-initialize policy & value heads fresh -> ZERO vocal bias leakage from Stage 1.5!
    nn.init.orthogonal_(model.pi_head.weight, gain=0.01)
    nn.init.zeros_(model.pi_head.bias)
    nn.init.orthogonal_(model.v_head.weight, gain=1.0)
    nn.init.zeros_(model.v_head.bias)

    # Verify zero leakage at u=0
    ev0 = eval_zeroshot_comp(model, device, n_trials_per_cell=80, seed=5050)
    print(f"  [{name} u=0 ZERO-LEAKAGE CHECK] Train3={ev0['train3_avg_exact']}% | Holdout(ウーウー)={ev0['holdout_exact']}% dist={ev0['holdout_dist']}", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_updates, eta_min=1.5e-4)

    obs_cur = np.stack([e.reset() for e in envs], axis=0)
    h_cur = torch.zeros(1, n_envs, model.d_model, device=device)

    history = []
    for u in range(1, n_updates + 1):
        model.train()
        frac = u / n_updates
        ent_c = max(0.01, 0.028 * (1.0 - 0.65 * frac))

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

        if u in (200, 400):
            mid = eval_zeroshot_comp(model, device, n_trials_per_cell=100, seed=5050)
            rec = {"u": u, "sec": round(time.time() - t0, 1), "train3": mid["train3_avg_exact"], "holdout": mid["holdout_exact"], "holdout_need": mid["holdout_need_acc"], "holdout_loc": mid["holdout_loc_acc"], "holdout_dist": mid["holdout_dist"]}
            history.append(rec)
            print(f"  [{name} u={u}/{n_updates} {rec['sec']}s] Train3={rec['train3']}% | ZERO-SHOT Holdout={rec['holdout']}% (Need={rec['holdout_need']}% Loc={rec['holdout_loc']}%) dist={rec['holdout_dist']}", flush=True)

    final_ev = eval_zeroshot_comp(model, device, n_trials_per_cell=200, seed=6060)
    res = {"elapsed_sec": round(time.time() - t0, 1), "u0_check": ev0, "history": history, "final": final_ev}
    print(f"\n[{name}] ({res['elapsed_sec']}s) Train3={final_ev['train3_avg_exact']}% | ZERO-SHOT HOLDOUT(ウーウー)={final_ev['holdout_exact']}% (Need={final_ev['holdout_need_acc']}% Loc={final_ev['holdout_loc_acc']}%)", flush=True)
    for k, v in final_ev["per_cell"].items():
        print(f"  {k}: Exact={v['exact_acc']}% (Need={v['need_slot_acc']}% Loc={v['loc_slot_acc']}%) dist={v['dist']}", flush=True)

    tag = name.split()[0].lower()
    torch.save(model.state_dict(), f"D:/voxel_baby_exp/stage2_5_{tag}.pt")
    return res


def main():
    n_updates = int(sys.argv[1]) if len(sys.argv) > 1 else 550
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 2.5 Strict Zero-Shot 3D Compositionality (n_updates={n_updates}) | Device: {device}", flush=True)

    res_rl = train_stage2_5("Pure_RL_Comp (wm=0)", "D:/voxel_baby_exp/stage1_5_pure_rl_gru.pt", wm_coef=0.0, rollout_horizon=0, device=device, n_updates=n_updates, seed=77)
    res_wm = train_stage2_5("WM_4step_Comp (H=4)", "D:/voxel_baby_exp/stage1_5_wm_4step_gru.pt", wm_coef=1.5, rollout_horizon=4, device=device, n_updates=n_updates, seed=77)

    out = {"n_updates": n_updates, "pure_rl_comp": res_rl, "wm_4step_comp": res_wm}
    with open("D:/voxel_baby_exp/stage2_5_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nSTAGE 2.5 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
