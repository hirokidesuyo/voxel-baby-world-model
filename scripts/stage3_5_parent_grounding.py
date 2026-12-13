"""
STAGE 3.5: Parent Single-Word Vocal Grounding in the 3D World (ZERO Language Rewards!)
Tests the exact bottleneck diagnosed in Stage 3 (where silent parent led to 8.3% zero-shot & ウウ/ママ stuttering):
  - Same 6 proto-words (ピ/ウ/マ x カ/ト/ソ = 9 concepts, 36 pairs, chance = 2.8%)
  - Same 7 training cells & SAME 2 STRICT ZERO-SHOT HOLDOUTS (0 training exposures each):
      * Holdout A: (Thirst, SE Floor) -> ウ・ソ
      * Holdout B: (Warmth, SW Floor) -> マ・ト
  - ONLY CHANGE vs Stage 3:
      * During training (ONLY in the 7 training cells), the caregiving parent speaks SINGLE grounded
        proto-words into the baby's Unified Auditory Cortex (`last_heard`):
          - If baby hasn't spoken yet and a need is low: parent occasionally whispers the single Need word (p=0.25)
          - After baby speaks a 1st Need word and pauses/moves without finishing: parent gently whispers
            the single 3D-Zone word (カ/ト/ソ, p=0.60)
      * STILL ZERO language/imitation rewards (pure homeostatic eating reward + 4-step 3D world model prediction)!
      * At test time: parent is 100% SILENT (zero prompts, zero hints) -> pure spontaneous zero-shot composition!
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
    TOK_NAMES, ZONE_SPOTS, TRAIN_CELLS, HOLDOUT_CELLS, eval_stage3, V_STEP
)


class Voxel3DStage35World(Voxel3DStage3World):
    """Same 3-zone 3D world, adding natural single-word parent vocal grounding during training."""
    def __init__(self, rng, allowed_cells=TRAIN_CELLS, parent_speaks=True):
        self.parent_speaks = parent_speaks
        super().__init__(rng, allowed_cells=allowed_cells)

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

        dropped_now = False
        if self.parent_cd == 0 and self.block is None and len(self.recent_sounds) == 2:
            s1, s2 = self.recent_sounds[0], self.recent_sounds[1]
            if s1 in (1, 2, 3) and s2 in (4, 5, 6):
                drop_color = s1 - 1
                bx, by, bz = ZONE_SPOTS[s2 - 4]
                self.block = [bx, by, bz, drop_color, 18]
                self.parent_cd = 6
                self.recent_sounds.clear()
                dropped_now = True

        # Unified Auditory Cortex: baby hears its own voice if it spoke;
        # otherwise, during training, parent naturally grounds SINGLE words (Need or 3D Zone) into last_heard!
        if sound != 0:
            self.last_heard = sound
        elif self.parent_speaks and (not dropped_now) and self.block is None:
            need_tok = self.target_need + 1  # 1..3
            zone_tok = self.target_zone + 4  # 4..6
            if len(self.recent_sounds) == 1 and self.recent_sounds[0] == need_tok and self.rng.random() < 0.60:
                # Baby uttered the right 1st Need word and paused -> parent gently models the single 3D-zone word!
                self.last_heard = zone_tok
            elif len(self.recent_sounds) == 0 and self.rng.random() < 0.25:
                # Gentle single-word grounding of either current need or current 3D zone (50/50)
                self.last_heard = need_tok if self.rng.random() < 0.5 else zone_tok
            else:
                self.last_heard = 0
        else:
            self.last_heard = 0

        # Drain ONLY active need -> guarantees 0 accidental exposures to held-out cells!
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


def train_stage35(name, ckpt_path, wm_coef, rollout_horizon, device, n_updates=750, seed=88):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_envs = 96
    rollout_len = 24
    gamma = 0.96

    envs = [Voxel3DStage35World(np.random.default_rng(seed * 1000 + i), allowed_cells=TRAIN_CELLS, parent_speaks=True) for i in range(n_envs)]
    model = Stage3WorldModelNet(obs_dim=OBS_DIM, n_actions=N_ACTIONS, d_model=128).to(device)
    model.warm_start_from_stage1_5(ckpt_path, device)

    # Note: eval_stage3 uses Voxel3DStage3World which is 100% SILENT PARENT!
    ev0 = eval_stage3(model, device, n_trials_per_cell=60, seed=7070)
    print(f"  [{name} u=0 SILENT-PARENT ZERO-LEAKAGE] Train7={ev0['train7_avg_exact']}% | Holdout2={ev0['holdout2_avg_exact']}% (chance=2.8%)", flush=True)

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

    res = {
        "elapsed_sec": round(time.time() - t0, 1),
        "u0_check": ev0,
        "history": history,
        "final_intact": final_intact,
        "final_muted": final_muted,
    }
    print(f"\n[{name}] ({res['elapsed_sec']}s) SILENT-TEST Train7={final_intact['train7_avg_exact']}% | ZERO-SHOT Holdout2={final_intact['holdout2_avg_exact']}% (Need={final_intact['holdout2_need_acc']}% Zone={final_intact['holdout2_zone_acc']}%)", flush=True)
    print(f"  Muted Self-Audio -> Train7={final_muted['train7_avg_exact']}% | Holdout2={final_muted['holdout2_avg_exact']}%", flush=True)
    for k, v in final_intact["per_cell"].items():
        if "HOLDOUT" in k:
            print(f"  {k}: Exact={v['exact']}% (Need={v['need']}% Zone={v['zone']}%) top3={v['top3']}", flush=True)
    tag = name.split()[0].lower()
    torch.save(model.state_dict(), f"D:/voxel_baby_exp/stage3_5_{tag}.pt")
    return res


def main():
    n_updates = int(sys.argv[1]) if len(sys.argv) > 1 else 750
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 3.5 Parent Single-Word Grounding in 3D (6 proto-words, chance=2.8%, n_updates={n_updates}) | Device: {device}", flush=True)

    res_rl = train_stage35("Pure_RL_Stage35 (wm=0)", "D:/voxel_baby_exp/stage1_5_pure_rl_gru.pt", wm_coef=0.0, rollout_horizon=0, device=device, n_updates=n_updates, seed=88)
    res_wm = train_stage35("WM_4step_Stage35 (H=4)", "D:/voxel_baby_exp/stage1_5_wm_4step_gru.pt", wm_coef=1.5, rollout_horizon=4, device=device, n_updates=n_updates, seed=88)

    out = {"n_updates": n_updates, "pure_rl_stage35": res_rl, "wm_4step_stage35": res_wm}
    with open("D:/voxel_baby_exp/stage3_5_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nSTAGE 3.5 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
