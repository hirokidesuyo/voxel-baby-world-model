"""
STAGE 2: Strict Investigation of Minimal 2-Sound ("ピッ"/"ウー") Emergence on the 3D World Model
Continues from Stage 1.5 pretrained 3D checkpoints (Pure_RL_GRU vs WM_4step_GRU):
  - ZERO language rewards (pure homeostatic eating reward + 4-step 3D world model prediction for WM)
  - Automatic "pity-drop" weaned to 0.0 -> baby MUST communicate with parent via 2-sound signals to survive in 3D!
  - Part 2A: 700-update emergence comparison (Pure_RL_GRU vs WM_4step_GRU)
  - Part 2B: 4-Part Scientific Dissection of the Emerged Minimal Sound System:
      1. 3x4 Confusion Matrix, Precision/Recall, MI (bits), 3D Survival
      2. Counterfactual Need-Flip Causality Test (exact same 3D state, swap only internal need!)
      3. Sequential 2-Sound Disambiguation: P(2nd=Pi | 1st=Pi, Hunger) vs P(2nd=Uu | 1st=Pi, Warmth)
         + Self-Auditory Feedback Ablation (mute self-voice vs intact)
      4. Error & Noise Anatomy (tied needs vs clear needs, block-present vs block-absent)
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
    Voxel3DWorldV2, RecurrentWorldModel3DNet, OBS_DIM, N_ACTIONS, SUPPLY_SPOTS,
    compute_mi, dissect_recurrent_model
)


class Voxel3DWorldStage2(Voxel3DWorldV2):
    """Same 4-quadrant 3D Voxel World, but pity-drop weaned to 0 (parent responds ONLY to baby's 2-sound calls)."""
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
                    if self.static_grid[nx, ny, nz] == 2:  # V_STEP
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
            reward -= 0.012
        elif action == 8:
            sound = 2
            reward -= 0.012

        if sound != 0:
            self.recent_sounds.append(sound)
            if len(self.recent_sounds) > 2:
                self.recent_sounds.pop(0)

        if self.parent_cd > 0:
            self.parent_cd -= 1
        if self.parent_cd == 0 and self.block is None and len(self.recent_sounds) == 2:
            pair = tuple(self.recent_sounds)
            drop_color = None
            if pair == (1, 1):   drop_color = 0  # ピッピッ -> Red
            elif pair == (2, 2): drop_color = 1  # ウーウー -> Blue
            elif pair == (1, 2): drop_color = 2  # ピッウー -> Yellow
            if drop_color is not None:
                bx, by, bz = SUPPLY_SPOTS[int(self.rng.integers(0, len(SUPPLY_SPOTS)))]
                self.block = [bx, by, bz, drop_color, 26]
                self.parent_cd = 6
                self.recent_sounds.clear()

        # NO automatic pity-drop in Stage 2! Pure vocal-survival coupling.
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


def evaluate_stage2(model, device, n_episodes=80, seed=999):
    model.eval()
    rng = np.random.default_rng(seed)
    env = Voxel3DWorldStage2(np.random.default_rng(seed + 1))
    surv, total_steps, climbs_z1 = 0, 0, 0
    mat_all = np.zeros((3, 4), dtype=np.int64)
    mat_clear = np.zeros((3, 4), dtype=np.int64)  # gap between lowest & 2nd-lowest need >= 3.0 AND no block present
    mat_tied = np.zeros((3, 4), dtype=np.int64)   # gap < 3.0
    mat_blk_present = np.zeros((3, 4), dtype=np.int64)

    for _ in range(n_episodes):
        obs = env.reset()
        h = torch.zeros(1, 1, model.d_model, device=device)
        snd_buf = []
        for _ in range(120):
            with torch.no_grad():
                logits, _, _, h = model.step_gru(torch.from_numpy(obs[None, :]).to(device), h)
                probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
            act = int(rng.choice(N_ACTIONS, p=probs))
            needs = sorted([env.hunger, env.thirst, env.warmth])
            gap = needs[1] - needs[0]
            had_blk = (env.block is not None)
            ln = env.lowest_need()

            obs, _, done = env.step(act)
            if env.z >= 1:
                climbs_z1 += 1
            if act in (7, 8):
                snd_buf.append(1 if act == 7 else 2)
                if len(snd_buf) == 2:
                    p_idx = {(1, 1): 0, (2, 2): 1, (1, 2): 2, (2, 1): 3}[tuple(snd_buf)]
                    mat_all[ln, p_idx] += 1
                    if had_blk:
                        mat_blk_present[ln, p_idx] += 1
                    elif gap >= 3.0:
                        mat_clear[ln, p_idx] += 1
                    else:
                        mat_tied[ln, p_idx] += 1
                    snd_buf.clear()
            if done:
                break
        total_steps += env.step_count
        if env.hp > 0:
            surv += 1

    def acc_of(m):
        return round(100.0 * (m[0, 0] + m[1, 1] + m[2, 2]) / max(1, m.sum()), 1)

    return {
        "surv_rate": round(100.0 * surv / n_episodes, 1),
        "avg_steps": round(total_steps / n_episodes, 1),
        "z1_steps_per_ep": round(climbs_z1 / n_episodes, 1),
        "signal_acc": acc_of(mat_all),
        "mi_bits": round(compute_mi(mat_all), 4),
        "mat_all": mat_all.tolist(),
        "clear_need_no_block": {"acc": acc_of(mat_clear), "mi": round(compute_mi(mat_clear), 4), "n": int(mat_clear.sum()), "mat": mat_clear.tolist()},
        "tied_need_no_block": {"acc": acc_of(mat_tied), "mi": round(compute_mi(mat_tied), 4), "n": int(mat_tied.sum())},
        "block_already_present": {"acc": acc_of(mat_blk_present), "mi": round(compute_mi(mat_blk_present), 4), "n": int(mat_blk_present.sum())},
    }


def counterfactual_and_ablation_tests(model, device, n_trials=200, seed=4040):
    """
    Part 2B:
      1. Counterfactual Need-Flip Causality: identical 3D spot, empty room, flip ONLY internal need (Hunger=3 vs Thirst=3 vs Warmth=3)
         and record the first 2-sound utterance emitted within 20 steps.
      2. Sequential 2-Sound Disambiguation & Self-Auditory Feedback Ablation:
         After uttering 1st sound "ピッ", compare P(2nd=ピッ | Hunger) vs P(2nd=ウー | Warmth)
         both with normal self-hearing AND with self-audio muted (last_heard forced to 0).
    """
    model.eval()
    rng = np.random.default_rng(seed)
    spots = [(2, 3, 0), (1, 2, 0), (3, 2, 0), (2, 1, 0), (2, 0, 1)]

    def run_cf(mute_self_audio=False):
        cf_mat = np.zeros((3, 4), dtype=np.int64)
        # Track 2nd sound given 1st sound == Pi (1)
        after_pi = {0: [0, 0], 1: [0, 0], 2: [0, 0]}  # need -> [count_2nd_Pi, count_2nd_Uu]
        for tr in range(n_trials):
            sx, sy, sz = spots[tr % len(spots)]
            for target_need in (0, 1, 2):
                env = Voxel3DWorldStage2(np.random.default_rng(seed * 100 + tr * 3 + target_need))
                env.reset()
                env.x, env.y, env.z = sx, sy, sz
                env.block = None
                env.hunger = 3.0 if target_need == 0 else 16.0
                env.thirst = 3.0 if target_need == 1 else 16.0
                env.warmth = 3.0 if target_need == 2 else 16.0
                obs = env.get_obs()
                h = torch.zeros(1, 1, model.d_model, device=device)
                snd_buf = []
                for _ in range(25):
                    with torch.no_grad():
                        logits, _, _, h = model.step_gru(torch.from_numpy(obs[None, :]).to(device), h)
                        probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
                    act = int(rng.choice(N_ACTIONS, p=probs))
                    if act in (7, 8):
                        s = 1 if act == 7 else 2
                        snd_buf.append(s)
                        if len(snd_buf) == 2:
                            p_idx = {(1, 1): 0, (2, 2): 1, (1, 2): 2, (2, 1): 3}[tuple(snd_buf)]
                            cf_mat[target_need, p_idx] += 1
                            if snd_buf[0] == 1:
                                after_pi[target_need][0 if snd_buf[1] == 1 else 1] += 1
                            break
                    obs, _, done = env.step(act)
                    if mute_self_audio:
                        obs[89:92] = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # force silence in auditory slot
                    if done:
                        break
        acc = round(100.0 * (cf_mat[0, 0] + cf_mat[1, 1] + cf_mat[2, 2]) / max(1, cf_mat.sum()), 1)
        p_pi_given_pi_hunger = round(100.0 * after_pi[0][0] / max(1, sum(after_pi[0])), 1)
        p_uu_given_pi_warmth = round(100.0 * after_pi[2][1] / max(1, sum(after_pi[2])), 1)
        return {
            "cf_acc": acc,
            "cf_mi_bits": round(compute_mi(cf_mat), 4),
            "cf_mat": cf_mat.tolist(),
            "after_1st_Pi": {
                "P(2nd=Pi | Hunger)": p_pi_given_pi_hunger,
                "P(2nd=Uu | Warmth)": p_uu_given_pi_warmth,
                "counts_hunger_pi_uu": after_pi[0],
                "counts_warmth_pi_uu": after_pi[2],
            },
        }

    return {
        "intact_self_audio": run_cf(mute_self_audio=False),
        "muted_self_audio": run_cf(mute_self_audio=True),
    }


def continue_train_stage2(name, ckpt_path, wm_coef, rollout_horizon, device, n_updates=700, seed=101):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_envs = 96
    rollout_len = 24
    gamma = 0.96

    envs = [Voxel3DWorldStage2(np.random.default_rng(seed * 1000 + i)) for i in range(n_envs)]
    model = RecurrentWorldModel3DNet(obs_dim=OBS_DIM, d_model=128).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    opt = torch.optim.Adam(model.parameters(), lr=8e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_updates, eta_min=1e-4)

    obs_cur = np.stack([e.reset() for e in envs], axis=0)
    h_cur = torch.zeros(1, n_envs, model.d_model, device=device)

    history = []
    for u in range(1, n_updates + 1):
        model.train()
        frac = u / n_updates
        ent_c = max(0.008, 0.022 * (1.0 - 0.65 * frac))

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

        if u % 175 == 0 and u < n_updates:
            pe = evaluate_stage2(model, device, n_episodes=40, seed=777)
            rec = {"u": u, "sec": round(time.time() - t0, 1), "surv": pe["surv_rate"], "sig": pe["signal_acc"], "mi": pe["mi_bits"], "clear_sig": pe["clear_need_no_block"]["acc"], "clear_mi": pe["clear_need_no_block"]["mi"]}
            history.append(rec)
            print(f"  [{name} u={u}/{n_updates} {rec['sec']}s] Surv={rec['surv']}% | All: Sig={rec['sig']}% MI={rec['mi']} | ClearNoBlk: Sig={rec['clear_sig']}% MI={rec['clear_mi']}", flush=True)

    ev = evaluate_stage2(model, device, n_episodes=80, seed=999)
    cf = counterfactual_and_ablation_tests(model, device, n_trials=200, seed=4040)
    dis = dissect_recurrent_model(model, device, seed=2026)

    res = {
        "elapsed_sec": round(time.time() - t0, 1),
        "history": history,
        "eval": ev,
        "counterfactual_ablation": cf,
        "world_model_dissection": dis,
    }
    print(f"\n[{name}] ({res['elapsed_sec']}s) Surv={ev['surv_rate']}% z1={ev['z1_steps_per_ep']} | All: Sig={ev['signal_acc']}% MI={ev['mi_bits']} bits", flush=True)
    print(f"  All Mat: {ev['mat_all']}", flush=True)
    print(f"  ClearNeed(NoBlk): Sig={ev['clear_need_no_block']['acc']}% MI={ev['clear_need_no_block']['mi']} (n={ev['clear_need_no_block']['n']}) Mat={ev['clear_need_no_block']['mat']}", flush=True)
    print(f"  TiedNeed(NoBlk):  Sig={ev['tied_need_no_block']['acc']}% (n={ev['tied_need_no_block']['n']}) | BlkPresent: Sig={ev['block_already_present']['acc']}% (n={ev['block_already_present']['n']})", flush=True)
    print(f"  Counterfactual (Intact): Acc={cf['intact_self_audio']['cf_acc']}% MI={cf['intact_self_audio']['cf_mi_bits']} | After1stPi: {cf['intact_self_audio']['after_1st_Pi']}", flush=True)
    print(f"  Counterfactual (Muted):  Acc={cf['muted_self_audio']['cf_acc']}% MI={cf['muted_self_audio']['cf_mi_bits']} | After1stPi: {cf['muted_self_audio']['after_1st_Pi']}", flush=True)
    print(f"  3D World Model retained: OP={dis['object_permanence_color_acc']} | Imag={dis['imagination_mse']} | PR={dis['geometry']['effective_dim_PR']}", flush=True)

    tag = name.split()[0].lower()
    torch.save(model.state_dict(), f"D:/voxel_baby_exp/stage2_{tag}.pt")
    return res


def main():
    n_updates = int(sys.argv[1]) if len(sys.argv) > 1 else 700
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 2 Minimal 2-Sound Emergence & Dissection (n_updates={n_updates}) | Device: {device}", flush=True)

    res_rl = continue_train_stage2(
        "Pure_RL_Stage2 (wm=0)",
        "D:/voxel_baby_exp/stage1_5_pure_rl_gru.pt",
        wm_coef=0.0, rollout_horizon=0, device=device, n_updates=n_updates, seed=101
    )
    res_wm = continue_train_stage2(
        "WM_4step_Stage2 (H=4)",
        "D:/voxel_baby_exp/stage1_5_wm_4step_gru.pt",
        wm_coef=1.5, rollout_horizon=4, device=device, n_updates=n_updates, seed=101
    )

    out = {"n_updates": n_updates, "pure_rl_stage2": res_rl, "wm_4step_stage2": res_wm}
    with open("D:/voxel_baby_exp/stage2_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nSTAGE 2 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
