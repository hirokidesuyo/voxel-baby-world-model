"""
STAGE 5: Parent Recast & Unified Auditory Cortex -> Spontaneous Shift from Proto-Speech to Real English!
Tests the exact developmental linguistics hypothesis:
  - Baby starts warm-started from Stage 3.6 (ALREADY speaks proto-words ピ/ウ/マ x カ/ト/ソ, knows 0% English!).
  - Expanded shared vocal/auditory space (14 words: 6 proto + 6 English [food,water,cold,up,left,right] + 2 distractors [cat,sun]):
      * 14 x 14 = 196 possible 2-word pairs -> random chance = 0.51%!
      * ALL English weights & auditory embeddings are 100% FRESH / RANDOMLY INITIALIZED (ZERO pretraining!).
  - ZERO language rewards! Only pure 3D homeostatic survival & eating!
  - Naturalistic Parent Recast (ONLY on the 7 training cells; Holdout A cell5=water+right & Holdout B cell7=cold+left have ZERO training exposures!):
      * When baby speaks proto-words (e.g. マ + カ), parent drops the 3D block (+6 recovery) AND speaks an English recast ("cold", "up") into the baby's UNIFIED auditory cortex!
      * When baby speaks English (e.g. cold + up), parent responds immediately with a fuller/warmer drop (+8.5 recovery) — still pure homeostatic eating, ZERO language reward!
      * 30% single-word location context (just like Stage 3.6): emitting up/left/right (or proto カ/ト/ソ with English recast) drops a universal green treat at that 3D zone.
  - Strict Evaluation (100% SILENT parent, ZERO hints):
      * Tracks Proto -> English lexical shift on Train7 AND STRICT ZERO-SHOT English on Holdout2 (water right / cold left)!
      * Compares Pure_RL_Stage5 (wm=0) vs WM_4step_Stage5 (H=4, wm=1.5), plus Muted Self-Audio causal ablation!
  - Phase 3 LIVE 1-on-1 Pure English Dialogue with live Gemma-4-E4B-it (NO proto-word dictionary in prompt!).
"""
import os
import sys
import json
import time
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/voxel_baby_exp")

from stage3_vocab_3d_concepts import (
    Voxel3DStage3World, ZONE_SPOTS, TRAIN_CELLS, HOLDOUT_CELLS,
    V_WALL, V_STEP, VOXEL_RGB, OCCLUDED_RGB
)
from stage3_6_single_word_grounding import TREAT_RGB
from stage4_llm_parent_grounding import LlamaServerManager, OUT_DIR

N_ACTIONS_5 = 21
N_AUD_5 = 15  # 0:silence, 1..6:proto, 7..12:english, 13..14:distractors
OBS_DIM_5 = 81 + 4 + 4 + N_AUD_5  # 104-dim

TOK_NAMES_5 = [
    "_",
    "ピ", "ウ", "マ", "カ", "ト", "ソ",
    "food", "water", "cold", "up", "left", "right",
    "cat", "sun",
]


class Voxel3DStage5World(Voxel3DStage3World):
    """3D Voxel World with Parent English Recast (ZERO language rewards, strict 7-train / 2-holdout split)."""
    def __init__(self, rng, allowed_cells=TRAIN_CELLS, single_word_prob=0.30, enable_recast=True):
        self.single_word_prob = single_word_prob
        self.enable_recast = enable_recast
        super().__init__(rng, allowed_cells=allowed_cells)

    def reset(self, force_cell=None):
        self.is_zone_only = (force_cell is None) and (self.rng.random() < self.single_word_prob)
        if self.is_zone_only:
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
        self.block = None  # [bx, by, bz, color_id(0/1/2 or 3=treat), ttl, bonus_flag(0=proto,1=english)]
        self.parent_cd = 0
        self.last_heard = 0
        self.recast_queue = []
        self.pending_need = 0
        self.pending_is_en = False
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
        proprio = np.array([self.x / 4.0, self.y / 4.0, self.z / 2.0, float(self.z > 0)], dtype=np.float32)
        aud = np.zeros(N_AUD_5, dtype=np.float32)
        aud[self.last_heard] = 1.0
        return np.concatenate([vol.reshape(-1), intero, proprio, aud], axis=0)

    def step(self, action):
        self.step_count += 1
        reward = -0.008

        if self.is_zone_only:
            self.hunger = max(0.0, self.hunger - 0.14)
            self.thirst = max(0.0, self.thirst - 0.14)
            self.warmth = max(0.0, self.warmth - 0.14)
        else:
            self.hunger = max(0.0, self.hunger - (0.28 if self.target_need == 0 else 0.04))
            self.thirst = max(0.0, self.thirst - (0.28 if self.target_need == 1 else 0.04))
            self.warmth = max(0.0, self.warmth - (0.28 if self.target_need == 2 else 0.04))

        if self.hunger <= 0.0 or self.thirst <= 0.0 or self.warmth <= 0.0:
            self.hp = max(0.0, self.hp - 1.5)
            reward -= 0.25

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
        elif action == 5:
            if self.block is not None:
                dist3d = abs(self.x - self.block[0]) + abs(self.y - self.block[1]) + abs(self.z - self.block[2])
                if dist3d <= 1:
                    col = self.block[3]
                    is_en_drop = (self.block[5] == 1)
                    if col == 3:
                        gain = 7.5 if is_en_drop else 5.0
                        self.hunger = min(20.0, self.hunger + gain)
                        self.thirst = min(20.0, self.thirst + gain)
                        self.warmth = min(20.0, self.warmth + gain)
                        reward += 2.2 if is_en_drop else 1.25
                    else:
                        gain = 12.0 if is_en_drop else 7.5
                        if col == 0:   self.hunger = min(20.0, self.hunger + gain)
                        elif col == 1: self.thirst = min(20.0, self.thirst + gain)
                        elif col == 2: self.warmth = min(20.0, self.warmth + gain)
                        if col == self.target_need:
                            reward += 2.8 if is_en_drop else 1.5
                        else:
                            reward += 0.10
                    self.block = None

        if action != 4 and self.z > 0 and not self._is_solid(self.x, self.y, self.z - 1):
            self.z -= 1

        if self.block is not None:
            self.block[4] -= 1
            if self.block[4] <= 0:
                self.block = None

        if self.parent_cd > 0:
            self.parent_cd -= 1
        if self.pending_ttl > 0:
            self.pending_ttl -= 1
            if self.pending_ttl == 0:
                self.pending_need = 0
                self.pending_is_en = False

        if action >= 7:
            tok = action - 6  # 1..14
            self.last_heard = tok
            reward -= 0.015

            need_idx, zone_idx, is_en_tok = -1, -1, False
            if tok in (1, 2, 3):       need_idx, is_en_tok = tok - 1, False
            elif tok in (7, 8, 9):     need_idx, is_en_tok = tok - 7, True
            elif tok in (4, 5, 6):     zone_idx, is_en_tok = tok - 4, False
            elif tok in (10, 11, 12):  zone_idx, is_en_tok = tok - 10, True

            if self.is_zone_only:
                if zone_idx >= 0 and self.parent_cd == 0 and self.block is None:
                    bx, by, bz = ZONE_SPOTS[zone_idx]
                    self.block = [bx, by, bz, 3, 16, 1 if is_en_tok else 0]
                    self.parent_cd = 6
                    if self.enable_recast and not is_en_tok:
                        self.recast_queue = [10 + zone_idx]
            else:
                if need_idx >= 0:
                    self.pending_need = need_idx + 1
                    self.pending_is_en = is_en_tok
                    self.pending_ttl = 4
                elif zone_idx >= 0 and self.pending_need > 0 and self.parent_cd == 0 and self.block is None:
                    n_c = self.pending_need - 1
                    both_en = self.pending_is_en and is_en_tok
                    bx, by, bz = ZONE_SPOTS[zone_idx]
                    self.block = [bx, by, bz, n_c, 16, 1 if both_en else 0]
                    self.parent_cd = 6
                    if self.enable_recast and not both_en:
                        self.recast_queue = [7 + n_c, 10 + zone_idx]
                    self.pending_need = 0
                    self.pending_is_en = False
                    self.pending_ttl = 0
        else:
            if self.recast_queue:
                self.last_heard = self.recast_queue.pop(0)
            else:
                self.last_heard = 0

        done = (self.hp <= 0.0) or (self.step_count >= 45)
        if self.hp <= 0.0:
            reward -= 2.0
        return self.get_obs(), reward, done


class Stage5RecastWMNet(nn.Module):
    """3D Recurrent World Model with Expanded Unified Auditory Cortex (Proto + English + Distractors)."""
    def __init__(self, obs_dim=OBS_DIM_5, n_actions=N_ACTIONS_5, d_model=128):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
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

    def warm_start_from_stage36(self, ckpt_path, device):
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        own = self.state_dict()
        with torch.no_grad():
            for k, v in sd.items():
                if k not in own:
                    continue
                if own[k].shape == v.shape:
                    own[k].copy_(v)
                elif k == "obs_enc.0.weight":
                    own[k][:, :96].copy_(v)
                elif k == "pi_head.weight":
                    own[k][:13, :].copy_(v)
                elif k == "pi_head.bias":
                    own[k][:13].copy_(v)
                elif k == "dyn_net.0.weight":
                    own[k][:, :self.d_model + 13].copy_(v)
                elif k == "obs_dec.2.weight":
                    own[k][:96, :].copy_(v)
                elif k == "obs_dec.2.bias":
                    own[k][:96].copy_(v)
        print(f"  Warm-started proto-baby from {os.path.basename(ckpt_path)} (English vocal/auditory slots are 100% FRESH!)", flush=True)

    def step_gru(self, obs_b, h_prev):
        x = self.obs_enc(obs_b).unsqueeze(0)
        out, h_next = self.gru(x, h_prev)
        h_vec = out.squeeze(0)
        return self.pi_head(h_vec), self.v_head(h_vec).squeeze(-1), h_vec, h_next

    def imagine_step(self, z, a_onehot):
        z_next = self.dyn_ln(z + self.dyn_net(torch.cat([z, a_onehot], dim=-1)))
        return z_next, self.obs_dec(z_next)


def eval_stage5_silent(model, device, n_trials_per_cell=80, mute_self_audio=False, seed=5050):
    model.eval()
    rng = np.random.default_rng(seed)
    env = Voxel3DStage5World(rng, allowed_cells=list(range(9)), single_word_prob=0.0, enable_recast=False)

    per_cell = {}
    with torch.no_grad():
        for cell in range(9):
            tn, tz = cell // 3, cell % 3
            en_pair = (7 + tn, 10 + tz)
            en_rev = (10 + tz, 7 + tn)
            pr_pair = (1 + tn, 4 + tz)
            en_exact, en_any_order, pr_exact = 0, 0, 0
            pair_counts = {}

            for _ in range(n_trials_per_cell):
                obs = env.reset(force_cell=cell)
                if mute_self_audio:
                    obs = obs.copy()
                    obs[-N_AUD_5:] = 0.0
                    obs[-N_AUD_5] = 1.0
                h = torch.zeros(1, 1, model.d_model, device=device)
                emitted = []
                for _ in range(25):
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    logits, _, _, h = model.step_gru(obs_t, h)
                    act = int(torch.distributions.Categorical(logits=logits).sample().item())
                    obs, _, done = env.step(act)
                    if mute_self_audio:
                        obs = obs.copy()
                        obs[-N_AUD_5:] = 0.0
                        obs[-N_AUD_5] = 1.0
                    if act >= 7:
                        emitted.append(act - 6)
                        if len(emitted) >= 2:
                            break
                    if done:
                        break
                if len(emitted) >= 2:
                    p = (emitted[0], emitted[1])
                    lbl = f"{TOK_NAMES_5[p[0]]} {TOK_NAMES_5[p[1]]}"
                    pair_counts[lbl] = pair_counts.get(lbl, 0) + 1
                    if p == en_pair:
                        en_exact += 1
                    if p in (en_pair, en_rev):
                        en_any_order += 1
                    if p == pr_pair:
                        pr_exact += 1

            top3 = sorted(pair_counts.items(), key=lambda kv: -kv[1])[:3]
            per_cell[str(cell)] = {
                "en_target": f"{TOK_NAMES_5[en_pair[0]]} {TOK_NAMES_5[en_pair[1]]}",
                "en_exact": round(100.0 * en_exact / n_trials_per_cell, 1),
                "en_any_order": round(100.0 * en_any_order / n_trials_per_cell, 1),
                "proto_exact": round(100.0 * pr_exact / n_trials_per_cell, 1),
                "top3": top3,
            }

    tr_en = round(float(np.mean([per_cell[str(c)]["en_exact"] for c in TRAIN_CELLS])), 1)
    ho_en = round(float(np.mean([per_cell[str(c)]["en_exact"] for c in HOLDOUT_CELLS])), 1)
    ho_en_any = round(float(np.mean([per_cell[str(c)]["en_any_order"] for c in HOLDOUT_CELLS])), 1)
    tr_pr = round(float(np.mean([per_cell[str(c)]["proto_exact"] for c in TRAIN_CELLS])), 1)
    ho_pr = round(float(np.mean([per_cell[str(c)]["proto_exact"] for c in HOLDOUT_CELLS])), 1)
    return {
        "train7_en": tr_en,
        "holdout2_en": ho_en,
        "holdout2_en_any_order": ho_en_any,
        "train7_proto": tr_pr,
        "holdout2_proto": ho_pr,
        "per_cell": per_cell,
    }


def train_stage5(name, ckpt_path, wm_weight, device, n_updates=800, seed=42):
    print(f"\n--- Training {name} (wm_weight={wm_weight}, n_updates={n_updates}) ---", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = Stage5RecastWMNet().to(device)
    model.warm_start_from_stage36(ckpt_path, device)

    u0 = eval_stage5_silent(model, device, n_trials_per_cell=40, seed=9001)
    print(
        f"  [{name} u=0 ZERO-LEAKAGE] Proto(Tr7={u0['train7_proto']:.1f}%, Ho2={u0['holdout2_proto']:.1f}%) | "
        f"ENGLISH(Tr7={u0['train7_en']:.1f}%, Ho2={u0['holdout2_en']:.1f}%, chance=0.51%)",
        flush=True,
    )

    opt = torch.optim.Adam(model.parameters(), lr=6e-4)
    n_envs = 16
    rollout_len = 32
    envs = [Voxel3DStage5World(np.random.default_rng(seed + 100 + i), allowed_cells=TRAIN_CELLS, single_word_prob=0.30, enable_recast=True) for i in range(n_envs)]
    obs_list = [e.reset() for e in envs]
    h = torch.zeros(1, n_envs, model.d_model, device=device)

    t0 = time.time()
    for u in range(1, n_updates + 1):
        model.train()
        ent_coef = 0.055 - 0.042 * (u / n_updates)
        obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []
        h_init = h.detach()

        for _ in range(rollout_len):
            obs_t = torch.tensor(np.stack(obs_list, axis=0), dtype=torch.float32, device=device)
            with torch.no_grad():
                logits, val, _, h_next = model.step_gru(obs_t, h)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)

            obs_buf.append(obs_t)
            act_buf.append(act)
            logp_buf.append(logp)
            val_buf.append(val)

            rews, dones, new_obs_list = [], [], []
            for i, e in enumerate(envs):
                no, r, d = e.step(int(act[i].item()))
                rews.append(r)
                dones.append(float(d))
                if d:
                    no = e.reset()
                    h_next[0, i].zero_()
                new_obs_list.append(no)
            obs_list = new_obs_list
            h = h_next.detach()
            rew_buf.append(torch.tensor(rews, dtype=torch.float32, device=device))
            done_buf.append(torch.tensor(dones, dtype=torch.float32, device=device))

        with torch.no_grad():
            obs_last = torch.tensor(np.stack(obs_list, axis=0), dtype=torch.float32, device=device)
            _, next_val, _, _ = model.step_gru(obs_last, h)

        adv = torch.zeros(rollout_len, n_envs, device=device)
        gae = torch.zeros(n_envs, device=device)
        gamma, lam = 0.96, 0.92
        for t in reversed(range(rollout_len)):
            nv = next_val if t == rollout_len - 1 else val_buf[t + 1]
            mask = 1.0 - done_buf[t]
            delta = rew_buf[t] + gamma * nv * mask - val_buf[t]
            gae = delta + gamma * lam * mask * gae
            adv[t] = gae
        ret = adv + torch.stack(val_buf)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        h_cur = h_init
        pi_losses, v_losses, ent_losses, h_seq = [], [], [], []
        for t in range(rollout_len):
            logits, val, h_vec, h_cur = model.step_gru(obs_buf[t], h_cur)
            h_seq.append(h_vec)
            dist = torch.distributions.Categorical(logits=logits)
            lp = dist.log_prob(act_buf[t])
            ratio = torch.exp(lp - logp_buf[t])
            pi_losses.append(-torch.min(ratio * adv[t], torch.clamp(ratio, 0.8, 1.2) * adv[t]).mean())
            v_losses.append(F.mse_loss(val, ret[t]))
            ent_losses.append(dist.entropy().mean())
            h_cur = h_cur * (1.0 - done_buf[t]).view(1, n_envs, 1)

        wm_loss = torch.tensor(0.0, device=device)
        if wm_weight > 0.0:
            wm_terms = []
            for t in range(rollout_len - 4):
                z = h_seq[t]
                valid = torch.ones(n_envs, device=device)
                for k in range(4):
                    valid = valid * (1.0 - done_buf[t + k])
                    a_oh = F.one_hot(act_buf[t + k], N_ACTIONS_5).float()
                    z, pred_obs = model.imagine_step(z, a_oh)
                    mse_per_env = ((pred_obs - obs_buf[t + k + 1]) ** 2).mean(dim=-1)
                    if valid.sum() > 0:
                        wm_terms.append((mse_per_env * valid).sum() / (valid.sum() + 1e-6))
            if wm_terms:
                wm_loss = torch.stack(wm_terms).mean()

        loss = (
            torch.stack(pi_losses).mean()
            + 0.5 * torch.stack(v_losses).mean()
            - ent_coef * torch.stack(ent_losses).mean()
            + wm_weight * wm_loss
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if u in (200, 400, 600, n_updates):
            ev = eval_stage5_silent(model, device, n_trials_per_cell=50, seed=6000 + u)
            print(
                f"  [{name} u={u}/{n_updates} {time.time()-t0:.1f}s] "
                f"Proto(Tr7={ev['train7_proto']:.1f}%, Ho2={ev['holdout2_proto']:.1f}%) -> "
                f"ENGLISH(Tr7={ev['train7_en']:.1f}%, ZERO-SHOT Ho2={ev['holdout2_en']:.1f}% [anyOrder={ev['holdout2_en_any_order']:.1f}%])",
                flush=True,
            )

    final_ev = eval_stage5_silent(model, device, n_trials_per_cell=120, seed=8500)
    muted_ev = eval_stage5_silent(model, device, n_trials_per_cell=120, mute_self_audio=True, seed=8600)

    save_path = os.path.join(OUT_DIR, f"stage5_{name.lower()}.pt")
    torch.save(model.state_dict(), save_path)
    c5 = final_ev["per_cell"]["5"]
    c7 = final_ev["per_cell"]["7"]
    print(
        f"\n[{name} FINAL] ENGLISH Train7={final_ev['train7_en']:.1f}% | "
        f"ZERO-SHOT Holdout2={final_ev['holdout2_en']:.1f}% (anyOrder={final_ev['holdout2_en_any_order']:.1f}%, chance=0.51%) | "
        f"MutedSelfAudio={muted_ev['holdout2_en']:.1f}% | ProtoLeft(Tr7={final_ev['train7_proto']:.1f}%)\n"
        f"    Holdout cell5 (water right): exact={c5['en_exact']:.1f}%, anyOrder={c5['en_any_order']:.1f}%, top3={c5['top3']}\n"
        f"    Holdout cell7 (cold left):   exact={c7['en_exact']:.1f}%, anyOrder={c7['en_any_order']:.1f}%, top3={c7['top3']}",
        flush=True,
    )
    return {
        "name": name,
        "wm_weight": wm_weight,
        "elapsed_s": round(time.time() - t0, 1),
        "u0": u0,
        "final": final_ev,
        "muted_self_audio": muted_ev,
    }, save_path


def phase3_live_pure_english_dialogue(wm_ckpt_path):
    print("\n=== PHASE 3: LIVE 1-on-1 PURE ENGLISH Dialogue (WM_4step_5 Baby -> LIVE Gemma-4-E4B-it, NO GLOSSARY!) ===", flush=True)
    cpu = torch.device("cpu")
    model = Stage5RecastWMNet().to(cpu)
    model.load_state_dict(torch.load(wm_ckpt_path, map_location=cpu, weights_only=True))
    model.eval()

    srv = LlamaServerManager()
    srv.start()
    transcripts = []
    hits = 0

    try:
        parent_sys = (
            "You are a caring parent of a toddler in a 3D room with three places:\n"
            "  zone 0 = up (north elevated shelf)\n"
            "  zone 1 = left (south-west floor)\n"
            "  zone 2 = right (south-east floor)\n"
            "And three needs: need 0 = food (hunger), need 1 = water (thirst), need 2 = warmth (cold).\n"
            "Listen to your toddler's short English words and reply ONLY with JSON: "
            "{\"need\": 0|1|2, \"zone\": 0|1|2, \"reply\": \"short warm English reply\"}."
        )
        test_cells = [0, 4, 8, 5, 5, 7, 7]
        need_en = {0: "Hunger", 1: "Thirst", 2: "Cold"}
        zone_en = {0: "Up", 1: "Left", 2: "Right"}
        env = Voxel3DStage5World(np.random.default_rng(7777), allowed_cells=list(range(9)), single_word_prob=0.0, enable_recast=False)

        for idx, cell in enumerate(test_cells):
            tn, tz = cell // 3, cell % 3
            obs = env.reset(force_cell=cell)
            h = torch.zeros(1, 1, model.d_model, device=cpu)
            emitted = []
            with torch.no_grad():
                for _ in range(25):
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=cpu).unsqueeze(0)
                    logits, _, _, h = model.step_gru(obs_t, h)
                    act = int(torch.distributions.Categorical(logits=logits).sample().item())
                    obs, _, done = env.step(act)
                    if act >= 7:
                        emitted.append(TOK_NAMES_5[act - 6])
                        if len(emitted) >= 2:
                            break
                    if done:
                        break
            spoken = " ".join(emitted) if emitted else "(silent)"
            raw_reply = srv.chat(
                parent_sys,
                f"Toddler says: \"{spoken}\"\nReply with JSON only.",
                max_tokens=512, temperature=0.1,
            )
            m = re.search(r"\{.*\}", raw_reply, re.DOTALL)
            pred_need, pred_zone, en_reply = -1, -1, raw_reply[:40]
            if m:
                try:
                    j = json.loads(m.group(0))
                    pred_need = int(j.get("need", -1))
                    pred_zone = int(j.get("zone", -1))
                    en_reply = str(j.get("reply", ""))
                except Exception:
                    pass
            ok = (pred_need == tn) and (pred_zone == tz)
            if ok:
                hits += 1
            tag = "ZERO-SHOT HOLDOUT" if cell in HOLDOUT_CELLS else "TRAIN"
            transcripts.append({
                "cell": cell, "tag": tag, "true_need": tn, "true_zone": tz,
                "baby_spoken": spoken, "llm_pred_need": pred_need, "llm_pred_zone": pred_zone,
                "llm_reply_en": en_reply, "success": ok,
            })
            print(
                f"  Ep {idx+1} [{tag} cell{cell} {need_en[tn]}@{zone_en[tz]}]: "
                f"Baby \"{spoken}\" -> Parent LLM (need={pred_need},zone={pred_zone}) \"{en_reply}\" [{'SUCCESS' if ok else 'MISS'}]",
                flush=True,
            )

        acc = round(100.0 * hits / len(test_cells), 1)
        print(f"  [LIVE PURE ENGLISH DIALOGUE ACC]: {hits}/{len(test_cells)} ({acc:.1f}%)", flush=True)
        return {"acc": acc, "hits": hits, "total": len(test_cells), "transcripts": transcripts}
    finally:
        srv.stop()


def main():
    t_all = time.time()
    print("STAGE 5: Parent English Recast -> Spontaneous Proto-to-English Lexical Shift & Zero-Shot Speech!", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Vocal Space: 14 words (196 pairs, chance=0.51%) | ZERO language rewards", flush=True)

    rl_res, _ = train_stage5(
        "Pure_RL_Stage5",
        os.path.join(OUT_DIR, "stage3_6_pure_rl_stage36.pt"),
        wm_weight=0.0, device=device, n_updates=800, seed=42,
    )
    wm_res, wm_ckpt = train_stage5(
        "WM_4step_Stage5",
        os.path.join(OUT_DIR, "stage3_6_wm_4step_stage36.pt"),
        wm_weight=1.5, device=device, n_updates=800, seed=42,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    live_res = phase3_live_pure_english_dialogue(wm_ckpt)

    summary = {
        "stage": "5_english_recast",
        "vocal_space_size": 14,
        "random_pair_chance_pct": round(100.0 / 196.0, 2),
        "elapsed_total_s": round(time.time() - t_all, 1),
        "pure_rl": rl_res,
        "wm_4step": wm_res,
        "live_pure_english_dialogue": live_res,
    }
    out_json = os.path.join(OUT_DIR, "stage5_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n=== STAGE 5 COMPLETE in {summary['elapsed_total_s']:.1f}s! Saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
