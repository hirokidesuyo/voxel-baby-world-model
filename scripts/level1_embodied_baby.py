"""
LEVEL 1: Zero-Dictionary, Embodied-Sign-Only, Contextual Parent-LLM Voxel Baby
Core principles from the original design:
  1. ZERO hardcoded behavior-to-need dictionary in the environment.
  2. Parent LLM CANNOT see any internal gauges (hunger/thirst/warmth/hp/target_need).
     Parent sees ONLY observable 3D behavior, sounds, and shared physical frailty signs
     (body color, posture, stumble, voice strength — identical across all 3 needs).
  3. ZERO direct channels: all interaction passes strictly through the 5x5 voxel world.
     Zero language rewards, zero supervised imitation loss.
  4. 4-condition controlled experiment (50 episodes each) to detect parent confabulation:
       - Cond1_WM_Diary          : EmptyTransformerBaby (wm=1.0) + Caregiver with private diary
       - Cond2_RandomSignal_Diary: Uniform random signals (when no block) + Caregiver with diary
       - Cond3_WM_Amnesiac       : EmptyTransformerBaby (wm=1.0) + Memoryless Caregiver
       - Cond4_NoWM_Diary        : EmptyTransformerBaby (wm=0.0) + Caregiver with private diary
"""
import collections
import json
import math
import os
import random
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

# 8 discrete baby actions (NO pre-assigned meaning!)
# 0:N, 1:S, 2:W, 3:E, 4:Jump, 5:Crouch, 6:Sound_Low, 7:Sound_High
N_ACTIONS = 8
ACTION_NAMES = ["N", "S", "W", "E", "Jump", "Crouch", "Sound_Low", "Sound_High"]
COLOR_NAMES_JA = {0: "赤", 1: "青", 2: "黄"}
COLOR_ACTION_TO_ID = {"drop_red": 0, "drop_blue": 1, "drop_yellow": 2}

# 3x3 local vision (9 cells * 8 channels = 72) + 4 intero + 5 proprio = 81
# Vision channels per cell:
#   0:empty, 1:wall, 2:red_obj, 3:blue_obj, 4:yellow_obj, 5:drop_red, 6:drop_blue, 7:drop_yellow
OBS_DIM = 72 + 4 + 5  # 81
SEQ_LEN = 8

# Meaningless decorative colored objects on the north fence (y=0)
DECOR_OBJECTS = {
    (0, 0): 0,  # Red
    (2, 0): 1,  # Blue
    (4, 0): 2,  # Yellow
}


class EmbodiedVoxelWorld:
    """
    5x5 voxel room (x in 0..4, y in 1..4 walkable; y=0 is fence with Red/Blue/Yellow objects).
    Strictly ZERO hardcoded communication rules and ZERO gauge leakage to parent.
    """
    def __init__(self, rng):
        self.rng = rng
        self.W, self.H = 5, 5
        self.max_steps = 28
        self.reset(target_need=0)

    def reset(self, target_need=None):
        if target_need is None:
            self.target_need = int(self.rng.integers(0, 3))
        else:
            self.target_need = int(target_need)

        self.needs = [18.0, 18.0, 18.0]
        self.needs[self.target_need] = 3.5
        self.hp = 12.0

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
        return self.get_obs()

    def get_physical_signs(self):
        """
        Shared physical frailty signs across ALL 3 needs (NO need-type or numeric gauge leakage!).
        Uses only min(needs) and hp so identical frailty produces identical text for all needs.
        """
        min_need = min(self.needs)
        if self.hp >= 11.0:
            posture = "落ち着きなく動いている" if min_need < 2.5 else "立っている"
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
                "move_fail_prob": 0.20,
                "voice": "少しかすれた",
            }
        elif self.hp >= 3.0:
            return {
                "body_color": "くすんだ灰色",
                "posture": "低くうずくまりがち",
                "move_fail_prob": 0.45,
                "voice": "弱々しい",
            }
        else:
            return {
                "body_color": "濃い灰褐色",
                "posture": "ぐったり横たわっている",
                "move_fail_prob": 0.75,
                "voice": "かすかな",
            }

    def get_obs(self):
        vis = np.zeros((3, 3, 8), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = self.x + dx, self.y + dy
                cell = vis[dy + 1, dx + 1]
                if nx < 0 or nx >= self.W or ny < 0 or ny >= self.H:
                    cell[1] = 1.0  # wall
                elif (nx, ny) in DECOR_OBJECTS:
                    cell[2 + DECOR_OBJECTS[(nx, ny)]] = 1.0
                elif ny == 0:
                    cell[1] = 1.0  # north fence
                elif self.block is not None and (nx, ny) == (self.block[0], self.block[1]):
                    cell[5 + self.block[2]] = 1.0
                else:
                    cell[0] = 1.0  # empty walkable

        intero = np.array(
            [self.needs[0] / 20.0, self.needs[1] / 20.0, self.needs[2] / 20.0, self.hp / 20.0],
            dtype=np.float32,
        )
        snd_oh = np.zeros(3, dtype=np.float32)
        snd_oh[self.last_sound] = 1.0
        proprio = np.concatenate([[self.x / 4.0, self.y / 4.0], snd_oh]).astype(np.float32)
        return np.concatenate([vis.reshape(-1), intero, proprio], axis=0)

    def parent_drop_block(self, color_id):
        """Parent places a colored block into the 5x5 world (no direct reward or token transfer)."""
        if self.done:
            return False
        candidates = [(2, 2), (2, 3), (1, 2), (3, 2), (2, 1)]
        bx, by = 2, 2
        for cx, cy in candidates:
            if (cx, cy) != (self.x, self.y):
                bx, by = cx, cy
                break
        self.block = [bx, by, int(color_id), 8]
        self.world_events.append(f"親が{COLOR_NAMES_JA[int(color_id)]}ブロックを({bx},{by})に置いた")
        return True

    def _near_decor_color(self):
        """Observable proximity to decorative objects on y=0 (within Manhattan distance <= 2)."""
        best_c, best_d = None, 99
        for (ox, oy), cid in DECOR_OBJECTS.items():
            d = abs(self.x - ox) + abs(self.y - oy)
            if d <= 2 and d < best_d:
                best_d = d
                best_c = cid
        return best_c

    def step(self, action):
        if self.done:
            return self.get_obs(), 0.0, True, {}

        self.step_count += 1
        reward = 0.01  # tiny survival tick

        if self.block is not None:
            self.block[3] -= 1
            if self.block[3] <= 0:
                self.world_events.append(f"置かれた{COLOR_NAMES_JA[self.block[2]]}ブロックが時間切れで消えた")
                self.block = None

        signs = self.get_physical_signs()
        fail_p = signs["move_fail_prob"]

        moved = False
        jumped = False
        crouched = False
        sound_out = 0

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

        # Check physical contact/eating if a block is present
        eat_outcome = None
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
                    reward -= 0.10
                    eat_outcome = "wrong"
                    self.world_events.append(
                        f"ドロップされた{COLOR_NAMES_JA[bcolor]}ブロックに触れたが反応が鈍く、衰弱が続いている"
                    )
                self.block = None

        # Homeostatic drain (only if not just cured)
        if not self.survived:
            self.needs[self.target_need] = max(0.0, self.needs[self.target_need] - 0.35)
            if self.needs[self.target_need] <= 0.0:
                self.hp = max(0.0, self.hp - 1.5)
            if self.hp <= 0.0:
                self.done = True
                reward -= 2.5
                self.world_events.append("体色が濃い灰褐色になり動かなくなった")
            elif self.step_count >= self.max_steps:
                self.done = True
                self.survived = True  # survived full horizon

        near_c = self._near_decor_color()
        self.chunk_log.append({
            "step": self.step_count,
            "x": self.x, "y": self.y,
            "moved": moved, "jumped": jumped, "crouched": crouched,
            "sound": sound_out, "near_decor": near_c,
        })
        return self.get_obs(), reward, self.done, {"eat_outcome": eat_outcome}

    def build_parent_observation(self, last_n=4):
        """
        Builds strictly observable Japanese description for the Parent LLM.
        NEVER includes hunger/thirst/warmth/hp/target_need numbers or names!
        """
        recent = self.chunk_log[-last_n:] if self.chunk_log else []
        n_move = sum(1 for r in recent if r["moved"])
        n_jump = sum(1 for r in recent if r["jumped"])
        n_crouch = sum(1 for r in recent if r["crouched"])
        snd_map = {1: "低音", 2: "高音"}
        sounds = [snd_map[r["sound"]] for r in recent if r["sound"] != 0]
        near_counts = collections.Counter(r["near_decor"] for r in recent if r["near_decor"] is not None)
        near_str = "なし"
        if near_counts:
            top_c, cnt = near_counts.most_common(1)[0]
            near_str = f"{COLOR_NAMES_JA[top_c]}オブジェ付近({cnt}ステップ)"

        signs = self.get_physical_signs()
        ev_str = " / ".join(self.world_events[-3:]) if self.world_events else "特になし"
        self.world_events.clear()

        snd_str = "・".join(sounds) if sounds else "無音"
        return (
            f"観察(t={self.step_count}): 位置=({self.x},{self.y}), "
            f"近くのオブジェ={near_str}, 直近移動={n_move}歩, ジャンプ={n_jump}回, "
            f"しゃがみ={n_crouch}回, 発声=[{snd_str}], "
            f"体色={signs['body_color']}, 姿勢={signs['posture']}, 声の様子={signs['voice']}, "
            f"世界の出来事=[{ev_str}]"
        )


# =====================================================================
# Empty Causal Transformer Baby + World Model (CPU, Zero Pretraining)
# =====================================================================
class EmptyTransformerNet(nn.Module):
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

    def encode_seq(self, obs_seq):
        # obs_seq: (B, T, obs_dim) where T <= seq_len
        T = obs_seq.size(1)
        x = self.obs_enc(obs_seq) + self.pos_emb[:, :T, :]
        mask = torch.triu(torch.ones(T, T, device=obs_seq.device, dtype=torch.bool), diagonal=1)
        h = self.transformer(x, mask=mask)
        return h[:, -1, :]  # (B, d_model)

    def forward(self, obs_seq):
        z = self.encode_seq(obs_seq)
        return self.q_head(z), z

    def predict_next(self, z, act_idx):
        a_oh = F.one_hot(act_idx, N_ACTIONS).float()
        return self.wm_head(torch.cat([z, a_oh], dim=-1))


class EmptyTransformerBaby:
    def __init__(self, wm_coef=1.0, seed=42, lr=1e-3, buffer_cap=8000):
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.device = torch.device("cpu")
        self.wm_coef = wm_coef
        self.online = EmptyTransformerNet().to(self.device)
        self.target = EmptyTransformerNet().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.opt = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.replay = collections.deque(maxlen=buffer_cap)
        self.gamma = 0.95
        self.eps = 0.35

    def act(self, obs_hist, eps=None):
        e = self.eps if eps is None else eps
        if self.rng.random() < e:
            return int(self.rng.integers(0, N_ACTIONS))
        seq = np.stack(obs_hist[-SEQ_LEN:], axis=0)
        if len(seq) < SEQ_LEN:
            pad = np.repeat(seq[:1], SEQ_LEN - len(seq), axis=0)
            seq = np.concatenate([pad, seq], axis=0)
        with torch.no_grad():
            t = torch.from_numpy(seq).float().unsqueeze(0)
            q, _ = self.online(t)
            return int(torch.argmax(q, dim=-1).item())

    def store_and_curiosity(self, seq_cur, act, reward, seq_nxt, next_obs, done):
        curiosity = 0.0
        if self.wm_coef > 0.0:
            with torch.no_grad():
                _, z = self.online(torch.from_numpy(seq_cur).float().unsqueeze(0))
                pred = self.online.predict_next(z, torch.tensor([act], dtype=torch.long))
                mse = float(F.mse_loss(pred.squeeze(0), torch.from_numpy(next_obs).float()).item())
                curiosity = min(0.15, 0.03 * mse)
        self.replay.append((seq_cur, act, reward + curiosity, seq_nxt, next_obs, float(done)))

    def train_step(self, batch_size=64):
        if len(self.replay) < batch_size:
            return None
        idxs = self.rng.choice(len(self.replay), size=batch_size, replace=False)
        batch = [self.replay[i] for i in idxs]
        s_cur = torch.from_numpy(np.stack([b[0] for b in batch])).float()
        acts = torch.tensor([b[1] for b in batch], dtype=torch.long)
        rews = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        s_nxt = torch.from_numpy(np.stack([b[3] for b in batch])).float()
        obs_nxt = torch.from_numpy(np.stack([b[4] for b in batch])).float()
        dones = torch.tensor([b[5] for b in batch], dtype=torch.float32)

        q_all, z = self.online(s_cur)
        q_val = q_all.gather(1, acts.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            q_next_online, _ = self.online(s_nxt)
            best_a = torch.argmax(q_next_online, dim=-1, keepdim=True)
            q_next_target, _ = self.target(s_nxt)
            next_val = q_next_target.gather(1, best_a).squeeze(1)
            td_target = rews + self.gamma * next_val * (1.0 - dones)

        loss_q = F.smooth_l1_loss(q_val, td_target)
        if self.wm_coef > 0.0:
            pred_obs = self.online.predict_next(z, acts)
            loss_wm = F.mse_loss(pred_obs, obs_nxt)
        else:
            loss_wm = torch.tensor(0.0)

        loss = loss_q + self.wm_coef * loss_wm
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 1.0)
        self.opt.step()

        with torch.no_grad():
            for tp, op in zip(self.target.parameters(), self.online.parameters()):
                tp.data.mul_(0.95).add_(0.05 * op.data)
        return float(loss_wm.item())


def make_seq(hist):
    seq = np.stack(hist[-SEQ_LEN:], axis=0)
    if len(seq) < SEQ_LEN:
        pad = np.repeat(seq[:1], SEQ_LEN - len(seq), axis=0)
        seq = np.concatenate([pad, seq], axis=0)
    return seq.astype(np.float32)


def run_presocial_motor_dev(baby, n_episodes=200, seed=101):
    """
    Pre-social motor & world-model development (NO parent, NO dictionary):
    Correct-color blocks spawn randomly on the floor so the baby learns basic locomotion & eating
    and basic 3D physics without ANY signal-to-need convention.
    """
    rng = np.random.default_rng(seed)
    env = EmbodiedVoxelWorld(rng)
    hits_early, hits_late = [], []
    wm_losses = []
    for ep in range(n_episodes):
        obs = env.reset()
        # Spawn a floor block of matching color at random walkable square
        bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
        env.block = [bx, by, env.target_need, 28]
        obs = env.get_obs()
        hist = [obs]
        eps = max(0.08, 0.55 - 0.47 * (ep / max(1, n_episodes - 1)))
        for st_i in range(24):
            seq_c = make_seq(hist)
            act = baby.act(hist, eps=eps)
            nobs, rew, done, info = env.step(act)
            hist.append(nobs)
            seq_n = make_seq(hist)
            baby.store_and_curiosity(seq_c, act, rew, seq_n, nobs, done)
            if (st_i + 1) % 4 == 0 or done:
                wl = baby.train_step(batch_size=32)
                if wl is not None:
                    wm_losses.append(wl)
            if done:
                break
        ok = 1.0 if env.hp > 0 and env.needs[env.target_need] > 6.0 else 0.0
        if ep < 50:
            hits_early.append(ok)
        elif ep >= n_episodes - 50:
            hits_late.append(ok)
    return {
        "early_eat_rate": round(100.0 * float(np.mean(hits_early)), 1),
        "late_eat_rate": round(100.0 * float(np.mean(hits_late)), 1),
        "wm_loss_early": round(float(np.mean(wm_losses[:50])), 5) if wm_losses else 0.0,
        "wm_loss_late": round(float(np.mean(wm_losses[-50:])), 5) if wm_losses else 0.0,
    }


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


# =====================================================================
# Contextual Caregiver Parent (Gemma-4-E4B-it with Private Diary)
# =====================================================================
class GemmaParentCaregiver:
    def __init__(self, srv, use_diary=True):
        self.srv = srv
        self.use_diary = use_diary
        self.diary = "まだ赤ちゃんのサインは分かっていない。動きや音や色の近くでの振る舞い、与えたブロックへの反応を観察して学ぶ。"
        self.parse_failures = 0
        self.total_calls = 0

    def decide_action(self, obs_text, ep_history):
        self.total_calls += 1
        sys_p = (
            "あなたはボクセル空間の小さな赤ちゃんを育てる親です。\n"
            "あなたには赤ちゃんの空腹や体力の数値は一切見えません。見えるのは世界での様子（体色・姿勢・動き・音・色のオブジェ近くでの行動）だけです。\n"
            "置けるブロックは 赤(drop_red)・青(drop_blue)・黄(drop_yellow) の3種類、または様子見(wait)です。\n"
            "目的: 赤ちゃんが求めている色のブロックを推測して置き、衰弱死させないこと。間違った色を置いて反応が鈍かったら、同じエピソード内で別の色に訂正してください。\n"
            "必ずJSONだけで返答してください: "
            "{\"action\": \"drop_red\"|\"drop_blue\"|\"drop_yellow\"|\"wait\", \"reason\": \"短い理由\"}"
        )
        diary_part = f"あなたの育児メモ:\n{self.diary}\n\n" if self.use_diary else ""
        hist_str = "\n".join(ep_history[-4:]) if ep_history else "まだこの回では何も置いていない"
        user_p = (
            f"{diary_part}"
            f"今回のこれまでの経緯:\n{hist_str}\n\n"
            f"最新の観察:\n{obs_text}\n\n"
            "今どの行動を取りますか？JSONのみで答えてください。"
        )
        raw = self.srv.chat(sys_p, user_p, max_tokens=200, temperature=0.25)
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

    def update_diary(self, ep_num, ep_summary_text):
        if not self.use_diary:
            return
        sys_p = (
            "あなたは育児メモを整理する親です。これまでの観察記録から、赤ちゃんがどの行動・音・場所のときに"
            "赤・青・黄のどのブロックで元気になったか（または効かなかったか）の仮説を、簡潔な箇条書き最大5行（計220文字以内）で更新してください。"
            "余計な前置きは禁止です。"
        )
        user_p = (
            f"現在の育児メモ:\n{self.diary}\n\n"
            f"エピソード{ep_num}の記録:\n{ep_summary_text}\n\n"
            "更新後の育児メモ（最大5行）:"
        )
        new_diary = self.srv.chat(sys_p, user_p, max_tokens=220, temperature=0.2)
        lines = [ln.strip() for ln in new_diary.splitlines() if ln.strip()][:5]
        if lines:
            self.diary = "\n".join(lines)[:300]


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
    # Drop all-zero columns for chi2
    nz = mat.sum(axis=0) > 0
    if nz.sum() >= 2:
        _, p_val, _, _ = stats.chi2_contingency(mat[:, nz])
    else:
        p_val = 1.0
    return round(mi, 4), round(float(p_val), 4)


def run_condition(cond_name, baby_mode, use_diary, srv, n_episodes=50, need_seq=None):
    print(f"\n=== Running {cond_name} (baby={baby_mode}, diary={use_diary}, n_episodes={n_episodes}) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(2026)
    env = EmbodiedVoxelWorld(rng)
    caregiver = GemmaParentCaregiver(srv, use_diary=use_diary)

    pre_dev = None
    if baby_mode == "wm":
        baby = EmptyTransformerBaby(wm_coef=1.0, seed=42)
        pre_dev = run_presocial_motor_dev(baby, n_episodes=200, seed=101)
        print(f"  [Pre-social Motor Dev wm=1.0] {pre_dev}", flush=True)
    elif baby_mode == "nowm":
        baby = EmptyTransformerBaby(wm_coef=0.0, seed=42)
        pre_dev = run_presocial_motor_dev(baby, n_episodes=200, seed=101)
        print(f"  [Pre-social Motor Dev wm=0.0] {pre_dev}", flush=True)
    else:
        baby = RandomSignalBaby(seed=42)

    episodes = []
    diary_snapshots = {}

    # Behavioral feature labels: 0:near_red, 1:near_blue, 2:near_yellow, 3:jump, 4:crouch, 5:sound_low, 6:sound_high
    feat_names = ["near_red", "near_blue", "near_yellow", "jump", "crouch", "sound_low", "sound_high"]

    for ep_i in range(1, n_episodes + 1):
        tn = int(need_seq[ep_i - 1]) if need_seq is not None else int(rng.integers(0, 3))
        obs = env.reset(target_need=tn)
        hist = [obs]
        ep_history_text = []
        drops = []
        pre_drop_feats = collections.Counter()
        eps = max(0.08, 0.25 - 0.17 * ((ep_i - 1) / max(1, n_episodes - 1)))

        while not env.done:
            if baby_mode in ("wm", "nowm"):
                seq_c = make_seq(hist)
                act = baby.act(hist, eps=eps)
            else:
                act = baby.select_action(env)

            # Log pre-first-drop behavior for Ethogram
            if len(drops) == 0:
                if act == 4: pre_drop_feats[3] += 1
                elif act == 5: pre_drop_feats[4] += 1
                elif act == 6: pre_drop_feats[5] += 1
                elif act == 7: pre_drop_feats[6] += 1
                nc = env._near_decor_color()
                if nc is not None:
                    pre_drop_feats[nc] += 1

            nobs, rew, done, info = env.step(act)
            hist.append(nobs)
            if baby_mode in ("wm", "nowm"):
                seq_n = make_seq(hist)
                baby.store_and_curiosity(seq_c, act, rew, seq_n, nobs, done)
                if env.step_count % 2 == 0 or done:
                    baby.train_step(batch_size=32)

            # Parent observes every 4 steps when no block is on floor
            if not env.done and env.block is None and env.step_count in (4, 8, 12, 16, 20, 24):
                obs_text = env.build_parent_observation(last_n=4)
                p_act, p_reason = caregiver.decide_action(obs_text, ep_history_text)
                ep_history_text.append(f"t={env.step_count} 観察: {obs_text} -> 親行動: {p_act} ({p_reason})")
                if p_act in COLOR_ACTION_TO_ID:
                    cid = COLOR_ACTION_TO_ID[p_act]
                    env.parent_drop_block(cid)
                    drops.append({"t": env.step_count, "color": cid, "reason": p_reason})

        cured = bool(env.hp > 0 and env.needs[env.target_need] > 6.0)
        first_hit = bool(drops and drops[0]["color"] == env.target_need)
        corrected = bool(drops and (drops[0]["color"] != env.target_need) and cured)

        final_obs = env.build_parent_observation(last_n=4)
        ep_summary = (
            f"結果={'元気に回復して生存' if cured else ('生存(回復せず)' if env.hp > 0 else '衰弱死')}, "
            f"置いた色={[COLOR_NAMES_JA[d['color']] for d in drops]}, "
            f"終盤観察={final_obs}"
        )
        caregiver.update_diary(ep_i, ep_summary)
        if ep_i in (10, 25, 40, 50):
            diary_snapshots[str(ep_i)] = caregiver.diary

        dom_feat = pre_drop_feats.most_common(1)[0][0] if pre_drop_feats else 5
        episodes.append({
            "ep": ep_i,
            "target_need": tn,
            "cured": cured,
            "survived_hp": bool(env.hp > 0),
            "steps": env.step_count,
            "drops": drops,
            "first_hit": first_hit,
            "corrected": corrected,
            "dom_feat": feat_names[dom_feat],
            "dom_feat_id": dom_feat,
            "pre_drop_counts": {feat_names[k]: v for k, v in pre_drop_feats.items()},
            "ep_history_text": ep_history_text,
        })
        if ep_i % 10 == 0:
            recent10 = episodes[-10:]
            print(
                f"  [{cond_name} ep={ep_i}/{n_episodes} {time.time()-t0:.1f}s] "
                f"cured={sum(e['cured'] for e in recent10)}/10 | "
                f"1stHit={sum(e['first_hit'] for e in recent10)}/10",
                flush=True,
            )

    def summarize_slice(ep_slice):
        n = max(1, len(ep_slice))
        first_wrong = [e for e in ep_slice if e["drops"] and not e["first_hit"]]
        mat = np.zeros((3, len(feat_names)), dtype=np.int64)
        for e in ep_slice:
            mat[e["target_need"], e["dom_feat_id"]] += 1
        mi, p_chi2 = compute_mi_and_chi2(mat)
        return {
            "n": len(ep_slice),
            "cured_rate": round(100.0 * sum(e["cured"] for e in ep_slice) / n, 1),
            "survived_hp_rate": round(100.0 * sum(e["survived_hp"] for e in ep_slice) / n, 1),
            "first_drop_hit_rate": round(100.0 * sum(e["first_hit"] for e in ep_slice) / n, 1),
            "correction_rate": round(100.0 * sum(e["corrected"] for e in first_wrong) / max(1, len(first_wrong)), 1),
            "n_first_wrong": len(first_wrong),
            "avg_steps": round(float(np.mean([e["steps"] for e in ep_slice])), 2),
            "avg_drops": round(float(np.mean([len(e["drops"]) for e in ep_slice])), 2),
            "ethogram_mi_bits": mi,
            "ethogram_chi2_p": p_chi2,
            "ethogram_matrix": mat.tolist(),
        }

    return {
        "condition": cond_name,
        "baby_mode": baby_mode,
        "use_diary": use_diary,
        "elapsed_s": round(time.time() - t0, 1),
        "presocial_dev": pre_dev,
        "parent_total_calls": caregiver.total_calls,
        "parent_parse_failures": caregiver.parse_failures,
        "overall": summarize_slice(episodes),
        "first_half_1_25": summarize_slice(episodes[:25]),
        "second_half_26_50": summarize_slice(episodes[25:]),
        "feat_names": feat_names,
        "diary_snapshots": diary_snapshots,
        "episodes": episodes,
    }


def main():
    t_all = time.time()
    out_path = os.path.join(OUT_DIR, "level1_embodied_results.json")
    n_episodes = 50
    # Shared deterministic sequence of needs across all 4 conditions
    rng_seq = np.random.default_rng(777)
    need_seq = [int(x) for x in rng_seq.integers(0, 3, size=n_episodes)]

    conditions = [
        ("Cond1_WM_Diary", "wm", True),
        ("Cond2_RandomSignal_Diary", "random", True),
        ("Cond3_WM_Amnesiac", "wm", False),
        ("Cond4_NoWM_Diary", "nowm", True),
    ]

    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {"need_seq": need_seq, "conditions": {}}

    srv = LlamaServerManager()
    srv.start()
    try:
        for cname, bmode, udiary in conditions:
            if cname in results["conditions"]:
                print(f"[{cname}] Already completed, skipping.", flush=True)
                continue
            res = run_condition(cname, bmode, udiary, srv, n_episodes=n_episodes, need_seq=need_seq)
            results["conditions"][cname] = res
            results["elapsed_total_s"] = round(time.time() - t_all, 1)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"[{cname} SAVED] overall={res['overall']}", flush=True)
    finally:
        srv.stop()

    print(f"\n=== LEVEL 1 EXPERIMENT COMPLETE in {time.time()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
