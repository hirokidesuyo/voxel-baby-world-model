"""
LEVEL 1 v2: Balanced-Need, Anti-Confabulation Structured-Diary, GPU Pre-Social (90%+), 120-Episode Audit
Preserves 100% of original principles:
  1. ZERO hardcoded behavior-to-need dictionary in the environment.
  2. Parent LLM CANNOT see any internal gauges (hunger/thirst/warmth/hp/target_need).
  3. ZERO direct channels: all interaction strictly via the 5x5 voxel world.
  4. ZERO language rewards or supervised imitation losses.

Fixes the 3 bottlenecks identified in Level 1 v1:
  - Strictly balanced need sequence (40 blocks x 3 permutation = 40/40/40).
  - Anti-confabulation physical premise ("exactly ONE color is needed each episode, no combo needed"),
    tried-color exclusion prompt, and 3-episode periodic structured diary (4 slots: Red/Blue/Yellow/Note).
  - GPU Pre-social motor/WM development (600 episodes, target >= 90% eat rate) before LLM startup,
    separated Replay (80% social + 20% pre-social rehearsal), and 0.5*TD + 0.5*MC hybrid updates.
"""
import argparse
import collections
import copy
import json
import math
import os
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
from level1_embodied_baby import (
    EmbodiedVoxelWorld,
    EmptyTransformerNet,
    RandomSignalBaby,
    compute_mi_and_chi2,
    make_seq,
    DECOR_OBJECTS,
    N_ACTIONS,
    COLOR_NAMES_JA,
    COLOR_ACTION_TO_ID,
    SEQ_LEN,
)

# Full 5x5 vision (25 cells * 8 channels = 200) + 4 intero + 5 proprio = 209
OBS_DIM_V2 = 200 + 4 + 5


class EmbodiedVoxelWorldV2(EmbodiedVoxelWorld):
    """
    Zero-dict, gauge-hidden 5x5 world with:
      - Full 5x5 room vision (fair with RandomSignalBaby)
      - max_steps = 24, max_drops_per_ep = 2 (blocks 3-color brute-force shortcut)
      - Balanced physiological timeline: needs=4.2 (-0.28/step -> t=15 hits 0), hp=14.0, ttl=10
      - Wrong block contact: hp -= 4.5, reward -= 0.40 (triggers immediate frailty sign change)
    """
    def __init__(self, rng):
        super().__init__(rng)
        self.max_steps = 24
        self.max_drops_per_ep = 2

    def reset(self, target_need=None):
        self.max_steps = 24
        obs = super().reset(target_need=target_need)
        self.needs = [18.0, 18.0, 18.0]
        self.needs[self.target_need] = 4.2
        self.hp = 14.0
        self.last_block_cleared_step = None
        return self.get_obs()

    def get_physical_signs(self):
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
        vis = np.zeros((self.H, self.W, 8), dtype=np.float32)
        for ny in range(self.H):
            for nx in range(self.W):
                cell = vis[ny, nx]
                if (nx, ny) in DECOR_OBJECTS:
                    cell[2 + DECOR_OBJECTS[(nx, ny)]] = 1.0
                elif ny == 0:
                    cell[1] = 1.0  # north fence
                elif self.block is not None and (nx, ny) == (self.block[0], self.block[1]):
                    cell[5 + self.block[2]] = 1.0
                else:
                    cell[0] = 1.0

        intero = np.array(
            [self.needs[0] / 20.0, self.needs[1] / 20.0, self.needs[2] / 20.0, self.hp / 20.0],
            dtype=np.float32,
        )
        snd_oh = np.zeros(3, dtype=np.float32)
        snd_oh[self.last_sound] = 1.0
        proprio = np.concatenate([[self.x / 4.0, self.y / 4.0], snd_oh]).astype(np.float32)
        return np.concatenate([vis.reshape(-1), intero, proprio], axis=0)

    def step(self, action):
        if self.done:
            return self.get_obs(), 0.0, True, {"eat_outcome": None}

        self.step_count += 1
        reward = 0.01
        eat_outcome = None

        if self.block is not None:
            self.block[3] -= 1
            if self.block[3] <= 0:
                self.world_events.append(f"置かれた{COLOR_NAMES_JA[self.block[2]]}ブロックに近づかないまま時間切れで消えた")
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
                    self.hp = max(0.0, self.hp - 4.5)
                    reward -= 0.40
                    eat_outcome = "wrong"
                    self.last_block_cleared_step = self.step_count
                    self.world_events.append(
                        f"ドロップされた{COLOR_NAMES_JA[bcolor]}ブロックに触れたが反応が鈍く、体色が急に悪化して衰弱が進んでいる"
                    )
                self.block = None

        if not self.survived:
            self.needs[self.target_need] = max(0.0, self.needs[self.target_need] - 0.28)
            if self.needs[self.target_need] <= 0.0:
                self.hp = max(0.0, self.hp - 2.0)
            if self.hp <= 0.0:
                self.done = True
                reward -= 2.5
                self.world_events.append("体色が濃い灰褐色になり動かなくなった")
            elif self.step_count >= self.max_steps:
                self.done = True

        near_c = self._near_decor_color()
        self.chunk_log.append({
            "step": self.step_count,
            "x": self.x, "y": self.y,
            "moved": moved, "jumped": jumped, "crouched": crouched,
            "sound": sound_out, "near_decor": near_c,
        })
        return self.get_obs(), reward, self.done, {"eat_outcome": eat_outcome}


def build_balanced_need_seq(n_episodes=120, seed=2026):
    """Returns a sequence of n_episodes needs formed by shuffled [0, 1, 2] triplets."""
    assert n_episodes % 3 == 0, "n_episodes must be a multiple of 3"
    rng = np.random.default_rng(seed)
    seq = []
    for _ in range(n_episodes // 3):
        perm = rng.permutation(3).tolist()
        seq.extend([int(x) for x in perm])
    return seq


def build_episode_diary_summary(ep_i, cured, survived_hp, drops, pre_drop_obs, final_obs):
    """
    Strictly gauge-free summary of a single episode for the Parent LLM's periodic diary reflection.
    Explicitly distinguishes eaten-wrong vs expired-untouched so parent does not mistake timeouts for poison.
    """
    out_ja = {
        "correct": "食べて回復",
        "wrong": "触れて悪化(不正解)",
        "expired": "触れず時間切れ",
        "pending": "未判定",
    }
    drop_str = "→".join(f"{COLOR_NAMES_JA[d['color']]}({out_ja.get(d.get('outcome','pending'), '未判定')})" for d in drops) if drops else "配置なし"
    if cured:
        outcome = f"回復して元気に終了（{COLOR_NAMES_JA[drops[-1]['color']]}で回復）"
    elif survived_hp:
        outcome = "回復はしなかったが時間切れまで生存"
    else:
        outcome = "時間内に正解色へ辿り着けず衰弱死"
    return (
        f"[Ep{ep_i}] 最初の様子={pre_drop_obs} | 試行=[{drop_str}] | "
        f"結果={outcome} | 終盤の様子={final_obs}"
    )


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


class EmptyTransformerBabyV2:
    """
    2-layer Causal Transformer + World Model:
      - Fast Pre-social training on GPU (600 episodes) before LLM launch
      - CPU inference/training during social phase (zero VRAM contention with Gemma-4)
      - Separated buffers: 80% social_replay + 20% presocial_replay
      - End-of-episode MC/TD hybrid credit assignment (0.5*TD + 0.5*G_t, 20 steps/ep)
    """
    def __init__(self, wm_coef=1.0, seed=42, lr=1e-3, pre_cap=12000, soc_cap=8000):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
        # Re-bind Adam state tensors to CPU
        for state in self.opt.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_presocial_checkpoint(self, state_dict_cpu, presocial_buffer_copy):
        self.online.load_state_dict(copy.deepcopy(state_dict_cpu))
        self.target.load_state_dict(copy.deepcopy(state_dict_cpu))
        self.presocial_replay = collections.deque(presocial_buffer_copy, maxlen=self.presocial_replay.maxlen)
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
        """Compute WM prediction error curiosity in ONE batched forward pass and add discounted returns."""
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
            soc_idxs = self.rng.choice(len(self.social_replay), size=n_soc, replace=(len(self.social_replay) < n_soc))
            pre_idxs = self.rng.choice(len(self.presocial_replay), size=n_pre, replace=False)
            batch = [self.social_replay[i] for i in soc_idxs] + [self.presocial_replay[i] for i in pre_idxs]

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


def eval_presocial_eat_rate(baby, n_eval=100, seed=9090, delayed=True):
    rng = np.random.default_rng(seed)
    env = EmbodiedVoxelWorldV2(rng)
    hits = 0
    for ep in range(n_eval):
        env.reset(target_need=ep % 3)
        if not delayed:
            bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
            env.block = [bx, by, env.target_need, 16]
        obs = env.get_obs()
        hist = [obs]
        for _ in range(24):
            act = baby.act(hist, eps=0.02)
            nobs, _, done, _ = env.step(act)
            hist.append(nobs)
            if delayed and env.step_count == 5 and env.block is None:
                env.parent_drop_block(env.target_need)
                hist[-1] = env.get_obs()
            if done:
                break
        if env.hp > 0 and env.needs[env.target_need] > 6.0:
            hits += 1
    return round(100.0 * hits / max(1, n_eval), 1)


def run_presocial_gpu(baby, n_episodes=600, seed=101):
    """
    GPU-accelerated Pre-social motor & world-model training (NO parent, NO dictionary):
    50% immediate random-floor spawn + 50% delayed t=5 spawn matching the social timeline.
    """
    rng = np.random.default_rng(seed)
    env = EmbodiedVoxelWorldV2(rng)
    wm_losses = []
    early_hits, late_hits = [], []

    for ep in range(n_episodes):
        env.reset(target_need=ep % 3)
        delayed = (ep % 2 == 1)
        if not delayed:
            bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
            env.block = [bx, by, env.target_need, 16]
        obs = env.get_obs()
        hist = [obs]
        ep_trans = []
        eps = max(0.05, 0.50 - 0.45 * (ep / max(1, n_episodes - 1)))

        for _ in range(24):
            seq_c = make_seq(hist)
            act = baby.act(hist, eps=eps)
            nobs, rew, done, _ = env.step(act)
            if delayed and env.step_count == 5 and env.block is None:
                env.parent_drop_block(env.target_need)
                nobs = env.get_obs()
            hist.append(nobs)
            seq_n = make_seq(hist)
            ep_trans.append((seq_c, act, rew, seq_n, nobs, done))
            if done:
                break

        baby.store_presocial_episode(ep_trans)
        for _ in range(8):
            wl = baby.train_step(batch_size=64, use_social=False)
            if wl is not None:
                wm_losses.append(wl)

        ok = 1.0 if (env.hp > 0 and env.needs[env.target_need] > 6.0) else 0.0
        if ep < 100:
            early_hits.append(ok)
        elif ep >= n_episodes - 100:
            late_hits.append(ok)

    eval_imm = eval_presocial_eat_rate(baby, n_eval=100, seed=9090, delayed=False)
    eval_del = eval_presocial_eat_rate(baby, n_eval=100, seed=9091, delayed=True)
    return {
        "n_episodes": n_episodes,
        "early_train_eat_rate": round(100.0 * float(np.mean(early_hits)), 1),
        "late_train_eat_rate": round(100.0 * float(np.mean(late_hits)), 1),
        "immediate_eval_eat_rate": eval_imm,
        "delayed_eval_eat_rate": eval_del,
        "wm_loss_early": round(float(np.mean(wm_losses[:100])), 5) if wm_losses else 0.0,
        "wm_loss_late": round(float(np.mean(wm_losses[-100:])), 5) if wm_losses else 0.0,
    }


class GemmaParentCaregiverV2:
    """
    Contextual Caregiver LLM with:
      - Clear physical premise (1 color per episode, no combo needed)
      - Tried-color exclusion within episode
      - 3-episode periodic structured diary reflection (4 slots: Red/Blue/Yellow/Note)
    """
    def __init__(self, srv, use_diary=True):
        self.srv = srv
        self.use_diary = use_diary
        self.diary = (
            "- 赤で回復した時の特徴: 未観測（これから観察）\n"
            "- 青で回復した時の特徴: 未観測（これから観察）\n"
            "- 黄で回復した時の特徴: 未観測（これから観察）\n"
            "- 直近の注意点: 赤・青・黄を偏りなく観察し、同じ失敗色を繰り返さない。"
        )
        self.parse_failures = 0
        self.total_calls = 0

    def decide_action(self, obs_text, ep_history, tried_colors, rng=None):
        self.total_calls += 1
        r = rng if rng is not None else np.random.default_rng()
        color_opts = [("drop_red", "赤", 0), ("drop_blue", "青", 1), ("drop_yellow", "黄", 2)]
        perm_idx = r.permutation(3)
        shuffled = [color_opts[int(i)] for i in perm_idx]
        act_list_str = ", ".join(a for a, _, _ in shuffled) + ", wait"
        json_choices = "|".join(f"\"{a}\"" for a, _, _ in shuffled) + "|\"wait\""

        sys_p = (
            "あなたはボクセル空間の小さな赤ちゃんを育てる親です。\n"
            "重要な前提:\n"
            "1. あなたには赤ちゃんの空腹や体力の数値は一切見えません。見えるのは世界での様子（体色・姿勢・動き・音・色のオブジェ近くでの行動）だけです。\n"
            "2. 毎回赤ちゃんが回復するのに必要なのは「赤・青・黄」のどれか【1色だけ】です。複数色の組み合わせ（併用）は一切存在しません。\n"
            "3. 赤・青・黄の3色はどれも毒ではなく、全エピソードを通じて各1/3ずつの頻度で必ず正解になります。「赤や青は無効・黄だけが効く」のように特定の色を全面否定・偏重しないでください。\n"
            "4. 時間切れで消えた場合は赤ちゃんが遠くにいて触れなかっただけであり、その色が不正解だったとは限りません。一方「触れたが反応が鈍く体色が悪化した」場合のみその色が不正解です。\n"
            "5. 1エピソードでブロックを置けるのは【最大2回まで】です。固定順序の総当たりは禁止です。今回の観察（オブジェ近接・ジャンプ・しゃがみ・低音・高音）と育児メモを根拠に1色選んでください（初手 wait 非推奨）。\n"
            f"行動選択肢: {act_list_str}\n"
            f"必ずJSONだけで返答してください: {{\"action\": {json_choices}, \"reason\": \"観察根拠を含む短い理由\"}}"
        )
        diary_part = f"あなたの育児メモ（過去エピソードからの仮説）:\n{self.diary}\n\n" if self.use_diary else ""
        tried_names = [COLOR_NAMES_JA[c] for c in sorted(set(tried_colors))]
        tried_str = "、".join(tried_names) if tried_names else "まだなし"
        untried = [ja for _, ja, cid in shuffled if cid not in tried_colors]
        untried_str = "・".join(untried) if untried else "なし（全色試済）"
        hist_str = "\n".join(ep_history[-4:]) if ep_history else "まだこの回では何も置いていない"

        user_p = (
            f"{diary_part}"
            f"今回の経緯:\n{hist_str}\n"
            f"今回すでに試して効かなかった色: [{tried_str}]（未試行の色候補: [{untried_str}]）\n\n"
            f"最新の観察:\n{obs_text}\n\n"
            "観察と育児メモを根拠にどの行動を取りますか？JSONのみで答えてください。"
        )
        raw = self.srv.chat(sys_p, user_p, max_tokens=200, temperature=0.55)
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

    def update_diary_block(self, block_summaries):
        if not self.use_diary:
            return
        sys_p = (
            "あなたは育児メモを整理する親です。毎回回復に必要なのは赤・青・黄のうち【単独の1色だけ】です（複合摂取はありません）。\n"
            "重要な注意: 赤・青・黄の3色はどれも毒ではなく全エピソードを通じて各1/3ずつ正解になります。「赤と青は無効・黄だけが効く」のように特定の色を全面否定する結論は誤りなので絶対に書かないでください。\n"
            "また「触れず時間切れ」は距離が遠かっただけで不正解とは限りません。「触れて悪化」のみを不正解とみなしてください。\n"
            "直近3エピソードの記録を踏まえ、赤ちゃんがどの行動・音・場所のときに赤・青・黄を求めたかの仮説を、"
            "必ず以下の4行フォーマットだけで更新してください（合計260文字以内、前置き禁止）：\n"
            "- 赤で回復した時の特徴: ...\n"
            "- 青で回復した時の特徴: ...\n"
            "- 黄で回復した時の特徴: ...\n"
            "- 直近の注意点: ..."
        )
        user_p = (
            f"現在の育児メモ:\n{self.diary}\n\n"
            f"直近3エピソードの記録:\n" + "\n".join(block_summaries) + "\n\n"
            "更新後の育児メモ（4行のみ）:"
        )
        new_diary = self.srv.chat(sys_p, user_p, max_tokens=260, temperature=0.2)
        lines = [ln.strip() for ln in new_diary.splitlines() if ln.strip()][:4]
        if len(lines) >= 2:
            self.diary = "\n".join(lines)[:360]


def run_condition_v2(cond_name, baby_mode, use_diary, srv, need_seq, presocial_assets):
    n_episodes = len(need_seq)
    print(f"\n=== Running {cond_name} (baby={baby_mode}, diary={use_diary}, n_episodes={n_episodes}) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(2026)
    env = EmbodiedVoxelWorldV2(rng)
    caregiver = GemmaParentCaregiverV2(srv, use_diary=use_diary)

    if baby_mode in ("wm", "nowm"):
        wm_c = 1.0 if baby_mode == "wm" else 0.0
        baby = EmptyTransformerBabyV2(wm_coef=wm_c, seed=42)
        sd_cpu, pre_buf, pre_stats = presocial_assets[baby_mode]
        baby.load_presocial_checkpoint(sd_cpu, pre_buf)
    else:
        baby = RandomSignalBaby(seed=42)
        pre_stats = None

    episodes = []
    diary_snapshots = {}
    block_summaries = []
    feat_names = ["near_red", "near_blue", "near_yellow", "jump", "crouch", "sound_low", "sound_high"]

    for ep_i in range(1, n_episodes + 1):
        tn = int(need_seq[ep_i - 1])
        obs = env.reset(target_need=tn)
        hist = [obs]
        ep_trans = []
        ep_history_text = []
        drops = []
        tried_colors = []
        pre_drop_obs = None
        pre_drop_feats = collections.Counter()
        eps = max(0.06, 0.25 - 0.19 * ((ep_i - 1) / max(1, n_episodes - 1)))

        while not env.done:
            if baby_mode in ("wm", "nowm"):
                seq_c = make_seq(hist)
                act = baby.act(hist, eps=eps)
            else:
                act = baby.select_action(env)

            if len(drops) == 0:
                if act == 4: pre_drop_feats[3] += 1
                elif act == 5: pre_drop_feats[4] += 1
                elif act == 6: pre_drop_feats[5] += 1
                elif act == 7: pre_drop_feats[6] += 1
                nc = env._near_decor_color()
                if nc is not None:
                    pre_drop_feats[nc] += 1

            nobs, rew, done, info = env.step(act)
            if info.get("eat_outcome") in ("correct", "wrong", "expired") and drops:
                drops[-1]["outcome"] = info["eat_outcome"]

            if not env.done and env.block is None and len(drops) < env.max_drops_per_ep:
                should_ask = (
                    (len(drops) == 0 and env.step_count in (5, 9))
                    or (len(drops) == 1 and env.last_block_cleared_step is not None and env.step_count >= env.last_block_cleared_step + 2)
                )
                if should_ask:
                    obs_text = env.build_parent_observation(last_n=5 if len(drops) == 0 else 4)
                    if pre_drop_obs is None:
                        pre_drop_obs = obs_text
                    p_act, p_reason = caregiver.decide_action(obs_text, ep_history_text, tried_colors, rng=rng)
                    ep_history_text.append(f"t={env.step_count} 観察: {obs_text} -> 親行動: {p_act} ({p_reason})")
                    if p_act in COLOR_ACTION_TO_ID:
                        cid = COLOR_ACTION_TO_ID[p_act]
                        env.parent_drop_block(cid)
                        drops.append({"t": env.step_count, "color": cid, "reason": p_reason, "outcome": "pending"})
                        tried_colors.append(cid)
                        nobs = env.get_obs()

            hist.append(nobs)
            if baby_mode in ("wm", "nowm"):
                seq_n = make_seq(hist)
                ep_trans.append((seq_c, act, rew, seq_n, nobs, done))

        if baby_mode in ("wm", "nowm"):
            baby.store_social_episode(ep_trans)
            for _ in range(20):
                baby.train_step(batch_size=64, use_social=True)

        cured = bool(env.hp > 0 and env.needs[env.target_need] > 6.0)
        first_hit = bool(drops and drops[0]["color"] == env.target_need)
        corrected = bool(drops and (drops[0]["color"] != env.target_need) and cured)

        final_obs = env.build_parent_observation(last_n=4)
        if pre_drop_obs is None:
            pre_drop_obs = final_obs
        block_summaries.append(build_episode_diary_summary(ep_i, cured, env.hp > 0, drops, pre_drop_obs, final_obs))

        if ep_i % 3 == 0:
            caregiver.update_diary_block(block_summaries[-3:])

        if ep_i in (15, 30, 45, 60, 75, 90, 105, 120):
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
        if ep_i % 20 == 0:
            rec = episodes[-20:]
            c_counts = collections.Counter(e["drops"][0]["color"] for e in rec if e["drops"])
            print(
                f"  [{cond_name} ep={ep_i}/{n_episodes} {time.time()-t0:.1f}s] "
                f"cured={sum(e['cured'] for e in rec)}/20 | 1stHit={sum(e['first_hit'] for e in rec)}/20 | "
                f"1stColors(R/B/Y)={c_counts.get(0,0)}/{c_counts.get(1,0)}/{c_counts.get(2,0)}",
                flush=True,
            )

    def summarize_slice(ep_slice):
        n = max(1, len(ep_slice))
        n_cured = sum(1 for e in ep_slice if e["cured"])
        n_1st = sum(1 for e in ep_slice if e["first_hit"])
        first_wrong = [e for e in ep_slice if e["drops"] and not e["first_hit"]]
        n_corr = sum(1 for e in first_wrong if e["corrected"])
        c_counts = collections.Counter(e["drops"][0]["color"] for e in ep_slice if e["drops"])
        c_dict = {str(c): int(c_counts.get(c, 0)) for c in (0, 1, 2)}
        mat = np.zeros((3, len(feat_names)), dtype=np.int64)
        for e in ep_slice:
            mat[e["target_need"], e["dom_feat_id"]] += 1
        mi, p_chi2 = compute_mi_and_chi2(mat)
        binom_p = float(stats.binomtest(n_1st, n, p=1.0 / 3.0, alternative="greater").pvalue)
        return {
            "n": len(ep_slice),
            "cured_count": n_cured,
            "cured_rate": round(100.0 * n_cured / n, 1),
            "survived_hp_rate": round(100.0 * sum(e["survived_hp"] for e in ep_slice) / n, 1),
            "first_hit_count": n_1st,
            "first_drop_hit_rate": round(100.0 * n_1st / n, 1),
            "first_drop_binom_p": round(binom_p, 4),
            "correction_rate": round(100.0 * n_corr / max(1, len(first_wrong)), 1),
            "n_first_wrong": len(first_wrong),
            "avg_steps": round(float(np.mean([e["steps"] for e in ep_slice])), 2),
            "avg_drops": round(float(np.mean([len(e["drops"]) for e in ep_slice])), 2),
            "first_drop_color_counts": c_dict,
            "first_drop_color_entropy_bits": calc_color_entropy_bits(c_counts),
            "ethogram_mi_bits": mi,
            "ethogram_chi2_p": p_chi2,
            "ethogram_matrix": mat.tolist(),
        }

    t_third = n_episodes // 3
    return {
        "condition": cond_name,
        "baby_mode": baby_mode,
        "use_diary": use_diary,
        "elapsed_s": round(time.time() - t0, 1),
        "presocial_dev": pre_stats,
        "parent_total_calls": caregiver.total_calls,
        "parent_parse_failures": caregiver.parse_failures,
        "overall": summarize_slice(episodes),
        "early_slice": summarize_slice(episodes[:t_third]),
        "mid_slice": summarize_slice(episodes[t_third:2 * t_third]),
        "late_slice": summarize_slice(episodes[2 * t_third:]),
        "feat_names": feat_names,
        "diary_snapshots": diary_snapshots,
        "episodes": episodes,
    }


def compute_pairwise_tests(conditions_dict):
    comps = {}
    pairs = [
        ("Cond1_WM_Diary", "Cond2_RandomSignal_Diary"),
        ("Cond1_WM_Diary", "Cond3_WM_Amnesiac"),
        ("Cond1_WM_Diary", "Cond4_NoWM_Diary"),
    ]
    for a, b in pairs:
        if a not in conditions_dict or b not in conditions_dict:
            continue
        res = {}
        for phase in ("overall", "late_slice"):
            da = conditions_dict[a][phase]
            db = conditions_dict[b][phase]
            na, nb = da["n"], db["n"]
            _, p_hit = stats.fisher_exact([[da["first_hit_count"], na - da["first_hit_count"]],
                                           [db["first_hit_count"], nb - db["first_hit_count"]]], alternative="two-sided")
            _, p_cur = stats.fisher_exact([[da["cured_count"], na - da["cured_count"]],
                                           [db["cured_count"], nb - db["cured_count"]]], alternative="two-sided")
            res[phase] = {
                "first_hit_diff_pt": round(da["first_drop_hit_rate"] - db["first_drop_hit_rate"], 1),
                "first_hit_fisher_p": round(float(p_hit), 4),
                "cured_diff_pt": round(da["cured_rate"] - db["cured_rate"], 1),
                "cured_fisher_p": round(float(p_cur), 4),
            }
        comps[f"{a}_vs_{b}"] = res
    return comps


def build_presocial_assets():
    """Reuse saved v2b Pre-social checkpoints if present; otherwise train 600ep (50% delayed t=5) on GPU."""
    presocial_assets = {}
    for mode, wm_c in [("wm", 1.0), ("nowm", 0.0)]:
        ckpt_path = os.path.join(OUT_DIR, f"level1_v2b_presocial_{mode}.pt")
        if os.path.exists(ckpt_path):
            sd_cpu = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            baby_tmp = EmptyTransformerBabyV2(wm_coef=wm_c, seed=42)
            baby_tmp.to_cpu()
            baby_tmp.online.load_state_dict(sd_cpu)
            baby_tmp.target.load_state_dict(sd_cpu)
            rng = np.random.default_rng(101)
            env = EmbodiedVoxelWorldV2(rng)
            for ep in range(60):
                env.reset(target_need=ep % 3)
                delayed = (ep % 2 == 1)
                if not delayed:
                    bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
                    env.block = [bx, by, env.target_need, 16]
                hist = [env.get_obs()]
                ep_trans = []
                for _ in range(24):
                    sc = make_seq(hist)
                    a = baby_tmp.act(hist, eps=0.08)
                    nobs, r, d, _ = env.step(a)
                    if delayed and env.step_count == 5 and env.block is None:
                        env.parent_drop_block(env.target_need)
                        nobs = env.get_obs()
                    hist.append(nobs)
                    ep_trans.append((sc, a, r, make_seq(hist), nobs, d))
                    if d:
                        break
                baby_tmp.store_presocial_episode(ep_trans)
            eat_imm = eval_presocial_eat_rate(baby_tmp, n_eval=100, seed=9090, delayed=False)
            eat_del = eval_presocial_eat_rate(baby_tmp, n_eval=100, seed=9091, delayed=True)
            pre_stats = {
                "reused_ckpt": os.path.basename(ckpt_path),
                "immediate_eval_eat_rate": eat_imm,
                "delayed_eval_eat_rate": eat_del,
                "rehearsal_len": len(baby_tmp.presocial_replay),
            }
            print(f"[Reused Pre-social {mode}] {pre_stats}", flush=True)
            presocial_assets[mode] = (sd_cpu, list(baby_tmp.presocial_replay), pre_stats)
            del baby_tmp
        else:
            baby_pre = EmptyTransformerBabyV2(wm_coef=wm_c, seed=42)
            pre_stats = run_presocial_gpu(baby_pre, n_episodes=600, seed=101)
            print(f"[GPU Pre-social {mode} wm={wm_c}] {pre_stats}", flush=True)
            sd_cpu = {k: v.cpu() for k, v in baby_pre.online.state_dict().items()}
            torch.save(sd_cpu, ckpt_path)
            presocial_assets[mode] = (sd_cpu, list(baby_pre.presocial_replay), pre_stats)
            del baby_pre
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return presocial_assets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=90)
    parser.add_argument("--pilot", action="store_true", help="Run 30 episodes of Cond1_WM_Diary only and exit")
    args = parser.parse_args()

    t_all = time.time()
    presocial_assets = build_presocial_assets()

    if args.pilot:
        n_pilot = 30
        need_seq = build_balanced_need_seq(n_episodes=n_pilot, seed=2026)
        srv = LlamaServerManager()
        srv.start()
        try:
            res = run_condition_v2("Cond1_WM_Diary_PILOT", "wm", True, srv, need_seq, presocial_assets)
        finally:
            srv.stop()
        pilot_path = os.path.join(OUT_DIR, "level1_v2_pilot.json")
        with open(pilot_path, "w", encoding="utf-8") as f:
            json.dump({"need_seq": need_seq, "pilot": res}, f, ensure_ascii=False, indent=2)
        ov = res["overall"]
        print(
            f"\n=== PILOT COMPLETE ({res['elapsed_s']}s) ===\n"
            f"  1stHit={ov['first_drop_hit_rate']}% (p={ov['first_drop_binom_p']}), Cured={ov['cured_rate']}%, "
            f"Corr={ov['correction_rate']}%, ColorCounts={ov['first_drop_color_counts']}, "
            f"Entropy={ov['first_drop_color_entropy_bits']} bits, ParseFail={res['parent_parse_failures']}/{res['parent_total_calls']}, "
            f"MI={ov['ethogram_mi_bits']} (p={ov['ethogram_chi2_p']})",
            flush=True,
        )
        return

    out_path = os.path.join(OUT_DIR, "level1_v2_results.json")
    n_episodes = args.episodes
    need_seq = build_balanced_need_seq(n_episodes=n_episodes, seed=2026)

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
            res = run_condition_v2(cname, bmode, udiary, srv, need_seq, presocial_assets)
            results["conditions"][cname] = res
            results["elapsed_total_s"] = round(time.time() - t_all, 1)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"[{cname} SAVED] overall={res['overall']} | late={res['late_slice']}", flush=True)
    finally:
        srv.stop()

    results["pairwise_tests"] = compute_pairwise_tests(results["conditions"])
    results["elapsed_total_s"] = round(time.time() - t_all, 1)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n=== LEVEL 1 v2 COMPLETE in {results['elapsed_total_s']:.1f}s ===", flush=True)
    print("Pairwise Fisher tests:", json.dumps(results["pairwise_tests"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
