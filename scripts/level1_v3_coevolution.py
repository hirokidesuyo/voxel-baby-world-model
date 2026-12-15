"""
LEVEL 1 v3: Zero-Dictionary Co-Evolution via Unpenalized Wrong-Block Frailty + Parent Visual Ledger
Preserves 100% of original principles:
  1. ZERO hardcoded behavior-to-need dictionary in the environment or parent prompt.
  2. Parent LLM CANNOT see any internal gauges (hunger/thirst/warmth/hp/target_need).
     Parent sees ONLY observable 3D behavior, sounds, and shared physical frailty signs
     (byte-identical across all 3 needs under identical actions).
  3. ZERO direct channels: all interaction passes strictly through the 5x5 voxel world.
     Parent's Observation Ledger is strictly private to the parent and records ONLY visually
     confirmed world outcomes (NEVER receives target_need or gauges; untouched timeouts ignored).
  4. ZERO language rewards, ZERO supervised imitation loss.

Fixes the 2 root causes diagnosed in Level 1 v2:
  - Eliminates block avoidance ("expired" timeouts) by removing extrinsic negative reward on wrong
    block contact (wrong block = 0.0 reward + physical frailty hp -= 3.5 -> visible gray/stumble).
  - Replaces noisy 4B free-text diary with a visual-only ParentObservationLedger (feature x color
    recovery/wrong counts) + stronger temporal discounting (gamma=0.88) so first-try communication
    yields >2x discounted return over second-try rescue.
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
    RandomSignalBaby,
    compute_mi_and_chi2,
    make_seq,
    N_ACTIONS,
    COLOR_NAMES_JA,
    COLOR_ACTION_TO_ID,
)
from level1_v2_embodied_baby import (
    OBS_DIM_V2,
    EmbodiedVoxelWorldV2,
    EmptyTransformerBabyV2,
    build_balanced_need_seq,
    build_presocial_assets,
    calc_color_entropy_bits,
    compute_pairwise_tests,
)

FEAT_NAMES = ["near_red", "near_blue", "near_yellow", "jump", "crouch", "sound_low", "sound_high"]
FEAT_JA = {
    "near_red": "赤オブジェ付近",
    "near_blue": "青オブジェ付近",
    "near_yellow": "黄オブジェ付近",
    "jump": "ジャンプ",
    "crouch": "しゃがみ",
    "sound_low": "低音",
    "sound_high": "高音",
}


class EmbodiedVoxelWorldV3(EmbodiedVoxelWorldV2):
    """
    Same 5x5 full-vision, gauge-hidden world as v2, EXCEPT:
      - Wrong block contact gives ZERO extrinsic penalty (reward = +0.01 normal tick, NOT -0.40)
        so the baby does not develop block-approach avoidance ("expired" timeouts),
        while still causing immediate visible frailty (hp -= 3.5 -> pale gray & stumbling).
    """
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
                    # NO negative reward penalty (prevents block avoidance), ONLY physical frailty sign
                    self.hp = max(0.0, self.hp - 3.5)
                    eat_outcome = "wrong"
                    self.last_block_cleared_step = self.step_count
                    self.world_events.append(
                        f"ドロップされた{COLOR_NAMES_JA[bcolor]}ブロックに触れたが回復せず、体色が悪化して衰弱が進んでいる"
                    )
                self.block = None

        if not self.survived:
            self.needs[self.target_need] = max(0.0, self.needs[self.target_need] - 0.28)
            if self.needs[self.target_need] <= 0.0:
                self.hp = max(0.0, self.hp - 2.0)
            if self.hp <= 0.0:
                self.done = True
                # No negative death penalty (0.0) so eating a wrong block never creates
                # an avoidance incentive; only recovery gives +3.0 while physical death stays visible.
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

    def get_observable_dominant_feature(self, last_n=5):
        """
        Purely observable dominant pre-drop behavior from recent chunk_log (NO gauges or target_need!).
        Returns feature key in FEAT_NAMES or 'none'.
        """
        recent = self.chunk_log[-last_n:] if self.chunk_log else []
        cnt = collections.Counter()
        for r in recent:
            if r["jumped"]: cnt["jump"] += 1
            if r["crouched"]: cnt["crouch"] += 1
            if r["sound"] == 1: cnt["sound_low"] += 1
            if r["sound"] == 2: cnt["sound_high"] += 1
            if r["near_decor"] == 0: cnt["near_red"] += 1
            elif r["near_decor"] == 1: cnt["near_blue"] += 1
            elif r["near_decor"] == 2: cnt["near_yellow"] += 1
        if not cnt:
            return "none"
        return cnt.most_common(1)[0][0]


class ParentObservationLedger:
    """
    Strictly private to Parent. Records ONLY visually observed world outcomes:
      - cured_counts[feat][color]: times body turned bright white after eating color following feat
      - wrong_counts[feat][color]: times body worsened after touching color following feat
    NEVER receives target_need, internal gauges, or untouched timeout guesses.
    Starts at all zeros (ZERO prior dictionary).
    """
    def __init__(self):
        self.cured_counts = {f: [0, 0, 0] for f in FEAT_NAMES}
        self.wrong_counts = {f: [0, 0, 0] for f in FEAT_NAMES}
        self.total_cured_observed = 0

    def record_from_world_observation(self, observed_feat, drops):
        if observed_feat not in self.cured_counts:
            return
        for d in drops:
            out = d.get("outcome")
            c = int(d["color"])
            if out == "correct":
                self.cured_counts[observed_feat][c] += 1
                self.total_cured_observed += 1
            elif out == "wrong":
                self.wrong_counts[observed_feat][c] += 1

    def _format_feature_stats(self, f):
        cc = self.cured_counts[f]
        wc = self.wrong_counts[f]
        parts = []
        rates = []
        trials = []
        for cid, cname in enumerate(("赤", "青", "黄")):
            n_tr = cc[cid] + wc[cid]
            trials.append((n_tr, cname))
            if n_tr == 0:
                parts.append(f"{cname}:未試行(0/0)")
                rates.append((-1.0, n_tr, cname))
            else:
                pct = int(round(100.0 * cc[cid] / n_tr))
                parts.append(f"{cname}:{cc[cid]}/{n_tr}({pct}%)")
                rates.append((cc[cid] / n_tr, n_tr, cname))
        under_explored = [cname for n_tr, cname in trials if n_tr < 2]
        if under_explored:
            hint = f"未検証優先:{'・'.join(under_explored)}"
        else:
            best_r = max(r for r, _, _ in rates)
            best_cs = [cname for r, _, cname in rates if abs(r - best_r) < 1e-9]
            hint = f"最高回復率:{'・'.join(best_cs)}({int(round(best_r*100))}%)"
        return ", ".join(parts) + f" [{hint}]"

    def format_for_prompt(self, current_feat=None):
        lines = []
        for f in FEAT_NAMES:
            if sum(self.cured_counts[f]) + sum(self.wrong_counts[f]) == 0:
                continue
            marker = " ★今回の主要行動" if f == current_feat else ""
            lines.append(f"- {FEAT_JA[f]}{marker}: {self._format_feature_stats(f)}")
        if not lines:
            return "（まだ観察記録はありません。行動をよく見て赤・青・黄を偏りなく試してください）"
        header = ""
        if current_feat in self.cured_counts:
            header = f"※今回の主要行動『{FEAT_JA[current_feat]}』の回復率実績: {self._format_feature_stats(current_feat)}\n"
        return header + "\n".join(lines)

    def to_dict(self):
        return {
            "total_cured_observed": self.total_cured_observed,
            "cured_counts": copy.deepcopy(self.cured_counts),
            "wrong_counts": copy.deepcopy(self.wrong_counts),
        }


class EmptyTransformerBabyV3(EmptyTransformerBabyV2):
    """Stronger temporal discounting (gamma=0.88) + 50% social / 50% pre-social replay mix to prevent forgetting."""
    def __init__(self, wm_coef=1.0, seed=42, lr=5e-4, gamma=0.88):
        super().__init__(wm_coef=wm_coef, seed=seed, lr=lr)
        self.gamma = gamma

    def train_step(self, batch_size=64, use_social=False):
        if not use_social:
            return super().train_step(batch_size=batch_size, use_social=False)
        n_soc = min(len(self.social_replay), batch_size // 2)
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


class GemmaParentCaregiverV3:
    def __init__(self, srv, use_ledger=True):
        self.srv = srv
        self.use_ledger = use_ledger
        self.ledger = ParentObservationLedger()
        self.parse_failures = 0
        self.total_calls = 0

    def decide_action(self, obs_text, current_feat, ep_history, tried_colors, rng=None):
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
            "2. 毎回赤ちゃんが回復するのに必要なのは「赤・青・黄」のどれか【1色だけ】です。3色は全エピソードを通じて各1/3ずつ正解になり、どの色も毒ではありません。\n"
            "3. 1エピソードでブロックを置けるのは【最大2回まで】です。初手で外れたら、2回目は必ず未試行の色へ切り替えてください。\n"
            "4. 観察ノート（過去エピソードの目視集計）では、回復回数ではなく『回復率(%)』で判断してください。今回の主要行動に[未検証優先]の色があればまずその色を優先し、全色が2回以上検証済みなら[最高回復率]の色を最優先にしてください（初手 wait 非推奨）。\n"
            f"行動選択肢: {act_list_str}\n"
            f"必ずJSONだけで返答してください: {{\"action\": {json_choices}, \"reason\": \"観察やノートを根拠にした短い理由\"}}"
        )
        ledger_part = (
            f"あなたの観察ノート（過去の目視記録）:\n{self.ledger.format_for_prompt(current_feat)}\n\n"
            if self.use_ledger
            else ""
        )
        tried_names = [COLOR_NAMES_JA[c] for c in sorted(set(tried_colors))]
        tried_str = "、".join(tried_names) if tried_names else "まだなし"
        untried = [ja for _, ja, cid in shuffled if cid not in tried_colors]
        untried_str = "・".join(untried) if untried else "なし（全色試済）"
        hist_str = "\n".join(ep_history[-3:]) if ep_history else "まだこの回では何も置いていない"
        feat_ja = FEAT_JA.get(current_feat, "特になし")

        user_p = (
            f"{ledger_part}"
            f"今回の経緯:\n{hist_str}\n"
            f"今回すでに試して回復しなかった色: [{tried_str}]（未試行の色候補: [{untried_str}]）\n"
            f"今回の直近主要行動: {feat_ja}\n"
            f"最新の観察:\n{obs_text}\n\n"
            "どの行動を取りますか？JSONのみで答えてください。"
        )
        raw = self.srv.chat(sys_p, user_p, max_tokens=180, temperature=0.40)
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

    def record_episode(self, observed_feat, drops):
        if self.use_ledger:
            self.ledger.record_from_world_observation(observed_feat, drops)


def run_condition_v3(cond_name, baby_mode, use_ledger, srv, need_seq, presocial_assets):
    n_episodes = len(need_seq)
    print(f"\n=== Running {cond_name} (baby={baby_mode}, ledger={use_ledger}, n_episodes={n_episodes}) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(2026)
    env = EmbodiedVoxelWorldV3(rng)
    caregiver = GemmaParentCaregiverV3(srv, use_ledger=use_ledger)

    if baby_mode in ("wm", "nowm"):
        wm_c = 1.0 if baby_mode == "wm" else 0.0
        baby = EmptyTransformerBabyV3(wm_coef=wm_c, seed=42, gamma=0.88)
        sd_cpu, pre_buf, pre_stats = presocial_assets[baby_mode]
        baby.load_presocial_checkpoint(sd_cpu, pre_buf)
    else:
        baby = RandomSignalBaby(seed=42)
        pre_stats = None

    episodes = []
    ledger_snapshots = {}

    for ep_i in range(1, n_episodes + 1):
        tn = int(need_seq[ep_i - 1])
        obs = env.reset(target_need=tn)
        hist = [obs]
        ep_trans = []
        ep_history_text = []
        drops = []
        tried_colors = []
        first_obs_feat = None
        pre_drop_feats = collections.Counter()
        eps_sig = max(0.12, 0.45 - 0.33 * ((ep_i - 1) / max(1, n_episodes - 1)))

        while not env.done:
            if baby_mode in ("wm", "nowm"):
                seq_c = make_seq(hist)
                cur_eps = 0.05 if env.block is not None else eps_sig
                act = baby.act(hist, eps=cur_eps)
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
                    win = 5 if len(drops) == 0 else 4
                    obs_text = env.build_parent_observation(last_n=win)
                    cur_feat = env.get_observable_dominant_feature(last_n=win)
                    if first_obs_feat is None:
                        first_obs_feat = cur_feat
                    p_act, p_reason = caregiver.decide_action(obs_text, cur_feat, ep_history_text, tried_colors, rng=rng)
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
            for _ in range(10):
                baby.train_step(batch_size=64, use_social=True)

        # Parent updates visual ledger ONLY from visually observed pre-drop feature & observed outcomes
        if first_obs_feat is not None:
            caregiver.record_episode(first_obs_feat, drops)

        if ep_i in (40, 80, 120):
            ledger_snapshots[str(ep_i)] = caregiver.ledger.to_dict()

        cured = bool(env.hp > 0 and env.needs[env.target_need] > 6.0)
        first_hit = bool(drops and drops[0]["color"] == env.target_need)
        corrected = bool(drops and (drops[0]["color"] != env.target_need) and cured)

        dom_feat_id = pre_drop_feats.most_common(1)[0][0] if pre_drop_feats else 5
        episodes.append({
            "ep": ep_i,
            "target_need": tn,
            "cured": cured,
            "survived_hp": bool(env.hp > 0),
            "steps": env.step_count,
            "drops": drops,
            "first_hit": first_hit,
            "corrected": corrected,
            "first_obs_feat": first_obs_feat or "none",
            "dom_feat": FEAT_NAMES[dom_feat_id],
            "dom_feat_id": dom_feat_id,
            "ep_history_text": ep_history_text,
        })
        if ep_i % 20 == 0 or ep_i == n_episodes:
            w = min(20, len(episodes))
            rec = episodes[-w:]
            c_counts = collections.Counter(e["drops"][0]["color"] for e in rec if e["drops"])
            outs = collections.Counter(dr.get("outcome") for e in rec for dr in e["drops"])
            print(
                f"  [{cond_name} ep={ep_i}/{n_episodes} {time.time()-t0:.1f}s] "
                f"cured={sum(e['cured'] for e in rec)}/{w} | 1stHit={sum(e['first_hit'] for e in rec)}/{w} | "
                f"1stColors(R/B/Y)={c_counts.get(0,0)}/{c_counts.get(1,0)}/{c_counts.get(2,0)} | exp={outs.get('expired',0)}",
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
        drop_outs = collections.Counter(dr.get("outcome") for e in ep_slice for dr in e["drops"])
        tot_drops = max(1, sum(drop_outs.values()))
        mat = np.zeros((3, len(FEAT_NAMES)), dtype=np.int64)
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
            "drop_outcomes": dict(drop_outs),
            "expired_pct_of_drops": round(100.0 * drop_outs.get("expired", 0) / tot_drops, 1),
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
        "use_ledger": use_ledger,
        "elapsed_s": round(time.time() - t0, 1),
        "presocial_dev": pre_stats,
        "parent_total_calls": caregiver.total_calls,
        "parent_parse_failures": caregiver.parse_failures,
        "overall": summarize_slice(episodes),
        "early_slice": summarize_slice(episodes[:t_third]),
        "mid_slice": summarize_slice(episodes[t_third:2 * t_third]),
        "late_slice": summarize_slice(episodes[2 * t_third:]),
        "feat_names": FEAT_NAMES,
        "final_ledger": caregiver.ledger.to_dict(),
        "ledger_snapshots": ledger_snapshots,
        "episodes": episodes,
    }


def compute_pairwise_v3(conditions_dict):
    comps = {}
    pairs = [
        ("Cond1_WM_Ledger", "Cond2_RandomSignal_Ledger"),
        ("Cond1_WM_Ledger", "Cond3_WM_Amnesiac"),
        ("Cond1_WM_Ledger", "Cond4_NoWM_Ledger"),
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--pilot", action="store_true", help="Run 45 episodes of Cond1_WM_Ledger only")
    args = parser.parse_args()

    t_all = time.time()
    presocial_assets = build_presocial_assets()

    if args.pilot:
        n_pilot = 45
        need_seq = build_balanced_need_seq(n_episodes=n_pilot, seed=2026)
        srv = LlamaServerManager()
        srv.start()
        try:
            res = run_condition_v3("Cond1_WM_Ledger_PILOT", "wm", True, srv, need_seq, presocial_assets)
        finally:
            srv.stop()
        pilot_path = os.path.join(OUT_DIR, "level1_v3_pilot.json")
        with open(pilot_path, "w", encoding="utf-8") as f:
            json.dump({"need_seq": need_seq, "pilot": res}, f, ensure_ascii=False, indent=2)
        ov = res["overall"]
        print(
            f"\n=== V3 PILOT COMPLETE ({res['elapsed_s']}s) ===\n"
            f"  1stHit={ov['first_drop_hit_rate']}% (p={ov['first_drop_binom_p']}) | Cured={ov['cured_rate']}% | "
            f"Corr={ov['correction_rate']}% | Expired%={ov['expired_pct_of_drops']}% ({ov['drop_outcomes']})\n"
            f"  Colors={ov['first_drop_color_counts']} | Entropy={ov['first_drop_color_entropy_bits']} bits | "
            f"ParseFail={res['parent_parse_failures']}/{res['parent_total_calls']} | "
            f"MI={ov['ethogram_mi_bits']} (p={ov['ethogram_chi2_p']})",
            flush=True,
        )
        print("  Final Ledger:", res["final_ledger"]["cured_counts"], flush=True)
        return

    out_path = os.path.join(OUT_DIR, "level1_v3_results.json")
    n_episodes = args.episodes
    need_seq = build_balanced_need_seq(n_episodes=n_episodes, seed=2026)

    conditions = [
        ("Cond1_WM_Ledger", "wm", True),
        ("Cond2_RandomSignal_Ledger", "random", True),
        ("Cond3_WM_Amnesiac", "wm", False),
        ("Cond4_NoWM_Ledger", "nowm", True),
    ]

    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {"need_seq": need_seq, "conditions": {}}

    srv = LlamaServerManager()
    srv.start()
    try:
        for cname, bmode, uled in conditions:
            if cname in results["conditions"]:
                print(f"[{cname}] Already completed, skipping.", flush=True)
                continue
            res = run_condition_v3(cname, bmode, uled, srv, need_seq, presocial_assets)
            results["conditions"][cname] = res
            results["elapsed_total_s"] = round(time.time() - t_all, 1)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"[{cname} SAVED] overall={res['overall']} | late={res['late_slice']}", flush=True)
    finally:
        srv.stop()

    results["pairwise_tests"] = compute_pairwise_v3(results["conditions"])
    results["elapsed_total_s"] = round(time.time() - t_all, 1)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n=== LEVEL 1 v3 COMPLETE in {results['elapsed_total_s']:.1f}s ===", flush=True)
    print("Pairwise Fisher tests:", json.dumps(results["pairwise_tests"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
