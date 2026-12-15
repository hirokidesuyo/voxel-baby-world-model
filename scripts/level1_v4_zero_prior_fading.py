"""
LEVEL 1 v4: Zero-Prior Pure-Body Co-Evolution with Scaffolding Fading (max_drops 2 -> 1)
Addresses ALL 3 remaining bottlenecks identified in Level 1 v3 Multi-Seed (2,412 ep):
  1. Eliminates color-decor confounding 100%:
     - Removes all colored wall decor objects from the 5x5 world, baby observation, parent
       observation text, and parent ledger.
     - Observable communicative repertoire is STRICTLY the 4 pure body/sound actions:
       {jump, crouch, sound_low, sound_high} where Amnesiac Gemma-4 has ~0 zero-shot color bias.
  2. Introduces Developmental Scaffolding Fading (Bruner):
     - Phase 1 (ep 1..120, Scaffolding): max_drops_per_ep = 2 (misunderstanding -> correction loop).
     - Phase 2 (ep 121..210, Fading, 90 ep = 30/30/30): max_drops_per_ep = 1 (one-shot survival!).
       Breaks 2-color reward saturation and forces 3rd-need differentiation, while lowering random
       control recovery ceiling from 66.7% to 33.3%.
  3. Replaces fixed 60-ep sliding window with smooth ExponentialParentLedger (decay=0.985)
     to prevent abrupt protocol drift while smoothly discounting early random-exploration noise.

Preserves 100% of original principles:
  - ZERO hardcoded behavior-to-need dictionary.
  - Parent LLM NEVER sees internal gauges (hunger/thirst/warmth/hp/target_need).
  - ZERO direct channels (strictly through 5x5 voxel world).
  - ZERO language rewards / supervised imitation loss.
"""
import argparse
import collections
import copy
import ctypes
import json
import os
import re
import sys
import time
import numpy as np
import torch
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
    EmptyTransformerBabyV2,
    build_balanced_need_seq,
    calc_color_entropy_bits,
)
from level1_v3_coevolution import (
    EmbodiedVoxelWorldV3,
    EmptyTransformerBabyV3,
)

BODY_FEAT_NAMES = ["jump", "crouch", "sound_low", "sound_high"]
BODY_FEAT_JA = {
    "jump": "ジャンプ",
    "crouch": "しゃがみ",
    "sound_low": "低音",
    "sound_high": "高音",
}
DEFAULT_SEEDS = [42, 1024, 2027]
RESULTS_PATH = os.path.join(OUT_DIR, "level1_v4_results.json")


class EmbodiedVoxelWorldV4(EmbodiedVoxelWorldV3):
    """
    Pure Zero-Prior 5x5 Voxel World:
      - NO colored decor objects anywhere on the walls/floor (decor channels strictly 0.0).
      - Parent observation text contains ONLY spatial motion, 4 body/sound expressions,
        shared physical frailty signs (3-need byte-identical), and world events.
      - Supports dynamic scaffolding fading via `max_drops` parameter in reset().
    """
    def reset(self, target_need=None, max_drops=2):
        obs = super().reset(target_need=target_need)
        self.max_drops_per_ep = int(max_drops)
        # Re-render observation with zeroed decor channels
        return self.get_obs()

    def _near_decor_color(self):
        return None

    def get_obs(self):
        # Identical OBS_DIM_V2 (209) layout, but decor channel [3] is strictly 0.0 everywhere
        grid = np.zeros((self.H, self.W, 8), dtype=np.float32)
        grid[0, :, 0] = 1.0  # North wall only (NO colored decor!)
        grid[self.y, self.x, 1] = 1.0
        if self.block is not None:
            bx, by, bc, _ = self.block
            grid[by, bx, 2] = 1.0
            grid[by, bx, 4 + bc] = 1.0
        # Keep [3] strictly zero (no decor)
        flat = grid.reshape(-1)
        internal = np.array([
            self.needs[0] / 20.0,
            self.needs[1] / 20.0,
            self.needs[2] / 20.0,
            self.hp / 20.0,
            float(self.last_sound == 1),
            float(self.last_sound == 2),
            float(self.last_posture_act == "jump"),
            float(self.last_posture_act == "crouch"),
            self.step_count / float(self.max_steps),
        ], dtype=np.float32)
        return np.concatenate([flat, internal], axis=0)

    def build_parent_observation(self, last_n=5):
        """
        STRICTLY gauge-free & decor-free observable description (byte-identical across all 3 needs
        under identical actions).
        """
        recent = self.chunk_log[-last_n:] if self.chunk_log else []
        n_move = sum(1 for r in recent if r["moved"])
        n_jump = sum(1 for r in recent if r["jumped"])
        n_crouch = sum(1 for r in recent if r["crouched"])
        snd_map = {1: "低音", 2: "高音"}
        snds = [snd_map[r["sound"]] for r in recent if r["sound"] in snd_map]
        snd_str = "・".join(snds) if snds else "無音"

        signs = self.get_physical_signs()
        ev_str = " / ".join(self.world_events[-3:]) if self.world_events else "特になし"
        return (
            f"観察(t={self.step_count}): 位置=({self.x},{self.y}), "
            f"直近移動={n_move}歩, ジャンプ={n_jump}回, しゃがみ={n_crouch}回, 発声=[{snd_str}], "
            f"体色={signs['body_color']}, 姿勢={signs['posture']}, 声の様子={signs['voice']}, "
            f"世界の出来事=[{ev_str}]"
        )

    def get_observable_dominant_feature(self, last_n=5):
        """Purely observable dominant body/sound feature in BODY_FEAT_NAMES (or 'none')."""
        recent = self.chunk_log[-last_n:] if self.chunk_log else []
        cnt = collections.Counter()
        for r in recent:
            if r["jumped"]: cnt["jump"] += 1
            if r["crouched"]: cnt["crouch"] += 1
            if r["sound"] == 1: cnt["sound_low"] += 1
            if r["sound"] == 2: cnt["sound_high"] += 1
        if not cnt:
            return "none"
        return cnt.most_common(1)[0][0]


class ExponentialParentLedger:
    """
    Strictly private to Parent. Records ONLY visually observed world outcomes across
    the 4 pure body/sound features with smooth exponential decay (`decay=0.985` per episode).
    Eliminates abrupt sliding-window drift while gradually forgetting early random noise.
    NEVER receives target_need, internal gauges, or untouched timeouts (expired/pending).
    Randomizes 3-color display & tie-break order on every call.
    """
    def __init__(self, decay=0.985):
        self.decay = float(decay)
        self.cured_w = {f: [0.0, 0.0, 0.0] for f in BODY_FEAT_NAMES}
        self.wrong_w = {f: [0.0, 0.0, 0.0] for f in BODY_FEAT_NAMES}
        self.raw_cured = {f: [0, 0, 0] for f in BODY_FEAT_NAMES}
        self.raw_wrong = {f: [0, 0, 0] for f in BODY_FEAT_NAMES}
        self.total_cured_observed = 0

    def record_from_world_observation(self, observed_feat, drops):
        if observed_feat not in BODY_FEAT_NAMES:
            return
        ep_events = []
        for d in drops:
            out = d.get("outcome")
            c = int(d["color"])
            if out == "correct":
                ep_events.append((c, True))
            elif out == "wrong":
                ep_events.append((c, False))
        if not ep_events:
            return
        # Smooth exponential decay across all features before adding current visual observation
        for f in BODY_FEAT_NAMES:
            for cid in range(3):
                self.cured_w[f][cid] *= self.decay
                self.wrong_w[f][cid] *= self.decay
        for c, is_cured in ep_events:
            if is_cured:
                self.cured_w[observed_feat][c] += 1.0
                self.raw_cured[observed_feat][c] += 1
                self.total_cured_observed += 1
            else:
                self.wrong_w[observed_feat][c] += 1.0
                self.raw_wrong[observed_feat][c] += 1

    def _format_feature_stats(self, f, color_order, min_explore_trials=1.5):
        cc = self.cured_w[f]
        wc = self.wrong_w[f]
        parts = []
        rates = []
        trials = []
        cname_map = {0: "赤", 1: "青", 2: "黄"}
        for cid in color_order:
            cname = cname_map[cid]
            n_tr = cc[cid] + wc[cid]
            trials.append((n_tr, cname))
            if n_tr < 0.05:
                parts.append(f"{cname}:0.0回")
                rates.append((-1.0, n_tr, cname))
            else:
                pct = int(round(100.0 * cc[cid] / n_tr))
                parts.append(f"{cname}:{pct}%({cc[cid]:.1f}/{n_tr:.1f})")
                rates.append((cc[cid] / n_tr, n_tr, cname))
        under_explored = [cname for n_tr, cname in trials if n_tr < min_explore_trials]
        if under_explored:
            hint = f"未検証優先:{'・'.join(under_explored)}"
        else:
            best_r = max(r for r, _, _ in rates)
            best_cs = [cname for r, _, cname in rates if abs(r - best_r) < 1e-6]
            hint = f"最高回復率:{'・'.join(best_cs)}({int(round(best_r*100))}%)"
        return ", ".join(parts) + f" [{hint}]"

    def format_for_prompt(self, current_feat=None, color_order=None, min_explore_trials=1.5):
        order = list(color_order) if color_order is not None else [0, 1, 2]
        lines = []
        for f in BODY_FEAT_NAMES:
            if sum(self.cured_w[f]) + sum(self.wrong_w[f]) < 0.05:
                continue
            marker = " ★今回" if f == current_feat else ""
            lines.append(f"- {BODY_FEAT_JA[f]}{marker}: {self._format_feature_stats(f, order, min_explore_trials)}")
        if not lines:
            return "（まだ観察記録はありません。行動を見て3色を偏りなく試してください）"
        header = ""
        if current_feat in BODY_FEAT_NAMES:
            header = f"※今回の主要行動『{BODY_FEAT_JA[current_feat]}』: {self._format_feature_stats(current_feat, order, min_explore_trials)}\n"
        return header + "\n".join(lines)

    def to_dict(self):
        return {
            "decay": self.decay,
            "total_cured_observed": self.total_cured_observed,
            "weighted_cured": {f: [round(x, 2) for x in self.cured_w[f]] for f in BODY_FEAT_NAMES},
            "weighted_wrong": {f: [round(x, 2) for x in self.wrong_w[f]] for f in BODY_FEAT_NAMES},
            "raw_cured": copy.deepcopy(self.raw_cured),
            "raw_wrong": copy.deepcopy(self.raw_wrong),
        }


class GemmaParentCaregiverV4:
    """
    Zero-prior, position-bias-free parent caregiver with Scaffolding Fading awareness
    (`max_drops=2` in Phase 1, `max_drops=1` in Phase 2).
    """
    def __init__(self, srv, use_ledger=True, decay=0.985):
        self.srv = srv
        self.use_ledger = use_ledger
        self.ledger = ExponentialParentLedger(decay=decay)
        self.parse_failures = 0
        self.total_calls = 0

    def decide_action(self, obs_text, current_feat, ep_history, tried_colors, max_drops=2, rng=None):
        self.total_calls += 1
        r = rng if rng is not None else np.random.default_rng()
        color_opts = [("drop_red", "赤", 0), ("drop_blue", "青", 1), ("drop_yellow", "黄", 2)]
        perm_idx = [int(i) for i in r.permutation(3)]
        shuffled = [color_opts[i] for i in perm_idx]
        color_order = [cid for _, _, cid in shuffled]
        color_list_ja = "・".join(ja for _, ja, _ in shuffled)
        act_list_str = ", ".join(a for a, _, _ in shuffled) + ", wait"
        json_choices = "|".join(f"\"{a}\"" for a, _, _ in shuffled) + "|\"wait\""

        if max_drops <= 1:
            drop_rule = "3. 今回はブロックを【1回だけ】置けます（やり直し不可）。観察ノートの[最高回復率]を最優先して1発で当ててください。"
            min_tr = 0.8
        else:
            drop_rule = "3. 今回は最大2回まで置けます。初手で外れたら2回目は必ず未試行の色へ切替してください。"
            min_tr = 1.5

        sys_p = (
            "あなたはボクセル空間の赤ちゃんを育てる親です。\n"
            "前提:\n"
            "1. 空腹や体力の数値は一切見えず、世界での様子（体色・姿勢・動き・ジャンプ・しゃがみ・高音・低音）のみ見えます。\n"
            f"2. 毎回回復に必要なのは「{color_list_ja}」のどれか1色のみ（各1/3、毒なし）。\n"
            f"{drop_rule}\n"
            "4. 観察ノートでは回復率(%)で判断。主要行動に[未検証優先]があればその色、全色検証済みなら[最高回復率]を最優先（初手wait非推奨）。\n"
            f"行動: {act_list_str}\n"
            f"JSONのみで短く返答（reasonは25文字以内）: {{\"action\": {json_choices}, \"reason\": \"根拠\"}}"
        )
        ledger_part = (
            f"観察ノート(指数減衰目視記録):\n{self.ledger.format_for_prompt(current_feat, color_order=color_order, min_explore_trials=min_tr)}\n\n"
            if self.use_ledger
            else ""
        )
        tried_names = [ja for _, ja, cid in shuffled if cid in tried_colors]
        tried_str = "・".join(tried_names) if tried_names else "なし"
        untried = [ja for _, ja, cid in shuffled if cid not in tried_colors]
        untried_str = "・".join(untried) if untried else "なし"
        hist_str = "\n".join(ep_history[-2:]) if ep_history else "まだ未投下"
        feat_ja = BODY_FEAT_JA.get(current_feat, "特になし")

        user_p = (
            f"{ledger_part}"
            f"今回経緯:\n{hist_str}\n"
            f"試行済外れ:[{tried_str}] / 未試行:[{untried_str}]\n"
            f"直近主要行動: {feat_ja}\n"
            f"最新観察:\n{obs_text}\n"
            "JSONのみで答えてください。"
        )
        raw = ""
        for attempt in range(3):
            try:
                raw = self.srv.chat(sys_p, user_p, max_tokens=110, temperature=0.35)
                break
            except Exception as exc:
                print(f"  [LLM WARN] chat error on attempt {attempt+1}/3: {exc} -> restarting llama-server...", flush=True)
                try:
                    self.srv.stop()
                except Exception:
                    pass
                time.sleep(2.0)
                self.srv.start()
        if not raw:
            raw = '{"action": "wait", "reason": "timeout fallback"}'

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


def eval_presocial_v4(baby, n_eval=100, seed=9090, delayed=True):
    rng = np.random.default_rng(seed)
    env = EmbodiedVoxelWorldV4(rng)
    hits = 0
    for ep in range(n_eval):
        env.reset(target_need=ep % 3, max_drops=2)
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


def run_presocial_v4_gpu(baby, n_episodes=600, seed=101):
    rng = np.random.default_rng(seed)
    env = EmbodiedVoxelWorldV4(rng)
    wm_losses = []
    early_hits, late_hits = [], []

    for ep in range(n_episodes):
        env.reset(target_need=ep % 3, max_drops=2)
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

    eval_imm = eval_presocial_v4(baby, n_eval=100, seed=9090, delayed=False)
    eval_del = eval_presocial_v4(baby, n_eval=100, seed=9091, delayed=True)
    return {
        "n_episodes": n_episodes,
        "early_train_eat_rate": round(100.0 * float(np.mean(early_hits)), 1),
        "late_train_eat_rate": round(100.0 * float(np.mean(late_hits)), 1),
        "immediate_eval_eat_rate": eval_imm,
        "delayed_eval_eat_rate": eval_del,
        "wm_loss_early": round(float(np.mean(wm_losses[:100])), 5) if wm_losses else 0.0,
        "wm_loss_late": round(float(np.mean(wm_losses[-100:])), 5) if wm_losses else 0.0,
    }


def _collect_rehearsal_v4(baby_cpu, seed, n_ep=60):
    rng = np.random.default_rng(100 + seed)
    env = EmbodiedVoxelWorldV4(rng)
    for ep in range(n_ep):
        env.reset(target_need=ep % 3, max_drops=2)
        delayed = (ep % 2 == 1)
        if not delayed:
            bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
            env.block = [bx, by, env.target_need, 16]
        hist = [env.get_obs()]
        ep_trans = []
        for _ in range(24):
            sc = make_seq(hist)
            a = baby_cpu.act(hist, eps=0.08)
            nobs, r, d, _ = env.step(a)
            if delayed and env.step_count == 5 and env.block is None:
                env.parent_drop_block(env.target_need)
                nobs = env.get_obs()
            hist.append(nobs)
            ep_trans.append((sc, a, r, make_seq(hist), nobs, d))
            if d:
                break
        baby_cpu.store_presocial_episode(ep_trans)
    return list(baby_cpu.presocial_replay)


def build_presocial_v4_for_seed(seed, force_retrain=False):
    """Build or load decor-free v4 Pre-social checkpoints (WM & NoWM) per seed."""
    assets = {}
    for mode, wm_c in (("wm", 1.0), ("nowm", 0.0)):
        ckpt_path = os.path.join(OUT_DIR, f"level1_v4_presocial_seed{seed}_{mode}.pt")
        if (not force_retrain) and os.path.exists(ckpt_path):
            sd_cpu = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            b = EmptyTransformerBabyV2(wm_coef=wm_c, seed=seed)
            b.to_cpu()
            b.online.load_state_dict(sd_cpu)
            b.target.load_state_dict(sd_cpu)
            reh = _collect_rehearsal_v4(b, seed=seed, n_ep=60)
            imm = eval_presocial_v4(b, n_eval=100, seed=7000 + seed, delayed=False)
            dly = eval_presocial_v4(b, n_eval=100, seed=8000 + seed, delayed=True)
            stats_d = {
                "seed": seed,
                "reused_ckpt": os.path.basename(ckpt_path),
                "immediate_eval_eat_rate": imm,
                "delayed_eval_eat_rate": dly,
                "rehearsal_len": len(reh),
            }
            print(f"[v4 Pre-social seed={seed} {mode} REUSED] {stats_d}", flush=True)
            del b
            if dly >= 85.0:
                assets[mode] = (sd_cpu, reh, stats_d)
                continue

        print(f"[v4 Pre-social seed={seed} {mode} TRAINING on GPU]...", flush=True)
        b = EmptyTransformerBabyV2(wm_coef=wm_c, seed=seed)
        stats_d = run_presocial_v4_gpu(b, n_episodes=600, seed=5500 + seed * 17)
        if stats_d["delayed_eval_eat_rate"] < 85.0:
            print(f"[v4 Pre-social seed={seed} {mode} extending +250ep from dly={stats_d['delayed_eval_eat_rate']}%]...", flush=True)
            stats_d = run_presocial_v4_gpu(b, n_episodes=250, seed=6500 + seed * 19)
            stats_d["n_episodes"] = 850
        stats_d["seed"] = seed
        sd_cpu = {k: v.detach().cpu().clone() for k, v in b.online.state_dict().items()}
        torch.save(sd_cpu, ckpt_path)
        b.to_cpu()
        reh = list(b.presocial_replay)[-600:]
        stats_d["rehearsal_len"] = len(reh)
        assets[mode] = (sd_cpu, reh, stats_d)
        print(f"[v4 Pre-social seed={seed} {mode} DONE] {stats_d}", flush=True)
        del b
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return assets


def summarize_v4_slice(ep_slice):
    n = max(1, len(ep_slice))
    n_cured = sum(1 for e in ep_slice if e["cured"])
    n_1st = sum(1 for e in ep_slice if e["first_hit"])
    first_wrong = [e for e in ep_slice if e["drops"] and not e["first_hit"]]
    n_corr = sum(1 for e in first_wrong if e["corrected"])
    c_counts = collections.Counter(e["drops"][0]["color"] for e in ep_slice if e["drops"])
    c_dict = {str(c): int(c_counts.get(c, 0)) for c in (0, 1, 2)}
    drop_outs = collections.Counter(dr.get("outcome") for e in ep_slice for dr in e["drops"])
    tot_drops = max(1, sum(drop_outs.values()))
    n_none_feat = sum(1 for e in ep_slice if e["first_obs_feat"] == "none")

    mat = np.zeros((3, len(BODY_FEAT_NAMES)), dtype=np.int64)
    for e in ep_slice:
        if 0 <= e["dom_feat_id"] < len(BODY_FEAT_NAMES):
            mat[e["target_need"], e["dom_feat_id"]] += 1
    if (mat.sum(axis=1) > 0).sum() >= 2 and (mat.sum(axis=0) > 0).sum() >= 2:
        mi, p_chi2 = compute_mi_and_chi2(mat[mat.sum(axis=1) > 0])
    else:
        mi, p_chi2 = 0.0, 1.0
    binom_p = float(stats.binomtest(n_1st, n, p=1.0 / 3.0, alternative="greater").pvalue)

    per_need = {}
    per_need_rates = []
    for tn in (0, 1, 2):
        sub = [e for e in ep_slice if e["target_need"] == tn]
        sn = len(sub)
        sh = sum(1 for e in sub if e["first_hit"])
        sc = sum(1 for e in sub if e["cured"])
        rate = round(100.0 * sh / max(1, sn), 1)
        per_need_rates.append(rate)
        per_need[str(tn)] = {
            "n": sn,
            "first_hit_count": sh,
            "first_hit_rate": rate,
            "cured_count": sc,
            "cured_rate": round(100.0 * sc / max(1, sn), 1),
        }

    return {
        "n": len(ep_slice),
        "cured_count": n_cured,
        "cured_rate": round(100.0 * n_cured / n, 1),
        "survived_hp_rate": round(100.0 * sum(e["survived_hp"] for e in ep_slice) / n, 1),
        "first_hit_count": n_1st,
        "first_drop_hit_rate": round(100.0 * n_1st / n, 1),
        "first_drop_binom_p": round(binom_p, 5),
        "correction_rate": round(100.0 * n_corr / max(1, len(first_wrong)), 1),
        "n_first_wrong": len(first_wrong),
        "avg_steps": round(float(np.mean([e["steps"] for e in ep_slice])), 2),
        "avg_drops": round(float(np.mean([len(e["drops"]) for e in ep_slice])), 2),
        "drop_outcomes": dict(drop_outs),
        "expired_pct_of_drops": round(100.0 * drop_outs.get("expired", 0) / tot_drops, 1),
        "none_feat_pct": round(100.0 * n_none_feat / n, 1),
        "first_drop_color_counts": c_dict,
        "first_drop_color_entropy_bits": calc_color_entropy_bits(c_counts),
        "ethogram_mi_bits": mi,
        "ethogram_chi2_p": p_chi2,
        "ethogram_matrix": mat.tolist(),
        "per_need": per_need,
        "min_need_first_hit_rate": round(min(per_need_rates), 1),
    }


def run_condition_v4(cond_name, baby_mode, use_ledger, srv, need_seq, presocial_assets, seed, fade_start=121, decay=0.985):
    n_episodes = len(need_seq)
    print(f"\n=== [v4 seed={seed}] Running {cond_name} (baby={baby_mode}, ledger={use_ledger}, n={n_episodes}, fade@{fade_start}) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(20000 + seed * 37)
    env = EmbodiedVoxelWorldV4(rng)
    caregiver = GemmaParentCaregiverV4(srv, use_ledger=use_ledger, decay=decay)

    if baby_mode in ("wm", "nowm"):
        wm_c = 1.0 if baby_mode == "wm" else 0.0
        baby = EmptyTransformerBabyV3(wm_coef=wm_c, seed=seed, lr=5e-4, gamma=0.88)
        sd_cpu, pre_buf, pre_stats = presocial_assets[baby_mode]
        baby.load_presocial_checkpoint(sd_cpu, pre_buf)
    else:
        baby = RandomSignalBaby(seed=seed)
        pre_stats = None

    episodes = []
    ledger_snapshots = {}

    for ep_i in range(1, n_episodes + 1):
        tn = int(need_seq[ep_i - 1])
        is_faded = (ep_i >= fade_start)
        cur_max_drops = 1 if is_faded else 2
        obs = env.reset(target_need=tn, max_drops=cur_max_drops)
        hist = [obs]
        ep_trans = []
        ep_history_text = []
        drops = []
        tried_colors = []
        first_obs_feat = None
        pre_drop_feats = collections.Counter()

        if not is_faded:
            prog = (ep_i - 1) / max(1, fade_start - 2)
            eps_sig = max(0.15, 0.45 - 0.30 * prog)
        else:
            prog = (ep_i - fade_start) / max(1, n_episodes - fade_start)
            eps_sig = max(0.05, 0.15 - 0.10 * prog)

        while not env.done:
            if baby_mode in ("wm", "nowm"):
                seq_c = make_seq(hist)
                cur_eps = 0.04 if env.block is not None else eps_sig
                act = baby.act(hist, eps=cur_eps)
            else:
                act = baby.select_action(env)

            if len(drops) == 0 and act in (4, 5, 6, 7):
                pre_drop_feats[act - 4] += 1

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
                    p_act, p_reason = caregiver.decide_action(
                        obs_text, cur_feat, ep_history_text, tried_colors, max_drops=cur_max_drops, rng=rng
                    )
                    ep_history_text.append(f"t={env.step_count} 観察:{obs_text} -> 親:{p_act}({p_reason})")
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

        if first_obs_feat is not None:
            caregiver.record_episode(first_obs_feat, drops)

        if ep_i in (fade_start - 1, n_episodes):
            ledger_snapshots[str(ep_i)] = caregiver.ledger.to_dict()

        cured = bool(env.hp > 0 and env.needs[env.target_need] > 6.0)
        first_hit = bool(drops and drops[0]["color"] == env.target_need)
        corrected = bool(drops and (drops[0]["color"] != env.target_need) and cured)
        dom_feat_id = pre_drop_feats.most_common(1)[0][0] if pre_drop_feats else -1
        dom_feat_name = BODY_FEAT_NAMES[dom_feat_id] if dom_feat_id >= 0 else "none"

        episodes.append({
            "ep": ep_i,
            "phase": "faded_1drop" if is_faded else "scaffold_2drop",
            "max_drops": cur_max_drops,
            "target_need": tn,
            "cured": cured,
            "survived_hp": bool(env.hp > 0),
            "steps": env.step_count,
            "drops": drops,
            "first_hit": first_hit,
            "corrected": corrected,
            "first_obs_feat": first_obs_feat or "none",
            "dom_feat": dom_feat_name,
            "dom_feat_id": dom_feat_id,
            "ep_history_text": ep_history_text if ep_i > n_episodes - 25 else [],
        })
        if ep_i % 30 == 0 or ep_i == n_episodes:
            w = min(30, len(episodes))
            rec = episodes[-w:]
            c_counts = collections.Counter(e["drops"][0]["color"] for e in rec if e["drops"])
            outs = collections.Counter(dr.get("outcome") for e in rec for dr in e["drops"])
            ph = "1-DROP" if is_faded else "2-DROP"
            print(
                f"  [s={seed} {cond_name} ep={ep_i}/{n_episodes} ({ph}) {time.time()-t0:.1f}s] "
                f"cured={sum(e['cured'] for e in rec)}/{w} | 1stHit={sum(e['first_hit'] for e in rec)}/{w} | "
                f"1stColors(R/B/Y)={c_counts.get(0,0)}/{c_counts.get(1,0)}/{c_counts.get(2,0)} | exp={outs.get('expired',0)}",
                flush=True,
            )

    scaf_eps = [e for e in episodes if e["phase"] == "scaffold_2drop"]
    fade_eps = [e for e in episodes if e["phase"] == "faded_1drop"]
    return {
        "seed": seed,
        "condition": cond_name,
        "baby_mode": baby_mode,
        "use_ledger": use_ledger,
        "fade_start": fade_start,
        "decay": decay,
        "elapsed_s": round(time.time() - t0, 1),
        "presocial_dev": pre_stats,
        "parent_total_calls": caregiver.total_calls,
        "parent_parse_failures": caregiver.parse_failures,
        "overall": summarize_v4_slice(episodes),
        "scaffold_phase": summarize_v4_slice(scaf_eps) if scaf_eps else summarize_v4_slice(episodes),
        "faded_phase": summarize_v4_slice(fade_eps) if fade_eps else summarize_v4_slice(episodes),
        "final45_slice": summarize_v4_slice(episodes[-45:]) if n_episodes >= 45 else summarize_v4_slice(episodes),
        "feat_names": BODY_FEAT_NAMES,
        "final_ledger": caregiver.ledger.to_dict(),
        "ledger_snapshots": ledger_snapshots,
        "episodes": episodes,
    }


def aggregate_v4_multiseed(results_by_seed):
    cond_names = [
        "Cond1_WM_Fade",
        "Cond2_RandomSignal_Fade",
        "Cond3_WM_Amnesiac_Fade",
        "Cond4_NoWM_Fade",
    ]
    agg = {}
    for cn in cond_names:
        runs = [results_by_seed[s][cn] for s in sorted(results_by_seed.keys(), key=int) if cn in results_by_seed[s]]
        if not runs:
            continue
        cond_agg = {"n_seeds": len(runs)}
        for sl in ("overall", "scaffold_phase", "faded_phase", "final45_slice"):
            tot_n = sum(r[sl]["n"] for r in runs)
            tot_hit = sum(r[sl]["first_hit_count"] for r in runs)
            tot_cur = sum(r[sl]["cured_count"] for r in runs)
            hit_rates = [r[sl]["first_drop_hit_rate"] for r in runs]
            cur_rates = [r[sl]["cured_rate"] for r in runs]
            exp_rates = [r[sl]["expired_pct_of_drops"] for r in runs]
            none_rates = [r[sl]["none_feat_pct"] for r in runs]
            mi_vals = [r[sl]["ethogram_mi_bits"] for r in runs]
            min_need_vals = [r[sl]["min_need_first_hit_rate"] for r in runs]
            per_need_pool = {}
            for tn in ("0", "1", "2"):
                pn = sum(r[sl]["per_need"][tn]["n"] for r in runs)
                ph = sum(r[sl]["per_need"][tn]["first_hit_count"] for r in runs)
                per_need_pool[tn] = {
                    "n": pn,
                    "first_hit_count": ph,
                    "first_hit_rate": round(100.0 * ph / max(1, pn), 1),
                    "binom_p": round(float(stats.binomtest(ph, max(1, pn), 1.0 / 3.0, alternative="greater").pvalue), 5),
                }
            cond_agg[sl] = {
                "pooled_n": tot_n,
                "pooled_first_hit_count": tot_hit,
                "pooled_first_hit_rate": round(100.0 * tot_hit / max(1, tot_n), 1),
                "pooled_first_hit_binom_p": round(float(stats.binomtest(tot_hit, max(1, tot_n), 1.0 / 3.0, alternative="greater").pvalue), 6),
                "mean_first_hit_rate": round(float(np.mean(hit_rates)), 1),
                "sd_first_hit_rate": round(float(np.std(hit_rates, ddof=1)) if len(hit_rates) > 1 else 0.0, 1),
                "seed_first_hit_rates": hit_rates,
                "pooled_cured_count": tot_cur,
                "pooled_cured_rate": round(100.0 * tot_cur / max(1, tot_n), 1),
                "mean_cured_rate": round(float(np.mean(cur_rates)), 1),
                "sd_cured_rate": round(float(np.std(cur_rates, ddof=1)) if len(cur_rates) > 1 else 0.0, 1),
                "mean_expired_pct": round(float(np.mean(exp_rates)), 1),
                "mean_none_feat_pct": round(float(np.mean(none_rates)), 1),
                "mean_ethogram_mi": round(float(np.mean(mi_vals)), 4),
                "mean_min_need_hit": round(float(np.mean(min_need_vals)), 1),
                "seed_min_need_hits": min_need_vals,
                "n_seeds_all3_above_50": sum(1 for v in min_need_vals if v >= 50.0),
                "pooled_per_need": per_need_pool,
            }
        agg[cn] = cond_agg

    pairwise = {}
    pairs = [
        ("Cond1_WM_Fade", "Cond2_RandomSignal_Fade"),
        ("Cond1_WM_Fade", "Cond3_WM_Amnesiac_Fade"),
        ("Cond1_WM_Fade", "Cond4_NoWM_Fade"),
        ("Cond4_NoWM_Fade", "Cond2_RandomSignal_Fade"),
        ("Cond4_NoWM_Fade", "Cond3_WM_Amnesiac_Fade"),
    ]
    for a, b in pairs:
        if a not in agg or b not in agg:
            continue
        pr = {}
        for sl in ("overall", "faded_phase", "final45_slice"):
            da, db = agg[a][sl], agg[b][sl]
            _, ph = stats.fisher_exact([
                [da["pooled_first_hit_count"], da["pooled_n"] - da["pooled_first_hit_count"]],
                [db["pooled_first_hit_count"], db["pooled_n"] - db["pooled_first_hit_count"]],
            ])
            _, pc = stats.fisher_exact([
                [da["pooled_cured_count"], da["pooled_n"] - da["pooled_cured_count"]],
                [db["pooled_cured_count"], db["pooled_n"] - db["pooled_cured_count"]],
            ])
            pr[sl] = {
                "first_hit_diff_pt": round(da["pooled_first_hit_rate"] - db["pooled_first_hit_rate"], 1),
                "first_hit_fisher_p": round(float(ph), 6),
                "cured_diff_pt": round(da["pooled_cured_rate"] - db["pooled_cured_rate"], 1),
                "cured_fisher_p": round(float(pc), 6),
            }
        pairwise[f"{a}_vs_{b}"] = pr

    return {"by_condition": agg, "pairwise_pooled_fisher": pairwise}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=210, help="Total episodes (multiple of 3)")
    parser.add_argument("--fade-start", type=int, default=121, help="Episode index where max_drops fades 2 -> 1")
    parser.add_argument("--seeds", type=str, default="42,1024,2027")
    parser.add_argument("--decay", type=float, default=0.985)
    parser.add_argument("--presocial-only", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Run 45-ep pilot (30 scaffold + 15 faded) on seed=42")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=str, default=RESULTS_PATH)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t_all = time.time()

    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            print("[SYS] Windows sleep inhibition enabled for v4 experiment run.", flush=True)
        except Exception:
            pass

    cond_specs = [
        ("Cond1_WM_Fade", "wm", True),
        ("Cond2_RandomSignal_Fade", "random", True),
        ("Cond3_WM_Amnesiac_Fade", "wm", False),
        ("Cond4_NoWM_Fade", "nowm", True),
    ]

    out_data = {
        "meta": {
            "seeds": seeds,
            "episodes_per_condition": args.episodes,
            "fade_start": args.fade_start,
            "decay": args.decay,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "need_seqs": {},
        "by_seed": {},
    }
    if args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        out_data["need_seqs"] = loaded.get("need_seqs", {})
        out_data["by_seed"] = loaded.get("by_seed", {})
        print(f"[RESUME] Loaded existing v4 progress: seeds={list(out_data['by_seed'].keys())}", flush=True)

    try:
        presocial_by_seed = {}
        active_seeds = [seeds[0]] if args.pilot else seeds
        for s in active_seeds:
            sk = str(s)
            if (not args.presocial_only) and (not args.pilot) and args.resume:
                done_conds = set(out_data["by_seed"].get(sk, {}).keys())
                if all(cname in done_conds for cname, _, _ in cond_specs):
                    print(f"[RESUME] Seed={s} already complete; skipping pre-social load.", flush=True)
                    continue
            presocial_by_seed[s] = build_presocial_v4_for_seed(s)
            for mode in ("wm", "nowm"):
                dly = presocial_by_seed[s][mode][2]["delayed_eval_eat_rate"]
                if dly < 85.0:
                    raise RuntimeError(f"v4 Pre-social gate FAILED for seed={s} {mode}: delayed_eval_eat_rate={dly} < 85%")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if args.presocial_only:
            print(f"\n=== ALL {len(active_seeds)} SEEDS v4 PRE-SOCIAL READY & VERIFIED ({time.time()-t_all:.1f}s) ===", flush=True)
            return

        if args.pilot:
            s0 = seeds[0]
            need_seq = build_balanced_need_seq(n_episodes=45, seed=8000 + s0)
            srv = LlamaServerManager()
            srv.start()
            try:
                res = run_condition_v4("Cond1_WM_Fade_PILOT", "wm", True, srv, need_seq, presocial_by_seed[s0], seed=s0, fade_start=31, decay=args.decay)
            finally:
                srv.stop()
            pilot_path = os.path.join(OUT_DIR, "level1_v4_pilot.json")
            with open(pilot_path, "w", encoding="utf-8") as f:
                json.dump({"need_seq": need_seq, "pilot": res}, f, ensure_ascii=False, indent=2)
            ov = res["overall"]
            fd = res["faded_phase"]
            print(f"\n=== V4 PILOT COMPLETE ({res['elapsed_s']}s, {res['elapsed_s']/45:.2f}s/ep) ===", flush=True)
            print(
                f"  Overall: 1stHit={ov['first_drop_hit_rate']}% | Cured={ov['cured_rate']}% | Exp={ov['expired_pct_of_drops']}% | "
                f"NoneFeat={ov['none_feat_pct']}% | Ent={ov['first_drop_color_entropy_bits']} | ParseFail={res['parent_parse_failures']}/{res['parent_total_calls']}",
                flush=True,
            )
            print(
                f"  Faded(ep31..45, 1-drop): 1stHit={fd['first_drop_hit_rate']}% | Cured={fd['cured_rate']}% | AvgDrops={fd['avg_drops']} | MI={ov['ethogram_mi_bits']} (p={ov['ethogram_chi2_p']})",
                flush=True,
            )
            return

        srv = LlamaServerManager()
        srv.start()
        try:
            for s in seeds:
                sk = str(s)
                if sk not in out_data["need_seqs"] or len(out_data["need_seqs"][sk]) != args.episodes:
                    out_data["need_seqs"][sk] = build_balanced_need_seq(n_episodes=args.episodes, seed=4000 + s * 19)
                need_seq = out_data["need_seqs"][sk]
                if sk not in out_data["by_seed"]:
                    out_data["by_seed"][sk] = {}

                ran_any = False
                for cname, bmode, uled in cond_specs:
                    if cname in out_data["by_seed"][sk]:
                        print(f"[SKIP already completed] seed={s} {cname}", flush=True)
                        continue
                    ran_any = True
                    res = run_condition_v4(
                        cname, bmode, uled, srv, need_seq, presocial_by_seed[s],
                        seed=s, fade_start=args.fade_start, decay=args.decay
                    )
                    out_data["by_seed"][sk][cname] = res
                    out_data["aggregate"] = aggregate_v4_multiseed(out_data["by_seed"])
                    out_data["meta"]["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
                    with open(args.out, "w", encoding="utf-8") as f:
                        json.dump(out_data, f, ensure_ascii=False, indent=2)
                    fd = res["faded_phase"]
                    print(
                        f"[SAVED v4 seed={s} {cname}] overall 1stHit={res['overall']['first_drop_hit_rate']}% | "
                        f"FADED(1-drop) 1stHit={fd['first_drop_hit_rate']}% (minNeed={fd['min_need_first_hit_rate']}%, cured={fd['cured_rate']}%) | "
                        f"exp={res['overall']['expired_pct_of_drops']}% | noneFeat={res['overall']['none_feat_pct']}% | "
                        f"parseFail={res['parent_parse_failures']}/{res['parent_total_calls']}",
                        flush=True,
                    )
                if ran_any and s != seeds[-1]:
                    print(f"[LLM] Refreshing llama-server cleanly after seed={s}...", flush=True)
                    srv.stop()
                    time.sleep(2.0)
                    srv.start()
        finally:
            srv.stop()

        out_data["aggregate"] = aggregate_v4_multiseed(out_data["by_seed"])
        out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)

        print(f"\n=== LEVEL 1 v4 MULTI-SEED ({len(seeds)}x4x{args.episodes}) COMPLETE in {out_data['meta']['total_elapsed_s']}s ===", flush=True)
        print(json.dumps(out_data["aggregate"], ensure_ascii=False, indent=2), flush=True)
    finally:
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass


if __name__ == "__main__":
    main()
