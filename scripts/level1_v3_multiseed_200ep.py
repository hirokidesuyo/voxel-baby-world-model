"""
LEVEL 1 v3 Multi-Seed & 201-Episode Co-Evolution Verification
Objectives:
  1. Verify 3-seed reproducibility (seeds = [42, 1024, 2027]) with INDEPENDENT:
     - Pre-social empty Transformer initial weights & pre-social training (WM and NoWM per seed)
     - 201-episode balanced need sequence (67 red / 67 blue / 67 yellow; every triplet has {0,1,2})
     - Environment, exploration, and parent option-order RNGs
  2. Test whether extending to 201 episodes + eliminating color-order position bias +
     sliding visual observation window (last 60 episodes) enables full 3-color differentiation.
  3. Determine the true effect of World Model (Cond1_WM_Ledger vs Cond4_NoWM_Ledger) across 3 seeds
     against both negative controls (Cond2_RandomSignal_Ledger, Cond3_WM_Amnesiac).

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
    COLOR_NAMES_JA,
    COLOR_ACTION_TO_ID,
)
from level1_v2_embodied_baby import (
    EmbodiedVoxelWorldV2,
    EmptyTransformerBabyV2,
    build_balanced_need_seq,
    calc_color_entropy_bits,
    eval_presocial_eat_rate,
    run_presocial_gpu,
)
from level1_v3_coevolution import (
    FEAT_NAMES,
    FEAT_JA,
    EmbodiedVoxelWorldV3,
    EmptyTransformerBabyV3,
)

DEFAULT_SEEDS = [42, 1024, 2027]
RESULTS_PATH = os.path.join(OUT_DIR, "level1_v3_multiseed_200ep_results.json")


class SlidingParentLedger:
    """
    Strictly private to Parent. Records ONLY visually observed world outcomes from the
    most recent `window` episodes (default 60) so early random-exploration noise decays naturally
    during non-stationary parent-baby co-evolution.
    NEVER receives target_need, internal gauges, or untouched timeouts (expired/pending).
    Randomizes color display order & tie-break order on every call to eliminate position bias.
    """
    def __init__(self, window=60):
        self.window = int(window)
        self.records = collections.deque(maxlen=self.window)
        self.total_cured_observed = 0

    def record_from_world_observation(self, observed_feat, drops):
        if observed_feat not in FEAT_NAMES:
            return
        ep_events = []
        for d in drops:
            out = d.get("outcome")
            c = int(d["color"])
            if out == "correct":
                ep_events.append((c, True))
                self.total_cured_observed += 1
            elif out == "wrong":
                ep_events.append((c, False))
        if ep_events:
            self.records.append((observed_feat, ep_events))

    def _aggregate_counts(self):
        cured = {f: [0, 0, 0] for f in FEAT_NAMES}
        wrong = {f: [0, 0, 0] for f in FEAT_NAMES}
        for feat, evs in self.records:
            for c, is_cured in evs:
                if is_cured:
                    cured[feat][c] += 1
                else:
                    wrong[feat][c] += 1
        return cured, wrong

    def _format_feature_stats(self, f, cured, wrong, color_order):
        cc = cured[f]
        wc = wrong[f]
        parts = []
        rates = []
        trials = []
        cname_map = {0: "赤", 1: "青", 2: "黄"}
        for cid in color_order:
            cname = cname_map[cid]
            n_tr = cc[cid] + wc[cid]
            trials.append((n_tr, cname))
            if n_tr == 0:
                parts.append(f"{cname}:0/0")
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

    def format_for_prompt(self, current_feat=None, color_order=None):
        order = list(color_order) if color_order is not None else [0, 1, 2]
        cured, wrong = self._aggregate_counts()
        lines = []
        for f in FEAT_NAMES:
            if sum(cured[f]) + sum(wrong[f]) == 0:
                continue
            marker = " ★今回" if f == current_feat else ""
            lines.append(f"- {FEAT_JA[f]}{marker}: {self._format_feature_stats(f, cured, wrong, order)}")
        if not lines:
            return "（まだ観察記録はありません。行動を見て3色を偏りなく試してください）"
        header = ""
        if current_feat in cured:
            header = f"※直近{self.window}回での主要行動『{FEAT_JA[current_feat]}』: {self._format_feature_stats(current_feat, cured, wrong, order)}\n"
        return header + "\n".join(lines)

    def to_dict(self):
        cured, wrong = self._aggregate_counts()
        return {
            "window": self.window,
            "active_records": len(self.records),
            "total_cured_observed": self.total_cured_observed,
            "cured_counts": cured,
            "wrong_counts": wrong,
        }


class GemmaParentCaregiverV3MS:
    """
    Position-bias-free, concise-JSON parent caregiver using SlidingParentLedger.
    Shuffles 3-color order consistently across prompt text, ledger stats, and JSON schema.
    """
    def __init__(self, srv, use_ledger=True, ledger_window=60):
        self.srv = srv
        self.use_ledger = use_ledger
        self.ledger = SlidingParentLedger(window=ledger_window)
        self.parse_failures = 0
        self.total_calls = 0

    def decide_action(self, obs_text, current_feat, ep_history, tried_colors, rng=None):
        self.total_calls += 1
        r = rng if rng is not None else np.random.default_rng()
        color_opts = [("drop_red", "赤", 0), ("drop_blue", "青", 1), ("drop_yellow", "黄", 2)]
        perm_idx = [int(i) for i in r.permutation(3)]
        shuffled = [color_opts[i] for i in perm_idx]
        color_order = [cid for _, _, cid in shuffled]
        color_list_ja = "・".join(ja for _, ja, _ in shuffled)
        act_list_str = ", ".join(a for a, _, _ in shuffled) + ", wait"
        json_choices = "|".join(f"\"{a}\"" for a, _, _ in shuffled) + "|\"wait\""

        sys_p = (
            "あなたはボクセル空間の赤ちゃんを育てる親です。\n"
            "前提:\n"
            "1. 空腹や体力の数値は一切見えず、世界での様子（体色・姿勢・動き・音・オブジェ付近）のみ見えます。\n"
            f"2. 毎回回復に必要なのは「{color_list_ja}」のどれか1色のみ（各1/3、毒なし）。\n"
            "3. 1回につき置けるのは最大2回まで。初手で外れたら2回目は必ず未試行の色へ切替。\n"
            "4. 観察ノートでは回復回数ではなく『回復率(%)』で判断。主要行動に[未検証優先]があればその色、全色2回以上なら[最高回復率]を最優先（初手wait非推奨）。\n"
            f"行動: {act_list_str}\n"
            f"JSONのみで短く返答（reasonは25文字以内）: {{\"action\": {json_choices}, \"reason\": \"根拠\"}}"
        )
        ledger_part = (
            f"観察ノート(直近目視):\n{self.ledger.format_for_prompt(current_feat, color_order=color_order)}\n\n"
            if self.use_ledger
            else ""
        )
        tried_names = [ja for _, ja, cid in shuffled if cid in tried_colors]
        tried_str = "・".join(tried_names) if tried_names else "なし"
        untried = [ja for _, ja, cid in shuffled if cid not in tried_colors]
        untried_str = "・".join(untried) if untried else "なし"
        hist_str = "\n".join(ep_history[-2:]) if ep_history else "まだ未投下"
        feat_ja = FEAT_JA.get(current_feat, "特になし")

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
                raw = self.srv.chat(sys_p, user_p, max_tokens=110, temperature=0.40)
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


def _collect_rehearsal(baby_cpu, seed, n_ep=60):
    rng = np.random.default_rng(100 + seed)
    env = EmbodiedVoxelWorldV2(rng)
    for ep in range(n_ep):
        env.reset(target_need=ep % 3)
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


def build_presocial_assets_for_seed(seed, force_retrain=False):
    """
    Build or load independent Pre-social checkpoints (WM & NoWM) for a given seed.
    Must be run BEFORE starting llama-server so GPU is exclusively available for PyTorch,
    then fully freed before LLM serving starts.
    """
    assets = {}
    for mode, wm_c in (("wm", 1.0), ("nowm", 0.0)):
        ckpt_path = os.path.join(OUT_DIR, f"level1_v3_presocial_seed{seed}_{mode}.pt")
        legacy_path = os.path.join(OUT_DIR, f"level1_v2b_presocial_{mode}.pt")
        load_path = None
        if not force_retrain:
            if os.path.exists(ckpt_path):
                load_path = ckpt_path
            elif seed == 42 and os.path.exists(legacy_path):
                load_path = legacy_path

        if load_path is not None:
            sd_cpu = torch.load(load_path, map_location="cpu", weights_only=True)
            b = EmptyTransformerBabyV2(wm_coef=wm_c, seed=seed)
            b.to_cpu()
            b.online.load_state_dict(sd_cpu)
            b.target.load_state_dict(sd_cpu)
            reh = _collect_rehearsal(b, seed=seed, n_ep=60)
            imm = eval_presocial_eat_rate(b, n_eval=100, seed=7000 + seed, delayed=False)
            dly = eval_presocial_eat_rate(b, n_eval=100, seed=8000 + seed, delayed=True)
            stats_d = {
                "seed": seed,
                "reused_ckpt": os.path.basename(load_path),
                "immediate_eval_eat_rate": imm,
                "delayed_eval_eat_rate": dly,
                "rehearsal_len": len(reh),
            }
            print(f"[Pre-social seed={seed} {mode} REUSED] {stats_d}", flush=True)
            del b
            if dly >= 85.0:
                assets[mode] = (sd_cpu, reh, stats_d)
                continue

        print(f"[Pre-social seed={seed} {mode} TRAINING on GPU]...", flush=True)
        b = EmptyTransformerBabyV2(wm_coef=wm_c, seed=seed)
        stats_d = run_presocial_gpu(b, n_episodes=600, seed=5000 + seed * 17)
        if stats_d["delayed_eval_eat_rate"] < 85.0:
            print(f"[Pre-social seed={seed} {mode} extending +250ep from dly={stats_d['delayed_eval_eat_rate']}%]...", flush=True)
            stats_d = run_presocial_gpu(b, n_episodes=250, seed=6000 + seed * 19)
            stats_d["n_episodes"] = 850
        stats_d["seed"] = seed
        sd_cpu = {k: v.detach().cpu().clone() for k, v in b.online.state_dict().items()}
        torch.save(sd_cpu, ckpt_path)
        b.to_cpu()
        reh = list(b.presocial_replay)[-600:]
        stats_d["rehearsal_len"] = len(reh)
        assets[mode] = (sd_cpu, reh, stats_d)
        print(f"[Pre-social seed={seed} {mode} DONE] {stats_d}", flush=True)
        del b
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return assets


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
        "per_need": per_need,
        "min_need_first_hit_rate": round(min(per_need_rates), 1),
    }


def run_condition_v3ms(cond_name, baby_mode, use_ledger, srv, need_seq, presocial_assets, seed, ledger_window=60):
    n_episodes = len(need_seq)
    print(f"\n=== [seed={seed}] Running {cond_name} (baby={baby_mode}, ledger={use_ledger}, n={n_episodes}) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(10000 + seed * 31)
    env = EmbodiedVoxelWorldV3(rng)
    caregiver = GemmaParentCaregiverV3MS(srv, use_ledger=use_ledger, ledger_window=ledger_window)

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
        obs = env.reset(target_need=tn)
        hist = [obs]
        ep_trans = []
        ep_history_text = []
        drops = []
        tried_colors = []
        first_obs_feat = None
        pre_drop_feats = collections.Counter()
        eps_sig = max(0.10, 0.45 - 0.35 * ((ep_i - 1) / max(1, n_episodes - 1)))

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

        if ep_i in (67, 134, n_episodes):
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
            "ep_history_text": ep_history_text if ep_i > n_episodes - 25 else [],
        })
        if ep_i % 30 == 0 or ep_i == n_episodes:
            w = min(30, len(episodes))
            rec = episodes[-w:]
            c_counts = collections.Counter(e["drops"][0]["color"] for e in rec if e["drops"])
            outs = collections.Counter(dr.get("outcome") for e in rec for dr in e["drops"])
            print(
                f"  [s={seed} {cond_name} ep={ep_i}/{n_episodes} {time.time()-t0:.1f}s] "
                f"cured={sum(e['cured'] for e in rec)}/{w} | 1stHit={sum(e['first_hit'] for e in rec)}/{w} | "
                f"1stColors(R/B/Y)={c_counts.get(0,0)}/{c_counts.get(1,0)}/{c_counts.get(2,0)} | exp={outs.get('expired',0)}",
                flush=True,
            )

    t_third = n_episodes // 3
    return {
        "seed": seed,
        "condition": cond_name,
        "baby_mode": baby_mode,
        "use_ledger": use_ledger,
        "ledger_window": ledger_window,
        "elapsed_s": round(time.time() - t0, 1),
        "presocial_dev": pre_stats,
        "parent_total_calls": caregiver.total_calls,
        "parent_parse_failures": caregiver.parse_failures,
        "overall": summarize_slice(episodes),
        "early_slice": summarize_slice(episodes[:t_third]),
        "mid_slice": summarize_slice(episodes[t_third:2 * t_third]),
        "late_slice": summarize_slice(episodes[2 * t_third:]),
        "final30_slice": summarize_slice(episodes[-30:]) if n_episodes >= 30 else summarize_slice(episodes),
        "feat_names": FEAT_NAMES,
        "final_ledger": caregiver.ledger.to_dict(),
        "ledger_snapshots": ledger_snapshots,
        "episodes": episodes,
    }


def aggregate_multiseed(results_by_seed):
    cond_names = [
        "Cond1_WM_Ledger",
        "Cond2_RandomSignal_Ledger",
        "Cond3_WM_Amnesiac",
        "Cond4_NoWM_Ledger",
    ]
    agg = {}
    for cn in cond_names:
        runs = [results_by_seed[s][cn] for s in sorted(results_by_seed.keys(), key=int) if cn in results_by_seed[s]]
        if not runs:
            continue
        cond_agg = {"n_seeds": len(runs)}
        for sl in ("overall", "early_slice", "mid_slice", "late_slice", "final30_slice"):
            tot_n = sum(r[sl]["n"] for r in runs)
            tot_hit = sum(r[sl]["first_hit_count"] for r in runs)
            tot_cur = sum(r[sl]["cured_count"] for r in runs)
            tot_fw = sum(r[sl]["n_first_wrong"] for r in runs)
            tot_corr = sum(int(round(r[sl]["correction_rate"] * r[sl]["n_first_wrong"] / 100.0)) for r in runs)
            hit_rates = [r[sl]["first_drop_hit_rate"] for r in runs]
            cur_rates = [r[sl]["cured_rate"] for r in runs]
            exp_rates = [r[sl]["expired_pct_of_drops"] for r in runs]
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
                "mean_ethogram_mi": round(float(np.mean(mi_vals)), 4),
                "mean_min_need_hit": round(float(np.mean(min_need_vals)), 1),
                "seed_min_need_hits": min_need_vals,
                "pooled_per_need": per_need_pool,
                "pooled_correction_rate": round(100.0 * tot_corr / max(1, tot_fw), 1),
            }
        agg[cn] = cond_agg

    pairwise = {}
    pairs = [
        ("Cond1_WM_Ledger", "Cond2_RandomSignal_Ledger"),
        ("Cond1_WM_Ledger", "Cond3_WM_Amnesiac"),
        ("Cond1_WM_Ledger", "Cond4_NoWM_Ledger"),
        ("Cond4_NoWM_Ledger", "Cond2_RandomSignal_Ledger"),
        ("Cond4_NoWM_Ledger", "Cond3_WM_Amnesiac"),
    ]
    for a, b in pairs:
        if a not in agg or b not in agg:
            continue
        pr = {}
        for sl in ("overall", "late_slice", "final30_slice"):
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
    parser.add_argument("--episodes", type=int, default=201, help="Episodes per condition per seed (multiple of 3)")
    parser.add_argument("--seeds", type=str, default="42,1024,2027")
    parser.add_argument("--ledger-window", type=int, default=60)
    parser.add_argument("--presocial-only", action="store_true", help="Only build & verify 3-seed pre-social checkpoints")
    parser.add_argument("--smoke", action="store_true", help="Run 12-ep single-seed smoke check with real LLM")
    parser.add_argument("--resume", action="store_true", help="Resume from existing results JSON")
    parser.add_argument("--out", type=str, default=RESULTS_PATH)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t_all = time.time()

    # Keep Windows awake during active experiment run (restored in finally)
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
            print("[SYS] Windows sleep inhibition enabled for experiment run.", flush=True)
        except Exception:
            pass

    cond_specs = [
        ("Cond1_WM_Ledger", "wm", True),
        ("Cond2_RandomSignal_Ledger", "random", True),
        ("Cond3_WM_Amnesiac", "wm", False),
        ("Cond4_NoWM_Ledger", "nowm", True),
    ]

    out_data = {
        "meta": {
            "seeds": seeds,
            "episodes_per_condition": args.episodes,
            "ledger_window": args.ledger_window,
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
        print(f"[RESUME] Loaded existing progress from {args.out}: seeds={list(out_data['by_seed'].keys())}", flush=True)

    try:
        # Step 1: Build/verify Pre-social assets ONLY for seeds that still have work to run
        presocial_by_seed = {}
        for s in seeds:
            sk = str(s)
            if (not args.presocial_only) and (not args.smoke) and args.resume:
                done_conds = set(out_data["by_seed"].get(sk, {}).keys())
                if all(cname in done_conds for cname, _, _ in cond_specs):
                    print(f"[RESUME] Seed={s} already has all 4 conditions complete; skipping pre-social load.", flush=True)
                    continue
            presocial_by_seed[s] = build_presocial_assets_for_seed(s)
            for mode in ("wm", "nowm"):
                dly = presocial_by_seed[s][mode][2]["delayed_eval_eat_rate"]
                if dly < 85.0:
                    raise RuntimeError(f"Pre-social gate FAILED for seed={s} {mode}: delayed_eval_eat_rate={dly} < 85%")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if args.presocial_only:
            print(f"\n=== ALL {len(seeds)} SEEDS PRE-SOCIAL READY & VERIFIED ({time.time()-t_all:.1f}s) ===", flush=True)
            return

        if args.smoke:
            s0 = seeds[0]
            need_seq = build_balanced_need_seq(n_episodes=12, seed=5000 + s0)
            srv = LlamaServerManager()
            srv.start()
            try:
                res = run_condition_v3ms("Cond1_WM_Ledger_SMOKE", "wm", True, srv, need_seq, presocial_by_seed[s0], seed=s0, ledger_window=args.ledger_window)
            finally:
                srv.stop()
            ov = res["overall"]
            print(f"\n=== SMOKE COMPLETE ({res['elapsed_s']}s, {res['elapsed_s']/12:.2f}s/ep) ===", flush=True)
            print(f"  ParseFail={res['parent_parse_failures']}/{res['parent_total_calls']} | Cured={ov['cured_rate']}% | 1stHit={ov['first_drop_hit_rate']}% | Exp={ov['expired_pct_of_drops']}% | Colors={ov['first_drop_color_counts']}", flush=True)
            return

        srv = LlamaServerManager()
        srv.start()
        try:
            for s in seeds:
                sk = str(s)
                if sk not in out_data["need_seqs"] or len(out_data["need_seqs"][sk]) != args.episodes:
                    out_data["need_seqs"][sk] = build_balanced_need_seq(n_episodes=args.episodes, seed=3000 + s * 13)
                need_seq = out_data["need_seqs"][sk]
                if sk not in out_data["by_seed"]:
                    out_data["by_seed"][sk] = {}

                ran_any = False
                for cname, bmode, uled in cond_specs:
                    if cname in out_data["by_seed"][sk]:
                        print(f"[SKIP already completed] seed={s} {cname}", flush=True)
                        continue
                    ran_any = True
                    res = run_condition_v3ms(cname, bmode, uled, srv, need_seq, presocial_by_seed[s], seed=s, ledger_window=args.ledger_window)
                    out_data["by_seed"][sk][cname] = res
                    out_data["aggregate"] = aggregate_multiseed(out_data["by_seed"])
                    out_data["meta"]["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
                    with open(args.out, "w", encoding="utf-8") as f:
                        json.dump(out_data, f, ensure_ascii=False, indent=2)
                    print(
                        f"[SAVED seed={s} {cname}] overall 1stHit={res['overall']['first_drop_hit_rate']}% | "
                        f"late 1stHit={res['late_slice']['first_drop_hit_rate']}% (minNeed={res['late_slice']['min_need_first_hit_rate']}%) | "
                        f"final30 1stHit={res['final30_slice']['first_drop_hit_rate']}% | cured={res['overall']['cured_rate']}% | "
                        f"exp={res['overall']['expired_pct_of_drops']}% | parseFail={res['parent_parse_failures']}/{res['parent_total_calls']}",
                        flush=True,
                    )
                # Refresh llama-server cleanly between seeds to prevent long-run stalls
                if ran_any and s != seeds[-1]:
                    print(f"[LLM] Refreshing llama-server cleanly after seed={s}...", flush=True)
                    srv.stop()
                    time.sleep(2.0)
                    srv.start()
        finally:
            srv.stop()

        out_data["aggregate"] = aggregate_multiseed(out_data["by_seed"])
        out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)

        print(f"\n=== LEVEL 1 v3 MULTI-SEED ({len(seeds)}x4x{args.episodes}) COMPLETE in {out_data['meta']['total_elapsed_s']}s ===", flush=True)
        print(json.dumps(out_data["aggregate"], ensure_ascii=False, indent=2), flush=True)
    finally:
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)  # ES_CONTINUOUS
            except Exception:
                pass


if __name__ == "__main__":
    main()
