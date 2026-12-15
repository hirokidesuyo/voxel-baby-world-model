"""
LEVEL 1 v4b: Probabilistic Scaffolding Fading + Parent Mutual Exclusivity Check
Targets 3/3 full-seed 3-color differentiation (all 3 needs >= 50%) in the decor-free,
zero-dictionary, gauge-hidden, zero-direct-channel 5x5 voxel world.

Fixes the 2-color lock-in (coverage collapse) diagnosed in v4:
  1. Probabilistic Scaffolding Fading (240 ep = 80/80/80):
     - Phase 1 (ep 1..90):    100% 2-drop (scaffolding)
     - Phase 2 (ep 91..180):  p_1drop ramps linearly 0.20 -> 0.80 (gradual fading with
                              20%..80% rescue episodes so an unassigned 3rd color never dies)
     - Phase 3 (ep 181..240): 100% 1-drop (60-ep autonomous evaluation = 20/20/20)
  2. Mutual Exclusivity Note in ExponentialParentLedger (ZERO dictionary, ZERO gauges):
     - Computes purely from the parent's own visual ledger whether any color currently has
       ZERO body/sound actions where it holds the highest recovery rate ("unassigned color").
     - If an unassigned color exists AND the current action has no strongly established
       dominant color (< 58% weighted rate or < 3.0 weighted trials), flags the unassigned
       color for verification. Applied identically to Cond1, Cond2 (Random), and Cond4.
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
    make_seq,
    COLOR_ACTION_TO_ID,
)
from level1_v2_embodied_baby import build_balanced_need_seq
from level1_v3_coevolution import EmptyTransformerBabyV3
from level1_v4_zero_prior_fading import (
    BODY_FEAT_NAMES,
    BODY_FEAT_JA,
    DEFAULT_SEEDS,
    EmbodiedVoxelWorldV4,
    ExponentialParentLedger,
    build_presocial_v4_for_seed,
    summarize_v4_slice,
)

RESULTS_PATH_V4B = os.path.join(OUT_DIR, "level1_v4b_results.json")


class MutualExclusivityLedger(ExponentialParentLedger):
    """
    ExponentialParentLedger + purely visual Mutual Exclusivity coverage check.
    Identifies colors that currently lead ZERO of the 4 body/sound actions in the parent's
    own visual ledger, without using any dictionary, gauges, or target_need.
    """
    def get_unassigned_colors(self, min_trials_for_claim=2.0):
        claimed = set()
        for f in BODY_FEAT_NAMES:
            cc = self.cured_w[f]
            wc = self.wrong_w[f]
            tots = [cc[i] + wc[i] for i in range(3)]
            if sum(tots) < min_trials_for_claim:
                continue
            rates = [cc[i] / tots[i] if tots[i] >= 0.8 else -1.0 for i in range(3)]
            best_r = max(rates)
            if best_r > 0.34:
                for i in range(3):
                    if abs(rates[i] - best_r) < 1e-6 and tots[i] >= 1.5:
                        claimed.add(i)
        return [c for c in (0, 1, 2) if c not in claimed]

    def format_for_prompt(self, current_feat=None, color_order=None, min_explore_trials=1.5):
        order = list(color_order) if color_order is not None else [0, 1, 2]
        base = super().format_for_prompt(current_feat=current_feat, color_order=order, min_explore_trials=min_explore_trials)
        # Only activate coverage check once at least 12 cured observations exist across the ledger
        if self.total_cured_observed < 12:
            return base
        unassigned = self.get_unassigned_colors()
        if not unassigned:
            return base
        cname_map = {0: "赤", 1: "青", 2: "黄"}
        un_ordered = [cname_map[c] for c in order if c in unassigned]
        # Check whether current_feat already has a strongly established dominant color (>= 58% & >= 3.0 trials)
        strong_claim = False
        if current_feat in BODY_FEAT_NAMES:
            cc = self.cured_w[current_feat]
            wc = self.wrong_w[current_feat]
            for cid in range(3):
                tr = cc[cid] + wc[cid]
                if tr >= 3.0 and (cc[cid] / tr) >= 0.58:
                    strong_claim = True
                    break
        if current_feat in BODY_FEAT_NAMES and not strong_claim:
            note = (
                f"\n※未割当色アラート: 現在どの行動でも最高回復率になっていない色=[{'・'.join(un_ordered)}]。"
                f"今回の行動『{BODY_FEAT_JA[current_feat]}』はまだ58%以上の確立色がないため、未割当色[{'・'.join(un_ordered)}]を優先検証してください。"
            )
        else:
            note = f"\n※ノート参考: まだ専用行動が確立していない色=[{'・'.join(un_ordered)}]（ただし今回の行動に58%以上の確立色があればそちらを優先）。"
        return base + note


class GemmaParentCaregiverV4b:
    def __init__(self, srv, use_ledger=True, decay=0.985):
        self.srv = srv
        self.use_ledger = use_ledger
        self.ledger = MutualExclusivityLedger(decay=decay)
        self.parse_failures = 0
        self.total_calls = 0

    def decide_action(self, obs_text, current_feat, ep_history, tried_colors, max_drops=2, allow_me_explore=True, rng=None):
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
            drop_rule = "3. 今回はブロックを【1回だけ】置けます（やり直し不可）。観察ノートの[最高回復率]（および未割当色アラートがあればその指示）を最優先して1発で当ててください。"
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
            "4. 観察ノートでは回復率(%)で判断。未割当色アラートや[未検証優先]の指示がある場合はそれに従い、確立色があれば[最高回復率]を最優先（初手wait非推奨）。\n"
            f"行動: {act_list_str}\n"
            f"JSONのみで短く返答（reasonは25文字以内）: {{\"action\": {json_choices}, \"reason\": \"根拠\"}}"
        )
        if self.use_ledger:
            if allow_me_explore:
                led_txt = self.ledger.format_for_prompt(current_feat, color_order=color_order, min_explore_trials=min_tr)
            else:
                led_txt = ExponentialParentLedger.format_for_prompt(self.ledger, current_feat, color_order=color_order, min_explore_trials=min_tr)
            ledger_part = f"観察ノート(指数減衰目視記録):\n{led_txt}\n\n"
        else:
            ledger_part = ""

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


def get_v4b_schedule(ep_i, n_episodes=240, rng=None):
    """
    3-stage probabilistic fading schedule:
      - ep 1..90:    100% 2-drop (scaffold)
      - ep 91..180:  p_1drop linearly 0.20 -> 0.80 (prob_fade)
      - ep 181..240: 100% 1-drop (eval_1drop)
    """
    r = rng if rng is not None else np.random.default_rng()
    p1_end = int(round(n_episodes * 0.375))  # 90 for 240
    p2_end = int(round(n_episodes * 0.75))   # 180 for 240
    if ep_i <= p1_end:
        return "scaffold_2drop", 2, 0.0, True
    elif ep_i <= p2_end:
        prog = (ep_i - p1_end - 1) / max(1, p2_end - p1_end - 1)
        p_1drop = 0.20 + 0.60 * prog
        md = 1 if r.random() < p_1drop else 2
        return "prob_fade", md, round(p_1drop, 3), True
    else:
        return "eval_1drop", 1, 1.0, True


def run_condition_v4b(cond_name, baby_mode, use_ledger, srv, need_seq, presocial_assets, seed, decay=0.985):
    n_episodes = len(need_seq)
    print(f"\n=== [v4b seed={seed}] Running {cond_name} (baby={baby_mode}, ledger={use_ledger}, n={n_episodes}) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(30000 + seed * 41)
    sched_rng = np.random.default_rng(40000 + seed * 43)
    env = EmbodiedVoxelWorldV4(rng)
    caregiver = GemmaParentCaregiverV4b(srv, use_ledger=use_ledger, decay=decay)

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
        phase, cur_max_drops, p_1d, allow_me = get_v4b_schedule(ep_i, n_episodes=n_episodes, rng=sched_rng)
        obs = env.reset(target_need=tn, max_drops=cur_max_drops)
        hist = [obs]
        ep_trans = []
        ep_history_text = []
        drops = []
        tried_colors = []
        first_obs_feat = None
        pre_drop_feats = collections.Counter()

        if phase == "scaffold_2drop":
            eps_sig = max(0.20, 0.45 - 0.25 * ((ep_i - 1) / max(1, int(n_episodes * 0.375) - 1)))
        elif phase == "prob_fade":
            p1_end = int(round(n_episodes * 0.375))
            p2_end = int(round(n_episodes * 0.75))
            eps_sig = max(0.10, 0.20 - 0.10 * ((ep_i - p1_end - 1) / max(1, p2_end - p1_end - 1)))
        else:
            p2_end = int(round(n_episodes * 0.75))
            eps_sig = max(0.05, 0.10 - 0.05 * ((ep_i - p2_end - 1) / max(1, n_episodes - p2_end - 1)))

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
                        obs_text, cur_feat, ep_history_text, tried_colors,
                        max_drops=cur_max_drops, allow_me_explore=allow_me, rng=rng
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

        if ep_i in (90, 180, n_episodes):
            ledger_snapshots[str(ep_i)] = caregiver.ledger.to_dict()

        cured = bool(env.hp > 0 and env.needs[env.target_need] > 6.0)
        first_hit = bool(drops and drops[0]["color"] == env.target_need)
        corrected = bool(drops and (drops[0]["color"] != env.target_need) and cured)
        dom_feat_id = pre_drop_feats.most_common(1)[0][0] if pre_drop_feats else -1
        dom_feat_name = BODY_FEAT_NAMES[dom_feat_id] if dom_feat_id >= 0 else "none"

        episodes.append({
            "ep": ep_i,
            "phase": phase,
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
            "ep_history_text": ep_history_text if ep_i > n_episodes - 20 else [],
        })
        if ep_i % 30 == 0 or ep_i == n_episodes:
            w = min(30, len(episodes))
            rec = episodes[-w:]
            c_counts = collections.Counter(e["drops"][0]["color"] for e in rec if e["drops"])
            outs = collections.Counter(dr.get("outcome") for e in rec for dr in e["drops"])
            print(
                f"  [s={seed} {cond_name} ep={ep_i}/{n_episodes} ({phase}) {time.time()-t0:.1f}s] "
                f"cured={sum(e['cured'] for e in rec)}/{w} | 1stHit={sum(e['first_hit'] for e in rec)}/{w} | "
                f"1stColors(R/B/Y)={c_counts.get(0,0)}/{c_counts.get(1,0)}/{c_counts.get(2,0)} | exp={outs.get('expired',0)}",
                flush=True,
            )

    p1_eps = [e for e in episodes if e["phase"] == "scaffold_2drop"]
    p2_eps = [e for e in episodes if e["phase"] == "prob_fade"]
    p3_eps = [e for e in episodes if e["phase"] == "eval_1drop"]
    return {
        "seed": seed,
        "condition": cond_name,
        "baby_mode": baby_mode,
        "use_ledger": use_ledger,
        "decay": decay,
        "elapsed_s": round(time.time() - t0, 1),
        "presocial_dev": pre_stats,
        "parent_total_calls": caregiver.total_calls,
        "parent_parse_failures": caregiver.parse_failures,
        "overall": summarize_v4_slice(episodes),
        "scaffold_phase": summarize_v4_slice(p1_eps) if p1_eps else summarize_v4_slice(episodes),
        "prob_fade_phase": summarize_v4_slice(p2_eps) if p2_eps else summarize_v4_slice(episodes),
        "eval_1drop_phase": summarize_v4_slice(p3_eps) if p3_eps else summarize_v4_slice(episodes),
        "feat_names": BODY_FEAT_NAMES,
        "final_ledger": caregiver.ledger.to_dict(),
        "ledger_snapshots": ledger_snapshots,
        "episodes": episodes,
    }


def aggregate_v4b(results_by_seed):
    cond_names = ["Cond1_WM_ProbFade", "Cond2_RandomSignal_ProbFade", "Cond4_NoWM_ProbFade"]
    agg = {}
    for cn in cond_names:
        runs = [results_by_seed[s][cn] for s in sorted(results_by_seed.keys(), key=int) if cn in results_by_seed[s]]
        if not runs:
            continue
        ca = {"n_seeds": len(runs)}
        for sl in ("overall", "scaffold_phase", "prob_fade_phase", "eval_1drop_phase"):
            tot_n = sum(r[sl]["n"] for r in runs)
            tot_hit = sum(r[sl]["first_hit_count"] for r in runs)
            tot_cur = sum(r[sl]["cured_count"] for r in runs)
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
            ca[sl] = {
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
                "n_seeds_all3_above_50": sum(1 for v in min_need_vals if v >= 50.0),
                "n_seeds_all3_above_40": sum(1 for v in min_need_vals if v >= 40.0),
                "pooled_per_need": per_need_pool,
            }
        agg[cn] = ca

    pairwise = {}
    pairs = [
        ("Cond1_WM_ProbFade", "Cond2_RandomSignal_ProbFade"),
        ("Cond1_WM_ProbFade", "Cond4_NoWM_ProbFade"),
        ("Cond4_NoWM_ProbFade", "Cond2_RandomSignal_ProbFade"),
    ]
    for a, b in pairs:
        if a not in agg or b not in agg:
            continue
        pr = {}
        for sl in ("overall", "prob_fade_phase", "eval_1drop_phase"):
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
    parser.add_argument("--episodes", type=int, default=240)
    parser.add_argument("--seeds", type=str, default="42,1024,2027")
    parser.add_argument("--decay", type=float, default=0.985)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=str, default=RESULTS_PATH_V4B)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t_all = time.time()

    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            print("[SYS] Windows sleep inhibition enabled for v4b run.", flush=True)
        except Exception:
            pass

    cond_specs = [
        ("Cond1_WM_ProbFade", "wm", True),
        ("Cond2_RandomSignal_ProbFade", "random", True),
        ("Cond4_NoWM_ProbFade", "nowm", True),
    ]

    out_data = {
        "meta": {
            "seeds": seeds,
            "episodes_per_condition": args.episodes,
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
        print(f"[RESUME] Loaded existing v4b progress: seeds={list(out_data['by_seed'].keys())}", flush=True)

    try:
        presocial_by_seed = {}
        for s in seeds:
            sk = str(s)
            if args.resume:
                done_conds = set(out_data["by_seed"].get(sk, {}).keys())
                if all(cname in done_conds for cname, _, _ in cond_specs):
                    print(f"[RESUME] Seed={s} already complete; skipping pre-social load.", flush=True)
                    continue
            presocial_by_seed[s] = build_presocial_v4_for_seed(s)
            for mode in ("wm", "nowm"):
                dly = presocial_by_seed[s][mode][2]["delayed_eval_eat_rate"]
                if dly < 85.0:
                    raise RuntimeError(f"v4 Pre-social gate FAILED for seed={s} {mode}: dly={dly}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        srv = LlamaServerManager()
        srv.start()
        try:
            for s in seeds:
                sk = str(s)
                if sk not in out_data["need_seqs"] or len(out_data["need_seqs"][sk]) != args.episodes:
                    out_data["need_seqs"][sk] = build_balanced_need_seq(n_episodes=args.episodes, seed=4500 + s * 23)
                need_seq = out_data["need_seqs"][sk]
                if sk not in out_data["by_seed"]:
                    out_data["by_seed"][sk] = {}

                ran_any = False
                for cname, bmode, uled in cond_specs:
                    if cname in out_data["by_seed"][sk]:
                        print(f"[SKIP already completed] seed={s} {cname}", flush=True)
                        continue
                    ran_any = True
                    res = run_condition_v4b(cname, bmode, uled, srv, need_seq, presocial_by_seed[s], seed=s, decay=args.decay)
                    out_data["by_seed"][sk][cname] = res
                    out_data["aggregate"] = aggregate_v4b(out_data["by_seed"])
                    out_data["meta"]["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
                    with open(args.out, "w", encoding="utf-8") as f:
                        json.dump(out_data, f, ensure_ascii=False, indent=2)
                    ev = res["eval_1drop_phase"]
                    pn = ev["per_need"]
                    print(
                        f"[SAVED v4b seed={s} {cname}] overall={res['overall']['first_drop_hit_rate']}% | "
                        f"EVAL(1-drop) 1stHit={ev['first_drop_hit_rate']}% (cured={ev['cured_rate']}%, "
                        f"R/B/Y={pn['0']['first_hit_rate']}/{pn['1']['first_hit_rate']}/{pn['2']['first_hit_rate']}, min={ev['min_need_first_hit_rate']}%) | "
                        f"exp={res['overall']['expired_pct_of_drops']}% | parseFail={res['parent_parse_failures']}/{res['parent_total_calls']}",
                        flush=True,
                    )
                if ran_any and s != seeds[-1]:
                    print(f"[LLM] Refreshing llama-server cleanly after seed={s}...", flush=True)
                    srv.stop()
                    time.sleep(2.0)
                    srv.start()
        finally:
            srv.stop()

        out_data["aggregate"] = aggregate_v4b(out_data["by_seed"])
        out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)

        print(f"\n=== LEVEL 1 v4b MULTI-SEED ({len(seeds)}x3x{args.episodes}) COMPLETE in {out_data['meta']['total_elapsed_s']}s ===", flush=True)
        print(json.dumps(out_data["aggregate"], ensure_ascii=False, indent=2), flush=True)
    finally:
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass


if __name__ == "__main__":
    main()
