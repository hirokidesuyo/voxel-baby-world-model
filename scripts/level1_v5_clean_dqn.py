"""
LEVEL 1 v5: Clean Recency-DQN + Pure Block-Present Pre-Social Rehearsal + Boltzmann Exploration
Targets 3/3 full-seed 3-color differentiation (all 3 needs >= 50%) in the decor-free,
zero-dictionary, gauge-hidden, zero-direct-channel 5x5 voxel world.

Surgically fixes the 3 baby-side DQN bottlenecks identified in v4 / v4b (while keeping
DQN's low-variance value averaging that proved far more sample-efficient than on-policy PPO
in this 80-ep/need regime):
  1. Pure Block-Present Pre-Social Rehearsal: strips ALL pre-drop (`env.block is None`)
     transitions from pre-social replay so `t=0..5` Q-values are NEVER contaminated by
     pre-social's "any action automatically gets a free correct block at t=5" noise,
     while preserving 100% of block-present eating skills.
  2. Short Recency Social Replay (`soc_cap=750`, ~45-50 recent episodes): matches the
     timescale of the parent's exponential ledger (`decay=0.985`, half-life ~46 ep) so
     100-ep-old random-parent noise is evicted instead of slowing 3rd-color adaptation.
  3. Boltzmann (Softmax) Pre-Drop Exploration (`tau: 0.45 -> 0.10`): smoothly shifts
     probability away from failing actions toward promising unused actions instead of
     rigid argmax / uniform eps-greedy.

Preserves 100% of original principles:
  - ZERO hardcoded behavior-to-need dictionary.
  - Parent LLM NEVER sees internal gauges (hunger/thirst/warmth/hp/target_need).
  - ZERO colored wall decor objects (pure {jump, crouch, sound_low, sound_high}).
  - ZERO direct channels, ZERO language rewards / supervised imitation loss.
"""
import argparse
import collections
import copy
import ctypes
import json
import os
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
    make_seq,
    N_ACTIONS,
    COLOR_ACTION_TO_ID,
)
from level1_v2_embodied_baby import (
    EmptyTransformerBabyV2,
    build_balanced_need_seq,
)
from level1_v3_coevolution import EmptyTransformerBabyV3
from level1_v4_zero_prior_fading import (
    BODY_FEAT_NAMES,
    DEFAULT_SEEDS,
    EmbodiedVoxelWorldV4,
    build_presocial_v4_for_seed,
    summarize_v4_slice,
)
from level1_v4b_prob_fading import (
    GemmaParentCaregiverV4b,
    get_v4b_schedule,
)

RESULTS_PATH_V5_DQN = os.path.join(OUT_DIR, "level1_v5_clean_dqn_results.json")


def filter_block_present_transitions(buf):
    """
    Keep ONLY transitions where a block is physically present in the baby's current visual
    grid (`grid[:, :, 2].sum() > 0.5`). Removes 100% of pre-social `t=0..5` delayed-drop
    transitions that otherwise contaminate social signaling Q-values.
    """
    pure = []
    for item in buf:
        seq_c = item[0]
        last_obs = seq_c[-1]
        grid = last_obs[:200].reshape(5, 5, 8)
        if grid[:, :, 2].sum() > 0.5:
            pure.append(item)
    return pure


class CleanRecencyDQNBabyV5(EmptyTransformerBabyV3):
    """
    Recency-matched DQN (`soc_cap=750`, ~45-50 episodes) + Pure block-present pre-social
    eating rehearsal (70% social / 30% pure-eat) + Boltzmann pre-drop exploration.
    """
    def __init__(self, wm_coef=1.0, seed=42, lr=6e-4, gamma=0.88, soc_cap=750):
        super().__init__(wm_coef=wm_coef, seed=seed, lr=lr, gamma=gamma)
        self.social_replay = collections.deque(maxlen=int(soc_cap))
        self.social_lr = float(lr)

    def load_presocial_checkpoint(self, state_dict_cpu, presocial_buffer_copy):
        pure_eat = filter_block_present_transitions(presocial_buffer_copy)
        super().load_presocial_checkpoint(state_dict_cpu, pure_eat)
        # Re-bind Adam with configured lr after parent class load
        self.opt = torch.optim.Adam(self.online.parameters(), lr=self.social_lr)

    def act_boltzmann(self, obs_hist, tau=0.25):
        seq = make_seq(obs_hist)
        with torch.no_grad():
            t = torch.from_numpy(seq).to(self.device).unsqueeze(0)
            q, _ = self.online(t)
            q_np = q.squeeze(0).cpu().numpy().astype(np.float64)
        scaled = (q_np - np.max(q_np)) / max(0.03, float(tau))
        exp_q = np.exp(np.clip(scaled, -30.0, 0.0))
        probs = exp_q / max(1e-12, exp_q.sum())
        return int(self.rng.choice(N_ACTIONS, p=probs))

    def train_step(self, batch_size=64, use_social=False):
        if not use_social:
            return super().train_step(batch_size=batch_size, use_social=False)
        # 70% recency social replay + 30% pure block-present eating rehearsal
        n_soc = min(len(self.social_replay), int(batch_size * 0.70))
        n_pre = batch_size - n_soc
        if n_soc == 0 or len(self.presocial_replay) < 8:
            return None
        soc_idxs = self.rng.choice(len(self.social_replay), size=n_soc, replace=(len(self.social_replay) < n_soc))
        pre_idxs = self.rng.choice(len(self.presocial_replay), size=n_pre, replace=(len(self.presocial_replay) < n_pre))
        batch = [self.social_replay[int(i)] for i in soc_idxs] + [self.presocial_replay[int(i)] for i in pre_idxs]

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
            hybrid_target = 0.4 * td_target + 0.6 * mc_ret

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
                tp.data.mul_(0.94).add_(0.06 * op.data)
        return float(loss_wm.item())


def run_condition_v5_dqn(cond_name, baby_mode, use_ledger, srv, need_seq, presocial_assets, seed, decay=0.985):
    n_episodes = len(need_seq)
    print(f"\n=== [v5-CleanDQN seed={seed}] Running {cond_name} (baby={baby_mode}, ledger={use_ledger}, n={n_episodes}) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(70000 + seed * 59)
    sched_rng = np.random.default_rng(80000 + seed * 61)
    env = EmbodiedVoxelWorldV4(rng)
    caregiver = GemmaParentCaregiverV4b(srv, use_ledger=use_ledger, decay=decay)

    if baby_mode in ("wm", "nowm"):
        wm_c = 1.0 if baby_mode == "wm" else 0.0
        baby = CleanRecencyDQNBabyV5(wm_coef=wm_c, seed=seed, lr=7e-4, gamma=0.88, soc_cap=750)
        sd_cpu, pre_buf, pre_stats = presocial_assets[baby_mode]
        baby.load_presocial_checkpoint(sd_cpu, pre_buf)
        print(f"  [CleanRehearsal] kept {len(baby.presocial_replay)}/{len(pre_buf)} pure block-present transitions (0% pre-drop noise).", flush=True)
    else:
        baby = RandomSignalBaby(seed=seed)
        pre_stats = None

    episodes = []
    ledger_snapshots = {}

    for ep_i in range(1, n_episodes + 1):
        tn = int(need_seq[ep_i - 1])
        phase, cur_max_drops, _, allow_me = get_v4b_schedule(ep_i, n_episodes=n_episodes, rng=sched_rng)
        obs = env.reset(target_need=tn, max_drops=cur_max_drops)
        hist = [obs]
        ep_trans = []
        ep_history_text = []
        drops = []
        tried_colors = []
        first_obs_feat = None
        pre_drop_feats = collections.Counter()

        # Boltzmann temperature schedule matched to Q-value scale (0.2..1.5) for earlier 3-color emergence
        if phase == "scaffold_2drop":
            tau = max(0.14, 0.28 - 0.14 * ((ep_i - 1) / max(1, int(n_episodes * 0.375) - 1)))
        elif phase == "prob_fade":
            p1_end = int(round(n_episodes * 0.375))
            p2_end = int(round(n_episodes * 0.75))
            tau = max(0.09, 0.14 - 0.05 * ((ep_i - p1_end - 1) / max(1, p2_end - p1_end - 1)))
        else:
            p2_end = int(round(n_episodes * 0.75))
            tau = max(0.06, 0.09 - 0.03 * ((ep_i - p2_end - 1) / max(1, n_episodes - p2_end - 1)))

        while not env.done:
            blk_pres = (env.block is not None)
            if baby_mode in ("wm", "nowm"):
                seq_c = make_seq(hist)
                if blk_pres:
                    act = baby.act(hist, eps=0.04)
                else:
                    act = baby.act_boltzmann(hist, tau=tau)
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
            for _ in range(12):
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


def aggregate_v5_dqn(results_by_seed):
    cond_names = ["Cond1_WM_CleanDQN", "Cond2_Random_CleanDQN", "Cond4_NoWM_CleanDQN"]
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
        ("Cond1_WM_CleanDQN", "Cond2_Random_CleanDQN"),
        ("Cond1_WM_CleanDQN", "Cond4_NoWM_CleanDQN"),
        ("Cond4_NoWM_CleanDQN", "Cond2_Random_CleanDQN"),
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
    parser.add_argument("--pilot", action="store_true", help="Run 1-seed Cond1 pilot (240ep) on first seed in --seeds")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=str, default=RESULTS_PATH_V5_DQN)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t_all = time.time()

    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            print("[SYS] Windows sleep inhibition enabled for v5-CleanDQN run.", flush=True)
        except Exception:
            pass

    cond_specs = [
        ("Cond1_WM_CleanDQN", "wm", True),
        ("Cond2_Random_CleanDQN", "random", True),
        ("Cond4_NoWM_CleanDQN", "nowm", True),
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
        print(f"[RESUME] Loaded existing v5-CleanDQN progress: seeds={list(out_data['by_seed'].keys())}", flush=True)

    try:
        presocial_by_seed = {}
        active_seeds = [seeds[0]] if args.pilot else seeds
        for s in active_seeds:
            sk = str(s)
            if (not args.pilot) and args.resume:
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

        if args.pilot:
            s0 = seeds[0]
            need_seq = build_balanced_need_seq(n_episodes=args.episodes, seed=4500 + s0 * 23)
            srv = LlamaServerManager()
            srv.start()
            try:
                res = run_condition_v5_dqn(f"Cond1_WM_CleanDQN_PILOT_s{s0}", "wm", True, srv, need_seq, presocial_by_seed[s0], seed=s0, decay=args.decay)
            finally:
                srv.stop()
            pilot_path = os.path.join(OUT_DIR, f"level1_v5_cleandqn_pilot_s{s0}.json")
            with open(pilot_path, "w", encoding="utf-8") as f:
                json.dump({"need_seq": need_seq, "pilot": res}, f, ensure_ascii=False, indent=2)
            ev = res["eval_1drop_phase"]
            pn = ev["per_need"]
            print(f"\n=== V5-CLEANDQN PILOT (seed={s0}) COMPLETE ({res['elapsed_s']}s) ===", flush=True)
            print(
                f"  Overall: 1stHit={res['overall']['first_drop_hit_rate']}% | Exp={res['overall']['expired_pct_of_drops']}% | ParseFail={res['parent_parse_failures']}/{res['parent_total_calls']}",
                flush=True,
            )
            print(
                f"  EVAL(1-drop 60ep): 1stHit={ev['first_drop_hit_rate']}% | Cured={ev['cured_rate']}% | "
                f"R/B/Y={pn['0']['first_hit_rate']}/{pn['1']['first_hit_rate']}/{pn['2']['first_hit_rate']} (min={ev['min_need_first_hit_rate']}%) | MI={ev['ethogram_mi_bits']} (p={ev['ethogram_chi2_p']})",
                flush=True,
            )
            return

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
                    res = run_condition_v5_dqn(cname, bmode, uled, srv, need_seq, presocial_by_seed[s], seed=s, decay=args.decay)
                    out_data["by_seed"][sk][cname] = res
                    out_data["aggregate"] = aggregate_v5_dqn(out_data["by_seed"])
                    out_data["meta"]["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
                    with open(args.out, "w", encoding="utf-8") as f:
                        json.dump(out_data, f, ensure_ascii=False, indent=2)
                    ev = res["eval_1drop_phase"]
                    pn = ev["per_need"]
                    print(
                        f"[SAVED v5-CleanDQN seed={s} {cname}] overall={res['overall']['first_drop_hit_rate']}% | "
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

        out_data["aggregate"] = aggregate_v5_dqn(out_data["by_seed"])
        out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)

        print(f"\n=== LEVEL 1 v5-CLEANDQN MULTI-SEED ({len(seeds)}x3x{args.episodes}) COMPLETE in {out_data['meta']['total_elapsed_s']}s ===", flush=True)
        print(json.dumps(out_data["aggregate"], ensure_ascii=False, indent=2), flush=True)
    finally:
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass


if __name__ == "__main__":
    main()
