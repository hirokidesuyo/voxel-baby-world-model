"""
Track 2 (Level 4) Integrated Experiment Runner:
  - GPU Pre-social development (900ep + optional +300ep extension):
      enforces delayed_eval_eat_rate >= 85.0% and (for wm) vocal_1step_acc >= 90.0%.
  - Exp 1 / Pilot (`P2_win24`, unstructured 24-ep raw window + 6 native tokens only):
      * 280ep training on balanced Seen-7 pairs (`scaffold_2drop -> prob_fade -> eval_1drop`)
      * Delayed weak CQL (`0.0 -> 0.12`), smooth `beta_img` decay (`1.8 -> 0.40 -> 0.0`), late probe (`0.10`)
      * Completely frozen evaluations on `Seen7_Eval (28ep)` and `Holdout2_ZeroShot (36ep)`
        comparing `Cond1_MPC` vs `Cond1_PureQ` vs `Cond3_Deaf` vs `Cond4_NoWM` vs `Cond2_Random`.
  - Exp 2 (`P2_win12`, unstructured 12-ep raw window ablation):
      * Measures 4B LLM memory-window degradation boundary across 3 seeds.
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.request
import numpy as np
import torch
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_server_utils import LLAMA_SERVER, MODEL_PATH, PORT, BASE_URL, OUT_DIR, LlamaServerManager
from level3_phoneme_first_words import save_json_atomic
from level4_compositional_world import (
    ACT_VOCAL_START,
    N_ACTIONS_L4,
    OBJ_NAMES_JA,
    PROC_NAMES_JA,
    CompositionalVoxelWorldL4,
    UnstructuredWindowCaregiverL4,
    build_balanced_pair_seq_l4,
    get_seed_l4_config,
    make_seq_l4,
    parse_phrase_to_pair,
    phrase_tuple_to_str,
    split_seen7_holdout2,
)
from level4_comp_planner import (
    LatentCompMPCBabyL4,
    eval_presocial_l4,
    run_presocial_l4_gpu,
)


class LlamaServerManagerL4(LlamaServerManager):
    """Gemma-4-E4B-it with -c 4096 to fit P2_win24 raw 24-episode window cleanly."""

    def start(self, timeout=90):
        cmd = [
            LLAMA_SERVER,
            "-m", MODEL_PATH,
            "--port", str(self.port),
            "-ngl", "99",
            "-c", "4096",
            "--log-disable",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                    if r.status == 200 and json.loads(r.read().decode("utf-8")).get("status") == "ok":
                        print(f"  [LLM-L4] Gemma-4-E4B-it (-c 4096) ready in {time.time()-t0:.1f}s", flush=True)
                        return True
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError("llama-server failed to become healthy within timeout")


class RandomVocalBabyL4:
    """Uniformly random over all 13 actions when no block is present; walks directly to placed blocks."""

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def select_action(self, env):
        if env.block is None:
            return int(self.rng.integers(0, N_ACTIONS_L4))
        bx, by, _, _, _ = env.block
        dx, dy = bx - env.x, by - env.y
        if abs(dx) >= abs(dy):
            return 3 if dx > 0 else 2
        return 1 if dy > 0 else 0


def _collect_rehearsal_l4(baby_cpu, m2s, obj_w, act_w, seed, n_ep=180):
    rng = np.random.default_rng(300 + seed)
    env = CompositionalVoxelWorldL4(rng, motor_to_syl=m2s, obj_words=obj_w, act_words=act_w, deaf=baby_cpu.deaf)
    for ep in range(n_ep):
        t_obj, t_act = (ep // 3) % 3, ep % 3
        env.reset(target_obj=t_obj, target_act=t_act, max_drops=2)
        delayed = (ep % 2 == 1)
        if not delayed:
            bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
            env.block = [bx, by, t_obj, t_act, 14]
        hist = [env.get_obs()]
        ep_trans = []
        for _ in range(env.max_steps):
            sc = make_seq_l4(hist)
            if env.block is None and rng.random() < 0.55:
                a = int(rng.integers(ACT_VOCAL_START, N_ACTIONS_L4))
            else:
                a = baby_cpu.act(hist, eps=0.08)
            nobs, r, d, _ = env.step(a)
            if delayed and env.step_count == 5 and env.block is None:
                env.parent_apply_action(t_obj, t_act, spoken_phrase=None)
                nobs = env.get_obs()
            hist.append(nobs)
            ep_trans.append((sc, a, r, make_seq_l4(hist), nobs, d))
            if d:
                break
        baby_cpu.store_presocial_episode(ep_trans)
    return list(baby_cpu.presocial_replay)


def build_presocial_l4_for_seed(seed, m2s, obj_w, act_w, force_retrain=False):
    assets = {}
    specs = [("wm", 1.0, False), ("deaf", 1.0, True), ("nowm", 0.0, False)]
    for mode, wm_c, deaf in specs:
        ckpt_path = os.path.join(OUT_DIR, f"level4_v2_presocial_seed{seed}_{mode}.pt")
        need_wm = (wm_c > 0.0 and not deaf)
        if (not force_retrain) and os.path.exists(ckpt_path):
            sd_cpu = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            b = LatentCompMPCBabyL4(wm_coef=wm_c, deaf=deaf, seed=seed)
            b.to_cpu()
            b.online.load_state_dict(sd_cpu)
            b.target.load_state_dict(sd_cpu)
            reh = _collect_rehearsal_l4(b, m2s, obj_w, act_w, seed=seed, n_ep=180)
            imm, v_acc, eos_acc = eval_presocial_l4(b, m2s, obj_w, act_w, n_eval=54, seed=7300 + seed, delayed=False)
            dly, _, _ = eval_presocial_l4(b, m2s, obj_w, act_w, n_eval=54, seed=8300 + seed, delayed=True)
            vocal_9_acc = round((v_acc * 8 + eos_acc) / 9.0, 1)
            if dly >= 85.0 and ((not need_wm) or vocal_9_acc >= 90.0):
                stats_d = {
                    "seed": seed,
                    "reused_ckpt": os.path.basename(ckpt_path),
                    "immediate_eval_eat_rate": imm,
                    "delayed_eval_eat_rate": dly,
                    "vocal_8syl_acc": v_acc,
                    "eos_1step_acc": eos_acc,
                    "vocal_1step_acc": vocal_9_acc,
                    "rehearsal_len": len(reh[-3600:]),
                }
                print(f"[L4 Pre-social seed={seed} {mode} REUSED] {stats_d}", flush=True)
                assets[mode] = (sd_cpu, reh[-3600:], stats_d)
                del b
                continue
            del b

        print(f"[L4 Pre-social seed={seed} {mode} TRAINING on GPU]...", flush=True)
        sd_cpu, reh, stats_d = run_presocial_l4_gpu(
            m2s, obj_w, act_w, wm_coef=wm_c, deaf=deaf, seed=seed, n_episodes=900
        )
        if stats_d["delayed_eval_eat_rate"] < 85.0 or (need_wm and stats_d["vocal_1step_acc"] < 90.0):
            print(f"[L4 Pre-social seed={seed} {mode} retrying 1200ep after {stats_d}]...", flush=True)
            sd_cpu, reh, stats_d = run_presocial_l4_gpu(
                m2s, obj_w, act_w, wm_coef=wm_c, deaf=deaf, seed=seed + 5000, n_episodes=1200
            )
        if stats_d["delayed_eval_eat_rate"] < 85.0 or (need_wm and stats_d["vocal_1step_acc"] < 90.0):
            raise RuntimeError(
                f"Pre-social gate failed for seed={seed} mode={mode}: "
                f"delayed_eat={stats_d['delayed_eval_eat_rate']}%, vocal_1step_acc={stats_d['vocal_1step_acc']}%"
            )
        torch.save(sd_cpu, ckpt_path)
        assets[mode] = (sd_cpu, reh[-3600:], stats_d)
        print(f"[L4 Pre-social seed={seed} {mode} DONE] {stats_d}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return assets


def get_l4_schedule(ep_i, n_episodes, sched_rng):
    """
    Revision 1 280-ep compositional schedule:
      - scaffold_4drop (1..105): cur_max_drops=4, cur_cql=0.0, beta_img=0.0 (<=14) then 1.8
      - prob_fade (106..210): p_1drop ramps 0.20 -> 0.85 (else max_drops=2), cur_cql=0.12,
        beta_img fades 1.8 -> 0.50, p_probe=0.10 from ep >= round(0.5625*n) (158)
      - eval_1drop (211..280): 100% 1-drop, cur_cql=0.12, beta_img=0.0 (pure Q evaluation)
    """
    p1_end = int(round(n_episodes * 0.375))
    p2_end = int(round(n_episodes * 0.75))
    probe_start = int(round(n_episodes * 0.5625))  # 158 for 280ep
    warmup_end = int(round(n_episodes * 0.05))  # 14 for 280ep

    if ep_i <= p1_end:
        phase = "scaffold_4drop"
        cur_max_drops = 4
        tau = max(0.14, 0.28 - 0.14 * ((ep_i - 1) / max(1, p1_end - 1)))
        beta_img = 0.0 if ep_i <= warmup_end else 1.8
    elif ep_i <= p2_end:
        phase = "prob_fade"
        prog = (ep_i - p1_end - 1) / max(1, p2_end - p1_end - 1)
        p_1drop = 0.20 + 0.65 * prog
        cur_max_drops = 1 if float(sched_rng.random()) < p_1drop else 2
        tau = max(0.07, 0.14 - 0.07 * prog)
        beta_img = 1.8 - 1.3 * prog  # 1.8 -> 0.50
    else:
        phase = "eval_1drop"
        cur_max_drops = 1
        prog = (ep_i - p2_end - 1) / max(1, n_episodes - p2_end - 1)
        tau = max(0.035, 0.06 - 0.025 * prog)
        beta_img = 0.0

    cur_cql = 0.0 if phase == "scaffold_4drop" else 0.12
    p_probe = 0.10 if (probe_start <= ep_i <= p2_end) else 0.0
    return phase, cur_max_drops, tau, beta_img, p_probe, cur_cql


def summarize_l4_slice(episodes, obj_words, act_words):
    n = len(episodes)
    if n == 0:
        return {"n": 0}
    exact_cnt = sum(1 for e in episodes if e["exact_phrase"])
    obj_w_cnt = sum(1 for e in episodes if e["obj_word_match"])
    act_w_cnt = sum(1 for e in episodes if e["act_word_match"])
    hit_both_cnt = sum(1 for e in episodes if e["first_hit_both"])
    hit_obj_cnt = sum(1 for e in episodes if e["first_hit_obj"])
    hit_act_cnt = sum(1 for e in episodes if e["first_hit_act"])
    cured_cnt = sum(1 for e in episodes if e["cured"])

    all_drops = [d for e in episodes for d in e["drops"]]
    exp_cnt = sum(1 for d in all_drops if d.get("outcome") == "expired")

    len_stats = {}
    for L in (2, 3, 4):
        sub = [e for e in episodes if e["target_len"] == L]
        if sub:
            len_stats[f"len{L}_n"] = len(sub)
            len_stats[f"len{L}_exact_rate"] = round(100.0 * sum(1 for e in sub if e["exact_phrase"]) / len(sub), 1)
            len_stats[f"len{L}_hit_both_rate"] = round(100.0 * sum(1 for e in sub if e["first_hit_both"]) / len(sub), 1)

    binom_exact_p = float(stats.binomtest(exact_cnt, n, p=1.0 / 4680.0, alternative="greater").pvalue)
    binom_hit_p = float(stats.binomtest(hit_both_cnt, n, p=1.0 / 9.0, alternative="greater").pvalue)

    return {
        "n": n,
        "exact_phrase_count": exact_cnt,
        "exact_phrase_rate": round(100.0 * exact_cnt / n, 1),
        "exact_phrase_binom_p": round(binom_exact_p, 8),
        "obj_word_count": obj_w_cnt,
        "obj_word_rate": round(100.0 * obj_w_cnt / n, 1),
        "act_word_count": act_w_cnt,
        "act_word_rate": round(100.0 * act_w_cnt / n, 1),
        "first_hit_both_count": hit_both_cnt,
        "first_hit_both_rate": round(100.0 * hit_both_cnt / n, 1),
        "first_hit_both_binom_p": round(binom_hit_p, 8),
        "first_hit_obj_rate": round(100.0 * hit_obj_cnt / n, 1),
        "first_hit_act_rate": round(100.0 * hit_act_cnt / n, 1),
        "cured_count": cured_cnt,
        "cured_rate": round(100.0 * cured_cnt / n, 1),
        "expired_pct": round(100.0 * exp_cnt / max(1, len(all_drops)), 1),
        **len_stats,
    }


def run_l4_training(cond_name, baby_mode, window_len, srv, seen7_seq, presocial_assets, m2s, obj_w, act_w, seed, save_ckpt=True):
    n_episodes = len(seen7_seq)
    print(f"\n=== [L4-Train seed={seed} P2_win{window_len}] {cond_name} (mode={baby_mode}, n={n_episodes}) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(310000 + seed * 67 + int(window_len) * 11)
    sched_rng = np.random.default_rng(320000 + seed * 71)
    deaf_flag = (baby_mode == "deaf")
    env = CompositionalVoxelWorldL4(rng, motor_to_syl=m2s, obj_words=obj_w, act_words=act_w, deaf=deaf_flag)
    caregiver = UnstructuredWindowCaregiverL4(srv, obj_words=obj_w, act_words=act_w, window_len=window_len)

    if baby_mode in ("wm", "deaf", "nowm"):
        wm_c = 0.0 if baby_mode == "nowm" else 1.0
        baby = LatentCompMPCBabyL4(
            wm_coef=wm_c, deaf=deaf_flag, seed=seed, lr=7e-4, gamma=0.88,
            soc_cap=900, prefix_drop_p=0.30, cql_alpha=0.12, cql_tau=0.5,
        )
        sd_cpu, pre_buf, pre_stats = presocial_assets[baby_mode]
        baby.load_presocial_checkpoint(sd_cpu, pre_buf)
        print(
            f"  [CleanRehearsal-L4] eat={len(baby.presocial_replay)} "
            f"vocal_wm={len(baby.wm_vocal_replay)} (of {len(pre_buf)}).",
            flush=True,
        )
    else:
        baby = RandomVocalBabyL4(seed=seed)
        pre_stats = None

    episodes = []
    for ep_i in range(1, n_episodes + 1):
        t_obj, t_act = seen7_seq[ep_i - 1]
        phase, cur_max_drops, tau, beta_img, p_probe, cur_cql = get_l4_schedule(ep_i, n_episodes, sched_rng)
        use_pureq_probe = (p_probe > 0.0 and rng.random() < p_probe)
        obs = env.reset(target_obj=t_obj, target_act=t_act, max_drops=cur_max_drops)
        hist = [obs]
        ep_trans = []
        ep_history_text = []
        drops = []
        tried_pairs = []
        first_utt = None

        while not env.done:
            blk_pres = (env.block is not None)
            if baby_mode in ("wm", "deaf", "nowm"):
                seq_c = make_seq_l4(hist)
                if blk_pres:
                    act = baby.act(hist, eps=0.04)
                elif use_pureq_probe or beta_img <= 0.0:
                    act = baby.act_pure_q(hist, tau=max(0.05, tau))
                else:
                    act = baby.act_mpc_beam_varlen(hist, tau=tau, beta_img=beta_img, beam_width=5, frozen_eval=False)
            else:
                act = baby.select_action(env)

            nobs, rew, done, info = env.step(act)
            if info.get("eat_outcome") in ("correct", "wrong", "expired") and drops:
                drops[-1]["outcome"] = info["eat_outcome"]

            if not env.done and env.block is None and len(drops) < env.max_drops_per_ep and env.should_query_parent():
                cur_utt_t = env.get_current_utterance()
                cur_utt_str = phrase_tuple_to_str(cur_utt_t)
                obs_text = env.build_parent_observation(last_n=6)
                if first_utt is None:
                    first_utt = cur_utt_t
                p_obj, p_act, p_reason = caregiver.decide_action(
                    obs_text, cur_utt_str, ep_history_text, tried_pairs, max_drops=cur_max_drops, rng=rng
                )
                if p_obj is not None and p_act is not None:
                    ep_history_text.append(
                        f"t={env.step_count} 発声:[{cur_utt_str}] -> 親:{OBJ_NAMES_JA[p_obj]}/{PROC_NAMES_JA[p_act]}({p_reason})"
                    )
                    spoken_phr = obj_w[p_obj] + act_w[p_act]
                    env.parent_apply_action(p_obj, p_act, spoken_phrase=spoken_phr)
                    drops.append({"t": env.step_count, "obj": p_obj, "act": p_act, "reason": p_reason, "outcome": "pending"})
                    tried_pairs.append((p_obj, p_act))
                    nobs = env.get_obs()
                else:
                    ep_history_text.append(f"t={env.step_count} 発声:[{cur_utt_str}] -> 親:wait({p_reason})")
                    env.reset_turn_utterance()

            hist.append(nobs)
            if baby_mode in ("wm", "deaf", "nowm"):
                ep_trans.append((seq_c, act, rew, make_seq_l4(hist), nobs, done))

        if baby_mode in ("wm", "deaf", "nowm"):
            baby.store_social_episode(ep_trans)
            for _ in range(12):
                baby.train_step(batch_size=64, use_social=True, cql_alpha_override=cur_cql)
            if ep_i % 6 == 0:
                baby.sync_target()

        cured = bool(env.survived)
        first_utt_str = phrase_tuple_to_str(first_utt)
        caregiver.record_episode(first_utt_str, drops, ep_i=ep_i, cured=cured)

        tgt_phr = tuple(obj_w[t_obj] + act_w[t_act])
        parsed = parse_phrase_to_pair(first_utt, obj_w, act_w)
        obj_w_match = bool(
            (parsed is not None and parsed[0] == t_obj)
            or (first_utt is not None and tuple(first_utt[: len(obj_w[t_obj])]) == tuple(obj_w[t_obj]))
        )
        act_w_match = bool(
            (parsed is not None and parsed[1] == t_act)
            or (first_utt is not None and tuple(first_utt[-len(act_w[t_act]) :]) == tuple(act_w[t_act]))
        )
        episodes.append({
            "ep": ep_i,
            "phase": phase,
            "probe_pureq": bool(use_pureq_probe),
            "target_obj": int(t_obj),
            "target_act": int(t_act),
            "target_len": len(tgt_phr),
            "target_phrase": phrase_tuple_to_str(tgt_phr),
            "first_utt": first_utt_str,
            "exact_phrase": bool(first_utt == tgt_phr),
            "obj_word_match": obj_w_match,
            "act_word_match": act_w_match,
            "first_hit_both": bool(drops and drops[0]["obj"] == t_obj and drops[0]["act"] == t_act),
            "first_hit_obj": bool(drops and drops[0]["obj"] == t_obj),
            "first_hit_act": bool(drops and drops[0]["act"] == t_act),
            "cured": cured,
            "steps": env.step_count,
            "drops": drops,
        })
        if ep_i % 35 == 0 or ep_i == n_episodes:
            w = min(35, len(episodes))
            rec = episodes[-w:]
            ar_info = ""
            if baby_mode == "wm" and baby is not None:
                buckets = baby._get_rec_audio_buckets()
                n_b = len(buckets)
                if n_b >= 4:
                    ar_ce = baby._eval_ar_buckets_ce(baby.online.ar_audio_head, buckets)
                    if ar_ce > 0.15:
                        ar_ce, _ = baby.consolidate_ar_audio_head(n_steps=360, n_candidates=2)
                    ar_info = f" | ar_b={n_b} ar_ce={ar_ce:.3f}"
                else:
                    ar_info = f" | ar_b={n_b}"
            print(
                f"  [s={seed} P2_w{window_len} {cond_name} ep={ep_i}/{n_episodes} ({phase}, beta={beta_img:.2f}) {time.time()-t0:.1f}s] "
                f"ExactPhr={sum(e['exact_phrase'] for e in rec)}/{w} | 1stHit={sum(e['first_hit_both'] for e in rec)}/{w} | cured={sum(e['cured'] for e in rec)}/{w}{ar_info}",
                flush=True,
            )

    ckpt_path = None
    post_v9 = None
    post_rec_len = None
    if baby_mode in ("wm", "deaf", "nowm"):
        _, post_v8, post_eos = eval_presocial_l4(baby, m2s, obj_w, act_w, n_eval=27, seed=9800 + seed, delayed=True)
        post_v9 = round((post_v8 * 8 + post_eos) / 9.0, 1)
        post_rec_len = len(baby.rec_audio_replay)
        print(
            f"  [PostTrain-L4 {cond_name}] vocal_wm_9_acc={post_v9}% "
            f"(8syl={post_v8}%, eos={post_eos}%) rec_audio_len={post_rec_len}",
            flush=True,
        )
    if save_ckpt and baby_mode in ("wm", "deaf", "nowm"):
        ckpt_path = os.path.join(OUT_DIR, f"level4_v3_final_seed{seed}_w{window_len}_{cond_name}.pt")
        torch.save({
            "online": {k: v.detach().cpu().clone() for k, v in baby.online.state_dict().items()},
            "motor_to_syl": m2s,
            "obj_words": obj_w,
            "act_words": act_w,
            "window_len": window_len,
            "raw_window": list(caregiver.raw_window),
        }, ckpt_path)

    p1_eps = [e for e in episodes if e["phase"] == "scaffold_4drop"]
    p2_eps = [e for e in episodes if e["phase"] == "prob_fade"]
    p3_eps = [e for e in episodes if e["phase"] == "eval_1drop"]
    return {
        "seed": seed,
        "condition": cond_name,
        "window_len": window_len,
        "baby_mode": baby_mode,
        "obj_words": [phrase_tuple_to_str(w) for w in obj_w],
        "act_words": [phrase_tuple_to_str(w) for w in act_w],
        "ckpt_path": os.path.basename(ckpt_path) if ckpt_path else None,
        "elapsed_s": round(time.time() - t0, 1),
        "presocial_dev": pre_stats,
        "post_vocal_wm_9_acc": post_v9,
        "post_rec_audio_len": post_rec_len,
        "parent_total_calls": caregiver.total_calls,
        "parent_parse_failures": caregiver.parse_failures,
        "overall": summarize_l4_slice(episodes, obj_w, act_w),
        "scaffold_phase": summarize_l4_slice(p1_eps, obj_w, act_w) if p1_eps else {},
        "prob_fade_phase": summarize_l4_slice(p2_eps, obj_w, act_w) if p2_eps else {},
        "eval_1drop_phase": summarize_l4_slice(p3_eps, obj_w, act_w) if p3_eps else {},
        "episodes": episodes,
    }


def _load_frozen_l4(ckpt_path, baby_mode, deaf_flag, window_len, srv, seed):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    wm_c = 0.0 if baby_mode == "nowm" else 1.0
    baby = LatentCompMPCBabyL4(wm_coef=wm_c, deaf=deaf_flag, seed=seed)
    baby.to_cpu()
    baby.online.load_state_dict(ck["online"])
    baby.target.load_state_dict(ck["online"])
    baby.online.eval()
    cg = UnstructuredWindowCaregiverL4(srv, obj_words=ck["obj_words"], act_words=ck["act_words"], window_len=window_len)
    for ln in ck.get("raw_window", []):
        cg.raw_window.append(ln)
    return baby, cg, list(ck["motor_to_syl"]), [tuple(w) for w in ck["obj_words"]], [tuple(w) for w in ck["act_words"]]


def run_frozen_l4_eval(eval_name, ckpt_cond, baby_mode, window_len, use_mpc, srv, pairs_seq, m2s, obj_w, act_w, seed, split_tag):
    t0 = time.time()
    n_ep = len(pairs_seq)
    rng = np.random.default_rng(350000 + seed * 83 + (1 if use_mpc else 0) + (10 if split_tag == "Holdout2" else 0))
    deaf_flag = (baby_mode == "deaf")
    if ckpt_cond is not None:
        ckpt_path = os.path.join(OUT_DIR, f"level4_v3_final_seed{seed}_w{window_len}_{ckpt_cond}.pt")
        baby, cg, m2s_ck, obj_w, act_w = _load_frozen_l4(ckpt_path, baby_mode, deaf_flag, window_len, srv, seed)
    else:
        baby = RandomVocalBabyL4(seed=seed + 900)
        cg = UnstructuredWindowCaregiverL4(srv, obj_words=obj_w, act_words=act_w, window_len=window_len)
        m2s_ck = m2s

    env = CompositionalVoxelWorldL4(rng, motor_to_syl=m2s_ck, obj_words=obj_w, act_words=act_w, deaf=deaf_flag)
    episodes = []
    for ep_i, (t_obj, t_act) in enumerate(pairs_seq, start=1):
        obs = env.reset(target_obj=t_obj, target_act=t_act, max_drops=1)
        hist = [obs]
        ep_history_text = []
        drops = []
        first_utt = None

        while not env.done:
            blk_pres = (env.block is not None)
            if ckpt_cond is not None:
                if blk_pres:
                    act = baby.act(hist, eps=0.02)
                elif use_mpc:
                    act = baby.act_mpc_beam_varlen(hist, tau=0.04, beta_img=1.6, beam_width=5, frozen_eval=True)
                else:
                    act = baby.act_pure_q(hist, tau=0.04)
            else:
                act = baby.select_action(env)

            nobs, _, _, info = env.step(act)
            if info.get("eat_outcome") in ("correct", "wrong", "expired") and drops:
                drops[-1]["outcome"] = info["eat_outcome"]

            if not env.done and env.block is None and len(drops) < env.max_drops_per_ep and env.should_query_parent():
                cur_utt_t = env.get_current_utterance()
                cur_utt_str = phrase_tuple_to_str(cur_utt_t)
                obs_text = env.build_parent_observation(last_n=6)
                if first_utt is None:
                    first_utt = cur_utt_t
                p_obj, p_act, p_reason = cg.decide_action(obs_text, cur_utt_str, ep_history_text, [], max_drops=1, rng=rng)
                if p_obj is not None and p_act is not None:
                    ep_history_text.append(f"t={env.step_count} 発声:[{cur_utt_str}] -> {OBJ_NAMES_JA[p_obj]}/{PROC_NAMES_JA[p_act]}")
                    env.parent_apply_action(p_obj, p_act, spoken_phrase=(obj_w[p_obj] + act_w[p_act]))
                    drops.append({"t": env.step_count, "obj": p_obj, "act": p_act, "reason": p_reason, "outcome": "pending"})
                    nobs = env.get_obs()
                else:
                    env.reset_turn_utterance()
            hist.append(nobs)

        tgt_phr = tuple(obj_w[t_obj] + act_w[t_act])
        parsed = parse_phrase_to_pair(first_utt, obj_w, act_w)
        obj_w_match = bool(
            (parsed is not None and parsed[0] == t_obj)
            or (first_utt is not None and tuple(first_utt[: len(obj_w[t_obj])]) == tuple(obj_w[t_obj]))
        )
        act_w_match = bool(
            (parsed is not None and parsed[1] == t_act)
            or (first_utt is not None and tuple(first_utt[-len(act_w[t_act]) :]) == tuple(act_w[t_act]))
        )
        episodes.append({
            "ep": ep_i,
            "target_obj": int(t_obj),
            "target_act": int(t_act),
            "target_len": len(tgt_phr),
            "target_phrase": phrase_tuple_to_str(tgt_phr),
            "first_utt": phrase_tuple_to_str(first_utt),
            "exact_phrase": bool(first_utt == tgt_phr),
            "obj_word_match": obj_w_match,
            "act_word_match": act_w_match,
            "first_hit_both": bool(drops and drops[0]["obj"] == t_obj and drops[0]["act"] == t_act),
            "first_hit_obj": bool(drops and drops[0]["obj"] == t_obj),
            "first_hit_act": bool(drops and drops[0]["act"] == t_act),
            "cured": bool(env.survived),
            "drops": drops,
        })

    summ = summarize_l4_slice(episodes, obj_w, act_w)
    print(
        f"  -> [L4-Frozen {split_tag} seed={seed} w{window_len} {eval_name}] "
        f"ExactPhr={summ['exact_phrase_rate']}% (Obj={summ['obj_word_rate']}%, Act={summ['act_word_rate']}%) | "
        f"1stHit={summ['first_hit_both_rate']}% | cured={summ['cured_rate']}% | PF={cg.parse_failures}/{cg.total_calls} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return {
        "seed": seed,
        "eval_name": eval_name,
        "split": split_tag,
        "window_len": window_len,
        "baby_mode": baby_mode,
        "use_mpc": bool(use_mpc),
        "elapsed_s": round(time.time() - t0, 1),
        "parent_total_calls": cg.total_calls,
        "parent_parse_failures": cg.parse_failures,
        "summary": summ,
        "episodes": episodes,
    }


def _agg_train_group(by_seed, cond_names):
    out = {}
    for cn in cond_names:
        out[cn] = {}
        for ph in ("overall", "prob_fade_phase", "eval_1drop_phase"):
            items = [by_seed[sk][cn][ph] for sk in by_seed if cn in by_seed[sk] and ph in by_seed[sk][cn] and by_seed[sk][cn][ph].get("n", 0) > 0]
            if not items:
                continue
            n_tot = sum(x["n"] for x in items)
            ex_cnt = sum(x["exact_phrase_count"] for x in items)
            hit_cnt = sum(x["first_hit_both_count"] for x in items)
            cur_cnt = sum(x["cured_count"] for x in items)
            out[cn][ph] = {
                "n": n_tot,
                "exact_phrase_count": ex_cnt,
                "exact_phrase_rate": round(100.0 * ex_cnt / n_tot, 1),
                "exact_phrase_binom_p": round(float(stats.binomtest(ex_cnt, n_tot, p=1.0 / 4680.0, alternative="greater").pvalue), 8),
                "first_hit_both_count": hit_cnt,
                "first_hit_both_rate": round(100.0 * hit_cnt / n_tot, 1),
                "first_hit_both_binom_p": round(float(stats.binomtest(hit_cnt, n_tot, p=1.0 / 9.0, alternative="greater").pvalue), 8),
                "cured_rate": round(100.0 * cur_cnt / n_tot, 1),
                "seed_exact_rates": [x["exact_phrase_rate"] for x in items],
                "seed_hit_rates": [x["first_hit_both_rate"] for x in items],
            }
    return out


def _agg_frozen_group(by_seed, eval_names):
    out = {}
    for en in eval_names:
        items = [by_seed[sk][en]["summary"] for sk in by_seed if en in by_seed[sk]]
        if not items:
            continue
        n_tot = sum(x["n"] for x in items)
        ex_cnt = sum(x["exact_phrase_count"] for x in items)
        obj_cnt = sum(x["obj_word_count"] for x in items)
        act_cnt = sum(x["act_word_count"] for x in items)
        hit_cnt = sum(x["first_hit_both_count"] for x in items)
        cur_cnt = sum(x["cured_count"] for x in items)
        res_d = {
            "n": n_tot,
            "exact_phrase_count": ex_cnt,
            "exact_phrase_rate": round(100.0 * ex_cnt / n_tot, 1),
            "exact_phrase_binom_p": round(float(stats.binomtest(ex_cnt, n_tot, p=1.0 / 4680.0, alternative="greater").pvalue), 8),
            "obj_word_rate": round(100.0 * obj_cnt / n_tot, 1),
            "act_word_rate": round(100.0 * act_cnt / n_tot, 1),
            "first_hit_both_count": hit_cnt,
            "first_hit_both_rate": round(100.0 * hit_cnt / n_tot, 1),
            "first_hit_both_binom_p": round(float(stats.binomtest(hit_cnt, n_tot, p=1.0 / 9.0, alternative="greater").pvalue), 8),
            "cured_count": cur_cnt,
            "cured_rate": round(100.0 * cur_cnt / n_tot, 1),
            "seed_exact_rates": [x["exact_phrase_rate"] for x in items],
            "seed_hit_rates": [x["first_hit_both_rate"] for x in items],
            "seed_cured_rates": [x["cured_rate"] for x in items],
        }
        for L in (2, 3, 4):
            sub_ns = [x.get(f"len{L}_n", 0) for x in items]
            if sum(sub_ns) > 0:
                res_d[f"len{L}_n"] = sum(sub_ns)
                res_d[f"len{L}_exact_rate"] = round(
                    sum(x.get(f"len{L}_exact_rate", 0.0) * x.get(f"len{L}_n", 0) for x in items) / sum(sub_ns), 1
                )
        out[en] = res_d
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "exp1", "exp2"], required=True)
    parser.add_argument("--seeds", type=str, default="42,1024,2027")
    parser.add_argument("--episodes", type=int, default=280)
    parser.add_argument("--seen_eval_episodes", type=int, default=28)
    parser.add_argument("--holdout_eval_episodes", type=int, default=36)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            print("[SYS] Windows sleep inhibition enabled for Level 4 run.", flush=True)
        except Exception:
            pass

    out_data = {
        "meta": {"mode": args.mode, "seeds": seeds, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")},
        "train_by_seed": {},
        "seen7_frozen_by_seed": {},
        "holdout2_frozen_by_seed": {},
    }
    if args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        out_data["train_by_seed"] = loaded.get("train_by_seed", {})
        out_data["seen7_frozen_by_seed"] = loaded.get("seen7_frozen_by_seed", {})
        out_data["holdout2_frozen_by_seed"] = loaded.get("holdout2_frozen_by_seed", {})
        print(f"[RESUME] Loaded existing Level 4 progress from {args.out}", flush=True)

    srv = None
    t_all = time.time()
    try:
        active_seeds = [seeds[0]] if args.mode == "pilot" else seeds
        presocial_by_seed = {}
        for s in active_seeds:
            m2s, obj_w, act_w = get_seed_l4_config(s)
            presocial_by_seed[s] = build_presocial_l4_for_seed(s, m2s, obj_w, act_w)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        win_len = 12 if args.mode == "exp2" else 24
        prefix = "P2_win12__" if args.mode == "exp2" else ""

        for s in active_seeds:
            sk = str(s)
            out_data["train_by_seed"].setdefault(sk, {})
            out_data["seen7_frozen_by_seed"].setdefault(sk, {})
            out_data["holdout2_frozen_by_seed"].setdefault(sk, {})

            m2s, obj_w, act_w = get_seed_l4_config(s)
            seen7, holdout2 = split_seen7_holdout2(obj_w, act_w)
            seen7_train_seq = build_balanced_pair_seq_l4(seen7, n_episodes=args.episodes, seed=90000 + s * 29)
            seen7_eval_seq = build_balanced_pair_seq_l4(seen7, n_episodes=args.seen_eval_episodes, seed=95000 + s * 31)
            holdout2_eval_seq = build_balanced_pair_seq_l4(holdout2, n_episodes=args.holdout_eval_episodes, seed=97000 + s * 37)

            if args.mode in ("pilot", "exp1"):
                train_tasks = [
                    ("Cond1_CompMPC", "wm"),
                    ("Cond3_Deaf", "deaf"),
                    ("Cond4_NoWM", "nowm"),
                    ("Cond2_Random", "random"),
                ]
                frozen_specs = [
                    ("Cond1_MPC", "Cond1_CompMPC", "wm", True),
                    ("Cond1_PureQ", "Cond1_CompMPC", "wm", False),
                    ("Cond3_Deaf", "Cond3_Deaf", "deaf", False),
                    ("Cond4_NoWM", "Cond4_NoWM", "nowm", False),
                    ("Cond2_Random", None, "random", False),
                ]
            else:  # exp2: P2_win12 boundary ablation
                train_tasks = [
                    (f"{prefix}Cond1_CompMPC", "wm"),
                    (f"{prefix}Cond3_Deaf", "deaf"),
                    (f"{prefix}Cond4_NoWM", "nowm"),
                ]
                frozen_specs = [
                    (f"{prefix}Cond1_MPC", f"{prefix}Cond1_CompMPC", "wm", True),
                    (f"{prefix}Cond1_PureQ", f"{prefix}Cond1_CompMPC", "wm", False),
                    (f"{prefix}Cond3_Deaf", f"{prefix}Cond3_Deaf", "deaf", False),
                    (f"{prefix}Cond4_NoWM", f"{prefix}Cond4_NoWM", "nowm", False),
                ]

            pending_tr = [t for t in train_tasks if t[0] not in out_data["train_by_seed"][sk]]
            pending_s7 = [t for t in frozen_specs if t[0] not in out_data["seen7_frozen_by_seed"][sk]]
            pending_h2 = [t for t in frozen_specs if t[0] not in out_data["holdout2_frozen_by_seed"][sk]]
            if not pending_tr and not pending_s7 and not pending_h2:
                continue

            if srv is not None:
                srv.stop()
                time.sleep(2.0)
            srv = LlamaServerManagerL4()
            srv.start()

            for cond_name, bm in pending_tr:
                res = run_l4_training(
                    cond_name, bm, win_len, srv, seen7_train_seq, presocial_by_seed[s], m2s, obj_w, act_w, seed=s, save_ckpt=True
                )
                out_data["train_by_seed"][sk][cond_name] = res
                save_json_atomic(args.out, out_data)

            for ev_name, ck_name, bm, use_mpc in pending_s7:
                res_s7 = run_frozen_l4_eval(
                    ev_name, ck_name, bm, win_len, use_mpc, srv, seen7_eval_seq, m2s, obj_w, act_w, seed=s, split_tag="Seen7"
                )
                out_data["seen7_frozen_by_seed"][sk][ev_name] = res_s7
                save_json_atomic(args.out, out_data)

            for ev_name, ck_name, bm, use_mpc in pending_h2:
                res_h2 = run_frozen_l4_eval(
                    ev_name, ck_name, bm, win_len, use_mpc, srv, holdout2_eval_seq, m2s, obj_w, act_w, seed=s, split_tag="Holdout2"
                )
                out_data["holdout2_frozen_by_seed"][sk][ev_name] = res_h2
                save_json_atomic(args.out, out_data)

        tr_conds = sorted({k for sd in out_data["train_by_seed"].values() for k in sd.keys()})
        fr_conds = sorted({k for sd in out_data["holdout2_frozen_by_seed"].values() for k in sd.keys()})
        out_data["aggregate_train"] = _agg_train_group(out_data["train_by_seed"], tr_conds)
        out_data["aggregate_seen7_frozen"] = _agg_frozen_group(out_data["seen7_frozen_by_seed"], fr_conds)
        out_data["aggregate_holdout2_frozen"] = _agg_frozen_group(out_data["holdout2_frozen_by_seed"], fr_conds)
        out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
        out_data["meta"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_json_atomic(args.out, out_data)

        calls = (
            sum(c["parent_total_calls"] for sd in out_data["train_by_seed"].values() for c in sd.values())
            + sum(c["parent_total_calls"] for sd in out_data["seen7_frozen_by_seed"].values() for c in sd.values())
            + sum(c["parent_total_calls"] for sd in out_data["holdout2_frozen_by_seed"].values() for c in sd.values())
        )
        fails = (
            sum(c["parent_parse_failures"] for sd in out_data["train_by_seed"].values() for c in sd.values())
            + sum(c["parent_parse_failures"] for sd in out_data["seen7_frozen_by_seed"].values() for c in sd.values())
            + sum(c["parent_parse_failures"] for sd in out_data["holdout2_frozen_by_seed"].values() for c in sd.values())
        )
        print(f"\n=== LEVEL 4 SUMMARY (Total ParseFail: {fails}/{calls}) ===", flush=True)
        for cn, d_t in out_data["aggregate_train"].items():
            ev = d_t.get("eval_1drop_phase", d_t.get("overall", {}))
            print(f"  [Train eval_1drop] {cn:20s}: ExactPhr={ev.get('exact_phrase_rate')}% (p={ev.get('exact_phrase_binom_p')}) 1stHit={ev.get('first_hit_both_rate')}% cured={ev.get('cured_rate')}%", flush=True)
        for cn, d_s in out_data["aggregate_seen7_frozen"].items():
            print(f"  [Frozen Seen7]     {cn:20s}: ExactPhr={d_s['exact_phrase_rate']}% (Obj={d_s['obj_word_rate']}%, Act={d_s['act_word_rate']}%) 1stHit={d_s['first_hit_both_rate']}% cured={d_s['cured_rate']}%", flush=True)
        for cn, d_h in out_data["aggregate_holdout2_frozen"].items():
            print(f"  [Frozen Holdout2]  {cn:20s}: ExactPhr={d_h['exact_phrase_rate']}% (p={d_h['exact_phrase_binom_p']}) (Obj={d_h['obj_word_rate']}%, Act={d_h['act_word_rate']}%) 1stHit={d_h['first_hit_both_rate']}% (p={d_h['first_hit_both_binom_p']}) cured={d_h['cured_rate']}%", flush=True)
    finally:
        if srv is not None:
            try:
                srv.stop()
                print("  [LLM-L4] Gemma-4-E4B-it server stopped (VRAM freed).", flush=True)
            except Exception:
                pass
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass


if __name__ == "__main__":
    main()
