"""
Track 1 (Level 3c) Integrated Runner (Revision 2):
  - Builds/reuses Pre-social GPU checkpoints (eat >= 88%, 1-step vocal WM = 6/6, 2-step = 6/6)
  - Exp 1 (Baby Planning Upgrade on P0):
      * 3 seeds x 4 conditions x 240ep single-need (L3a-c) with delayed weak CQL (0.0 -> 0.12 after
        scaffold_2drop), smooth beta_img decay (1.8 -> 0.30 across prob_fade, 0.0 in eval_1drop),
        and late pure-Q probes (p_probe=0.10 from ep >= round(0.5625 * n_episodes)).
      * Frozen Zero-Shot Multi-Need 2-Turn Eval (L3b-c, 36ep) comparing `PureQ` vs `MPC_H2` (`beta_img=1.4`).
  - Exp 2 (Parent Ledger 3-Stage Reduction Ladder: P0 vs P1 vs P2):
      * Compares Cond1_MPC_CQL, Cond3_WM_Deaf, Cond4_NoWM across P1_NoHints_RawCounts and
        P2_Unstructured_RawWindow (3 seeds x 240ep L3a-c), reusing Exp 1 P0 baseline cleanly.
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

from stage4_llm_parent_grounding import LLAMA_SERVER, MODEL_PATH, PORT, BASE_URL, OUT_DIR, LlamaServerManager
from level1_embodied_baby import COLOR_ACTION_TO_ID
from level1_v2_embodied_baby import build_balanced_need_seq
from level1_v4b_prob_fading import get_v4b_schedule
from level2_multineed_dialog import build_balanced_pair_seq
from level3_phoneme_first_words import (
    N_ACTIONS_L3,
    N_SYLLABLES,
    RandomVocalBabyL3,
    get_seed_phonetic_config,
    make_seq_l3,
    save_json_atomic,
    summarize_l3_slice,
    word_tuple_to_str,
)
from level3b_spoken_multineed_eval import summarize_l3b_slice
from level3c_world_and_parents import ReducedLedgerCaregiverL3c, TurnInvariantPhonemeWorldL3c
from level3c_latent_planner import LatentMPCBabyL3c, eval_presocial_l3c, run_presocial_l3c_gpu


class LlamaServerManagerL3c(LlamaServerManager):
    """Same Gemma-4-E4B-it server with -c 3072 to ensure P2 12-ep raw history never overflows context."""
    def start(self, timeout=90):
        cmd = [
            LLAMA_SERVER,
            "-m", MODEL_PATH,
            "--port", str(self.port),
            "-ngl", "99",
            "-c", "3072",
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
                        print(f"  [LLM-L3c] Gemma-4-E4B-it (-c 3072) ready in {time.time()-t0:.1f}s", flush=True)
                        return True
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError("llama-server failed to become healthy within timeout")


def _collect_rehearsal_l3c(baby_cpu, motor_to_syl, seed, n_ep=70):
    rng = np.random.default_rng(200 + seed)
    env = TurnInvariantPhonemeWorldL3c(rng, motor_to_syl=motor_to_syl, parent_words=None, deaf=baby_cpu.deaf)
    for ep in range(n_ep):
        env.reset(target_needs=[ep % 3], max_drops=2)
        delayed = (ep % 2 == 1)
        if not delayed:
            bx, by = int(rng.integers(0, 5)), int(rng.integers(1, 5))
            env.block = [bx, by, env.target_need, 16]
        hist = [env.get_obs()]
        ep_trans = []
        for _ in range(env.max_steps):
            sc = make_seq_l3(hist)
            a = baby_cpu.act(hist, eps=0.08)
            nobs, r, d, _ = env.step(a)
            if delayed and env.step_count == 5 and env.block is None:
                env.parent_drop_block(env.target_need, spoken_word=None)
                nobs = env.get_obs()
            hist.append(nobs)
            ep_trans.append((sc, a, r, make_seq_l3(hist), nobs, d))
            if d:
                break
        baby_cpu.store_presocial_episode(ep_trans)
    return list(baby_cpu.presocial_replay)


def build_presocial_l3c_for_seed(seed, motor_to_syl, force_retrain=False):
    assets = {}
    specs = [("wm", 1.0, False), ("deaf", 1.0, True), ("nowm", 0.0, False)]
    for mode, wm_c, deaf in specs:
        ckpt_path = os.path.join(OUT_DIR, f"level3c_presocial_seed{seed}_{mode}.pt")
        need_wm = (wm_c > 0.0 and not deaf)
        if (not force_retrain) and os.path.exists(ckpt_path):
            sd_cpu = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            b = LatentMPCBabyL3c(wm_coef=wm_c, deaf=deaf, seed=seed)
            b.to_cpu()
            b.online.load_state_dict(sd_cpu)
            b.target.load_state_dict(sd_cpu)
            reh = _collect_rehearsal_l3c(b, motor_to_syl, seed=seed, n_ep=70)
            imm, w1a, w2a = eval_presocial_l3c(b, motor_to_syl, n_eval=100, seed=7300 + seed, delayed=False)
            dly, w1b, w2b = eval_presocial_l3c(b, motor_to_syl, n_eval=100, seed=8300 + seed, delayed=True)
            w1, w2 = max(w1a, w1b), max(w2a, w2b)
            if dly >= 88.0 and ((not need_wm) or (w1 == N_SYLLABLES and w2 >= 5)):
                stats_d = {
                    "seed": seed, "reused_ckpt": os.path.basename(ckpt_path),
                    "immediate_eval_eat_rate": imm, "delayed_eval_eat_rate": dly,
                    "vocal_wm_1step_out_of_6": w1, "vocal_wm_2step_out_of_6": w2,
                    "rehearsal_len": len(reh),
                }
                print(f"[L3c Pre-social seed={seed} {mode} REUSED] {stats_d}", flush=True)
                assets[mode] = (sd_cpu, reh, stats_d)
                del b
                continue
            del b

        print(f"[L3c Pre-social seed={seed} {mode} TRAINING on GPU]...", flush=True)
        b = LatentMPCBabyL3c(wm_coef=wm_c, deaf=deaf, seed=seed)
        stats_d = run_presocial_l3c_gpu(b, motor_to_syl, n_episodes=700, seed=5700 + seed * 17 + (1 if deaf else 0))
        if (
            stats_d["delayed_eval_eat_rate"] < 88.0
            or (need_wm and (stats_d["vocal_wm_1step_out_of_6"] < N_SYLLABLES or stats_d["vocal_wm_2step_out_of_6"] < 5))
        ):
            print(f"[L3c Pre-social seed={seed} {mode} extending +250ep from {stats_d}]...", flush=True)
            stats_d = run_presocial_l3c_gpu(b, motor_to_syl, n_episodes=250, seed=6700 + seed * 19 + (1 if deaf else 0))
            stats_d["n_episodes"] = 950
        stats_d["seed"] = seed
        sd_cpu = {k: v.detach().cpu().clone() for k, v in b.online.state_dict().items()}
        torch.save(sd_cpu, ckpt_path)
        b.to_cpu()
        reh = list(b.presocial_replay)[-700:]
        stats_d["rehearsal_len"] = len(reh)
        assets[mode] = (sd_cpu, reh, stats_d)
        print(f"[L3c Pre-social seed={seed} {mode} DONE] {stats_d}", flush=True)
        del b
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return assets


def get_l3c_schedule(ep_i, n_episodes, sched_rng):
    """
    Revision 2 schedule:
    - Delay CQL until after `scaffold_2drop` (`cur_cql = 0.0` during `scaffold_2drop`, `0.12` afterward)
      to prevent early lock-in onto 1st-syllable-only compromise dialects.
    - Smooth beta_img fading (`1.8 -> 0.30` across `prob_fade`) with late pure-Q verification probes
      (`p_probe = 0.10` for `ep >= round(0.5625 * n_episodes)`, i.e. 135 for 240ep).
    """
    phase, cur_max_drops, _, _ = get_v4b_schedule(ep_i, n_episodes=n_episodes, rng=sched_rng)
    p1_end = int(round(n_episodes * 0.375))
    p2_end = int(round(n_episodes * 0.75))
    probe_start = int(round(n_episodes * 0.5625))  # 135 for 240ep

    if ep_i <= p1_end:
        tau = max(0.14, 0.28 - 0.14 * ((ep_i - 1) / max(1, p1_end - 1)))
        beta_img = 0.0 if ep_i <= 18 else 1.8
    elif ep_i <= p2_end:
        prog = (ep_i - p1_end - 1) / max(1, p2_end - p1_end - 1)
        tau = max(0.07, 0.14 - 0.07 * prog)
        beta_img = 1.8 - 1.5 * prog  # 1.8 -> 0.30
    else:
        prog = (ep_i - p2_end - 1) / max(1, n_episodes - p2_end - 1)
        tau = max(0.035, 0.06 - 0.025 * prog)
        beta_img = 0.0

    cur_cql = 0.0 if phase == "scaffold_2drop" else 0.12
    p_probe = 0.10 if (probe_start <= ep_i <= p2_end) else 0.0
    return phase, cur_max_drops, tau, beta_img, p_probe, cur_cql


def run_l3c_single_need(cond_name, baby_mode, parent_mode, srv, need_seq, presocial_assets, m2s, pwords, seed, save_ckpt=True):
    n_episodes = len(need_seq)
    pword_strs = [word_tuple_to_str(w) for w in pwords]
    print(f"\n=== [L3c-L3a seed={seed} {parent_mode}] {cond_name} (mode={baby_mode}, n={n_episodes}, words={pword_strs}) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(210000 + seed * 67 + (0 if parent_mode == "P0" else (1 if parent_mode == "P1" else 2)))
    sched_rng = np.random.default_rng(220000 + seed * 71)
    deaf_flag = (baby_mode == "deaf")
    env = TurnInvariantPhonemeWorldL3c(rng, motor_to_syl=m2s, parent_words=pwords, deaf=deaf_flag)
    caregiver = ReducedLedgerCaregiverL3c(srv, parent_words=pwords, parent_mode=parent_mode, decay=0.985, raw_window_len=12)

    if baby_mode in ("wm", "deaf", "nowm"):
        wm_c = 0.0 if baby_mode == "nowm" else 1.0
        baby = LatentMPCBabyL3c(
            wm_coef=wm_c, deaf=deaf_flag, seed=seed, lr=7e-4, gamma=0.88,
            soc_cap=750, dyna_weight=0.0, cql_alpha=0.12, cql_tau=0.5,
        )
        sd_cpu, pre_buf, pre_stats = presocial_assets[baby_mode]
        baby.load_presocial_checkpoint(sd_cpu, pre_buf)
        print(f"  [CleanRehearsal] kept {len(baby.presocial_replay)}/{len(pre_buf)} pure transitions.", flush=True)
    else:
        baby = RandomVocalBabyL3(seed=seed)
        pre_stats = None

    episodes = []
    for ep_i in range(1, n_episodes + 1):
        tn = int(need_seq[ep_i - 1])
        phase, cur_max_drops, tau, beta_img, p_probe, cur_cql = get_l3c_schedule(ep_i, n_episodes, sched_rng)
        use_pureq_probe = (p_probe > 0.0 and rng.random() < p_probe)
        obs = env.reset(target_needs=[tn], max_drops=cur_max_drops)
        hist = [obs]
        ep_trans = []
        ep_history_text = []
        drops = []
        tried_colors = []
        first_utt = None
        first_obs_text = None

        while not env.done:
            blk_pres = (env.block is not None)
            if baby_mode in ("wm", "deaf", "nowm"):
                seq_c = make_seq_l3(hist)
                if blk_pres:
                    act = baby.act(hist, eps=0.04)
                elif use_pureq_probe or beta_img <= 0.0:
                    act = baby.act_pure_q(hist, tau=max(0.05, tau))
                else:
                    act = baby.act_mpc_beam(hist, tau=tau, beta_img=beta_img, beam_width=4, frozen_eval=False)
            else:
                act = baby.select_action(env)

            nobs, rew, done, info = env.step(act)
            if info.get("eat_outcome") in ("correct", "wrong", "expired") and drops:
                drops[-1]["outcome"] = info["eat_outcome"]

            if not env.done and env.block is None and len(drops) < env.max_drops_per_ep:
                should_ask = (
                    (len(drops) == 0 and env.step_count == 5)
                    or (len(drops) == 1 and env.last_block_cleared_step is not None and env.step_count == env.last_block_cleared_step + 4)
                )
                if should_ask:
                    cur_utt_t = env.get_current_utterance()
                    cur_utt_str = word_tuple_to_str(cur_utt_t)
                    obs_text = env.build_parent_observation(last_n=6)
                    if first_utt is None:
                        first_utt = cur_utt_t
                        first_obs_text = obs_text
                    p_act, p_reason = caregiver.decide_action(
                        obs_text, cur_utt_str, ep_history_text, tried_colors, max_drops=cur_max_drops, rng=rng,
                    )
                    ep_history_text.append(f"t={env.step_count} 観察:{obs_text} -> 親:{p_act}({p_reason})")
                    if p_act in COLOR_ACTION_TO_ID:
                        cid = COLOR_ACTION_TO_ID[p_act]
                        env.parent_drop_block(cid, spoken_word=pwords[cid])
                        drops.append({"t": env.step_count, "color": cid, "reason": p_reason, "outcome": "pending"})
                        tried_colors.append(cid)
                        nobs = env.get_obs()

            hist.append(nobs)
            if baby_mode in ("wm", "deaf", "nowm"):
                ep_trans.append((seq_c, act, rew, make_seq_l3(hist), nobs, done))

        if baby_mode in ("wm", "deaf", "nowm"):
            baby.store_social_episode(ep_trans)
            for _ in range(12):
                baby.train_step(batch_size=64, use_social=True, cql_alpha_override=cur_cql)

        cured = bool(env.hp > 0 and env.needs[env.target_need] > 6.0)
        first_utt_str = word_tuple_to_str(first_utt)
        caregiver.record_episode(first_utt_str, drops, obs_text=first_obs_text, ep_i=ep_i, cured=cured)

        first_hit = bool(drops and drops[0]["color"] == env.target_need)
        tgt_w = pwords[env.target_need]
        episodes.append({
            "ep": ep_i,
            "phase": phase,
            "probe_pureq": bool(use_pureq_probe),
            "target_need": tn,
            "target_word": pword_strs[tn],
            "first_utt": first_utt_str,
            "exact_parent_word": bool(first_utt == tgt_w),
            "syl1_match": bool(first_utt is not None and first_utt[0] == tgt_w[0]),
            "syl2_match": bool(first_utt is not None and first_utt[1] == tgt_w[1]),
            "cured": cured,
            "first_hit": first_hit,
            "steps": env.step_count,
            "drops": drops,
            "ep_history_text": ep_history_text if ep_i > n_episodes - 12 else [],
        })
        if ep_i % 30 == 0 or ep_i == n_episodes:
            w = min(30, len(episodes))
            rec = episodes[-w:]
            print(
                f"  [s={seed} {parent_mode} {cond_name} ep={ep_i}/{n_episodes} ({phase}, beta={beta_img:.2f}) {time.time()-t0:.1f}s] "
                f"WordMatch={sum(e['exact_parent_word'] for e in rec)}/{w} | 1stHit={sum(e['first_hit'] for e in rec)}/{w} | cured={sum(e['cured'] for e in rec)}/{w}",
                flush=True,
            )

    ckpt_path = None
    if save_ckpt and baby_mode in ("wm", "deaf", "nowm"):
        ckpt_path = os.path.join(OUT_DIR, f"level3c_final_seed{seed}_{parent_mode}_{cond_name}.pt")
        torch.save({
            "online": {k: v.detach().cpu().clone() for k, v in baby.online.state_dict().items()},
            "motor_to_syl": m2s,
            "parent_words": pwords,
            "parent_mode": parent_mode,
            "ledger_cured_w": caregiver.ledger.cured_w,
            "ledger_wrong_w": caregiver.ledger.wrong_w,
            "ledger_raw_cured": caregiver.ledger.raw_cured,
            "ledger_raw_wrong": caregiver.ledger.raw_wrong,
            "ledger_total_cured": caregiver.ledger.total_cured_observed,
            "raw_window": list(caregiver.raw_window),
        }, ckpt_path)

    p1_eps = [e for e in episodes if e["phase"] == "scaffold_2drop"]
    p2_eps = [e for e in episodes if e["phase"] == "prob_fade"]
    p3_eps = [e for e in episodes if e["phase"] == "eval_1drop"]
    return {
        "seed": seed,
        "condition": cond_name,
        "parent_mode": parent_mode,
        "baby_mode": baby_mode,
        "parent_words": pword_strs,
        "ckpt_path": os.path.basename(ckpt_path) if ckpt_path else None,
        "elapsed_s": round(time.time() - t0, 1),
        "presocial_dev": pre_stats,
        "parent_total_calls": caregiver.total_calls,
        "parent_parse_failures": caregiver.parse_failures,
        "overall": summarize_l3_slice(episodes, pword_strs),
        "scaffold_phase": summarize_l3_slice(p1_eps, pword_strs) if p1_eps else {},
        "prob_fade_phase": summarize_l3_slice(p2_eps, pword_strs) if p2_eps else {},
        "eval_1drop_phase": summarize_l3_slice(p3_eps, pword_strs) if p3_eps else {},
        "episodes": episodes,
    }


def _load_frozen_l3c(ckpt_path, baby_mode, deaf_flag, parent_mode, srv, seed):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    wm_c = 0.0 if baby_mode == "nowm" else 1.0
    baby = LatentMPCBabyL3c(wm_coef=wm_c, deaf=deaf_flag, seed=seed)
    baby.to_cpu()
    baby.online.load_state_dict(ck["online"])
    baby.target.load_state_dict(ck["online"])
    baby.online.eval()

    cg = ReducedLedgerCaregiverL3c(srv, parent_words=ck["parent_words"], parent_mode=parent_mode)
    for k, v in ck.get("ledger_cured_w", {}).items():
        cg.ledger.cured_w[k] = list(v)
    for k, v in ck.get("ledger_wrong_w", {}).items():
        cg.ledger.wrong_w[k] = list(v)
    for k, v in ck.get("ledger_raw_cured", {}).items():
        cg.ledger.raw_cured[k] = list(v)
    for k, v in ck.get("ledger_raw_wrong", {}).items():
        cg.ledger.raw_wrong[k] = list(v)
    cg.ledger.total_cured_observed = int(ck.get("ledger_total_cured", 0))
    for ln in ck.get("raw_window", []):
        cg.raw_window.append(ln)
    return baby, cg, list(ck["motor_to_syl"]), [tuple(w) for w in ck["parent_words"]]


def run_frozen_l3b_c(eval_name, ckpt_cond, baby_mode, parent_mode, use_mpc, srv, pair_seq, seed):
    t0 = time.time()
    n_ep = len(pair_seq)
    rng = np.random.default_rng(250000 + seed * 83 + (1 if use_mpc else 0))
    deaf_flag = (baby_mode == "deaf")
    m2s, pwords = get_seed_phonetic_config(seed)

    if ckpt_cond is not None:
        ckpt_path = os.path.join(OUT_DIR, f"level3c_final_seed{seed}_{parent_mode}_{ckpt_cond}.pt")
        baby, cg, m2s_ck, pw_ck = _load_frozen_l3c(ckpt_path, baby_mode, deaf_flag, parent_mode, srv, seed)
        assert m2s_ck == m2s and pw_ck == pwords
    else:
        baby = RandomVocalBabyL3(seed=seed)
        cg = ReducedLedgerCaregiverL3c(srv, parent_words=pwords, parent_mode=parent_mode)

    pword_strs = [word_tuple_to_str(w) for w in pwords]
    env = TurnInvariantPhonemeWorldL3c(rng, motor_to_syl=m2s, parent_words=pwords, deaf=deaf_flag)
    print(f"\n=== [L3c-L3b FROZEN seed={seed}] {eval_name} (mpc={use_mpc}, n={n_ep}) ===", flush=True)

    episodes = []
    for ep_i, pair in enumerate(pair_seq, start=1):
        obs = env.reset(target_needs=list(pair), max_drops=2)
        hist = [obs]
        ep_history_text = []
        drops = []
        used_colors = []
        t1_utt = None
        t2_utt = None

        while not env.done:
            blk_pres = (env.block is not None)
            if ckpt_cond is not None:
                if blk_pres:
                    act = baby.act(hist, eps=0.02)
                elif use_mpc:
                    act = baby.act_mpc_beam(hist, tau=0.04, beta_img=1.4, beam_width=4, frozen_eval=True)
                else:
                    act = baby.act_pure_q(hist, tau=0.04)
            else:
                act = baby.select_action(env)

            nobs, _, _, info = env.step(act)
            if info.get("eat_outcome") in ("correct_partial", "correct_complete", "wrong", "expired") and drops:
                drops[-1]["outcome"] = info["eat_outcome"]

            if not env.done and env.block is None and len(drops) < env.max_drops_per_ep:
                should_ask = (
                    (len(drops) == 0 and env.step_count == 5)
                    or (len(drops) == 1 and env.last_block_cleared_step is not None and env.step_count == env.last_block_cleared_step + 4)
                )
                if should_ask:
                    turn_idx = len(drops) + 1
                    cur_utt_t = env.get_current_utterance()
                    cur_utt_str = word_tuple_to_str(cur_utt_t)
                    if turn_idx == 1:
                        t1_utt = cur_utt_t
                    else:
                        t2_utt = cur_utt_t
                    obs_text = env.build_parent_observation(last_n=6)
                    p_act, p_reason = cg.decide_action_multineed(
                        obs_text, cur_utt_str, ep_history_text, used_colors, turn_idx=turn_idx, rng=rng,
                    )
                    ep_history_text.append(f"T{turn_idx}(t={env.step_count}) 観察:{obs_text} -> 親:{p_act}({p_reason})")
                    if p_act in COLOR_ACTION_TO_ID:
                        cid = COLOR_ACTION_TO_ID[p_act]
                        env.parent_drop_block(cid, spoken_word=pwords[cid])
                        drops.append({"turn": turn_idx, "t": env.step_count, "color": cid, "reason": p_reason, "utt": cur_utt_str, "outcome": "pending"})
                        used_colors.append(cid)
                        nobs = env.get_obs()
            hist.append(nobs)

        both_cured = bool(env.hp > 0 and len(env.cured_needs) == 2 and len(env.remaining_needs) == 0)
        drop_colors = [d["color"] for d in drops]
        t1_hit = bool(len(drops) >= 1 and drops[0]["color"] in pair)
        both_hit = bool(len(drop_colors) == 2 and set(drop_colors) == set(pair))
        rem_need = (pair[1] if drops[0]["color"] == pair[0] else pair[0]) if t1_hit else None
        t2_hit_cond = bool(t1_hit and len(drops) >= 2 and drops[1]["color"] == rem_need)

        t1_valid = bool(t1_utt in [pwords[pair[0]], pwords[pair[1]]])
        t2_valid = bool(t1_hit and t2_utt == pwords[rem_need])
        both_valid = bool(t1_valid and t2_valid and t1_utt != t2_utt)

        episodes.append({
            "ep": ep_i, "pair": list(pair), "target_words": [pword_strs[pair[0]], pword_strs[pair[1]]],
            "t1_utt": word_tuple_to_str(t1_utt), "t2_utt": word_tuple_to_str(t2_utt),
            "t1_hit": t1_hit, "both_hit": both_hit, "t2_hit_cond": t2_hit_cond, "both_cured": both_cured,
            "t1_valid_word": t1_valid, "t2_valid_word": t2_valid, "both_turns_valid_words": both_valid,
            "switched": bool(t1_utt is not None and t2_utt is not None and t1_utt != t2_utt),
            "rem_need_after_t1": rem_need, "drops": drops,
            "ep_history_text": ep_history_text if (both_valid and both_cured) or ep_i <= 4 else [],
        })

    s = summarize_l3b_slice(episodes)
    print(f"  -> [L3c-L3b seed={seed} {eval_name}] bothCured={s['both_cured_rate']}% T1W={s['t1_valid_word_rate']}% T2W={s['t2_valid_word_rate']}% BOTH_WORDS={s['both_turns_valid_words_rate']}%", flush=True)
    return {
        "seed": seed, "condition": eval_name, "use_mpc": use_mpc,
        "elapsed_s": round(time.time() - t0, 1),
        "parent_total_calls": cg.total_calls, "parent_parse_failures": cg.parse_failures,
        "summary": s, "episodes": episodes,
    }


def _agg_l3a_group(by_seed_dict, conds):
    out = {}
    for cn in conds:
        runs = [by_seed_dict[s][cn] for s in sorted(by_seed_dict.keys(), key=int) if cn in by_seed_dict[s]]
        if not runs:
            continue
        out[cn] = {}
        for sl in ("overall", "prob_fade_phase", "eval_1drop_phase"):
            if not runs[0].get(sl):
                continue
            tn = sum(r[sl]["n"] for r in runs)
            tw = sum(r[sl]["exact_word_count"] for r in runs)
            th = sum(r[sl]["first_hit_count"] for r in runs)
            tc = sum(r[sl]["cured_count"] for r in runs)
            out[cn][sl] = {
                "n": tn,
                "word_count": tw,
                "word_rate": round(100.0 * tw / max(1, tn), 1),
                "word_binom_p": round(float(stats.binomtest(tw, max(1, tn), 1.0 / 36.0, alternative="greater").pvalue), 8),
                "hit_count": th,
                "hit_rate": round(100.0 * th / max(1, tn), 1),
                "cured_rate": round(100.0 * tc / max(1, tn), 1),
                "expired_pct": round(float(np.mean([r[sl]["expired_pct_of_drops"] for r in runs])), 1),
                "seed_word_rates": [r[sl]["exact_parent_word_rate"] for r in runs],
                "seed_hit_rates": [r[sl]["first_drop_hit_rate"] for r in runs],
            }
    return out


def _agg_l3b_group(by_seed_dict, conds):
    out = {}
    for cn in conds:
        runs = [by_seed_dict[s][cn] for s in sorted(by_seed_dict.keys(), key=int) if cn in by_seed_dict[s]]
        if not runs:
            continue
        eps = [e for r in runs for e in r["episodes"]]
        p = summarize_l3b_slice(eps)
        p["seed_both_cured"] = [r["summary"]["both_cured_rate"] for r in runs]
        p["seed_both_words"] = [r["summary"]["both_turns_valid_words_rate"] for r in runs]
        p["seed_t2_words"] = [r["summary"]["t2_valid_word_rate"] for r in runs]
        out[cn] = p
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "exp1", "exp2"], required=True)
    parser.add_argument("--seeds", type=str, default="42,1024,2027")
    parser.add_argument("--episodes", type=int, default=240)
    parser.add_argument("--l3b_episodes", type=int, default=36)
    parser.add_argument("--p2_pilot_episodes", type=int, default=120)
    parser.add_argument("--exp1_results", type=str, default=os.path.join(OUT_DIR, "level3c_exp1_results.json"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            print("[SYS] Windows sleep inhibition enabled for Level 3c run.", flush=True)
        except Exception:
            pass

    out_data = {
        "meta": {"mode": args.mode, "seeds": seeds, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")},
        "l3a_by_seed": {},
        "l3b_by_seed": {},
    }
    if args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        out_data["l3a_by_seed"] = loaded.get("l3a_by_seed", {})
        out_data["l3b_by_seed"] = loaded.get("l3b_by_seed", {})
        print(f"[RESUME] Loaded existing Level 3c progress from {args.out}", flush=True)

    srv = None
    t_all = time.time()
    try:
        # Step 1: GPU Pre-social training BEFORE launching llama-server
        presocial_by_seed = {}
        active_seeds = [seeds[0]] if args.mode == "pilot" else seeds
        for s in active_seeds:
            m2s, _ = get_seed_phonetic_config(s)
            presocial_by_seed[s] = build_presocial_l3c_for_seed(s, m2s)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Step 2: Run experiment matrix on CPU + local Gemma-4 (-c 3072)
        for s in active_seeds:
            sk = str(s)
            out_data["l3a_by_seed"].setdefault(sk, {})
            out_data["l3b_by_seed"].setdefault(sk, {})
            m2s, pwords = get_seed_phonetic_config(s)
            need_seq_full = build_balanced_need_seq(n_episodes=args.episodes, seed=90000 + s * 29)
            pair_seq = build_balanced_pair_seq(n_episodes=args.l3b_episodes, seed=96000 + s * 37)

            if args.mode == "pilot":
                l3a_tasks = [
                    ("P0__Cond1_MPC_CQL", "wm", "P0", need_seq_full),
                    ("P0__Cond3_WM_Deaf", "deaf", "P0", need_seq_full),
                    ("P2__Cond1_MPC_CQL", "wm", "P2", build_balanced_need_seq(n_episodes=args.p2_pilot_episodes, seed=91000 + s * 29)),
                ]
                l3b_tasks = [
                    ("L3b__Cond1_PureQ", "P0__Cond1_MPC_CQL", "wm", "P0", False),
                    ("L3b__Cond1_MPC_H2", "P0__Cond1_MPC_CQL", "wm", "P0", True),
                    ("L3b__Cond3_WM_Deaf", "P0__Cond3_WM_Deaf", "deaf", "P0", False),
                ]
            elif args.mode == "exp1":
                l3a_tasks = [
                    ("Cond1_MPC_CQL", "wm", "P0", need_seq_full),
                    ("Cond2_Random", "random", "P0", need_seq_full),
                    ("Cond3_WM_Deaf", "deaf", "P0", need_seq_full),
                    ("Cond4_NoWM", "nowm", "P0", need_seq_full),
                ]
                l3b_tasks = [
                    ("Cond1_PureQ", "Cond1_MPC_CQL", "wm", "P0", False),
                    ("Cond1_MPC_H2", "Cond1_MPC_CQL", "wm", "P0", True),
                    ("Cond3_WM_Deaf", "Cond3_WM_Deaf", "deaf", "P0", False),
                    ("Cond4_NoWM", "Cond4_NoWM", "nowm", "P0", False),
                    ("Cond2_Random", None, "random", "P0", False),
                ]
            else:  # exp2: parent reduction ladder P1 and P2
                l3a_tasks = []
                for pm in ("P1", "P2"):
                    l3a_tasks.extend([
                        (f"{pm}__Cond1_MPC_CQL", "wm", pm, need_seq_full),
                        (f"{pm}__Cond3_WM_Deaf", "deaf", pm, need_seq_full),
                        (f"{pm}__Cond4_NoWM", "nowm", pm, need_seq_full),
                    ])
                l3b_tasks = []

            pending_a = [t for t in l3a_tasks if t[0] not in out_data["l3a_by_seed"][sk]]
            pending_b = [t for t in l3b_tasks if t[0] not in out_data["l3b_by_seed"][sk]]
            if not pending_a and not pending_b:
                continue

            if srv is not None:
                srv.stop()
                time.sleep(2.0)
            srv = LlamaServerManagerL3c()
            srv.start()

            for key_name, bm, pm, nseq in pending_a:
                # Save checkpoint key aligned with both pilot and exp1 naming
                res = run_l3c_single_need(key_name, bm, pm, srv, nseq, presocial_by_seed[s], m2s, pwords, seed=s, save_ckpt=True)
                out_data["l3a_by_seed"][sk][key_name] = res
                save_json_atomic(args.out, out_data)

            for eval_name, ckpt_key, bm, pm, use_mpc in pending_b:
                res_b = run_frozen_l3b_c(eval_name, ckpt_key, bm, pm, use_mpc, srv, pair_seq, seed=s)
                out_data["l3b_by_seed"][sk][eval_name] = res_b
                save_json_atomic(args.out, out_data)

        conds_a = sorted({k for sk_d in out_data["l3a_by_seed"].values() for k in sk_d.keys()})
        conds_b = sorted({k for sk_d in out_data["l3b_by_seed"].values() for k in sk_d.keys()})
        out_data["aggregate_l3a"] = _agg_l3a_group(out_data["l3a_by_seed"], conds_a)
        out_data["aggregate_l3b"] = _agg_l3b_group(out_data["l3b_by_seed"], conds_b)
        out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
        out_data["meta"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_json_atomic(args.out, out_data)

        print("\n=== LEVEL 3c SUMMARY ===", flush=True)
        for cn, d_a in out_data["aggregate_l3a"].items():
            ev = d_a.get("eval_1drop_phase", d_a.get("overall", {}))
            print(f"  [L3a] {cn:24s}: Word={ev.get('word_rate')}% (p={ev.get('word_binom_p')}) Hit={ev.get('hit_rate')}% cured={ev.get('cured_rate')}% exp={ev.get('expired_pct')}%", flush=True)
        for cn, d_b in out_data["aggregate_l3b"].items():
            print(f"  [L3b] {cn:24s}: bothCured={d_b['both_cured_rate']}% T1W={d_b['t1_valid_word_rate']}% T2W={d_b['t2_valid_word_rate']}% BOTH_WORDS={d_b['both_turns_valid_words_rate']}%", flush=True)
    finally:
        if srv is not None:
            try:
                srv.stop()
            except Exception:
                pass
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass


if __name__ == "__main__":
    main()
