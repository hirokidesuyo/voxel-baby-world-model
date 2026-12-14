"""
STAGE 5g: Pure English 6-Word Zero-Shot Compositionality (Stage 3.6 Vectorized Engine + Developmental English Grounding)
Fixes the exact Stage 5f root causes:
  1. Restores Stage 3.6's high-batch vectorized A2C+WM engine (n_envs=96, rollout_len=24 -> 2,304 steps/update,
     4.5x larger batch than Stage 5f's 512, eliminating small-batch variance & 'cold cold' WM Dark-Room collapse)
     with CosineAnnealingLR (1.0e-3 -> 1.5e-4) and vectorized H=4 open-loop latent imagination.
  2. True Developmental Two-Phase Pure English Schedule (750 updates, ZERO pretraining, ZERO extrinsic language rewards):
     - Phase 1 (u=1..250): Early single-word 3D zone grounding (single_word_prob: 0.50 -> 0.30) + caregiver English
       modeling on ONLY Train-7 & Zone-Only (p_model: 0.50 -> 0.0, echo_weight: 0.25 -> 0.0).
       Holdout A ('water right') & Holdout B ('cold left') have STRICTLY 0 EXPOSURES!
     - Phase 2 (u=251..750): 500 full updates of 100% SILENT autonomous 2-word English consolidation (p_model=0, echo=0).
  3. Strict 100%-SILENT evaluation (Pure_RL vs WM_4step, Need/Zone marginal acc, exact & anyOrder, Muted Self-Audio ablation)
     + Phase 3 LIVE 1-on-1 Pure English Dialogue with live Gemma-4-E4B-it (NO GLOSSARY!).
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
    Stage3WorldModelNet, OBS_DIM, N_ACTIONS, N_AUD,
    ZONE_SPOTS, TRAIN_CELLS, HOLDOUT_CELLS
)
from stage3_6_single_word_grounding import Voxel3DStage36World
from stage4_llm_parent_grounding import LlamaServerManager, OUT_DIR

EN_TOK_NAMES = ["_", "food", "water", "cold", "up", "left", "right"]


class Voxel3DStage5gWorld(Voxel3DStage36World):
    """Exact Stage 3.6 3D world + annealing caregiver English modeling (STRICT 0% leakage on Holdout2!)."""
    def __init__(self, rng, allowed_cells=TRAIN_CELLS, single_word_prob=0.50, parent_model_prob=0.50):
        self.parent_model_prob = parent_model_prob
        self.recast_queue = []
        self.heard_from_parent = 0
        super().__init__(rng, allowed_cells=allowed_cells, single_word_prob=single_word_prob)

    def reset(self, force_cell=None):
        obs = super().reset(force_cell=force_cell)
        self.recast_queue = []
        self.heard_from_parent = 0
        if force_cell is None and self.parent_model_prob > 0.0 and self.rng.random() < self.parent_model_prob:
            if self.is_zone_only:
                self.recast_queue = [4 + self.target_zone]  # up(4), left(5), right(6)
            else:
                self.recast_queue = [1 + self.target_need, 4 + self.target_zone]  # Train-7 ONLY!
        return obs

    def step(self, action):
        prev_q_len = len(self.recast_queue)
        obs, rew, done = super().step(action)
        if action < 7 and prev_q_len > 0:
            self.last_heard = self.recast_queue.pop(0)
            self.heard_from_parent = self.last_heard
            obs = self.get_obs()
        else:
            self.heard_from_parent = 0
        return obs, rew, done


def eval_stage5g_silent(model, device, n_trials_per_cell=150, mute_self_audio=False, seed=8080):
    """Strict 100%-SILENT evaluation on 6 pure English words (36 pairs, chance=2.78%)."""
    model.eval()
    rng = np.random.default_rng(seed)
    env = Voxel3DStage5gWorld(rng, allowed_cells=list(range(9)), single_word_prob=0.0, parent_model_prob=0.0)

    per_cell = {}
    with torch.no_grad():
        for cell in range(9):
            tn, tz = cell // 3, cell % 3
            tgt = (1 + tn, 4 + tz)
            rev = (4 + tz, 1 + tn)
            exact, any_ord, need_ok, zone_ok = 0, 0, 0, 0
            pair_counts = {}
            for _ in range(n_trials_per_cell):
                obs = env.reset(force_cell=cell)
                if mute_self_audio:
                    obs = obs.copy()
                    obs[-N_AUD:] = 0.0
                    obs[-N_AUD] = 1.0
                h = torch.zeros(1, 1, model.d_model, device=device)
                emitted = []
                for _ in range(25):
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    logits, _, _, h = model.step_gru(obs_t, h)
                    act = int(torch.distributions.Categorical(logits=logits).sample().item())
                    obs, _, done = env.step(act)
                    if mute_self_audio:
                        obs = obs.copy()
                        obs[-N_AUD:] = 0.0
                        obs[-N_AUD] = 1.0
                    if act >= 7:
                        emitted.append(act - 6)
                        if len(emitted) >= 2:
                            break
                    if done:
                        break
                if len(emitted) >= 2:
                    p = (emitted[0], emitted[1])
                    lbl = f"{EN_TOK_NAMES[p[0]]} {EN_TOK_NAMES[p[1]]}"
                    pair_counts[lbl] = pair_counts.get(lbl, 0) + 1
                    if p == tgt:
                        exact += 1
                    if p in (tgt, rev):
                        any_ord += 1
                    if tgt[0] in p:
                        need_ok += 1
                    if tgt[1] in p:
                        zone_ok += 1

            top3 = sorted(pair_counts.items(), key=lambda kv: -kv[1])[:3]
            per_cell[str(cell)] = {
                "target": f"{EN_TOK_NAMES[tgt[0]]} {EN_TOK_NAMES[tgt[1]]}",
                "exact": round(100.0 * exact / n_trials_per_cell, 1),
                "any_order": round(100.0 * any_ord / n_trials_per_cell, 1),
                "need": round(100.0 * need_ok / n_trials_per_cell, 1),
                "zone": round(100.0 * zone_ok / n_trials_per_cell, 1),
                "top3": top3,
            }

    tr7 = round(float(np.mean([per_cell[str(c)]["exact"] for c in TRAIN_CELLS])), 1)
    ho2 = round(float(np.mean([per_cell[str(c)]["exact"] for c in HOLDOUT_CELLS])), 1)
    ho2_any = round(float(np.mean([per_cell[str(c)]["any_order"] for c in HOLDOUT_CELLS])), 1)
    ho2_need = round(float(np.mean([per_cell[str(c)]["need"] for c in HOLDOUT_CELLS])), 1)
    ho2_zone = round(float(np.mean([per_cell[str(c)]["zone"] for c in HOLDOUT_CELLS])), 1)
    return {
        "train7": tr7, "holdout2": ho2, "holdout2_any_order": ho2_any,
        "holdout2_need": ho2_need, "holdout2_zone": ho2_zone, "per_cell": per_cell,
    }


def train_stage5g(name, stage15_ckpt, wm_coef, rollout_horizon, device, n_updates=750, seed=88):
    print(f"\n--- Training {name} (wm_coef={wm_coef}, H={rollout_horizon}, n_envs=96, n_updates={n_updates}) ---", flush=True)
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_envs = 96
    rollout_len = 24
    gamma = 0.96

    envs = [
        Voxel3DStage5gWorld(
            np.random.default_rng(seed * 1000 + i),
            allowed_cells=TRAIN_CELLS,
            single_word_prob=0.50,
            parent_model_prob=0.50,
        )
        for i in range(n_envs)
    ]
    model = Stage3WorldModelNet(obs_dim=OBS_DIM, n_actions=N_ACTIONS, d_model=128).to(device)
    model.warm_start_from_stage1_5(stage15_ckpt, device)

    u0 = eval_stage5g_silent(model, device, n_trials_per_cell=60, seed=7070)
    print(
        f"  [{name} u=0 ZERO-LEAKAGE] Train7={u0['train7']:.1f}% | Holdout2={u0['holdout2']:.1f}% (chance=2.8%)",
        flush=True,
    )

    opt = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_updates, eta_min=1.5e-4)

    obs_cur = np.stack([e.reset() for e in envs], axis=0)
    h_cur = torch.zeros(1, n_envs, model.d_model, device=device)

    history = []
    for u in range(1, n_updates + 1):
        model.train()
        frac = u / n_updates
        ent_c = max(0.012, 0.032 * (1.0 - 0.62 * frac))

        # Developmental schedule:
        # u=1..250: Single-word 3D grounding starts high (0.50 -> 0.30) + caregiver English modeling (0.50 -> 0.0)
        # u=251..750: 500 full updates of 100% SILENT autonomous 2-word English consolidation (p_model=0, echo=0)
        fade = max(0.0, 1.0 - (u / 250.0))
        p_model = 0.50 * fade
        echo_w = 0.25 * fade
        sw_prob = 0.30 + 0.20 * fade
        for e in envs:
            e.parent_model_prob = p_model
            e.single_word_prob = sw_prob

        obs_buf = np.zeros((rollout_len, n_envs, OBS_DIM), dtype=np.float32)
        act_buf = np.zeros((rollout_len, n_envs), dtype=np.int64)
        rew_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
        done_buf = np.zeros((rollout_len, n_envs), dtype=np.float32)
        nxt_buf = np.zeros((rollout_len, n_envs, OBS_DIM), dtype=np.float32)
        echo_buf = np.zeros((rollout_len, n_envs), dtype=np.int64)
        h_init = h_cur.detach().clone()

        with torch.no_grad():
            for st in range(rollout_len):
                obs_buf[st] = obs_cur
                for i in range(n_envs):
                    echo_buf[st, i] = envs[i].heard_from_parent
                logits, _, _, h_cur = model.step_gru(torch.from_numpy(obs_cur).to(device), h_cur)
                acts = torch.distributions.Categorical(logits=logits).sample().cpu().numpy()
                act_buf[st] = acts
                for i in range(n_envs):
                    nobs, r, done = envs[i].step(int(acts[i]))
                    rew_buf[st, i] = r
                    done_buf[st, i] = 1.0 if done else 0.0
                    nxt_buf[st, i] = nobs
                    if done:
                        obs_cur[i] = envs[i].reset()
                        h_cur[0, i].zero_()
                    else:
                        obs_cur[i] = nobs
            _, last_v, _, _ = model.step_gru(torch.from_numpy(obs_cur).to(device), h_cur)
            R = last_v.cpu().numpy()

        ret_buf = np.zeros_like(rew_buf)
        for st in reversed(range(rollout_len)):
            R = rew_buf[st] + gamma * R * (1.0 - done_buf[st])
            ret_buf[st] = R

        obs_t = torch.from_numpy(obs_buf).to(device)
        act_t = torch.from_numpy(act_buf).to(device)
        ret_t = torch.from_numpy(ret_buf).to(device)
        done_t = torch.from_numpy(done_buf).to(device)
        nxt_t = torch.from_numpy(nxt_buf).to(device)
        echo_t = torch.from_numpy(echo_buf).to(device)

        h = h_init
        logits_list, val_list, h_list = [], [], []
        for st in range(rollout_len):
            lg, vl, hv, h_next = model.step_gru(obs_t[st], h)
            logits_list.append(lg)
            val_list.append(vl)
            h_list.append(hv)
            h = h_next * (1.0 - done_t[st]).view(1, n_envs, 1)

        logits_all = torch.stack(logits_list, dim=0)
        val_all = torch.stack(val_list, dim=0)
        h_all = torch.stack(h_list, dim=0)

        adv = ret_t - val_all.detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        dist = torch.distributions.Categorical(logits=logits_all)
        loss_pi = -(dist.log_prob(act_t) * adv).mean()
        loss_ent = -ent_c * dist.entropy().mean()
        loss_v = 0.5 * F.mse_loss(val_all, ret_t)

        if echo_w > 0.0:
            mask_e = (echo_t > 0)
            if mask_e.any():
                loss_echo = echo_w * F.cross_entropy(logits_all[:, :, 7:][mask_e], echo_t[mask_e] - 1)
            else:
                loss_echo = torch.tensor(0.0, device=device)
        else:
            loss_echo = torch.tensor(0.0, device=device)

        if wm_coef > 0.0 and rollout_horizon >= 1:
            wm_losses = []
            max_start = rollout_len - rollout_horizon
            z = h_all[:max_start].reshape(-1, model.d_model)
            alive = torch.ones(max_start, n_envs, device=device)
            for k in range(rollout_horizon):
                a_k = F.one_hot(act_t[k:max_start + k], N_ACTIONS).float().reshape(-1, N_ACTIONS)
                z, pred_k = model.imagine_step(z, a_k)
                target_k = nxt_t[k:max_start + k].reshape(-1, OBS_DIM)
                m = alive.reshape(-1, 1)
                mse_k = (((pred_k - target_k) ** 2) * m).sum() / (m.sum() * OBS_DIM + 1e-6)
                wm_losses.append(mse_k)
                alive = alive * (1.0 - done_t[k:max_start + k])
            loss_wm = wm_coef * sum(wm_losses) / len(wm_losses)
        else:
            loss_wm = torch.tensor(0.0, device=device)

        loss = loss_pi + loss_ent + loss_v + loss_echo + loss_wm
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if u in (250, 500, n_updates):
            ev = eval_stage5g_silent(model, device, n_trials_per_cell=80, seed=7070)
            rec = {
                "u": u, "sec": round(time.time() - t0, 1),
                "train7": ev["train7"], "holdout2": ev["holdout2"],
                "holdout2_any": ev["holdout2_any_order"],
                "need": ev["holdout2_need"], "zone": ev["holdout2_zone"],
            }
            history.append(rec)
            print(
                f"  [{name} u={u}/{n_updates} {rec['sec']}s] SILENT-ENGLISH Tr7={rec['train7']}% | "
                f"ZERO-SHOT Ho2={rec['holdout2']}% [anyOrder={rec['holdout2_any']}%] (Need={rec['need']}% Zone={rec['zone']}%)",
                flush=True,
            )

    final_ev = eval_stage5g_silent(model, device, n_trials_per_cell=150, seed=8080, mute_self_audio=False)
    muted_ev = eval_stage5g_silent(model, device, n_trials_per_cell=150, seed=8080, mute_self_audio=True)

    save_path = os.path.join(OUT_DIR, f"stage5g_{name.lower()}.pt")
    torch.save(model.state_dict(), save_path)
    c5 = final_ev["per_cell"]["5"]
    c7 = final_ev["per_cell"]["7"]
    print(
        f"\n[{name} FINAL] ({time.time()-t0:.1f}s) ENGLISH Train7={final_ev['train7']:.1f}% | "
        f"ZERO-SHOT Holdout2={final_ev['holdout2']:.1f}% (anyOrder={final_ev['holdout2_any_order']:.1f}%, chance=2.8%) | "
        f"Need={final_ev['holdout2_need']:.1f}% Zone={final_ev['holdout2_zone']:.1f}%\n"
        f"    Muted Self-Audio -> Train7={muted_ev['train7']:.1f}% | Holdout2={muted_ev['holdout2']:.1f}% (anyOrder={muted_ev['holdout2_any_order']:.1f}%)\n"
        f"    Holdout cell5 (water right): exact={c5['exact']:.1f}%, anyOrder={c5['any_order']:.1f}% (Need={c5['need']}% Zone={c5['zone']}%) top3={c5['top3']}\n"
        f"    Holdout cell7 (cold left):   exact={c7['exact']:.1f}%, anyOrder={c7['any_order']:.1f}% (Need={c7['need']}% Zone={c7['zone']}%) top3={c7['top3']}",
        flush=True,
    )
    return {
        "name": name,
        "wm_coef": wm_coef,
        "elapsed_s": round(time.time() - t0, 1),
        "u0": u0,
        "history": history,
        "final": final_ev,
        "muted_self_audio": muted_ev,
    }, save_path


def phase3_live_pure_english_5g(wm_ckpt_path):
    print("\n=== PHASE 3: LIVE 1-on-1 PURE ENGLISH Dialogue (WM_4step_5g Baby -> LIVE Gemma-4-E4B-it, NO GLOSSARY!) ===", flush=True)
    cpu = torch.device("cpu")
    model = Stage3WorldModelNet(obs_dim=OBS_DIM, n_actions=N_ACTIONS, d_model=128).to(cpu)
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
            "Listen to your toddler's short English words (word order may be reversed, e.g. 'left cold' or 'right water') and reply ONLY with JSON: "
            "{\"need\": 0|1|2, \"zone\": 0|1|2, \"reply\": \"short warm English reply\"}."
        )
        test_cells = [0, 4, 8, 5, 5, 7, 7]
        need_en = {0: "Hunger", 1: "Thirst", 2: "Cold"}
        zone_en = {0: "Up", 1: "Left", 2: "Right"}
        env = Voxel3DStage5gWorld(np.random.default_rng(7777), allowed_cells=list(range(9)), single_word_prob=0.0, parent_model_prob=0.0)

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
                        emitted.append(EN_TOK_NAMES[act - 6])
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
    print("STAGE 5g: Pure English 6-Word Zero-Shot Compositionality (Stage 3.6 Engine + Developmental Grounding)", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Vocal Space: 6 pure English words (36 pairs, chance=2.8%) | ZERO extrinsic language rewards", flush=True)

    rl_res, _ = train_stage5g(
        "Pure_RL_Stage5g",
        os.path.join(OUT_DIR, "stage1_5_pure_rl_gru.pt"),
        wm_coef=0.0, rollout_horizon=0, device=device, n_updates=750, seed=88,
    )
    wm_res, wm_ckpt = train_stage5g(
        "WM_4step_Stage5g",
        os.path.join(OUT_DIR, "stage1_5_wm_4step_gru.pt"),
        wm_coef=1.5, rollout_horizon=4, device=device, n_updates=750, seed=88,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    live_res = phase3_live_pure_english_5g(wm_ckpt)

    summary = {
        "stage": "5g_english_zeroshot_breakthrough",
        "vocal_space_size": 6,
        "random_pair_chance_pct": 2.78,
        "elapsed_total_s": round(time.time() - t_all, 1),
        "pure_rl": rl_res,
        "wm_4step": wm_res,
        "live_pure_english_dialogue": live_res,
    }
    out_json = os.path.join(OUT_DIR, "stage5g_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n=== STAGE 5g COMPLETE in {summary['elapsed_total_s']:.1f}s! Saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
