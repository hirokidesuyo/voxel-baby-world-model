"""
STAGE 5f: Clean 6-Word Pure English Acquisition & Zero-Shot Compositionality (Stage 3.6 Architecture + Caregiver Babbling)
Tests our exact Stage 5e diagnosis:
  1. Clean 6-word uninflected English vocal space (36 pairs, random chance = 2.78% — apples-to-apples with Stage 3.6!):
     - Need words: 1=food (Hunger), 2=water (Thirst), 3=cold (Warmth)
     - Zone words: 4=up (North Shelf z=1), 5=left (SW Floor), 6=right (SE Floor)
  2. Warm-started from Stage 1.5 3D World Model checkpoints (ZERO prior language of any kind!), using the exact
     proven Stage 3.6 decoupled architecture (Stage3WorldModelNet — avoids Mirror E_phon WM-compression collapse!).
  3. Clean Two-Phase Developmental Schedule (850 updates, ZERO pretraining, ZERO extrinsic language rewards):
     - u = 1..350: Caregiver models English on ONLY Train-7 + 30% Location-Only (`p_model: 0.60 -> 0.0`,
       `echo_weight: 0.35 -> 0.0`). Holdout A (`water right`) & Holdout B (`cold left`) have 0 EXPOSURES!
     - u = 351..850: 500 updates of 100% SILENT autonomous 2-word English consolidation (`p_model=0, echo=0`)!
  4. Strict 100%-SILENT evaluation comparing Pure_RL vs WM_4step, Muted Self-Audio causal ablation,
     and Phase 3 LIVE 1-on-1 Pure English Dialogue with live Gemma-4-E4B-it (NO glossary!).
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


class Voxel3DStage5fWorld(Voxel3DStage36World):
    """Exact Stage 3.6 3D world with optional annealing caregiver English modeling (0% leakage on Holdout2!)."""
    def __init__(self, rng, allowed_cells=TRAIN_CELLS, single_word_prob=0.30, parent_model_prob=0.60):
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
        # If baby didn't speak on this step and caregiver has a word queued, deliver it to unified auditory cortex
        if action < 7 and prev_q_len > 0:
            self.last_heard = self.recast_queue.pop(0)
            self.heard_from_parent = self.last_heard
            obs = self.get_obs()
        else:
            self.heard_from_parent = 0
        return obs, rew, done


def eval_stage5f_silent(model, device, n_trials_per_cell=120, mute_self_audio=False, seed=5600):
    """Strict 100%-SILENT evaluation on 6 English words (36 pairs, chance=2.78%)."""
    model.eval()
    rng = np.random.default_rng(seed)
    env = Voxel3DStage5fWorld(rng, allowed_cells=list(range(9)), single_word_prob=0.0, parent_model_prob=0.0)

    per_cell = {}
    with torch.no_grad():
        for cell in range(9):
            tn, tz = cell // 3, cell % 3
            tgt = (1 + tn, 4 + tz)
            rev = (4 + tz, 1 + tn)
            exact, any_ord = 0, 0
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

            top3 = sorted(pair_counts.items(), key=lambda kv: -kv[1])[:3]
            per_cell[str(cell)] = {
                "target": f"{EN_TOK_NAMES[tgt[0]]} {EN_TOK_NAMES[tgt[1]]}",
                "exact": round(100.0 * exact / n_trials_per_cell, 1),
                "any_order": round(100.0 * any_ord / n_trials_per_cell, 1),
                "top3": top3,
            }

    tr7 = round(float(np.mean([per_cell[str(c)]["exact"] for c in TRAIN_CELLS])), 1)
    ho2 = round(float(np.mean([per_cell[str(c)]["exact"] for c in HOLDOUT_CELLS])), 1)
    ho2_any = round(float(np.mean([per_cell[str(c)]["any_order"] for c in HOLDOUT_CELLS])), 1)
    return {"train7": tr7, "holdout2": ho2, "holdout2_any_order": ho2_any, "per_cell": per_cell}


def train_stage5f(name, stage15_ckpt, wm_weight, device, n_updates=850, seed=42):
    print(f"\n--- Training {name} (wm_weight={wm_weight}, n_updates={n_updates}) ---", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = Stage3WorldModelNet().to(device)
    model.warm_start_from_stage1_5(stage15_ckpt, device)

    u0 = eval_stage5f_silent(model, device, n_trials_per_cell=50, seed=9001)
    print(
        f"  [{name} u=0 ZERO-LEAKAGE] Train7={u0['train7']:.1f}% | Holdout2={u0['holdout2']:.1f}% (chance=2.8%)",
        flush=True,
    )

    opt = torch.optim.Adam(model.parameters(), lr=7e-4)
    n_envs = 16
    rollout_len = 32
    envs = [
        Voxel3DStage5fWorld(
            np.random.default_rng(seed + 100 + i),
            allowed_cells=TRAIN_CELLS,
            single_word_prob=0.30,
            parent_model_prob=0.60,
        )
        for i in range(n_envs)
    ]
    obs_list = [e.reset() for e in envs]
    h = torch.zeros(1, n_envs, model.d_model, device=device)

    t0 = time.time()
    for u in range(1, n_updates + 1):
        model.train()
        frac = u / n_updates
        ent_coef = 0.042 - 0.027 * frac

        # Clean developmental fading: caregiver modeling & echolalia fade to 0.0 by u=350,
        # leaving 500 full updates (u=351..850) of 100% SILENT autonomous 2-word English consolidation!
        fade = max(0.0, 1.0 - (u / 350.0))
        p_model = 0.60 * fade
        echo_weight = 0.35 * fade
        for e in envs:
            e.parent_model_prob = p_model

        obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf, echo_tgt_buf = [], [], [], [], [], [], []
        h_init = h.detach()

        for _ in range(rollout_len):
            obs_t = torch.tensor(np.stack(obs_list, axis=0), dtype=torch.float32, device=device)
            echo_tgt = torch.tensor([e.heard_from_parent for e in envs], dtype=torch.long, device=device)

            with torch.no_grad():
                logits, val, _, h_next = model.step_gru(obs_t, h)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)

            obs_buf.append(obs_t)
            act_buf.append(act)
            logp_buf.append(logp)
            val_buf.append(val)
            echo_tgt_buf.append(echo_tgt)

            rews, dones, new_obs_list = [], [], []
            for i, e in enumerate(envs):
                no, r, d = e.step(int(act[i].item()))
                rews.append(r)
                dones.append(float(d))
                if d:
                    no = e.reset()
                    h_next[0, i].zero_()
                new_obs_list.append(no)
            obs_list = new_obs_list
            h = h_next.detach()
            rew_buf.append(torch.tensor(rews, dtype=torch.float32, device=device))
            done_buf.append(torch.tensor(dones, dtype=torch.float32, device=device))

        with torch.no_grad():
            obs_last = torch.tensor(np.stack(obs_list, axis=0), dtype=torch.float32, device=device)
            _, next_val, _, _ = model.step_gru(obs_last, h)

        adv = torch.zeros(rollout_len, n_envs, device=device)
        gae = torch.zeros(n_envs, device=device)
        gamma, lam = 0.96, 0.92
        for t in reversed(range(rollout_len)):
            nv = next_val if t == rollout_len - 1 else val_buf[t + 1]
            mask = 1.0 - done_buf[t]
            delta = rew_buf[t] + gamma * nv * mask - val_buf[t]
            gae = delta + gamma * lam * mask * gae
            adv[t] = gae
        ret = adv + torch.stack(val_buf)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        h_cur = h_init
        pi_losses, v_losses, ent_losses, echo_losses, h_seq = [], [], [], [], []
        for t in range(rollout_len):
            logits, val, h_vec, h_cur = model.step_gru(obs_buf[t], h_cur)
            h_seq.append(h_vec)
            dist = torch.distributions.Categorical(logits=logits)
            lp = dist.log_prob(act_buf[t])
            ratio = torch.exp(lp - logp_buf[t])
            pi_losses.append(-torch.min(ratio * adv[t], torch.clamp(ratio, 0.8, 1.2) * adv[t]).mean())
            v_losses.append(F.mse_loss(val, ret[t]))
            ent_losses.append(dist.entropy().mean())

            if echo_weight > 0.0:
                et = echo_tgt_buf[t]
                mask_e = (et > 0)
                if mask_e.any():
                    echo_losses.append(F.cross_entropy(logits[mask_e, 7:], et[mask_e] - 1))

            h_cur = h_cur * (1.0 - done_buf[t]).view(1, n_envs, 1)

        echo_loss = torch.stack(echo_losses).mean() if echo_losses else torch.tensor(0.0, device=device)

        wm_loss = torch.tensor(0.0, device=device)
        if wm_weight > 0.0:
            wm_terms = []
            for t in range(rollout_len - 4):
                z = h_seq[t]
                valid = torch.ones(n_envs, device=device)
                for k in range(4):
                    valid = valid * (1.0 - done_buf[t + k])
                    a_oh = F.one_hot(act_buf[t + k], N_ACTIONS).float()
                    z, pred_obs = model.imagine_step(z, a_oh)
                    mse_per_env = ((pred_obs - obs_buf[t + k + 1]) ** 2).mean(dim=-1)
                    if valid.sum() > 0:
                        wm_terms.append((mse_per_env * valid).sum() / (valid.sum() + 1e-6))
            if wm_terms:
                wm_loss = torch.stack(wm_terms).mean()

        loss = (
            torch.stack(pi_losses).mean()
            + 0.5 * torch.stack(v_losses).mean()
            - ent_coef * torch.stack(ent_losses).mean()
            + echo_weight * echo_loss
            + wm_weight * wm_loss
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if u in (200, 350, 600, n_updates):
            ev = eval_stage5f_silent(model, device, n_trials_per_cell=60, seed=6950 + u)
            print(
                f"  [{name} u={u}/{n_updates} {time.time()-t0:.1f}s] "
                f"ENGLISH(Tr7={ev['train7']:.1f}%, ZERO-SHOT Ho2={ev['holdout2']:.1f}% [anyOrder={ev['holdout2_any_order']:.1f}%]) | p_model={p_model:.2f}",
                flush=True,
            )

    final_ev = eval_stage5f_silent(model, device, n_trials_per_cell=150, seed=8500)
    muted_ev = eval_stage5f_silent(model, device, n_trials_per_cell=150, mute_self_audio=True, seed=8600)

    save_path = os.path.join(OUT_DIR, f"stage5f_{name.lower()}.pt")
    torch.save(model.state_dict(), save_path)
    c5 = final_ev["per_cell"]["5"]
    c7 = final_ev["per_cell"]["7"]
    print(
        f"\n[{name} FINAL] ENGLISH Train7={final_ev['train7']:.1f}% | "
        f"ZERO-SHOT Holdout2={final_ev['holdout2']:.1f}% (anyOrder={final_ev['holdout2_any_order']:.1f}%, chance=2.8%) | "
        f"MutedSelfAudio={muted_ev['holdout2']:.1f}% (anyOrder={muted_ev['holdout2_any_order']:.1f}%)\n"
        f"    Holdout cell5 (water right): exact={c5['exact']:.1f}%, anyOrder={c5['any_order']:.1f}%, top3={c5['top3']}\n"
        f"    Holdout cell7 (cold left):   exact={c7['exact']:.1f}%, anyOrder={c7['any_order']:.1f}%, top3={c7['top3']}",
        flush=True,
    )
    return {
        "name": name,
        "wm_weight": wm_weight,
        "elapsed_s": round(time.time() - t0, 1),
        "u0": u0,
        "final": final_ev,
        "muted_self_audio": muted_ev,
    }, save_path


def phase3_live_pure_english_5f(wm_ckpt_path):
    print("\n=== PHASE 3: LIVE 1-on-1 PURE ENGLISH Dialogue (WM_4step_5f Baby -> LIVE Gemma-4-E4B-it, NO GLOSSARY!) ===", flush=True)
    cpu = torch.device("cpu")
    model = Stage3WorldModelNet().to(cpu)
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
        env = Voxel3DStage5fWorld(np.random.default_rng(7777), allowed_cells=list(range(9)), single_word_prob=0.0, parent_model_prob=0.0)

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
    print("STAGE 5f: Clean 6-Word Pure English Acquisition & Zero-Shot Compositionality (Stage 1.5 -> English!)", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Vocal Space: 6 pure English words (36 pairs, chance=2.8%) | ZERO extrinsic language rewards", flush=True)

    rl_res, _ = train_stage5f(
        "Pure_RL_Stage5f",
        os.path.join(OUT_DIR, "stage1_5_pure_rl_gru.pt"),
        wm_weight=0.0, device=device, n_updates=850, seed=42,
    )
    wm_res, wm_ckpt = train_stage5f(
        "WM_4step_Stage5f",
        os.path.join(OUT_DIR, "stage1_5_wm_4step_gru.pt"),
        wm_weight=1.5, device=device, n_updates=850, seed=42,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    live_res = phase3_live_pure_english_5f(wm_ckpt)

    summary = {
        "stage": "5f_clean_english_6word",
        "vocal_space_size": 6,
        "random_pair_chance_pct": 2.78,
        "elapsed_total_s": round(time.time() - t_all, 1),
        "pure_rl": rl_res,
        "wm_4step": wm_res,
        "live_pure_english_dialogue": live_res,
    }
    out_json = os.path.join(OUT_DIR, "stage5f_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n=== STAGE 5f COMPLETE in {summary['elapsed_total_s']:.1f}s! Saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
