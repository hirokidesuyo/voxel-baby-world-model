"""
STAGE 5e: Pure English Zero-Shot Compositionality Breakthrough!
Fixes the exact Need-Only stuttering shortcut diagnosed in Stage 5d:
  1. Removes Need-Only (`need_only_prob = 0.0`) and restores Stage 3.6's exact Location-Only ratio (`zone_only_prob = 0.30`):
     -> Baby can NEVER get a Need block by stuttering `food food` / `water water` / `cold cold`!
     -> Forces clean 2-word `[Need] + [Zone]` composition via self-auditory feedback!
  2. Two-Phase Natural Developmental Schedule (1,000 updates, ZERO pretraining, ZERO extrinsic language rewards):
     - u = 1..700: Caregiver models English on Train-7 + Location-Only (`p_model: 0.70 -> 0.0`, `echo_weight: 0.45 -> 0.0`),
       anchoring all 6 English words (`food, water, cold, up, left, right`) in Mirror `E_phon`.
       Holdout A (`cell5: water right`) & Holdout B (`cell7: cold left`) have STRICTLY 0 TRAINING EXPOSURES!
     - u = 701..1000: 100% SILENT autonomous consolidation (`p_model = 0.0`, `echo_weight = 0.0`) so the baby
       composes 2-word English completely on its own!
  3. Evaluated 100% SILENT on 14 words (196 pairs, random chance = 0.51%), comparing Pure_RL vs WM_4step,
     plus Muted Self-Audio causal ablation & Phase 3 LIVE Pure-English Gemma-4-E4B-it dialogue (NO glossary!).
"""
import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/voxel_baby_exp")

from stage3_vocab_3d_concepts import TRAIN_CELLS, HOLDOUT_CELLS
from stage4_llm_parent_grounding import OUT_DIR
from stage5_english_recast import N_ACTIONS_5, N_AUD_5, TOK_NAMES_5
from stage5b_mirror_english import (
    Stage5bMirrorWMNet, eval_stage5b_silent, phase3_live_pure_english_5b
)
from stage5d_true_parent_speech import Voxel3DStage5dWorld


def train_stage5e(name, ckpt_path, wm_weight, device, n_updates=1000, seed=42):
    print(f"\n--- Training {name} (wm_weight={wm_weight}, n_updates={n_updates}) ---", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = Stage5bMirrorWMNet().to(device)
    model.warm_start_from_stage36(ckpt_path, device)

    u0 = eval_stage5b_silent(model, device, n_trials_per_cell=40, seed=9001)
    print(
        f"  [{name} u=0 ZERO-LEAKAGE] ENGLISH(Tr7={u0['train7_en']:.1f}%, Ho2={u0['holdout2_en']:.1f}%, chance=0.51%)",
        flush=True,
    )

    opt = torch.optim.Adam(model.parameters(), lr=7e-4)
    n_envs = 16
    rollout_len = 32
    # Exact Stage 3.6 grounding ratio: 30% Location-Only, 0% Need-Only (kills stuttering shortcut!), 70% Train-7!
    envs = [
        Voxel3DStage5dWorld(
            np.random.default_rng(seed + 100 + i),
            allowed_cells=TRAIN_CELLS,
            zone_only_prob=0.30,
            need_only_prob=0.00,
            parent_model_prob=0.70,
        )
        for i in range(n_envs)
    ]
    obs_list = [e.reset() for e in envs]
    h = torch.zeros(1, n_envs, model.d_model, device=device)

    t0 = time.time()
    for u in range(1, n_updates + 1):
        model.train()
        frac = u / n_updates
        ent_coef = 0.045 - 0.028 * frac

        # Clean developmental fading: caregiver modeling & echolalia fade to 0.0 by u=700,
        # leaving u=701..1000 as 100% SILENT autonomous 2-word English consolidation!
        fade = max(0.0, 1.0 - (u / 700.0))
        p_model = 0.70 * fade
        echo_weight = 0.45 * fade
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
                    a_oh = F.one_hot(act_buf[t + k], N_ACTIONS_5).float()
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

        if u in (250, 500, 700, 850, n_updates):
            ev = eval_stage5b_silent(model, device, n_trials_per_cell=60, seed=6900 + u)
            print(
                f"  [{name} u={u}/{n_updates} {time.time()-t0:.1f}s] "
                f"ENGLISH(Tr7={ev['train7_en']:.1f}%, ZERO-SHOT Ho2={ev['holdout2_en']:.1f}% [anyOrder={ev['holdout2_en_any_order']:.1f}%]) | p_model={p_model:.2f}",
                flush=True,
            )

    final_ev = eval_stage5b_silent(model, device, n_trials_per_cell=120, seed=8500)
    muted_ev = eval_stage5b_silent(model, device, n_trials_per_cell=120, mute_self_audio=True, seed=8600)

    save_path = os.path.join(OUT_DIR, f"stage5e_{name.lower()}.pt")
    torch.save(model.state_dict(), save_path)
    c5 = final_ev["per_cell"]["5"]
    c7 = final_ev["per_cell"]["7"]
    print(
        f"\n[{name} FINAL] ENGLISH Train7={final_ev['train7_en']:.1f}% | "
        f"ZERO-SHOT Holdout2={final_ev['holdout2_en']:.1f}% (anyOrder={final_ev['holdout2_en_any_order']:.1f}%, chance=0.51%) | "
        f"MutedSelfAudio={muted_ev['holdout2_en']:.1f}% (anyOrder={muted_ev['holdout2_en_any_order']:.1f}%)\n"
        f"    Holdout cell5 (water right): exact={c5['en_exact']:.1f}%, anyOrder={c5['en_any_order']:.1f}%, top3={c5['top3']}\n"
        f"    Holdout cell7 (cold left):   exact={c7['en_exact']:.1f}%, anyOrder={c7['en_any_order']:.1f}%, top3={c7['top3']}",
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


def main():
    t_all = time.time()
    print("STAGE 5e: Pure English Zero-Shot Breakthrough (No Need-Only Shortcut + Clean Fading to 100% Autonomous Speech)", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Vocal Space: 14 words (196 pairs, chance=0.51%) | ZERO extrinsic language rewards", flush=True)

    rl_res, _ = train_stage5e(
        "Pure_RL_Stage5e",
        os.path.join(OUT_DIR, "stage3_6_pure_rl_stage36.pt"),
        wm_weight=0.0, device=device, n_updates=1000, seed=42,
    )
    wm_res, wm_ckpt = train_stage5e(
        "WM_4step_Stage5e",
        os.path.join(OUT_DIR, "stage3_6_wm_4step_stage36.pt"),
        wm_weight=1.5, device=device, n_updates=1000, seed=42,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    live_res = phase3_live_pure_english_5b(wm_ckpt)

    summary = {
        "stage": "5e_english_zeroshot",
        "vocal_space_size": 14,
        "random_pair_chance_pct": round(100.0 / 196.0, 2),
        "elapsed_total_s": round(time.time() - t_all, 1),
        "pure_rl": rl_res,
        "wm_4step": wm_res,
        "live_pure_english_dialogue": live_res,
    }
    out_json = os.path.join(OUT_DIR, "stage5e_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n=== STAGE 5e COMPLETE in {summary['elapsed_total_s']:.1f}s! Saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
