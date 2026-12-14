"""
STAGE 4e: Unified Single-Model 3-Axis Natural Japanese 3D Grounding (Up/Shelf + Left/SW + Right/SE)
Fixes the hidden y=2 wall barrier discovered in Stage 4d's (2,3,0) start!
  - Single unified center start: (2, 2, 0) in an open 3D room during Guidance episodes
  - Symmetric climbable wooden stairs at (1,0,0) & (3,0,0) (V_STEP) flanking shelf support (2,0,0) (V_WALL)
  - ALL 3 zones are:
      * 100% INVISIBLE at t=0 (|dy| >= 2 > 1)
      * EXACTLY 3 moves + 1 Eat = 4 steps away (Up z=1, Left SW z=0, Right SE z=0)
      * 100% reachable & symmetric from a SINGLE start position (2, 2, 0)!
  - Stage 3.6 non-guidance episodes keep the exact original Stage 3.6 wall layout for faithful retention eval.
  - Exact same ZERO-PRETRAINING Masked Character 1D-CNN Auditory Cortex + ZERO language rewards.
  - Exact same real Gemma-4-E4B-it grounded Japanese corpus (stage4b_llm_utterances.json) + Phase 3 LIVE dialogue!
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
    OBS_DIM, N_ACTIONS, TOK_NAMES, ZONE_SPOTS, TRAIN_CELLS, HOLDOUT_CELLS,
    V_WALL, V_STEP
)
from stage3_6_single_word_grounding import Voxel3DStage36World
from stage4_llm_parent_grounding import (
    LlamaServerManager, CharVocab, eval_stage36_retention, parse_ja_lines, OUT_DIR
)
from stage4b_llm_parent_grounding import ZONE_PROMPT_SPEC, has_zone_cue
from stage4c_grounded_char_cnn import Voxel3DStage4cWorld, Stage4cMaskedCharWMNet


class Voxel3DStage4eWorld(Voxel3DStage4cWorld):
    """Unified open-center 3D arena for simultaneous 3-axis (Up/Left/Right) natural language grounding."""
    def __init__(self, rng, train_utterances, vocab, guidance_prob=0.75):
        super().__init__(rng, train_utterances, vocab, guidance_prob=guidance_prob)
        # Preserve original Stage 3.6 grid for non-guidance episodes
        self.grid_stage36 = self.static_grid.copy()
        # Build clean, obstacle-free, 100% symmetric 3-axis guidance grid
        g = np.zeros((self.GX, self.GY, self.GZ), dtype=np.int32)
        g[2, 0, 0] = V_WALL  # Solid shelf base under Zone 0 (2, 0, 1)
        g[1, 0, 0] = V_STEP  # Left climbable stair to z=1
        g[3, 0, 0] = V_STEP  # Right climbable stair to z=1 (symmetric!)
        self.grid_guidance = g
        self.reset()

    def reset(self, force_mode=None, force_zone=None, force_text=None, force_cell=None):
        obs = super().reset(force_mode=force_mode, force_zone=force_zone, force_text=force_text, force_cell=force_cell)
        if not hasattr(self, "grid_guidance"):
            return obs
        if self.is_guidance:
            self.static_grid = self.grid_guidance
            self.x, self.y, self.z = 2, 2, 0  # Exact geometric center: all 3 zones invisible & 4 steps away!
            obs = self.get_obs()
        else:
            self.static_grid = self.grid_stage36
            obs = self.get_obs()
        return obs


def compute_cross_corpus_t0_probe(model, train_utterances, unseen_utterances, vocab, device, seed=123):
    """
    Leak-free t=0 concept probe:
      - Extracts ONE feature vector per unique utterance (NO 60x duplication!)
      - Fits standardized ridge classifier strictly on unique train utterances (30 samples)
      - Evaluates on unique unseen utterances (24 samples)
      - Computes label-shuffled baseline (100 permutations) to verify ~33.3% chance under null
    """
    model.eval()
    env = Voxel3DStage4eWorld(np.random.default_rng(seed), train_utterances, vocab, guidance_prob=1.0)

    def extract(utt_dict):
        X_h, X_l, y = [], [], []
        with torch.no_grad():
            for z in (0, 1, 2):
                for txt in utt_dict[str(z)]:
                    obs = env.reset(force_mode="guidance", force_zone=z, force_text=txt)
                    h = torch.zeros(1, 1, model.d_model, device=device)
                    lf = model.encode_lang(torch.tensor([env.parent_ids], dtype=torch.long, device=device))
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    _, _, h_vec, _ = model.step_gru(obs_t, h, lf)
                    X_h.append(h_vec.squeeze(0).cpu().numpy())
                    X_l.append(lf.squeeze(0).cpu().numpy())
                    y.append(z)
        return np.array(X_h, dtype=np.float32), np.array(X_l, dtype=np.float32), np.array(y, dtype=np.int64)

    Xh_tr, Xl_tr, y_tr = extract(train_utterances)
    Xh_te, Xl_te, y_te = extract(unseen_utterances)

    def fit_eval_ridge(Xtr, ytr, Xte, yte, alpha=1.0):
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True) + 1e-6
        Xtr_s = (Xtr - mu) / sd
        Xte_s = (Xte - mu) / sd
        Ytr_oh = np.eye(3, dtype=np.float32)[ytr]
        W = np.linalg.solve(Xtr_s.T @ Xtr_s + alpha * np.eye(Xtr_s.shape[1], dtype=np.float32), Xtr_s.T @ Ytr_oh)
        return round(100.0 * float((np.argmax(Xte_s @ W, axis=1) == yte).mean()), 1)

    h_acc = fit_eval_ridge(Xh_tr, y_tr, Xh_te, y_te)
    l_acc = fit_eval_ridge(Xl_tr, y_tr, Xl_te, y_te)

    rng = np.random.default_rng(seed)
    shuf_accs = []
    for _ in range(100):
        y_tr_s = rng.permutation(y_tr)
        shuf_accs.append(fit_eval_ridge(Xh_tr, y_tr_s, Xh_te, y_te))
    shuf_mean = round(float(np.mean(shuf_accs)), 1)

    return {
        "h_t0_acc": h_acc,
        "lang_feat_acc": l_acc,
        "shuffle_acc": shuf_mean,
        "n_train_unique": int(len(y_tr)),
        "n_unseen_unique": int(len(y_te)),
    }


def _unique_loocv_probe(model, utterances_dict, vocab, device, seed=123):
    """Fallback leak-free LOO-CV over unique utterances when train_utterances is not provided."""
    model.eval()
    env = Voxel3DStage4eWorld(np.random.default_rng(seed), utterances_dict, vocab, guidance_prob=1.0)
    X_list, y_list = [], []
    with torch.no_grad():
        for z in (0, 1, 2):
            for txt in utterances_dict[str(z)]:
                obs = env.reset(force_mode="guidance", force_zone=z, force_text=txt)
                h = torch.zeros(1, 1, model.d_model, device=device)
                lf = model.encode_lang(torch.tensor([env.parent_ids], dtype=torch.long, device=device))
                obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                _, _, h_vec, _ = model.step_gru(obs_t, h, lf)
                X_list.append(h_vec.squeeze(0).cpu().numpy())
                y_list.append(z)
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    hits = 0
    for i in range(len(X)):
        mask = np.ones(len(X), dtype=bool)
        mask[i] = False
        Xtr, ytr = X[mask], y[mask]
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True) + 1e-6
        Xtr_s = (Xtr - mu) / sd
        Xte_s = (X[i:i+1] - mu) / sd
        Ytr_oh = np.eye(3, dtype=np.float32)[ytr]
        W = np.linalg.solve(Xtr_s.T @ Xtr_s + 1.0 * np.eye(Xtr_s.shape[1], dtype=np.float32), Xtr_s.T @ Ytr_oh)
        if int(np.argmax(Xte_s @ W, axis=1)[0]) == int(y[i]):
            hits += 1
    return round(100.0 * hits / max(1, len(X)), 1)


def eval_guidance_4e(model, utterances_dict, vocab, device, n_per_zone=60, mute_lang=False, seed=4050, train_utterances=None):
    model.eval()
    rng = np.random.default_rng(seed)
    env = Voxel3DStage4eWorld(rng, utterances_dict, vocab, guidance_prob=1.0)
    zone_hits = {0: 0, 1: 0, 2: 0}

    with torch.no_grad():
        for z in (0, 1, 2):
            pool = utterances_dict[str(z)]
            for t in range(n_per_zone):
                txt = "" if mute_lang else pool[t % len(pool)]
                obs = env.reset(force_mode="guidance", force_zone=z, force_text=txt)
                h = torch.zeros(1, 1, model.d_model, device=device)
                lang_feat = model.encode_lang(torch.tensor([env.parent_ids], dtype=torch.long, device=device))

                for step_i in range(22):
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    lf = lang_feat if step_i < 6 else None
                    logits, _, _, h = model.step_gru(obs_t, h, lf)
                    act = int(torch.distributions.Categorical(logits=logits).sample().item())
                    obs, _, done = env.step(act)
                    if done:
                        break
                if env.guidance_ate:
                    zone_hits[z] += 1

    per_zone = {str(z): round(100.0 * zone_hits[z] / n_per_zone, 1) for z in (0, 1, 2)}
    overall = round(100.0 * sum(zone_hits.values()) / (3 * n_per_zone), 1)

    if mute_lang:
        probe_info = {"h_t0_acc": 33.3, "lang_feat_acc": 33.3, "shuffle_acc": 33.3}
        probe_acc = 33.3
    elif train_utterances is not None:
        probe_info = compute_cross_corpus_t0_probe(model, train_utterances, utterances_dict, vocab, device, seed=123)
        probe_acc = probe_info["h_t0_acc"]
    else:
        probe_acc = _unique_loocv_probe(model, utterances_dict, vocab, device, seed=123)
        probe_info = {"loocv_h_t0_acc": probe_acc}

    return {"overall": overall, "per_zone": per_zone, "t0_concept_probe_acc": probe_acc, "t0_probe_detail": probe_info}


def train_stage4e(name, ckpt_path, wm_weight, corpus, vocab, device, n_updates=700, seed=42):
    print(f"\n--- Training {name} (wm_weight={wm_weight}, n_updates={n_updates}) ---", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = Stage4cMaskedCharWMNet(vocab.size).to(device)
    model.warm_start_from_stage36(ckpt_path, device)

    u0_unseen = eval_guidance_4e(model, corpus["unseen"], vocab, device, n_per_zone=30, seed=9001, train_utterances=corpus["train"])
    print(f"  [{name} u=0 ZERO-LEAKAGE] UnseenJP_Nav={u0_unseen['overall']:.1f}% (chance=33.3%) | zones={u0_unseen['per_zone']} | t0_Probe={u0_unseen['t0_concept_probe_acc']:.1f}% (detail={u0_unseen['t0_probe_detail']})", flush=True)

    lang_params = list(model.char_emb.parameters()) + list(model.char_conv.parameters()) + list(model.lang_proj.parameters())
    lang_ids_set = set(id(p) for p in lang_params)
    base_params = [p for p in model.parameters() if id(p) not in lang_ids_set]
    opt = torch.optim.Adam([
        {"params": lang_params, "lr": 1.5e-3},
        {"params": base_params, "lr": 4.0e-4},
    ])

    n_envs = 16
    rollout_len = 32
    envs = [Voxel3DStage4eWorld(np.random.default_rng(seed + 100 + i), corpus["train"], vocab, guidance_prob=0.75) for i in range(n_envs)]
    obs_list = [e.reset() for e in envs]
    h = torch.zeros(1, n_envs, model.d_model, device=device)

    t0 = time.time()
    for u in range(1, n_updates + 1):
        model.train()
        ent_coef = 0.045 - 0.032 * (u / n_updates)
        obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf, lang_buf = [], [], [], [], [], [], []
        h_init = h.detach()

        for _ in range(rollout_len):
            obs_t = torch.tensor(np.stack(obs_list, axis=0), dtype=torch.float32, device=device)
            l_t = torch.tensor(
                [e.parent_ids if (e.is_guidance and e.step_count < 6) else [0] * vocab.max_len for e in envs],
                dtype=torch.long, device=device,
            )
            with torch.no_grad():
                lf = model.encode_lang(l_t)
                logits, val, _, h_next = model.step_gru(obs_t, h, lf)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)

            obs_buf.append(obs_t)
            act_buf.append(act)
            logp_buf.append(logp)
            val_buf.append(val)
            lang_buf.append(l_t)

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
            l_last = torch.tensor(
                [e.parent_ids if (e.is_guidance and e.step_count < 6) else [0] * vocab.max_len for e in envs],
                dtype=torch.long, device=device,
            )
            _, next_val, _, _ = model.step_gru(obs_last, h, model.encode_lang(l_last))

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
        pi_losses, v_losses, ent_losses, h_seq = [], [], [], []
        for t in range(rollout_len):
            lf = model.encode_lang(lang_buf[t])
            logits, val, h_vec, h_cur = model.step_gru(obs_buf[t], h_cur, lf)
            h_seq.append(h_vec)
            dist = torch.distributions.Categorical(logits=logits)
            lp = dist.log_prob(act_buf[t])
            ratio = torch.exp(lp - logp_buf[t])
            pi_losses.append(-torch.min(ratio * adv[t], torch.clamp(ratio, 0.8, 1.2) * adv[t]).mean())
            v_losses.append(F.mse_loss(val, ret[t]))
            ent_losses.append(dist.entropy().mean())
            h_cur = h_cur * (1.0 - done_buf[t]).view(1, n_envs, 1)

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
            + wm_weight * wm_loss
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if u in (200, 400, 550, n_updates):
            ev_seen = eval_guidance_4e(model, corpus["train"], vocab, device, n_per_zone=40, seed=5000 + u)
            ev_unseen = eval_guidance_4e(model, corpus["unseen"], vocab, device, n_per_zone=40, seed=6000 + u, train_utterances=corpus["train"])
            print(
                f"  [{name} u={u}/{n_updates} {time.time()-t0:.1f}s] "
                f"SeenJP={ev_seen['overall']:.1f}% | UNSEEN_Paraphrase={ev_unseen['overall']:.1f}% "
                f"(zones={ev_unseen['per_zone']}, t0_Probe={ev_unseen['t0_concept_probe_acc']:.1f}%)",
                flush=True,
            )

    final_seen = eval_guidance_4e(model, corpus["train"], vocab, device, n_per_zone=60, seed=8100)
    final_unseen = eval_guidance_4e(model, corpus["unseen"], vocab, device, n_per_zone=60, seed=8200, train_utterances=corpus["train"])
    final_muted = eval_guidance_4e(model, corpus["unseen"], vocab, device, n_per_zone=60, mute_lang=True, seed=8300)
    final_ret = eval_stage36_retention(model, vocab, device, n_trials_per_cell=80, seed=8400)

    save_path = os.path.join(OUT_DIR, f"stage4e_{name.lower()}.pt")
    torch.save(model.state_dict(), save_path)
    res = {
        "name": name,
        "wm_weight": wm_weight,
        "elapsed_s": round(time.time() - t0, 1),
        "u0_unseen": u0_unseen,
        "seen_jp_nav": final_seen,
        "unseen_paraphrase_nav": final_unseen,
        "muted_parent_nav": final_muted,
        "stage36_retention": final_ret,
    }
    print(
        f"\n[{name} FINAL] SeenJP={final_seen['overall']:.1f}% (zones={final_seen['per_zone']}) | "
        f"UNSEEN_Paraphrase={final_unseen['overall']:.1f}% (zones={final_unseen['per_zone']}, t0_Probe={final_unseen['t0_concept_probe_acc']:.1f}%) | "
        f"MutedParent={final_muted['overall']:.1f}% | "
        f"Stage3.6_Ret(Train7={final_ret['train7']:.1f}%, Holdout2={final_ret['holdout2']:.1f}%)",
        flush=True,
    )
    return res, save_path


def phase3_live_dialogue_4e(wm_ckpt_path, corpus, vocab):
    print("\n=== PHASE 3: LIVE 1-on-1 Bidirectional Dialogue (Gemma-4-E4B-it <-> WM_4step_4e Baby) ===", flush=True)
    cpu = torch.device("cpu")
    model = Stage4cMaskedCharWMNet(vocab.size).to(cpu)
    model.load_state_dict(torch.load(wm_ckpt_path, map_location=cpu, weights_only=True))
    model.eval()

    srv = LlamaServerManager()
    srv.start()
    transcripts = []
    p2b_hits, b2p_hits = 0, 0

    try:
        print("\n[Live Direction 1: Gemma-4-E4B speaks brand-new grounded Japanese -> Unified 3-Axis Baby navigates 3D]", flush=True)
        env = Voxel3DStage4eWorld(np.random.default_rng(9999), corpus["unseen"], vocab, guidance_prob=1.0)
        for ep in range(6):
            z = ep % 3
            desc, rule = ZONE_PROMPT_SPEC[z]
            live_ja = ""
            for _ in range(2):
                raw = srv.chat(
                    "あなたは3D空間で赤ちゃんに話しかける優しい親です。1文だけ（8〜18文字）自然な日本語で出力してください。",
                    f"場所: {desc}\nルール: {rule}\n赤ちゃんにおやつの場所を教える新しいひとことを1文だけ言ってください。",
                    max_tokens=512, temperature=0.85,
                )
                cands = [s for s in parse_ja_lines(raw, n_max=3) if has_zone_cue(s, z)]
                if cands:
                    live_ja = cands[0]
                    break
            if not live_ja:
                live_ja = corpus["unseen"][str(z)][ep % len(corpus["unseen"][str(z)])]

            obs = env.reset(force_mode="guidance", force_zone=z, force_text=live_ja)
            h = torch.zeros(1, 1, model.d_model, device=cpu)
            with torch.no_grad():
                lf = model.encode_lang(torch.tensor([env.parent_ids], dtype=torch.long, device=cpu))
                path = [(env.x, env.y, env.z)]
                for step_i in range(22):
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=cpu).unsqueeze(0)
                    logits, _, _, h = model.step_gru(obs_t, h, lf if step_i < 6 else None)
                    act = int(torch.argmax(logits, dim=-1).item())
                    obs, _, done = env.step(act)
                    path.append((env.x, env.y, env.z))
                    if done:
                        break
            ok = bool(env.guidance_ate)
            if ok:
                p2b_hits += 1
            transcripts.append({
                "direction": "Parent->Baby", "target_zone": z, "live_parent_ja": live_ja,
                "baby_steps": len(path) - 1, "final_pos": list(path[-1]), "success": ok,
            })
            print(f"  Ep {ep+1} (Zone {z}): 親「{live_ja}」 -> Baby {len(path)-1}歩 {path[-1]} [{'SUCCESS' if ok else 'MISS'}]", flush=True)

        print("\n[Live Direction 2: Baby vocalizes 2-word proto-speech -> LIVE Gemma-4-E4B interprets & replies]", flush=True)
        test_cells = [0, 4, 8, 5, 7, 7]
        need_ja = {0: "空腹", 1: "渇き", 2: "寒さ"}
        env36 = Voxel3DStage36World(np.random.default_rng(7777), allowed_cells=list(range(9)), single_word_prob=0.0)
        parent_sys = (
            "あなたは3D空間の赤ちゃんの親です。赤ちゃんは6つの原始語を2語続けて話します。\n"
            "欲求語: ピ=ごはん(0), ウ=おみず(1), マ=あたたかいもの(2)\n"
            "場所語: カ=北高台(0), ト=南西床(1), ソ=南東床(2)\n"
            "語順が逆（トマ、ソウなど）になることもあります。\n"
            "重要: 発声に欲求語または場所語が含まれていない場合（例: 「ウウ」「ママ」などの同音反復や無言）は、"
            "推測や補完をせず、欠けている側のフィールドを必ず -1 にしてください。\n"
            "例1: 発声「マト」 -> {\"need\": 2, \"zone\": 1, \"reply\": \"あったかいもの南西におくね\"}\n"
            "例2: 発声「ソウ」 -> {\"need\": 1, \"zone\": 2, \"reply\": \"おみず南東においたよ\"}\n"
            "例3: 発声「ウウ」 -> {\"need\": 1, \"zone\": -1, \"reply\": \"おみずだね、どこにおく？\"}\n"
            "必ずJSONだけで答えてください。"
        )
        for idx, cell in enumerate(test_cells):
            true_need, true_zone = cell // 3, cell % 3
            obs = env36.reset(force_cell=cell)
            h = torch.zeros(1, 1, model.d_model, device=cpu)
            emitted = []
            with torch.no_grad():
                for _ in range(25):
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=cpu).unsqueeze(0)
                    logits, _, _, h = model.step_gru(obs_t, h, None)
                    act = int(torch.distributions.Categorical(logits=logits).sample().item())
                    obs, _, done = env36.step(act)
                    if act >= 7:
                        emitted.append(TOK_NAMES[act - 6])
                        if len(emitted) >= 2:
                            break
                    if done:
                        break
            spoken = "".join(emitted) if emitted else "(無言)"
            user_msg = f"赤ちゃんの発声: 「{spoken}」\n座標推測は禁止です。発声に含まれる情報のみからJSONで答えてください。"
            raw_reply = srv.chat(parent_sys, user_msg, max_tokens=512, temperature=0.1)
            m = re.search(r"\{.*\}", raw_reply, re.DOTALL)
            pred_need, pred_zone, ja_reply = -1, -1, raw_reply[:30]
            if m:
                try:
                    j = json.loads(m.group(0))
                    pred_need = int(j.get("need", -1))
                    pred_zone = int(j.get("zone", -1))
                    ja_reply = str(j.get("reply", ""))
                except Exception:
                    pass
            ok = (pred_need == true_need) and (pred_zone == true_zone)
            if ok:
                b2p_hits += 1
            tag = "HOLDOUT" if cell in HOLDOUT_CELLS else "TRAIN"
            transcripts.append({
                "direction": "Baby->Parent", "cell": cell, "tag": tag,
                "baby_spoken": spoken, "llm_pred_need": pred_need, "llm_pred_zone": pred_zone,
                "llm_reply_ja": ja_reply, "success": ok,
            })
            print(
                f"  Ep {idx+1} [{tag} cell{cell} {need_ja[true_need]}@Z{true_zone}]: "
                f"Baby「{spoken}」 -> 親LLM(need={pred_need},zone={pred_zone})「{ja_reply}」 [{'SUCCESS' if ok else 'MISS'}]",
                flush=True,
            )

        return {
            "live_parent_to_baby_acc": round(100.0 * p2b_hits / 6.0, 1),
            "live_baby_to_parent_acc": round(100.0 * b2p_hits / 6.0, 1),
            "transcripts": transcripts,
        }
    finally:
        srv.stop()


def main():
    t_all = time.time()
    print("STAGE 4e: Unified Single-Model 3-Axis Natural Japanese 3D Grounding (Open Center Start=(2,2,0))", flush=True)
    with open(os.path.join(OUT_DIR, "stage4b_llm_utterances.json"), "r", encoding="utf-8") as f:
        corpus = json.load(f)

    all_train_texts = []
    for v in corpus["train"].values():
        all_train_texts.extend(v)
    vocab = CharVocab(all_train_texts)
    print(f"  Loaded Gemma-4-E4B corpus | ZERO-LEAKAGE Train-Only CharVocab: {vocab.size} unique chars", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== PHASE 2: PyTorch GPU Training (Device: {device}) ===", flush=True)

    rl_res, _ = train_stage4e(
        "Pure_RL_Stage4e",
        os.path.join(OUT_DIR, "stage3_6_pure_rl_stage36.pt"),
        wm_weight=0.0, corpus=corpus, vocab=vocab, device=device, n_updates=700, seed=42,
    )
    wm_res, wm_ckpt = train_stage4e(
        "WM_4step_Stage4e",
        os.path.join(OUT_DIR, "stage3_6_wm_4step_stage36.pt"),
        wm_weight=1.5, corpus=corpus, vocab=vocab, device=device, n_updates=700, seed=42,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    live_res = phase3_live_dialogue_4e(wm_ckpt, corpus, vocab)

    summary = {
        "stage": "4e_unified_3axis",
        "start_pos": [2, 2, 0],
        "elapsed_total_s": round(time.time() - t_all, 1),
        "pure_rl": rl_res,
        "wm_4step": wm_res,
        "live_dialogue": live_res,
    }
    out_json = os.path.join(OUT_DIR, "stage4e_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n=== STAGE 4e COMPLETE in {summary['elapsed_total_s']:.1f}s! Saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
