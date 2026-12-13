"""
STAGE 4c: Zero-Pretraining Masked Character 1D-CNN Auditory Cortex + 3D World Model
Fixes the exact PAD-washout bug & Zone-0 exploration bottleneck found in Stage 4b:
  1. MaskedCharAuditoryNet (ZERO pretraining): Char Embedding(32) + Bigram Conv1d(48) +
     Strict Non-PAD Masked Mean-Pool & Max-Pool -> ZERO trailing-PAD washout of Japanese spatial words!
  2. Reuses the exact real Gemma-4-E4B-it corpus from stage4b_llm_utterances.json (zero overlap unseen set).
  3. Clean Wrong-Zone Empty-Box Termination (reward=0, done=True -> no risk-averse freezing, still kills camping),
     entropy annealing (0.04 -> 0.015) so Zone 0 (North Shelf z=1) is explored equally, ZERO language rewards!
  4. Full Phase 3 LIVE 1-on-1 bidirectional dialogue with live Gemma-4-E4B-it (Parent->Baby & Baby->Parent)!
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
    V_WALL, V_STEP, VOXEL_RGB, OCCLUDED_RGB, N_AUD
)
from stage3_6_single_word_grounding import Voxel3DStage36World
from stage4_llm_parent_grounding import (
    LlamaServerManager, CharVocab, eval_stage36_retention, parse_ja_lines, OUT_DIR
)
from stage4b_llm_parent_grounding import (
    ZONE_PROMPT_SPEC, has_zone_cue, Voxel3DStage4bWorld
)


class Voxel3DStage4cWorld(Voxel3DStage4bWorld):
    """Same equidistant 3D Guidance as Stage 4b, but wrong-zone hit ends cleanly with 0 reward (no freezing)."""
    def step(self, action):
        if not self.is_guidance:
            return Voxel3DStage36World.step(self, action)

        self.step_count += 1
        reward = -0.008

        nx, ny, nz = self.x, self.y, self.z
        if action == 0:   ny -= 1
        elif action == 1: ny += 1
        elif action == 2: nx -= 1
        elif action == 3: nx += 1

        if action in (0, 1, 2, 3):
            if 0 <= nx < self.GX and 0 <= ny < self.GY:
                if not self._is_solid(nx, ny, nz):
                    self.x, self.y = nx, ny
                elif nz + 1 < self.GZ and not self._is_solid(nx, ny, nz + 1):
                    if self.static_grid[nx, ny, nz] == V_STEP:
                        self.x, self.y, self.z = nx, ny, nz + 1
        elif action == 4:
            reward -= 0.01
            if self.z + 1 < self.GZ and not self._is_solid(self.x, self.y, self.z + 1):
                self.z += 1
        elif action == 5:  # Eat
            if self.block is not None:
                dist3d = abs(self.x - self.block[0]) + abs(self.y - self.block[1]) + abs(self.z - self.block[2])
                if dist3d <= 1:
                    self.hunger = min(20.0, self.hunger + 6.0)
                    self.thirst = min(20.0, self.thirst + 6.0)
                    self.warmth = min(20.0, self.warmth + 6.0)
                    reward += 2.0  # Homeostatic recovery upon eating!
                    self.block = None
                    self.guidance_ate = True

        if action != 4 and self.z > 0 and not self._is_solid(self.x, self.y, self.z - 1):
            self.z -= 1

        if action >= 7:
            self.last_heard = action - 6
            reward -= 0.015
        else:
            self.last_heard = 0

        # Empty-box wrong-zone termination (0 reward, episode ends -> kills single-zone camping cleanly)
        if not self.guidance_ate:
            for other_z in (0, 1, 2):
                if other_z == self.guidance_zone:
                    continue
                ox, oy, oz = ZONE_SPOTS[other_z]
                if abs(self.x - ox) + abs(self.y - oy) + abs(self.z - oz) <= 1:
                    self.wrong_zone_hit = True
                    break

        done = self.guidance_ate or self.wrong_zone_hit or (self.step_count >= 22)
        return self.get_obs(), reward, done


class Stage4cMaskedCharWMNet(nn.Module):
    """Stage 3.6 3D World Model + ZERO-PRETRAINING Masked Character 1D-CNN Auditory Cortex."""
    def __init__(self, vocab_size, obs_dim=OBS_DIM, n_actions=N_ACTIONS, d_model=128):
        super().__init__()
        self.d_model = d_model
        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # ZERO-PRETRAINING Masked Character Bigram CNN (no trailing-PAD washout!)
        self.char_emb = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.char_conv = nn.Conv1d(32, 48, kernel_size=2, padding=0)
        self.lang_proj = nn.Sequential(
            nn.Linear(96, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=False)
        self.pi_head = nn.Linear(d_model, n_actions)
        self.v_head = nn.Linear(d_model, 1)
        self.dyn_net = nn.Sequential(
            nn.Linear(d_model + n_actions, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.dyn_ln = nn.LayerNorm(d_model)
        self.obs_dec = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, obs_dim),
        )

    def warm_start_from_stage36(self, ckpt_path, device):
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        own = self.state_dict()
        loaded = 0
        with torch.no_grad():
            for k, v in sd.items():
                if k in own and own[k].shape == v.shape:
                    own[k].copy_(v)
                    loaded += 1
        print(f"  Warm-started {loaded} tensors from {os.path.basename(ckpt_path)} (MaskedCharCNN is 100% FRESH/UNTRAINED!)", flush=True)

    def encode_lang(self, lang_ids_b):
        # lang_ids_b: (B, L) long tensor; 0 = PAD
        mask = (lang_ids_b > 0).float()  # (B, L)
        has_lang = (mask.sum(dim=1) > 0).float().unsqueeze(-1)  # (B, 1)
        emb = self.char_emb(lang_ids_b)  # (B, L, 32)
        # Bigram conv over length L -> L-1
        x = F.gelu(self.char_conv(emb.transpose(1, 2)))  # (B, 48, L-1)
        # Valid bigram mask: both chars non-pad (or at least first char non-pad)
        m2 = mask[:, :-1].unsqueeze(1)  # (B, 1, L-1)
        denom = m2.sum(dim=2).clamp(min=1.0)  # (B, 1)
        mean_pool = (x * m2).sum(dim=2) / denom  # (B, 48)
        # Masked max pool
        x_masked = x.masked_fill(m2 == 0, -1e4)
        max_pool = x_masked.max(dim=2).values * has_lang  # (B, 48)
        feat = torch.cat([mean_pool, max_pool], dim=-1)  # (B, 96)
        return self.lang_proj(feat) * has_lang  # (B, d_model)

    def step_gru(self, obs_b, h_prev, lang_feat=None):
        e = self.obs_enc(obs_b)
        if lang_feat is not None:
            e = e + lang_feat
        out, h_new = self.gru(e.unsqueeze(0), h_prev)
        h = out.squeeze(0)
        return self.pi_head(h), self.v_head(h).squeeze(-1), h, h_new

    def imagine_step(self, z, act_oh):
        dz = self.dyn_net(torch.cat([z, act_oh], dim=-1))
        z_next = self.dyn_ln(z + dz)
        return z_next, self.obs_dec(z_next)


def eval_guidance_4c(model, utterances_dict, vocab, device, n_per_zone=60, mute_lang=False, seed=4040):
    model.eval()
    rng = np.random.default_rng(seed)
    env = Voxel3DStage4cWorld(rng, utterances_dict, vocab, guidance_prob=1.0)
    zone_hits = {0: 0, 1: 0, 2: 0}
    latents_t0, labels_t0 = [], []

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
                    logits, _, h_vec, h = model.step_gru(obs_t, h, lf)
                    if step_i == 0:
                        latents_t0.append(h_vec.squeeze(0).cpu().numpy())
                        labels_t0.append(z)
                    act = int(torch.distributions.Categorical(logits=logits).sample().item())
                    obs, _, done = env.step(act)
                    if done:
                        break
                if env.guidance_ate:
                    zone_hits[z] += 1

    per_zone = {str(z): round(100.0 * zone_hits[z] / n_per_zone, 1) for z in (0, 1, 2)}
    overall = round(100.0 * sum(zone_hits.values()) / (3 * n_per_zone), 1)

    X = np.array(latents_t0, dtype=np.float32)
    y = np.array(labels_t0, dtype=np.int64)
    perm = np.random.default_rng(123).permutation(len(X))
    n_tr = int(0.7 * len(X))
    Xtr, ytr = X[perm[:n_tr]], y[perm[:n_tr]]
    Xte, yte = X[perm[n_tr:]], y[perm[n_tr:]]
    Ytr_oh = np.eye(3, dtype=np.float32)[ytr]
    W = np.linalg.solve(Xtr.T @ Xtr + 1.0 * np.eye(Xtr.shape[1]), Xtr.T @ Ytr_oh)
    probe_acc = round(100.0 * float((np.argmax(Xte @ W, axis=1) == yte).mean()), 1)

    return {"overall": overall, "per_zone": per_zone, "t0_concept_probe_acc": probe_acc}


def train_stage4c(name, ckpt_path, wm_weight, corpus, vocab, device, n_updates=600, seed=42):
    print(f"\n--- Training {name} (wm_weight={wm_weight}, n_updates={n_updates}) ---", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = Stage4cMaskedCharWMNet(vocab.size).to(device)
    model.warm_start_from_stage36(ckpt_path, device)

    u0_unseen = eval_guidance_4c(model, corpus["unseen"], vocab, device, n_per_zone=30, seed=9001)
    print(f"  [{name} u=0 ZERO-LEAKAGE] UnseenJP_Nav={u0_unseen['overall']:.1f}% (chance=33.3%) | t0_Probe={u0_unseen['t0_concept_probe_acc']:.1f}%", flush=True)

    lang_params = list(model.char_emb.parameters()) + list(model.char_conv.parameters()) + list(model.lang_proj.parameters())
    lang_ids_set = set(id(p) for p in lang_params)
    base_params = [p for p in model.parameters() if id(p) not in lang_ids_set]
    opt = torch.optim.Adam([
        {"params": lang_params, "lr": 1.5e-3},
        {"params": base_params, "lr": 4.0e-4},
    ])

    n_envs = 16
    rollout_len = 32
    envs = [Voxel3DStage4cWorld(np.random.default_rng(seed + 100 + i), corpus["train"], vocab, guidance_prob=0.75) for i in range(n_envs)]
    obs_list = [e.reset() for e in envs]
    h = torch.zeros(1, n_envs, model.d_model, device=device)

    t0 = time.time()
    for u in range(1, n_updates + 1):
        model.train()
        ent_coef = 0.040 - 0.025 * (u / n_updates)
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

        if u in (200, 400, n_updates):
            ev_seen = eval_guidance_4c(model, corpus["train"], vocab, device, n_per_zone=40, seed=5000 + u)
            ev_unseen = eval_guidance_4c(model, corpus["unseen"], vocab, device, n_per_zone=40, seed=6000 + u)
            print(
                f"  [{name} u={u}/{n_updates} {time.time()-t0:.1f}s] "
                f"SeenJP={ev_seen['overall']:.1f}% | UNSEEN_Paraphrase={ev_unseen['overall']:.1f}% "
                f"(zones={ev_unseen['per_zone']}, t0_Probe={ev_unseen['t0_concept_probe_acc']:.1f}%)",
                flush=True,
            )

    final_seen = eval_guidance_4c(model, corpus["train"], vocab, device, n_per_zone=60, seed=8100)
    final_unseen = eval_guidance_4c(model, corpus["unseen"], vocab, device, n_per_zone=60, seed=8200)
    final_muted = eval_guidance_4c(model, corpus["unseen"], vocab, device, n_per_zone=60, mute_lang=True, seed=8300)
    final_ret = eval_stage36_retention(model, vocab, device, n_trials_per_cell=80, seed=8400)

    save_path = os.path.join(OUT_DIR, f"stage4c_{name.lower()}.pt")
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


def phase3_live_dialogue_4c(wm_ckpt_path, corpus, vocab):
    print("\n=== PHASE 3: LIVE 1-on-1 Bidirectional Dialogue (Gemma-4-E4B-it <-> WM_4step_4c Baby) ===", flush=True)
    cpu = torch.device("cpu")
    model = Stage4cMaskedCharWMNet(vocab.size).to(cpu)
    model.load_state_dict(torch.load(wm_ckpt_path, map_location=cpu, weights_only=True))
    model.eval()

    srv = LlamaServerManager()
    srv.start()
    transcripts = []
    p2b_hits, b2p_hits = 0, 0

    try:
        print("\n[Live Direction 1: Gemma-4-E4B speaks brand-new grounded Japanese -> Baby navigates 3D]", flush=True)
        env = Voxel3DStage4cWorld(np.random.default_rng(9999), corpus["unseen"], vocab, guidance_prob=1.0)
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
            "例1: 発声「マト」 -> {\"need\": 2, \"zone\": 1, \"reply\": \"あったかいもの南西におくね\"}\n"
            "例2: 発声「ソウ」 -> {\"need\": 1, \"zone\": 2, \"reply\": \"おみず南東においたよ\"}\n"
            "例3: 発声「ピカ」 -> {\"need\": 0, \"zone\": 0, \"reply\": \"ごはん上のたなにおくね\"}\n"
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
            user_msg = f"赤ちゃんの現在位置: ({env36.x},{env36.y},z={env36.z}) / 発声: 「{spoken}」\nJSONのみで答えてください。"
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
    print("STAGE 4c: Masked Character 1D-CNN Auditory Cortex x 3D World Model (Reusing Gemma-4-E4B Corpus)", flush=True)
    with open(os.path.join(OUT_DIR, "stage4b_llm_utterances.json"), "r", encoding="utf-8") as f:
        corpus = json.load(f)

    all_texts = []
    for d in (corpus["train"], corpus["unseen"]):
        for v in d.values():
            all_texts.extend(v)
    vocab = CharVocab(all_texts)
    print(f"  Loaded Gemma-4-E4B corpus | ZERO-PRETRAINING Japanese CharVocab: {vocab.size} unique chars", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== PHASE 2: PyTorch GPU Training (Device: {device}) ===", flush=True)

    rl_res, _ = train_stage4c(
        "Pure_RL_Stage4c",
        os.path.join(OUT_DIR, "stage3_6_pure_rl_stage36.pt"),
        wm_weight=0.0, corpus=corpus, vocab=vocab, device=device, n_updates=600, seed=42,
    )
    wm_res, wm_ckpt = train_stage4c(
        "WM_4step_Stage4c",
        os.path.join(OUT_DIR, "stage3_6_wm_4step_stage36.pt"),
        wm_weight=1.5, corpus=corpus, vocab=vocab, device=device, n_updates=600, seed=42,
    )
    torch.cuda.empty_cache()

    live_res = phase3_live_dialogue_4c(wm_ckpt, corpus, vocab)

    summary = {
        "stage": "Stage 4c (Masked Char-CNN x 3D World Model x Gemma-4-E4B-it)",
        "total_elapsed_s": round(time.time() - t_all, 1),
        "char_vocab_size": vocab.size,
        "Pure_RL_Stage4c": rl_res,
        "WM_4step_Stage4c": wm_res,
        "Phase3_Live_Dialogue": live_res,
    }
    with open(os.path.join(OUT_DIR, "stage4c_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSTAGE 4c COMPLETE in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
