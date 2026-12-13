"""
STAGE 4b: Clean 3D Grounding Fix — 3D World Model x External LLM Parent (Gemma-4-E4B-it)
Fixes the 3 exact bottlenecks diagnosed in Stage 4:
  1. Equidistant 3D Start (1,2,0) or (3,2,0): ALL 3 zones invisible at t=0 (|dy|=2>1) AND ~3 steps away
     (including climbing z=1 North Shelf!) + Wrong-Zone Termination ("empty box" -> ends episode).
     Completely eliminates the 3-step SW camping shortcut while keeping ZERO language rewards!
  2. Spatially Grounded Natural Japanese from Gemma-4-E4B-it: natural child-directed speech with real
     spatial cues (上/たな/たかい vs ひだり/にし vs みぎ/ひがし), zero ambiguous "ここ/あそぼうね",
     strict zero-overlap Unseen Paraphrase test set.
  3. Differential LR (1e-3 on fresh CharAuditoryEncoder, 3e-4 on warm-started Stage 3.6 backbone) +
     2-word baby vocalization + few-shot prompt for LIVE Gemma-4-E4B in Phase 3 Direction 2!
"""
import os
import sys
import json
import time
import re
import subprocess
import urllib.request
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
    LlamaServerManager, CharVocab, Stage4NaturalLangWorldModelNet,
    eval_stage36_retention, parse_ja_lines, OUT_DIR
)

ZONE_PROMPT_SPEC = {
    0: ("北の高い木のたなの上（z=1）", "「うえ」「上」「たかい」「高」「たな」「棚」「のぼ」「きた」「北」「てっぺん」のどれかを自然に含めること"),
    1: ("南西のひだりのゆか（z=0）", "「ひだり」「左」「にし」「西」のどれかを自然に含めること"),
    2: ("南東のみぎのゆか（z=0）", "「みぎ」「右」「ひがし」「東」のどれかを自然に含めること"),
}
ZONE_KEYWORDS = {
    0: ["うえ", "上", "たか", "高", "たな", "棚", "のぼ", "登", "きた", "北", "てっぺん"],
    1: ["ひだり", "左", "にし", "西"],
    2: ["みぎ", "右", "ひがし", "東"],
}


def has_zone_cue(text, z):
    return any(kw in text for kw in ZONE_KEYWORDS[z])


def phase1_generate_grounded_corpus():
    corpus_path = os.path.join(OUT_DIR, "stage4b_llm_utterances.json")
    print("\n=== PHASE 1: Spatially Grounded Gemma-4-E4B-it Japanese Generation ===", flush=True)
    srv = LlamaServerManager()
    srv.start()
    try:
        sys_p = (
            "あなたは3D空間で赤ちゃんに話しかける優しい親です。"
            "指示された場所におやつを置いたことを伝える短く自然な日本語（1文6〜18文字）を"
            "番号なしで1行に1文ずつ出力してください。前置きや説明は禁止です。"
        )
        train_pool, unseen_pool = {}, {}
        for z in (0, 1, 2):
            desc, rule = ZONE_PROMPT_SPEC[z]
            tr_lines = []
            for attempt in range(2):
                u_tr = (
                    f"場所: {desc}\nルール: {rule}\n"
                    "この場所におやつがあることを教える自然な日本語を18パターン作ってください。"
                    "『ここ』『あそこ』だけで済ませず、必ず方向や高さの言葉を入れてください。"
                )
                raw = srv.chat(sys_p, u_tr, max_tokens=1024, temperature=0.8)
                for s in parse_ja_lines(raw, n_max=24):
                    if has_zone_cue(s, z) and s not in tr_lines:
                        tr_lines.append(s)
                if len(tr_lines) >= 14:
                    break
            tr_lines = tr_lines[:14]

            un_lines = []
            for attempt in range(2):
                u_un = (
                    f"場所: {desc}\nルール: {rule}\n"
                    "以下の文とは違う表現で、新しい言い換えを12パターン作ってください:\n"
                    + "\n".join(tr_lines[:10])
                )
                raw = srv.chat(sys_p, u_un, max_tokens=1024, temperature=0.85)
                for s in parse_ja_lines(raw, n_max=20):
                    if has_zone_cue(s, z) and s not in tr_lines and s not in un_lines:
                        un_lines.append(s)
                if len(un_lines) >= 8:
                    break
            un_lines = un_lines[:8]

            if len(tr_lines) < 8 or len(un_lines) < 5:
                raise RuntimeError(f"Insufficient grounded utterances for zone {z}: tr={len(tr_lines)}, un={len(un_lines)}")

            train_pool[str(z)] = tr_lines
            unseen_pool[str(z)] = un_lines
            print(f"  Zone {z} ({desc}): train={len(tr_lines)}, unseen={len(un_lines)}", flush=True)
            print(f"    Train:  {tr_lines[:2]}", flush=True)
            print(f"    Unseen: {un_lines[:2]}", flush=True)

        corpus = {"model": "gemma-4-E4B-it-Q4_K_M", "train": train_pool, "unseen": unseen_pool}
        with open(corpus_path, "w", encoding="utf-8") as f:
            json.dump(corpus, f, ensure_ascii=False, indent=2)
        return corpus
    finally:
        srv.stop()


class Voxel3DStage4bWorld(Voxel3DStage36World):
    """Equidistant 3D Guidance (all 3 zones invisible at t=0 & ~3 steps away) + Wrong-Zone Termination."""
    def __init__(self, rng, train_utterances, vocab, guidance_prob=0.65):
        self.train_utterances = train_utterances
        self.vocab = vocab
        self.guidance_prob = guidance_prob
        self.is_guidance = False
        self.parent_text = ""
        self.parent_ids = [0] * vocab.max_len
        self.guidance_zone = -1
        self.guidance_ate = False
        self.wrong_zone_hit = False
        super().__init__(rng, allowed_cells=TRAIN_CELLS, single_word_prob=0.30)

    def reset(self, force_mode=None, force_zone=None, force_text=None, force_cell=None):
        self.guidance_ate = False
        self.wrong_zone_hit = False
        if force_mode == "guidance" or (force_mode is None and self.rng.random() < self.guidance_prob):
            self.is_guidance = True
            self.is_zone_only = False
            self.cell = -1
            self.target_need = -1
            z = int(self.rng.integers(0, 3)) if force_zone is None else int(force_zone)
            self.guidance_zone = z
            self.target_zone = z

            # Equidistant start flanking central pillar (2,2): ALL 3 zones have |dy|=2 > 1 -> 100% INVISIBLE at t=0!
            self.x, self.y, self.z = (1, 2, 0) if (self.rng.random() < 0.5) else (3, 2, 0)
            v = float(self.rng.uniform(7.5, 9.5))
            self.hunger = v; self.thirst = v; self.warmth = v
            self.hp = 20.0
            bx, by, bz = ZONE_SPOTS[z]
            self.block = [bx, by, bz, 3, 22]
            self.parent_cd = 99
            self.last_heard = 0
            self.recent_sounds = []
            self.pending_need = 0
            self.pending_ttl = 0
            self.step_count = 0

            if force_text is not None:
                self.parent_text = force_text
            else:
                pool = self.train_utterances[str(z)]
                self.parent_text = pool[int(self.rng.integers(0, len(pool)))]
            self.parent_ids = self.vocab.encode(self.parent_text) if self.parent_text else [0] * self.vocab.max_len
            return self.get_obs()
        else:
            self.is_guidance = False
            self.guidance_zone = -1
            self.parent_text = ""
            self.parent_ids = [0] * self.vocab.max_len
            return super().reset(force_cell=force_cell)

    def step(self, action):
        if not self.is_guidance:
            return super().step(action)

        self.step_count += 1
        reward = -0.01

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
                    reward += 1.8
                    self.block = None
                    self.guidance_ate = True

        if action != 4 and self.z > 0 and not self._is_solid(self.x, self.y, self.z - 1):
            self.z -= 1

        if action >= 7:
            self.last_heard = action - 6
            reward -= 0.015
        else:
            self.last_heard = 0

        # Physical Wrong-Zone Termination ("checked wrong room/box -> empty, episode ends"):
        if not self.guidance_ate:
            for other_z in (0, 1, 2):
                if other_z == self.guidance_zone:
                    continue
                ox, oy, oz = ZONE_SPOTS[other_z]
                if abs(self.x - ox) + abs(self.y - oy) + abs(self.z - oz) <= 1:
                    self.wrong_zone_hit = True
                    reward -= 0.45
                    break

        done = self.guidance_ate or self.wrong_zone_hit or (self.step_count >= 20)
        return self.get_obs(), reward, done


def eval_guidance_4b(model, utterances_dict, vocab, device, n_per_zone=60, mute_lang=False, seed=4040):
    model.eval()
    rng = np.random.default_rng(seed)
    env = Voxel3DStage4bWorld(rng, utterances_dict, vocab, guidance_prob=1.0)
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

                for step_i in range(20):
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    lf = lang_feat if step_i < 3 else None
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


def train_stage4b(name, ckpt_path, wm_weight, corpus, vocab, device, n_updates=550, seed=42):
    print(f"\n--- Training {name} (wm_weight={wm_weight}, n_updates={n_updates}) ---", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = Stage4NaturalLangWorldModelNet(vocab.size).to(device)
    model.warm_start_from_stage36(ckpt_path, device)

    u0_unseen = eval_guidance_4b(model, corpus["unseen"], vocab, device, n_per_zone=30, seed=9001)
    print(f"  [{name} u=0 ZERO-LEAKAGE] UnseenJP_Nav={u0_unseen['overall']:.1f}% (chance=33.3%) | t0_Probe={u0_unseen['t0_concept_probe_acc']:.1f}%", flush=True)

    # Differential LR: faster learning on fresh CharAuditoryEncoder, gentle on warm-started Stage 3.6 backbone
    lang_params = list(model.char_emb.parameters()) + list(model.char_gru.parameters()) + list(model.lang_proj.parameters())
    lang_ids_set = set(id(p) for p in lang_params)
    base_params = [p for p in model.parameters() if id(p) not in lang_ids_set]
    opt = torch.optim.Adam([
        {"params": lang_params, "lr": 1.2e-3},
        {"params": base_params, "lr": 3.5e-4},
    ])

    n_envs = 16
    rollout_len = 32
    envs = [Voxel3DStage4bWorld(np.random.default_rng(seed + 100 + i), corpus["train"], vocab, guidance_prob=0.65) for i in range(n_envs)]
    obs_list = [e.reset() for e in envs]
    h = torch.zeros(1, n_envs, model.d_model, device=device)

    t0 = time.time()
    for u in range(1, n_updates + 1):
        model.train()
        obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf, lang_buf = [], [], [], [], [], [], []
        h_init = h.detach()

        for _ in range(rollout_len):
            obs_t = torch.tensor(np.stack(obs_list, axis=0), dtype=torch.float32, device=device)
            l_t = torch.tensor(
                [e.parent_ids if (e.is_guidance and e.step_count < 3) else [0] * vocab.max_len for e in envs],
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
                [e.parent_ids if (e.is_guidance and e.step_count < 3) else [0] * vocab.max_len for e in envs],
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
            - 0.02 * torch.stack(ent_losses).mean()
            + wm_weight * wm_loss
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if u in (150, 350, n_updates):
            ev_seen = eval_guidance_4b(model, corpus["train"], vocab, device, n_per_zone=40, seed=5000 + u)
            ev_unseen = eval_guidance_4b(model, corpus["unseen"], vocab, device, n_per_zone=40, seed=6000 + u)
            print(
                f"  [{name} u={u}/{n_updates} {time.time()-t0:.1f}s] "
                f"SeenJP={ev_seen['overall']:.1f}% | UNSEEN_Paraphrase={ev_unseen['overall']:.1f}% "
                f"(zones={ev_unseen['per_zone']}, t0_Probe={ev_unseen['t0_concept_probe_acc']:.1f}%)",
                flush=True,
            )

    final_seen = eval_guidance_4b(model, corpus["train"], vocab, device, n_per_zone=60, seed=8100)
    final_unseen = eval_guidance_4b(model, corpus["unseen"], vocab, device, n_per_zone=60, seed=8200)
    final_muted = eval_guidance_4b(model, corpus["unseen"], vocab, device, n_per_zone=60, mute_lang=True, seed=8300)
    final_ret = eval_stage36_retention(model, vocab, device, n_trials_per_cell=80, seed=8400)

    save_path = os.path.join(OUT_DIR, f"stage4b_{name.lower()}.pt")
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
        f"\n[{name} FINAL] SeenJP={final_seen['overall']:.1f}% | "
        f"UNSEEN_Paraphrase={final_unseen['overall']:.1f}% (zones={final_unseen['per_zone']}, t0_Probe={final_unseen['t0_concept_probe_acc']:.1f}%) | "
        f"MutedParent={final_muted['overall']:.1f}% | "
        f"Stage3.6_Ret(Train7={final_ret['train7']:.1f}%, Holdout2={final_ret['holdout2']:.1f}%)",
        flush=True,
    )
    return res, save_path


def phase3_live_dialogue_4b(wm_ckpt_path, corpus, vocab):
    print("\n=== PHASE 3: LIVE 1-on-1 Bidirectional Dialogue (Gemma-4-E4B-it <-> WM_4step_4b Baby) ===", flush=True)
    cpu = torch.device("cpu")
    model = Stage4NaturalLangWorldModelNet(vocab.size).to(cpu)
    model.load_state_dict(torch.load(wm_ckpt_path, map_location=cpu, weights_only=True))
    model.eval()

    srv = LlamaServerManager()
    srv.start()
    transcripts = []
    p2b_hits, b2p_hits = 0, 0

    try:
        print("\n[Live Direction 1: Gemma-4-E4B speaks brand-new grounded Japanese -> Baby navigates 3D]", flush=True)
        env = Voxel3DStage4bWorld(np.random.default_rng(9999), corpus["unseen"], vocab, guidance_prob=1.0)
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
                for step_i in range(20):
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=cpu).unsqueeze(0)
                    logits, _, _, h = model.step_gru(obs_t, h, lf if step_i < 3 else None)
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
    print("STAGE 4b: Spatially Grounded 3D World Model x External LLM Parent (Gemma-4-E4B-it)", flush=True)
    corpus = phase1_generate_grounded_corpus()

    all_texts = []
    for d in (corpus["train"], corpus["unseen"]):
        for v in d.values():
            all_texts.extend(v)
    vocab = CharVocab(all_texts)
    print(f"  Built ZERO-PRETRAINING Japanese CharVocab: {vocab.size} unique chars", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== PHASE 2: PyTorch GPU Training (Device: {device}) ===", flush=True)

    rl_res, _ = train_stage4b(
        "Pure_RL_Stage4b",
        os.path.join(OUT_DIR, "stage3_6_pure_rl_stage36.pt"),
        wm_weight=0.0, corpus=corpus, vocab=vocab, device=device, n_updates=550, seed=42,
    )
    wm_res, wm_ckpt = train_stage4b(
        "WM_4step_Stage4b",
        os.path.join(OUT_DIR, "stage3_6_wm_4step_stage36.pt"),
        wm_weight=1.5, corpus=corpus, vocab=vocab, device=device, n_updates=550, seed=42,
    )
    torch.cuda.empty_cache()

    live_res = phase3_live_dialogue_4b(wm_ckpt, corpus, vocab)

    summary = {
        "stage": "Stage 4b (Spatially Grounded 3D World Model x Gemma-4-E4B-it)",
        "total_elapsed_s": round(time.time() - t_all, 1),
        "char_vocab_size": vocab.size,
        "Pure_RL_Stage4b": rl_res,
        "WM_4step_Stage4b": wm_res,
        "Phase3_Live_Dialogue": live_res,
    }
    with open(os.path.join(OUT_DIR, "stage4b_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSTAGE 4b COMPLETE in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
