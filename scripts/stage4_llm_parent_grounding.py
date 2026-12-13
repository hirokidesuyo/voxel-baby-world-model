"""
STAGE 4: 3D World Model x External LLM Parent (Gemma-4-E4B-it)
Bidirectional Natural Language Grounding with ZERO Pretraining & ZERO Language Rewards in the Baby!

Three VRAM-safe, non-overlapping phases on RTX 3060 (6GB VRAM):
  Phase 1: Launch real external LLM (Gemma-4-E4B-it via llama-server.exe) to generate:
           - Diverse natural Japanese child-directed speech (Training pool: 14 utterances/zone)
           - STRICT ZERO-LEAKAGE Unseen Paraphrase Test Set (8 utterances/zone, zero overlap)
           Shut down llama-server to free 100% GPU VRAM.
  Phase 2: Train Pure_RL_Stage4 vs WM_4step_Stage4 on GPU (warm-started from Stage 3.6,
           with a COMPLETELY UNTRAINED character-level Japanese Auditory GRU encoder).
           - 50% Parent Natural Language 3D Guidance (all 3 zones INVISIBLE at t=0 -> MUST listen!)
           - 50% Stage 3.6 Bidirectional Retention (6-word proto-speech + zero-shot)
           Evaluate: Seen Japanese Nav, UNSEEN Paraphrase Nav (chance=33.3%), Muted Parent Ablation,
           t=0 Cross-Modal 3D Concept Linear Probe (from heard Japanese BEFORE moving!),
           and Stage 3.6 6-Word Zero-Shot Retention.
  Phase 3: Relaunch LIVE Gemma-4-E4B-it (GPU) + Trained WM_4step Baby (CPU) for 12 LIVE 1-on-1
           bidirectional episodes:
           - 6 Live Parent->Baby episodes (Gemma generates brand-new Japanese on the fly -> Baby navigates 3D)
           - 6 Live Baby->Parent episodes (Baby vocalizes proto-speech incl. unseen ウソ/マト ->
             LIVE Gemma interprets baby's utterance + 3D state with NO rule table, drops item & replies in Japanese!)
"""
import os
import sys
import json
import time
import re
import subprocess
import urllib.request
import urllib.error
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
from stage3_6_single_word_grounding import Voxel3DStage36World, TREAT_RGB

LLAMA_SERVER = r"D:\llama.cpp\llama-server.exe"
MODEL_PATH = r"D:\models\gemma-4-e4b\gemma-4-E4B-it-Q4_K_M.gguf"
PORT = 18089
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_DIR = r"D:\voxel_baby_exp"

ZONE_DESC_JA = {
    0: "北の高い木のたなの上（z=1、のぼる場所）",
    1: "南西のひだりのゆか（z=0、ひだり下のすみ）",
    2: "南東のみぎのゆか（z=0、みぎ下のすみ）",
}


# =====================================================================
# External LLM Server Management (Gemma-4-E4B-it via llama-server.exe)
# =====================================================================
class LlamaServerManager:
    def __init__(self, port=PORT):
        self.port = port
        self.proc = None

    def start(self, timeout=90):
        cmd = [
            LLAMA_SERVER,
            "-m", MODEL_PATH,
            "--port", str(self.port),
            "-ngl", "99",
            "-c", "2048",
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
                    if r.status == 200:
                        data = json.loads(r.read().decode("utf-8"))
                        if data.get("status") == "ok":
                            print(f"  [LLM] Gemma-4-E4B-it server ready in {time.time()-t0:.1f}s", flush=True)
                            return True
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError("llama-server failed to become healthy within timeout")

    def chat(self, system_prompt, user_prompt, max_tokens=1024, temperature=0.75):
        payload = json.dumps({
            "model": "gemma-4-e4b",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max(max_tokens, 512),
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{BASE_URL}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            txt = (msg.get("content") or "").strip()
            txt = re.sub(r"<thought>.*?</thought>", "", txt, flags=re.DOTALL).strip()
            return txt

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=8)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
            time.sleep(1.5)
            print("  [LLM] Gemma-4-E4B-it server stopped (VRAM freed).", flush=True)


def parse_ja_lines(text, n_max=16):
    lines = []
    for raw in text.splitlines():
        s = re.sub(r"^[\s\d\.\-\*・（）\(\)「」\"']+", "", raw).strip()
        s = s.strip("「」\"' ")
        if 4 <= len(s) <= 28 and not any(w in s for w in ["以下", "リスト", "例:", "了解", "はい"]):
            if s not in lines:
                lines.append(s)
        if len(lines) >= n_max:
            break
    return lines


def phase1_generate_llm_corpus():
    corpus_path = os.path.join(OUT_DIR, "stage4_llm_utterances.json")
    print("\n=== PHASE 1: Real Gemma-4-E4B-it Japanese Child-Directed Speech Generation ===", flush=True)
    srv = LlamaServerManager()
    srv.start()
    try:
        sys_p = (
            "あなたは3D空間で赤ちゃんに話しかける優しい親です。"
            "指示された場所におやつやごはんを置いたことを伝える、短く自然な日本語の語りかけ（1文6〜16文字程度）を"
            "番号なしで1行に1文ずつ出力してください。前置きや説明は一切書かないでください。"
        )
        train_pool = {}
        unseen_pool = {}
        for z in (0, 1, 2):
            u_train = (
                f"場所: {ZONE_DESC_JA[z]}\n"
                "赤ちゃんにこの場所におやつがあることを教える自然な日本語を14パターン作ってください。"
                "ひらがな多めで、いろいろな言い回しを使ってください。"
            )
            raw_tr = srv.chat(sys_p, u_train, max_tokens=360, temperature=0.8)
            tr_lines = parse_ja_lines(raw_tr, n_max=14)

            u_unseen = (
                f"場所: {ZONE_DESC_JA[z]}\n"
                f"以下の文とは言い回しを変えた、新しい言い換え表現を8パターン作ってください:\n"
                + "\n".join(tr_lines[:8])
            )
            raw_un = srv.chat(sys_p, u_unseen, max_tokens=260, temperature=0.85)
            un_lines = [s for s in parse_ja_lines(raw_un, n_max=12) if s not in tr_lines][:8]

            # Safety check for minimum count
            if len(tr_lines) < 6 or len(un_lines) < 4:
                raise RuntimeError(f"Insufficient utterances generated for zone {z}: tr={len(tr_lines)}, un={len(un_lines)}")

            train_pool[str(z)] = tr_lines
            unseen_pool[str(z)] = un_lines
            print(f"  Zone {z} ({ZONE_DESC_JA[z]}): train={len(tr_lines)}, unseen={len(un_lines)}", flush=True)
            print(f"    Train sample:  {tr_lines[:2]}", flush=True)
            print(f"    Unseen sample: {un_lines[:2]}", flush=True)

        corpus = {"model": "gemma-4-E4B-it-Q4_K_M", "train": train_pool, "unseen": unseen_pool}
        with open(corpus_path, "w", encoding="utf-8") as f:
            json.dump(corpus, f, ensure_ascii=False, indent=2)
        return corpus
    finally:
        srv.stop()


# =====================================================================
# Character-Level Vocabulary (ZERO Pretraining)
# =====================================================================
class CharVocab:
    def __init__(self, texts):
        chars = sorted(set("".join(texts)))
        self.c2i = {"<PAD>": 0, "<UNK>": 1}
        for c in chars:
            if c not in self.c2i:
                self.c2i[c] = len(self.c2i)
        self.max_len = 28

    def encode(self, text):
        ids = [self.c2i.get(c, 1) for c in text[:self.max_len]]
        if len(ids) < self.max_len:
            ids += [0] * (self.max_len - len(ids))
        return ids

    @property
    def size(self):
        return len(self.c2i)


# =====================================================================
# Stage 4 World: 50% Hidden-Goal Natural Japanese 3D Guidance + 50% Stage 3.6
# =====================================================================
class Voxel3DStage4World(Voxel3DStage36World):
    def __init__(self, rng, train_utterances, vocab, guidance_prob=0.50):
        self.train_utterances = train_utterances
        self.vocab = vocab
        self.guidance_prob = guidance_prob
        self.is_guidance = False
        self.parent_text = ""
        self.parent_ids = [0] * vocab.max_len
        self.guidance_zone = -1
        self.guidance_ate = False
        super().__init__(rng, allowed_cells=TRAIN_CELLS, single_word_prob=0.30)

    def reset(self, force_mode=None, force_zone=None, force_text=None, force_cell=None):
        self.guidance_ate = False
        if force_mode == "guidance" or (force_mode is None and self.rng.random() < self.guidance_prob):
            self.is_guidance = True
            self.is_zone_only = False
            self.cell = -1
            self.target_need = -1
            z = int(self.rng.integers(0, 3)) if force_zone is None else int(force_zone)
            self.guidance_zone = z
            self.target_zone = z

            # Start at neutral center-south floor (2,3,0): ALL 3 zones are OUTSIDE 3x3x3 view!
            self.x, self.y, self.z = 2, 3, 0
            v = float(self.rng.uniform(7.5, 9.5))
            self.hunger = v; self.thirst = v; self.warmth = v
            self.hp = 20.0
            bx, by, bz = ZONE_SPOTS[z]
            self.block = [bx, by, bz, 3, 18]  # Hidden green treat at announced 3D zone (ttl=18)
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

        # Guidance episode: pure 3D physical navigation + eat (ZERO language reward!)
        self.step_count += 1
        reward = -0.01  # mild time pressure to navigate directly to the announced 3D zone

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
                    reward += 1.8  # Homeostatic recovery upon eating!
                    self.block = None
                    self.guidance_ate = True

        if action != 4 and self.z > 0 and not self._is_solid(self.x, self.y, self.z - 1):
            self.z -= 1

        if action >= 7:
            self.last_heard = action - 6
            reward -= 0.015
        else:
            self.last_heard = 0

        if self.block is not None:
            self.block[4] -= 1
            if self.block[4] <= 0:
                self.block = None

        done = self.guidance_ate or (self.step_count >= 16)
        return self.get_obs(), reward, done


# =====================================================================
# Stage 4 Baby Network: Stage 3.6 Backbone + UNTRAINED CharAuditoryEncoder
# =====================================================================
class Stage4NaturalLangWorldModelNet(nn.Module):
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
        # ZERO-PRETRAINING character-level Japanese auditory cortex
        self.char_emb = nn.Embedding(vocab_size, 24, padding_idx=0)
        self.char_gru = nn.GRU(24, 32, num_layers=1, batch_first=True)
        self.lang_proj = nn.Sequential(
            nn.Linear(32, d_model),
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
        print(f"  Warm-started {loaded} tensors from {os.path.basename(ckpt_path)} (CharAuditoryEncoder is 100% FRESH/UNTRAINED!)", flush=True)

    def encode_lang(self, lang_ids_b):
        # lang_ids_b: (B, L) long tensor; all-zeros -> silent parent
        has_lang = (lang_ids_b.sum(dim=1) > 0).float().unsqueeze(-1)  # (B, 1)
        emb = self.char_emb(lang_ids_b)  # (B, L, 24)
        _, h_lang = self.char_gru(emb)   # (1, B, 32)
        return self.lang_proj(h_lang.squeeze(0)) * has_lang  # (B, d_model)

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


# =====================================================================
# Quantitative Evaluations (Navigation + Unseen Paraphrase + Probe + Retention)
# =====================================================================
def eval_guidance_nav(model, utterances_dict, vocab, device, n_per_zone=60, mute_lang=False, seed=4040):
    model.eval()
    rng = np.random.default_rng(seed)
    env = Voxel3DStage4World(rng, utterances_dict, vocab, guidance_prob=1.0)
    zone_hits = {0: 0, 1: 0, 2: 0}
    latents_t0, labels_t0 = [], []

    with torch.no_grad():
        for z in (0, 1, 2):
            pool = utterances_dict[str(z)]
            for t in range(n_per_zone):
                txt = "" if mute_lang else pool[t % len(pool)]
                obs = env.reset(force_mode="guidance", force_zone=z, force_text=txt)
                h = torch.zeros(1, 1, model.d_model, device=device)
                lang_t = torch.tensor([env.parent_ids], dtype=torch.long, device=device)
                lang_feat = model.encode_lang(lang_t)

                for step_i in range(16):
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    # Parent speaks at t=0..2 (initial utterance), silent thereafter -> baby must remember in GRU!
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

    # t=0 Cross-Modal 3D Concept Linear Probe (predicting announced 3D zone BEFORE taking a single step!)
    X = np.array(latents_t0, dtype=np.float32)
    y = np.array(labels_t0, dtype=np.int64)
    # 70/30 split linear ridge classifier
    perm = np.random.default_rng(123).permutation(len(X))
    n_tr = int(0.7 * len(X))
    Xtr, ytr = X[perm[:n_tr]], y[perm[:n_tr]]
    Xte, yte = X[perm[n_tr:]], y[perm[n_tr:]]
    Ytr_oh = np.eye(3, dtype=np.float32)[ytr]
    W = np.linalg.solve(Xtr.T @ Xtr + 1.0 * np.eye(Xtr.shape[1]), Xtr.T @ Ytr_oh)
    probe_acc = round(100.0 * float((np.argmax(Xte @ W, axis=1) == yte).mean()), 1)

    return {"overall": overall, "per_zone": per_zone, "t0_concept_probe_acc": probe_acc}


def eval_stage36_retention(model, vocab, device, n_trials_per_cell=80, seed=7070):
    model.eval()
    rng = np.random.default_rng(seed)
    env = Voxel3DStage36World(rng, allowed_cells=list(range(9)), single_word_prob=0.0)
    train_accs, hold_accs = [], []
    with torch.no_grad():
        for cell in range(9):
            need, zone = cell // 3, cell % 3
            exact = 0
            for _ in range(n_trials_per_cell):
                obs = env.reset(force_cell=cell)
                h = torch.zeros(1, 1, model.d_model, device=device)
                emitted = []
                for _ in range(28):
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    logits, _, _, h = model.step_gru(obs_t, h, None)
                    act = int(torch.distributions.Categorical(logits=logits).sample().item())
                    obs, _, done = env.step(act)
                    if act >= 7:
                        emitted.append(act - 6)
                        if len(emitted) >= 2:
                            break
                    if done:
                        break
                if len(emitted) >= 2 and emitted[0] == (need + 1) and emitted[1] == (zone + 4):
                    exact += 1
            acc = 100.0 * exact / n_trials_per_cell
            if cell in TRAIN_CELLS:
                train_accs.append(acc)
            else:
                hold_accs.append(acc)
    return {
        "train7": round(float(np.mean(train_accs)), 1),
        "holdout2": round(float(np.mean(hold_accs)), 1),
    }


# =====================================================================
# Phase 2: Train Pure_RL_Stage4 vs WM_4step_Stage4 on GPU
# =====================================================================
def train_stage4(name, ckpt_path, wm_weight, corpus, vocab, device, n_updates=450, seed=42):
    print(f"\n--- Training {name} (wm_weight={wm_weight}, n_updates={n_updates}) ---", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = Stage4NaturalLangWorldModelNet(vocab.size).to(device)
    model.warm_start_from_stage36(ckpt_path, device)

    # Zero-leakage check at u=0
    u0_unseen = eval_guidance_nav(model, corpus["unseen"], vocab, device, n_per_zone=30, seed=9001)
    print(f"  [{name} u=0 ZERO-LEAKAGE] UnseenJP_Nav={u0_unseen['overall']:.1f}% (chance=33.3%) | t0_Probe={u0_unseen['t0_concept_probe_acc']:.1f}%", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=4e-4)
    n_envs = 16
    rollout_len = 32
    envs = [Voxel3DStage4World(np.random.default_rng(seed + 100 + i), corpus["train"], vocab, guidance_prob=0.55) for i in range(n_envs)]
    obs_list = [e.reset() for e in envs]
    h = torch.zeros(1, n_envs, model.d_model, device=device)

    t0 = time.time()
    for u in range(1, n_updates + 1):
        model.train()
        obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf, lang_buf, step_in_ep_buf = [], [], [], [], [], [], [], []
        h_init = h.detach()

        for _ in range(rollout_len):
            obs_np = np.stack(obs_list, axis=0)
            obs_t = torch.tensor(obs_np, dtype=torch.float32, device=device)
            # Parent speaks Japanese during first 3 steps of guidance episode; silent after -> GRU memory!
            l_ids = [e.parent_ids if (e.is_guidance and e.step_count < 3) else [0] * vocab.max_len for e in envs]
            l_t = torch.tensor(l_ids, dtype=torch.long, device=device)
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

            rews, dones = [], []
            new_obs_list = []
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

        # Bootstrap value
        with torch.no_grad():
            obs_last = torch.tensor(np.stack(obs_list, axis=0), dtype=torch.float32, device=device)
            l_last = torch.tensor([e.parent_ids if (e.is_guidance and e.step_count < 3) else [0] * vocab.max_len for e in envs], dtype=torch.long, device=device)
            _, next_val, _, _ = model.step_gru(obs_last, h, model.encode_lang(l_last))

        # GAE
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

        # Forward pass with grad
        h_cur = h_init
        pi_losses, v_losses, ent_losses, wm_losses = [], [], [], []
        h_seq = []
        for t in range(rollout_len):
            lf = model.encode_lang(lang_buf[t])
            logits, val, h_vec, h_cur = model.step_gru(obs_buf[t], h_cur, lf)
            h_seq.append(h_vec)
            dist = torch.distributions.Categorical(logits=logits)
            lp = dist.log_prob(act_buf[t])
            ratio = torch.exp(lp - logp_buf[t])
            s1 = ratio * adv[t]
            s2 = torch.clamp(ratio, 0.8, 1.2) * adv[t]
            pi_losses.append(-torch.min(s1, s2).mean())
            v_losses.append(F.mse_loss(val, ret[t]))
            ent_losses.append(dist.entropy().mean())
            # Reset hidden state on done
            mask = (1.0 - done_buf[t]).view(1, n_envs, 1)
            h_cur = h_cur * mask

        # 4-step open-loop latent imagination World Model loss
        wm_loss = torch.tensor(0.0, device=device)
        if wm_weight > 0.0:
            H_imag = 4
            wm_terms = []
            for t in range(rollout_len - H_imag):
                z = h_seq[t]
                valid = torch.ones(n_envs, device=device)
                for k in range(H_imag):
                    valid = valid * (1.0 - done_buf[t + k])
                    a_oh = F.one_hot(act_buf[t + k], N_ACTIONS).float()
                    z, pred_obs = model.imagine_step(z, a_oh)
                    target_obs = obs_buf[t + k + 1]
                    mse_per_env = ((pred_obs - target_obs) ** 2).mean(dim=-1)
                    if valid.sum() > 0:
                        wm_terms.append((mse_per_env * valid).sum() / (valid.sum() + 1e-6))
            if wm_terms:
                wm_loss = torch.stack(wm_terms).mean()

        loss = (
            torch.stack(pi_losses).mean()
            + 0.5 * torch.stack(v_losses).mean()
            - 0.015 * torch.stack(ent_losses).mean()
            + wm_weight * wm_loss
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if u in (150, 300, n_updates):
            ev_seen = eval_guidance_nav(model, corpus["train"], vocab, device, n_per_zone=40, seed=5000 + u)
            ev_unseen = eval_guidance_nav(model, corpus["unseen"], vocab, device, n_per_zone=40, seed=6000 + u)
            print(
                f"  [{name} u={u}/{n_updates} {time.time()-t0:.1f}s] "
                f"SeenJP={ev_seen['overall']:.1f}% | UNSEEN_Paraphrase={ev_unseen['overall']:.1f}% "
                f"(t0_Probe={ev_unseen['t0_concept_probe_acc']:.1f}%)",
                flush=True,
            )

    # Full final evaluation
    final_seen = eval_guidance_nav(model, corpus["train"], vocab, device, n_per_zone=60, seed=8100)
    final_unseen = eval_guidance_nav(model, corpus["unseen"], vocab, device, n_per_zone=60, seed=8200)
    final_muted = eval_guidance_nav(model, corpus["unseen"], vocab, device, n_per_zone=60, mute_lang=True, seed=8300)
    final_ret = eval_stage36_retention(model, vocab, device, n_trials_per_cell=80, seed=8400)

    save_name = f"stage4_{name.lower()}.pt"
    torch.save(model.state_dict(), os.path.join(OUT_DIR, save_name))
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
    return res, os.path.join(OUT_DIR, save_name)


# =====================================================================
# Phase 3: LIVE 1-on-1 Bidirectional Dialogue with Gemma-4-E4B-it!
# =====================================================================
def phase3_live_dialogue(wm_ckpt_path, corpus, vocab):
    print("\n=== PHASE 3: LIVE 1-on-1 Bidirectional Dialogue (Gemma-4-E4B-it <-> WM_4step Baby) ===", flush=True)
    # Load baby on CPU so Gemma-4-E4B gets 100% of 6GB VRAM
    cpu = torch.device("cpu")
    model = Stage4NaturalLangWorldModelNet(vocab.size).to(cpu)
    model.load_state_dict(torch.load(wm_ckpt_path, map_location=cpu, weights_only=True))
    model.eval()

    srv = LlamaServerManager()
    srv.start()
    transcripts = []
    p2b_hits = 0
    b2p_hits = 0

    try:
        # --- Direction 1: LIVE Parent -> Baby (6 episodes, 2 per zone) ---
        print("\n[Live Direction 1: Gemma-4-E4B speaks brand-new Japanese -> Baby navigates 3D]", flush=True)
        rng = np.random.default_rng(9999)
        env = Voxel3DStage4World(rng, corpus["unseen"], vocab, guidance_prob=1.0)
        for ep in range(6):
            z = ep % 3
            live_ja = srv.chat(
                "あなたは3D空間で赤ちゃんに話しかける優しい親です。1文だけ（8〜16文字、ひらがな多め）自然な日本語で出力してください。",
                f"今、{ZONE_DESC_JA[z]}におやつを置きました。赤ちゃんに教える新しいひとことを1文だけ言ってください。",
                max_tokens=45,
                temperature=0.85,
            )
            live_ja = parse_ja_lines(live_ja, n_max=1)
            live_ja = live_ja[0] if live_ja else corpus["unseen"][str(z)][0]

            obs = env.reset(force_mode="guidance", force_zone=z, force_text=live_ja)
            h = torch.zeros(1, 1, model.d_model, device=cpu)
            with torch.no_grad():
                lf = model.encode_lang(torch.tensor([env.parent_ids], dtype=torch.long, device=cpu))
                path = [(env.x, env.y, env.z)]
                for step_i in range(16):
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
            entry = {
                "direction": "Parent->Baby",
                "target_zone": z,
                "zone_desc": ZONE_DESC_JA[z],
                "live_parent_ja": live_ja,
                "baby_steps": len(path) - 1,
                "final_pos": list(path[-1]),
                "success": ok,
            }
            transcripts.append(entry)
            print(f"  Ep {ep+1} (Zone {z}): 親「{live_ja}」 -> Baby {len(path)-1}歩 {path[-1]} [{'SUCCESS' if ok else 'MISS'}]", flush=True)

        # --- Direction 2: LIVE Baby -> Parent (6 episodes, including unseen ウソ & マト!) ---
        print("\n[Live Direction 2: Baby vocalizes proto-speech -> LIVE Gemma-4-E4B interprets & replies]", flush=True)
        test_cells = [0, 4, 8, 5, 7, 7]  # 0=ピカ, 4=ウト, 8=マソ, 5=ウソ(HOLDOUT), 7=マト(HOLDOUT)x2
        need_ja = {0: "おなかがすいた(ごはん)", 1: "のどがかわいた(おみず)", 2: "さむい(あたたかいもの)"}
        env36 = Voxel3DStage36World(np.random.default_rng(7777), allowed_cells=list(range(9)), single_word_prob=0.0)
        parent_sys = (
            "あなたは3D空間の赤ちゃんの親です。赤ちゃんは6つの原始語を話します。\n"
            "欲求語: ピ=ごはん(0), ウ=おみず(1), マ=あたたかいもの(2)\n"
            "場所語: カ=北高台(0), ト=南西床(1), ソ=南東床(2)\n"
            "赤ちゃんは語順が逆（例: トマ、ソウ）になったり、言い淀むこともあります。\n"
            "赤ちゃんの発声と現在位置から意図を読み取り、必ず次のJSON形式だけで答えてください:\n"
            '{"need": 0か1か2, "zone": 0か1か2, "reply": "赤ちゃんへの優しい日本語の返事(15文字以内)"}'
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
                        if len(emitted) >= 3:
                            break
                    if done:
                        break
            spoken = "".join(emitted) if emitted else "(無言)"
            user_msg = (
                f"赤ちゃんの現在3D位置: ({env36.x}, {env36.y}, z={env36.z})\n"
                f"赤ちゃんの発声: 「{spoken}」\n"
                "どの物資(need: 0/1/2)をどの場所(zone: 0/1/2)に落としてあげますか？JSONのみで答えてください。"
            )
            raw_reply = srv.chat(parent_sys, user_msg, max_tokens=90, temperature=0.2)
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
            entry = {
                "direction": "Baby->Parent",
                "cell": cell,
                "tag": tag,
                "true_need": true_need,
                "true_zone": true_zone,
                "baby_spoken": spoken,
                "llm_pred_need": pred_need,
                "llm_pred_zone": pred_zone,
                "llm_reply_ja": ja_reply,
                "success": ok,
            }
            transcripts.append(entry)
            print(
                f"  Ep {idx+1} [{tag} cell{cell}: {need_ja[true_need]}@{ZONE_DESC_JA[true_zone][:4]}]: "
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
    print("STAGE 4: 3D World Model x External LLM Parent (Gemma-4-E4B-it)", flush=True)
    corpus = phase1_generate_llm_corpus()

    all_texts = []
    for d in (corpus["train"], corpus["unseen"]):
        for v in d.values():
            all_texts.extend(v)
    vocab = CharVocab(all_texts)
    print(f"  Built ZERO-PRETRAINING Japanese CharVocab: {vocab.size} unique chars", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== PHASE 2: PyTorch GPU Training (Device: {device}) ===", flush=True)

    rl_res, rl_ckpt = train_stage4(
        "Pure_RL_Stage4",
        os.path.join(OUT_DIR, "stage3_6_pure_rl_stage36.pt"),
        wm_weight=0.0,
        corpus=corpus,
        vocab=vocab,
        device=device,
        n_updates=450,
        seed=42,
    )
    wm_res, wm_ckpt = train_stage4(
        "WM_4step_Stage4",
        os.path.join(OUT_DIR, "stage3_6_wm_4step_stage36.pt"),
        wm_weight=1.5,
        corpus=corpus,
        vocab=vocab,
        device=device,
        n_updates=450,
        seed=42,
    )

    # Free GPU VRAM completely before launching Gemma-4-E4B for Phase 3!
    torch.cuda.empty_cache()

    live_res = phase3_live_dialogue(wm_ckpt, corpus, vocab)

    summary = {
        "stage": "Stage 4 (3D World Model x Gemma-4-E4B-it Bidirectional Grounding)",
        "total_elapsed_s": round(time.time() - t_all, 1),
        "char_vocab_size": vocab.size,
        "Pure_RL_Stage4": rl_res,
        "WM_4step_Stage4": wm_res,
        "Phase3_Live_Dialogue": live_res,
    }
    with open(os.path.join(OUT_DIR, "stage4_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nSTAGE 4 COMPLETE in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
