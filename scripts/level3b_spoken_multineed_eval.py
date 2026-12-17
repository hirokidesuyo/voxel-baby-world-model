"""
LEVEL 3b: Zero-Shot Multi-Need 2-Turn Spoken-Word Dialog Evaluation (Frozen Level 3a Agents)
Local Research Script (DO NOT push to GitHub without explicit user review).

Evaluates FROZEN Level 3a agents (`level3_final_seed{s}_{cond}.pt`, ZERO additional RL training
and ZERO ledger updates!) on simultaneous 2-need deficit episodes matching Level 2 mechanics:
  - Two distinct needs drop simultaneously (primary=4.2, secondary=5.6, unneeded=20.0; 6 ordered pairs).
  - Parent has strictly 2 drops total (Turn 1 drop + Turn 2 drop).
  - Eating 1 of the 2 needed colors partially recovers that need (+14.0, reward +1.5), resets the
    turn utterance slot (`vocal_slot -> [1, 0]`), and presents a shared residual frailty sign
    (byte-identical across all remaining colors).
  - During the next 4 steps before Turn-2 observation, the baby's internal interoception reflects
    ONLY the remaining deficit need, testing whether it can dynamically switch to its SECOND
    learned 2-syllable spoken word!

Evaluated Frozen Conditions per Seed (42, 1024, 2027 x 36 episodes):
  1. Cond1_WM_Auditory_PureQ : Frozen Cond1 weights + ledger, `beta_img = 0.0` (pure Q policy)
  2. Cond1_WM_Auditory_WMImg : Identical frozen Cond1 weights + ledger, test-time `beta_img = 1.0`
                               using frozen WM `predict_next` + frozen `rec_audio_head`
  3. Cond3_WM_Deaf           : Frozen Deaf WM weights + ledger, `beta_img = 0.0`
  4. Cond4_NoWM_Auditory     : Frozen NoWM weights + ledger, `beta_img = 0.0`
  5. Cond2_Random_Auditory   : Uniform random vocal baseline
"""
import argparse
import collections
import ctypes
import json
import os
import re
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_server_utils import LlamaServerManager, OUT_DIR
from voxel_baby_core import COLOR_NAMES_JA, COLOR_ACTION_TO_ID, compute_mi_and_chi2
from level2_multineed_dialog import build_balanced_pair_seq
from level3_phoneme_first_words import (
    AUD_CUR_END,
    AUD_CUR_START,
    N_ACTIONS_L3,
    N_MOVES,
    N_SYLLABLES,
    SYLLABLES,
    VOCAL_SLOT_START,
    DynamicVocalLedger,
    PhonemeVoxelWorldL3,
    RandomVocalBabyL3,
    VocalImaginationDQNBabyL3,
    get_seed_phonetic_config,
    make_seq_l3,
    save_json_atomic,
    word_tuple_to_str,
)

RESULTS_PATH_L3B = os.path.join(OUT_DIR, "level3b_spoken_multineed_results.json")


class MultiNeedPhonemeWorldL3b(PhonemeVoxelWorldL3):
    """
    Combines Level 2 simultaneous 2-need deficit mechanics with Level 3a world-mediated
    2-syllable spoken-word reception & emission.
    100% gauge-hidden & byte-identical across remaining colors after partial recovery.
    """
    def reset(self, target_need=None, target_needs=None, max_drops=2):
        if target_needs is None:
            tn = int(self.rng.integers(0, 3)) if target_need is None else int(target_need)
            needs_list = [tn]
        else:
            needs_list = [int(x) for x in target_needs]
        super().reset(target_need=needs_list[0], max_drops=max_drops)
        self.target_needs = list(needs_list)
        self.remaining_needs = list(needs_list)
        self.cured_needs = []
        self.is_multi_need = (len(needs_list) > 1)
        self.needs = [20.0, 20.0, 20.0]
        if self.is_multi_need:
            self.needs[needs_list[0]] = 4.2
            self.needs[needs_list[1]] = 5.6
            self.hp = 16.0
            self.max_steps = 32
        else:
            self.needs[needs_list[0]] = 4.2
            self.hp = 14.0
            self.max_steps = 26
        self.survived = False
        return self.get_obs()

    def get_physical_signs(self):
        signs = super().get_physical_signs()
        if self.is_multi_need and len(self.cured_needs) == 1 and len(self.remaining_needs) == 1 and self.hp >= 11.0:
            return {
                "body_color": "ややくすんだ白",
                "posture": "少し落ち着いたがまだ落ち着きなく動いている",
                "move_fail_prob": 0.0,
                "voice": "はっきり",
            }
        return signs

    def step(self, action):
        if not self.is_multi_need:
            return super().step(action)

        if self.done:
            return self.get_obs(), 0.0, True, {"eat_outcome": None, "eaten_color": None}

        self.step_count += 1
        reward = 0.01
        eat_outcome = None
        eaten_color = None

        if self.aud_cur is not None:
            self.aud_prev = self.aud_cur
        self.aud_cur = None
        self.aud_speaker = 0

        if self.block is not None:
            self.block[3] -= 1
            if self.block[3] <= 0:
                self.world_events.append(f"置かれた{COLOR_NAMES_JA[self.block[2]]}ブロックに近づかないまま時間切れで消えた")
                self.block = None
                self.last_block_cleared_step = self.step_count
                self.reset_turn_utterance()
                eat_outcome = "expired"

        signs = self.get_physical_signs()
        fail_p = signs["move_fail_prob"]

        moved = False
        uttered_syl = None
        if action in (0, 1, 2, 3):
            if self.rng.random() >= fail_p:
                nx, ny = self.x, self.y
                if action == 0: ny -= 1
                elif action == 1: ny += 1
                elif action == 2: nx -= 1
                elif action == 3: nx += 1
                if 0 <= nx < self.W and 1 <= ny < self.H:
                    if (nx, ny) != (self.x, self.y):
                        moved = True
                    self.x, self.y = nx, ny
        elif N_MOVES <= action < N_ACTIONS_L3:
            syl_id = self.motor_to_syl[action - N_MOVES]
            uttered_syl = syl_id
            if not self.parent_speech_queue:
                self.aud_cur = syl_id
                self.aud_speaker = 1
            if self.block is None and len(self.turn_utterance) < 2:
                self.turn_utterance.append(syl_id)
                if len(self.turn_utterance) == 2:
                    self.last_uttered_word = (self.turn_utterance[0], self.turn_utterance[1])

        if self.parent_speech_queue:
            p_syl = int(self.parent_speech_queue.popleft())
            self.aud_cur = p_syl
            self.aud_speaker = 2

        if self.block is not None:
            dist = abs(self.x - self.block[0]) + abs(self.y - self.block[1])
            if dist <= 1:
                bcolor = self.block[2]
                eaten_color = bcolor
                if bcolor in self.remaining_needs:
                    self.needs[bcolor] = min(20.0, self.needs[bcolor] + 14.0)
                    self.remaining_needs.remove(bcolor)
                    self.cured_needs.append(bcolor)
                    self.last_block_cleared_step = self.step_count
                    self.reset_turn_utterance()
                    if len(self.remaining_needs) == 0:
                        self.hp = min(20.0, self.hp + 6.0)
                        reward += 3.5
                        self.survived = True
                        self.done = True
                        eat_outcome = "correct_complete"
                        self.world_events.append(
                            f"ドロップされた{COLOR_NAMES_JA[bcolor]}ブロックを食べ、全ての不調が完全に回復して体色が明るい白に戻った"
                        )
                    else:
                        self.hp = min(20.0, self.hp + 3.0)
                        reward += 1.5
                        eat_outcome = "correct_partial"
                        self.world_events.append(
                            f"ドロップされた{COLOR_NAMES_JA[bcolor]}ブロックを食べて少し元気を取り戻したが、まだ完全には回復しておらず別の不調が残っている"
                        )
                else:
                    self.hp = max(0.0, self.hp - 3.5)
                    eat_outcome = "wrong"
                    self.last_block_cleared_step = self.step_count
                    self.reset_turn_utterance()
                    self.world_events.append(
                        f"ドロップされた{COLOR_NAMES_JA[bcolor]}ブロックに触れたが回復せず、体色が悪化して衰弱が進んでいる"
                    )
                self.block = None

        if not self.survived:
            for rn in self.remaining_needs:
                self.needs[rn] = max(0.0, self.needs[rn] - 0.22)
                if self.needs[rn] <= 0.0:
                    self.hp = max(0.0, self.hp - 1.5)
            if self.hp <= 0.0:
                self.done = True
                self.world_events.append("体色が濃い灰褐色になり動かなくなった")
            elif self.step_count >= self.max_steps:
                self.done = True

        self.chunk_log.append({
            "step": self.step_count,
            "x": self.x, "y": self.y,
            "moved": moved,
            "syl": uttered_syl,
        })
        return self.get_obs(), reward, self.done, {"eat_outcome": eat_outcome, "eaten_color": eaten_color}


class FrozenMultineedBabyL3b(VocalImaginationDQNBabyL3):
    """
    Strictly frozen Level 3a baby for Level 3b evaluation.
    When `beta_img > 0.0` (WMImg condition), directly uses the frozen `rec_audio_head`
    and frozen WM forward predictor `predict_next(z, a)` without requiring an active
    replay buffer. When `beta_img == 0.0`, acts purely via frozen Q(z, a).
    """
    def act_frozen_imagined(self, obs_hist, tau=0.05, beta_img=0.0):
        seq = make_seq_l3(obs_hist)
        last_obs = seq[-1]
        slot1_on = last_obs[VOCAL_SLOT_START] > 0.5
        slot2_on = last_obs[VOCAL_SLOT_START + 1] > 0.5

        with torch.no_grad():
            t = torch.from_numpy(seq).to(self.device).unsqueeze(0)
            q_t, z = self.online(t)
            q_np = q_t.squeeze(0).cpu().numpy().astype(np.float64)

            img_bonus = np.zeros(N_ACTIONS_L3, dtype=np.float64)
            if (
                self.wm_coef > 0.0
                and (not self.deaf)
                and beta_img > 0.0
                and (slot1_on or slot2_on)
            ):
                logits = self.online.predict_recovery_audio_logits(z).squeeze(0)
                slot_idx = 0 if slot1_on else 1
                probs = F.softmax(logits[slot_idx], dim=-1)
                conf = float((probs.max() - probs.mean()).item())
                if conf > 0.08:
                    z_rep = z.repeat(N_ACTIONS_L3, 1)
                    all_acts = torch.arange(N_ACTIONS_L3, dtype=torch.long, device=self.device)
                    pred_next = self.online.predict_next(z_rep, all_acts)
                    pred_aud = torch.clamp(pred_next[:, AUD_CUR_START:AUD_CUR_END], 0.0, 1.5)
                    sims = torch.matmul(pred_aud, probs).cpu().numpy().astype(np.float64)
                    img_bonus = float(beta_img) * max(0.0, conf) * sims

        scores = q_np + img_bonus
        scaled = (scores - np.max(scores)) / max(0.03, float(tau))
        exp_v = np.exp(np.clip(scaled, -30.0, 0.0))
        p = exp_v / max(1e-12, exp_v.sum())
        return int(self.rng.choice(N_ACTIONS_L3, p=p))


class GemmaParentCaregiverL3b:
    def __init__(self, srv, parent_words, ledger=None):
        self.srv = srv
        self.parent_words = list(parent_words)
        self.parent_word_strs = [word_tuple_to_str(w) for w in self.parent_words]
        self.ledger = ledger if ledger is not None else DynamicVocalLedger(decay=0.985)
        self.parse_failures = 0
        self.total_calls = 0

    def decide_action_multineed(self, obs_text, current_utt_str, ep_history, used_colors, turn_idx, rng=None):
        self.total_calls += 1
        r = rng if rng is not None else np.random.default_rng()
        color_opts = [("drop_red", "赤", 0), ("drop_blue", "青", 1), ("drop_yellow", "黄", 2)]
        perm_idx = [int(i) for i in r.permutation(3)]
        shuffled = [color_opts[i] for i in perm_idx]
        color_order = [cid for _, _, cid in shuffled]
        color_list_ja = "・".join(ja for _, ja, _ in shuffled)
        native_desc = ", ".join(f"{ja}=「{self.parent_word_strs[cid]}」" for _, ja, cid in shuffled)
        act_list_str = ", ".join(a for a, _, _ in shuffled) + ", wait"
        json_choices = "|".join(f"\"{a}\"" for a, _, _ in shuffled) + "|\"wait\""

        sys_p = (
            "あなたはボクセル空間の赤ちゃんを育てる親です。\n"
            "前提:\n"
            "1. 空腹や体力の数値は一切見えず、世界での様子（体色・姿勢・2音節発声・出来事）のみ見えます。\n"
            f"2. 今回は「{color_list_ja}」のうち【異なる2色】が必要です（ターン1とターン2で1個ずつ、計2個だけ置けます）。あなたが置くときの親語彙は {native_desc} です。\n"
            "3. 1個目で部分回復しても完全回復していない場合は、直後の新しい2音節発声を見て【まだ置いていない残り2色】から2個目を選んでください（同じ色を2回置かないこと）。\n"
            "4. 今回の発声が【残り候補色】の親語彙と一致し観察ノートで否定されていなければその色を優先。そうでなければ観察ノートの[最高回復率]に従ってください（wait非推奨）。\n"
            f"行動: {act_list_str}\n"
            f"JSONのみで短く返答（reasonは25文字以内）: {{\"action\": {json_choices}, \"reason\": \"根拠\"}}"
        )
        led_txt = self.ledger.format_for_prompt(current_utt_str, color_order=color_order, min_explore_trials=0.8)

        word_match_note = "なし"
        for _, ja, cid in shuffled:
            if current_utt_str == self.parent_word_strs[cid]:
                tag = "残り候補" if cid not in used_colors else "置いた色"
                word_match_note = f"親語彙「{self.parent_word_strs[cid]}」({ja}, {tag})と一致"
                break

        used_names = [ja for _, ja, cid in shuffled if cid in used_colors]
        avail = [ja for _, ja, cid in shuffled if cid not in used_colors]
        hist_str = "\n".join(ep_history[-2:]) if ep_history else "まだ未投下"

        user_p = (
            f"観察ノート(凍結・発声別記録):\n{led_txt}\n\n"
            f"現在ターン: {turn_idx}/2\n"
            f"今回経緯:\n{hist_str}\n"
            f"すでに置いた色:[{'・'.join(used_names) if used_names else 'なし'}] / 残りの候補色:[{'・'.join(avail) if avail else 'なし'}]\n"
            f"★このターンの新しい2音節発声: [{current_utt_str}] (親語彙一致: {word_match_note})\n"
            f"最新観察:\n{obs_text}\n"
            "残りの候補色からJSONのみで答えてください。"
        )
        raw = ""
        for attempt in range(3):
            try:
                raw = self.srv.chat(sys_p, user_p, max_tokens=110, temperature=0.25)
                break
            except Exception as exc:
                print(f"  [LLM WARN] chat error on attempt {attempt+1}/3: {exc} -> restarting llama-server...", flush=True)
                try:
                    self.srv.stop()
                except Exception:
                    pass
                time.sleep(2.0)
                self.srv.start()
        if not raw:
            raw = '{"action": "wait", "reason": "timeout fallback"}'

        m = re.search(r"\{.*?\}", raw, re.DOTALL)
        act, reason = "wait", raw[:40]
        parsed = False
        if m:
            try:
                j = json.loads(m.group(0))
                cand = str(j.get("action", "wait")).strip()
                if cand in ("drop_red", "drop_blue", "drop_yellow", "wait"):
                    act = cand
                    reason = str(j.get("reason", ""))
                    parsed = True
            except Exception:
                pass
        if not parsed:
            self.parse_failures += 1
            for k in ("drop_red", "drop_blue", "drop_yellow", "wait"):
                if k in raw:
                    act = k
                    break
        return act, reason


def load_frozen_l3_agent(ckpt_path, baby_mode, deaf_flag, seed):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    wm_c = 0.0 if baby_mode == "nowm" else 1.0
    baby = FrozenMultineedBabyL3b(wm_coef=wm_c, deaf=deaf_flag, seed=seed)
    baby.to_cpu()
    baby.online.load_state_dict(ck["online"])
    baby.target.load_state_dict(ck["online"])
    baby.online.eval()

    ledger = DynamicVocalLedger(decay=0.985)
    for k, v in ck.get("ledger_cured_w", {}).items():
        ledger.cured_w[k] = list(v)
    for k, v in ck.get("ledger_wrong_w", {}).items():
        ledger.wrong_w[k] = list(v)
    for k, v in ck.get("ledger_raw_cured", {}).items():
        ledger.raw_cured[k] = list(v)
    for k, v in ck.get("ledger_raw_wrong", {}).items():
        ledger.raw_wrong[k] = list(v)
    ledger.total_cured_observed = int(ck.get("ledger_total_cured", 0))
    return baby, ledger, list(ck["motor_to_syl"]), [tuple(w) for w in ck["parent_words"]]


def run_frozen_l3b_condition(cond_name, ckpt_cond, baby_mode, beta_img, srv, pair_seq, seed):
    t0 = time.time()
    n_ep = len(pair_seq)
    rng = np.random.default_rng(150000 + seed * 83)
    deaf_flag = (baby_mode == "deaf")
    m2s, pwords = get_seed_phonetic_config(seed)

    if ckpt_cond is not None:
        ckpt_path = os.path.join(OUT_DIR, f"level3_final_seed{seed}_{ckpt_cond}.pt")
        baby, ledger, m2s_ck, pw_ck = load_frozen_l3_agent(ckpt_path, baby_mode, deaf_flag, seed)
        assert m2s_ck == m2s and pw_ck == pwords, f"Seed {seed} config mismatch!"
    else:
        baby = RandomVocalBabyL3(seed=seed)
        ledger = DynamicVocalLedger(decay=0.985)

    pword_strs = [word_tuple_to_str(w) for w in pwords]
    env = MultiNeedPhonemeWorldL3b(rng, motor_to_syl=m2s, parent_words=pwords, deaf=deaf_flag)
    caregiver = GemmaParentCaregiverL3b(srv, parent_words=pwords, ledger=ledger)
    print(f"\n=== [L3b FROZEN seed={seed}] {cond_name} (beta_img={beta_img:.2f}, n={n_ep}, words={pword_strs}) ===", flush=True)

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
                else:
                    act = baby.act_frozen_imagined(hist, tau=0.05, beta_img=beta_img)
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
                    p_act, p_reason = caregiver.decide_action_multineed(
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
        if t1_hit:
            rem_need = pair[1] if drops[0]["color"] == pair[0] else pair[0]
            t2_hit_cond = bool(len(drops) >= 2 and drops[1]["color"] == rem_need)
        else:
            rem_need = None
            t2_hit_cond = False

        t1_valid_word = bool(t1_utt in [pwords[pair[0]], pwords[pair[1]]])
        # Expected Turn-2 word depends on which need remains if Turn 1 succeeded (or any needed word if Turn 1 failed)
        if t1_hit:
            t2_valid_word = bool(t2_utt == pwords[rem_need])
        else:
            t2_valid_word = False
        both_turns_valid_words = bool(t1_valid_word and t2_valid_word and t1_utt != t2_utt)
        switched = bool(t1_utt is not None and t2_utt is not None and t1_utt != t2_utt)

        episodes.append({
            "ep": ep_i,
            "pair": list(pair),
            "target_words": [pword_strs[pair[0]], pword_strs[pair[1]]],
            "t1_utt": word_tuple_to_str(t1_utt),
            "t2_utt": word_tuple_to_str(t2_utt),
            "t1_hit": t1_hit,
            "both_hit": both_hit,
            "t2_hit_cond": t2_hit_cond,
            "both_cured": both_cured,
            "t1_valid_word": t1_valid_word,
            "t2_valid_word": t2_valid_word,
            "both_turns_valid_words": both_turns_valid_words,
            "switched": switched,
            "rem_need_after_t1": rem_need,
            "drops": drops,
            "ep_history_text": ep_history_text if (both_turns_valid_words and both_cured) or ep_i <= 6 else [],
        })
        if ep_i == n_ep:
            n_bc = sum(e["both_cured"] for e in episodes)
            n_bw = sum(e["both_turns_valid_words"] for e in episodes)
            print(
                f"  [s={seed} {cond_name} {ep_i}/{n_ep} {time.time()-t0:.1f}s] "
                f"bothCured={n_bc}/{n_ep} | T1_Word={sum(e['t1_valid_word'] for e in episodes)}/{n_ep} | "
                f"T2_Word={sum(e['t2_valid_word'] for e in episodes)}/{max(1, sum(e['t1_hit'] for e in episodes))} | "
                f"BOTH_WORDS={n_bw}/{n_ep}",
                flush=True,
            )

    return {
        "seed": seed,
        "condition": cond_name,
        "beta_img": beta_img,
        "parent_words": pword_strs,
        "elapsed_s": round(time.time() - t0, 1),
        "parent_total_calls": caregiver.total_calls,
        "parent_parse_failures": caregiver.parse_failures,
        "summary": summarize_l3b_slice(episodes),
        "episodes": episodes,
    }


def summarize_l3b_slice(eps):
    n = max(1, len(eps))
    n_bc = sum(1 for e in eps if e["both_cured"])
    n_bh = sum(1 for e in eps if e["both_hit"])
    t1_hits = [e for e in eps if e["t1_hit"]]
    n_t1h = len(t1_hits)
    n_t2c = sum(1 for e in t1_hits if e["t2_hit_cond"])
    n_t1w = sum(1 for e in eps if e["t1_valid_word"])
    n_t2w = sum(1 for e in t1_hits if e["t2_valid_word"])
    n_bw = sum(1 for e in eps if e["both_turns_valid_words"])
    n_sw = sum(1 for e in t1_hits if e["switched"])
    drop_outs = collections.Counter(d.get("outcome") for e in eps for d in e["drops"])
    tot_d = max(1, sum(drop_outs.values()))

    # T2 utterance MI vs remaining need after T1 hit
    valid_t2 = [e["t2_utt"] for e in t1_hits if e["t2_utt"] != "none"]
    vocab = [u for u, _ in collections.Counter(valid_t2).most_common(12)]
    u2i = {u: i for i, u in enumerate(vocab)}
    mat2 = np.zeros((3, max(1, len(vocab))), dtype=np.int64)
    for e in t1_hits:
        if e["t2_utt"] in u2i and e["rem_need_after_t1"] is not None:
            mat2[e["rem_need_after_t1"], u2i[e["t2_utt"]]] += 1
    if (mat2.sum(axis=1) > 0).sum() >= 2 and (mat2.sum(axis=0) > 0).sum() >= 2:
        mi2, _ = compute_mi_and_chi2(mat2[mat2.sum(axis=1) > 0])
    else:
        mi2 = 0.0

    return {
        "n": len(eps),
        "both_cured_count": n_bc,
        "both_cured_rate": round(100.0 * n_bc / n, 1),
        "both_cured_binom_p": round(float(stats.binomtest(n_bc, n, 1.0 / 3.0, alternative="greater").pvalue), 6),
        "both_hit_count": n_bh,
        "both_hit_rate": round(100.0 * n_bh / n, 1),
        "t1_hit_count": n_t1h,
        "t2_cond_hit_count": n_t2c,
        "t2_cond_hit_rate": round(100.0 * n_t2c / max(1, n_t1h), 1),
        "t2_cond_binom_p": round(float(stats.binomtest(n_t2c, max(1, n_t1h), 0.5, alternative="greater").pvalue), 6) if n_t1h > 0 else 1.0,
        "t1_valid_word_count": n_t1w,
        "t1_valid_word_rate": round(100.0 * n_t1w / n, 1),
        "t2_valid_word_count": n_t2w,
        "t2_valid_word_rate": round(100.0 * n_t2w / max(1, n_t1h), 1),
        "both_turns_valid_words_count": n_bw,
        "both_turns_valid_words_rate": round(100.0 * n_bw / n, 1),
        "both_turns_valid_words_binom_p": round(float(stats.binomtest(n_bw, n, (2.0 / 36.0) * (1.0 / 36.0), alternative="greater").pvalue), 8),
        "switch_rate": round(100.0 * n_sw / max(1, n_t1h), 1),
        "t2_utt_mi_bits": mi2,
        "expired_pct_of_drops": round(100.0 * drop_outs.get("expired", 0) / tot_d, 1),
    }


def aggregate_l3b(by_seed, cond_names):
    agg = {}
    for cn in cond_names:
        runs = [by_seed[s][cn] for s in sorted(by_seed.keys(), key=int) if cn in by_seed[s]]
        if not runs:
            continue
        eps_all = [e for r in runs for e in r["episodes"]]
        pool = summarize_l3b_slice(eps_all)
        pool["n_seeds"] = len(runs)
        pool["seed_both_cured"] = [r["summary"]["both_cured_rate"] for r in runs]
        pool["seed_both_words"] = [r["summary"]["both_turns_valid_words_rate"] for r in runs]
        pool["seed_t1_words"] = [r["summary"]["t1_valid_word_rate"] for r in runs]
        pool["seed_t2_words"] = [r["summary"]["t2_valid_word_rate"] for r in runs]
        agg[cn] = pool

    pairwise = {}
    pairs = [
        ("Cond1_WM_Auditory_WMImg", "Cond1_WM_Auditory_PureQ"),
        ("Cond1_WM_Auditory_WMImg", "Cond3_WM_Deaf"),
        ("Cond1_WM_Auditory_WMImg", "Cond4_NoWM_Auditory"),
        ("Cond1_WM_Auditory_WMImg", "Cond2_Random_Auditory"),
        ("Cond1_WM_Auditory_PureQ", "Cond3_WM_Deaf"),
        ("Cond1_WM_Auditory_PureQ", "Cond4_NoWM_Auditory"),
        ("Cond1_WM_Auditory_PureQ", "Cond2_Random_Auditory"),
    ]
    for a, b in pairs:
        if a not in agg or b not in agg:
            continue
        da, db = agg[a], agg[b]
        _, p_bc = stats.fisher_exact([[da["both_cured_count"], da["n"] - da["both_cured_count"]], [db["both_cured_count"], db["n"] - db["both_cured_count"]]])
        _, p_bw = stats.fisher_exact([[da["both_turns_valid_words_count"], da["n"] - da["both_turns_valid_words_count"]], [db["both_turns_valid_words_count"], db["n"] - db["both_turns_valid_words_count"]]])
        _, p_t2 = stats.fisher_exact([[da["t2_cond_hit_count"], max(1, da["t1_hit_count"]) - da["t2_cond_hit_count"]], [db["t2_cond_hit_count"], max(1, db["t1_hit_count"]) - db["t2_cond_hit_count"]]])
        pairwise[f"{a}_vs_{b}"] = {
            "both_cured_diff_pt": round(da["both_cured_rate"] - db["both_cured_rate"], 1),
            "both_cured_fisher_p": round(float(p_bc), 6),
            "both_words_diff_pt": round(da["both_turns_valid_words_rate"] - db["both_turns_valid_words_rate"], 1),
            "both_words_fisher_p": round(float(p_bw), 8),
            "t2_cond_diff_pt": round(da["t2_cond_hit_rate"] - db["t2_cond_hit_rate"], 1),
            "t2_cond_fisher_p": round(float(p_t2), 6),
        }
    return {"by_condition": agg, "pairwise_pooled_fisher": pairwise}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=36)
    parser.add_argument("--seeds", type=str, default="42,1024,2027")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=str, default=RESULTS_PATH_L3B)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cond_specs = [
        ("Cond1_WM_Auditory_PureQ", "Cond1_WM_Auditory", "wm", 0.0),
        ("Cond1_WM_Auditory_WMImg", "Cond1_WM_Auditory", "wm", 1.0),
        ("Cond3_WM_Deaf", "Cond3_WM_Deaf", "deaf", 0.0),
        ("Cond4_NoWM_Auditory", "Cond4_NoWM_Auditory", "nowm", 0.0),
        ("Cond2_Random_Auditory", None, "random", 0.0),
    ]

    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            print("[SYS] Windows sleep inhibition enabled for Level 3b run.", flush=True)
        except Exception:
            pass

    out_data = {
        "meta": {
            "seeds": seeds,
            "episodes_per_condition": args.episodes,
            "syllables": SYLLABLES,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "by_seed": {},
    }
    if args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        out_data["by_seed"] = loaded.get("by_seed", {})
        print(f"[RESUME] Loaded Level 3b progress: seeds={list(out_data['by_seed'].keys())}", flush=True)

    t_all = time.time()
    srv = None
    try:
        for s in seeds:
            sk = str(s)
            if sk not in out_data["by_seed"]:
                out_data["by_seed"][sk] = {}
            pending = [cs for cs in cond_specs if cs[0] not in out_data["by_seed"][sk]]
            if not pending:
                continue
            pair_seq = build_balanced_pair_seq(n_episodes=args.episodes, seed=96000 + s * 37)

            if srv is not None:
                srv.stop()
                time.sleep(2.0)
            srv = LlamaServerManager()
            srv.start()

            for cname, ckpt_c, bmode, bimg in pending:
                res = run_frozen_l3b_condition(cname, ckpt_c, bmode, bimg, srv, pair_seq, seed=s)
                out_data["by_seed"][sk][cname] = res
                save_json_atomic(args.out, out_data)

        agg = aggregate_l3b(out_data["by_seed"], [c[0] for c in cond_specs])
        out_data["aggregate"] = agg
        out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
        out_data["meta"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_json_atomic(args.out, out_data)

        print("\n=== LEVEL 3b SUMMARY ===", flush=True)
        for cn, p in agg["by_condition"].items():
            print(
                f"  {cn:24s}: bothCured={p['both_cured_rate']}% (p={p['both_cured_binom_p']}) | "
                f"bothHit={p['both_hit_rate']}% | T2cond={p['t2_cond_hit_rate']}% | "
                f"T1Word={p['t1_valid_word_rate']}% T2Word={p['t2_valid_word_rate']}% | "
                f"BOTH_WORDS={p['both_turns_valid_words_rate']}% (p={p['both_turns_valid_words_binom_p']})",
                flush=True,
            )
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
