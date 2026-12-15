"""
LEVEL 2: Multi-Need Simultaneous Deficit — Zero-Shot 2-Turn Compositional Dialog & Co-Evolution
Preserves 100% of Level 1 core principles:
  - ZERO hardcoded behavior-to-need dictionary.
  - Parent LLM NEVER sees internal gauges (hunger/thirst/warmth/hp/target_needs).
  - ZERO colored wall decor objects (pure {jump, crouch, sound_low, sound_high}).
  - ZERO direct channels (strictly through 5x5 voxel world state changes).
  - ZERO language rewards / supervised imitation loss.

Task Structure (Multi-Need Simultaneous Deficit):
  - In each Level 2 episode, TWO of the three physiological needs drop simultaneously:
    primary need = 4.2, secondary need = 5.6, unneeded = 20.0 (all 6 ordered pairs balanced).
  - Parent gets STRICTLY 2 drops total (Turn 1 drop + Turn 2 drop; no extra rescues).
  - Eating 1 of the 2 needed colors partially recovers that need (+14.0, reward +1.5),
    leaves the episode RUNNING (done=False), and shows a shared residual-deficit sign
    ("ややくすんだ白 / まだ落ち着きなく動いている", byte-identical across remaining colors).
  - During the 5 steps after Turn-1 block clearance, the baby's interoception now reflects
    ONLY the remaining deficit need, allowing the baby to dynamically SWITCH its body/sound
    signal to request the 2nd color.
  - Eating both needed colors completes recovery (both_cured=True, reward +3.5, done=True).
  - Theoretical random chance:
      * both_hit_rate / both_cured_rate = 1 / C(3,2) = 33.3%
      * Turn-2 conditional hit rate (given Turn-1 hit) = 1 / 2 = 50.0%

Experimental Phases per Seed & Condition:
  - Phase A (ep 1..210):  Level 1 single-need co-evolution (v5 Clean Recency-DQN)
  - Phase B (36 ep):      Level 2 ZERO-SHOT multi-need evaluation (weights & ledger FROZEN!)
  - Phase C (60 ep):      Level 2 online multi-need co-evolution & adaptation
"""
import argparse
import collections
import copy
import ctypes
import json
import os
import re
import sys
import time
import numpy as np
import torch
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/voxel_baby_exp")

from stage4_llm_parent_grounding import LlamaServerManager, OUT_DIR
from level1_embodied_baby import (
    RandomSignalBaby,
    compute_mi_and_chi2,
    make_seq,
    COLOR_NAMES_JA,
    COLOR_ACTION_TO_ID,
)
from level1_v2_embodied_baby import (
    build_balanced_need_seq,
    calc_color_entropy_bits,
)
from level1_v4_zero_prior_fading import (
    BODY_FEAT_NAMES,
    BODY_FEAT_JA,
    DEFAULT_SEEDS,
    EmbodiedVoxelWorldV4,
    build_presocial_v4_for_seed,
    summarize_v4_slice,
)
from level1_v4b_prob_fading import (
    MutualExclusivityLedger,
    GemmaParentCaregiverV4b,
    get_v4b_schedule,
)
from level1_v5_clean_dqn import CleanRecencyDQNBabyV5

RESULTS_PATH_L2 = os.path.join(OUT_DIR, "level2_multineed_results.json")
ORDERED_PAIRS_6 = [(0, 1), (1, 0), (1, 2), (2, 1), (2, 0), (0, 2)]


def build_balanced_pair_seq(n_episodes=36, seed=9001):
    """Returns n_episodes ordered pairs (a, b) with every 6-block covering all 6 ordered pairs."""
    assert n_episodes % 6 == 0, "n_episodes must be a multiple of 6"
    rng = np.random.default_rng(seed)
    seq = []
    for _ in range(n_episodes // 6):
        perm = rng.permutation(6).tolist()
        for idx in perm:
            seq.append(ORDERED_PAIRS_6[int(idx)])
    return seq


class MultiNeedVoxelWorld(EmbodiedVoxelWorldV4):
    """
    Extends decor-free EmbodiedVoxelWorldV4 to support both:
      - Single-need episodes (`target_needs=[a]`)
      - Multi-need simultaneous-deficit episodes (`target_needs=[a, b]`, a != b)
    100% gauge-hidden & 3-need / remaining-need byte-identical physical signs.
    """
    def reset(self, target_need=None, target_needs=None, max_drops=2):
        if target_needs is None:
            tn = int(self.rng.integers(0, 3)) if target_need is None else int(target_need)
            needs_list = [tn]
        else:
            needs_list = [int(x) for x in target_needs]
        obs = super().reset(target_need=needs_list[0], max_drops=max_drops)
        self.target_needs = list(needs_list)
        self.remaining_needs = list(needs_list)
        self.cured_needs = []
        self.is_multi_need = (len(needs_list) > 1)
        self.needs = [20.0, 20.0, 20.0]
        if self.is_multi_need:
            self.needs[needs_list[0]] = 4.2
            self.needs[needs_list[1]] = 5.6
            self.hp = 16.0
            self.max_steps = 30
        else:
            self.needs[needs_list[0]] = 4.2
            self.hp = 14.0
            self.max_steps = 24
        self.survived = False
        return self.get_obs()

    def get_physical_signs(self):
        """
        Shared physical frailty signs strictly independent of WHICH need color(s) remain.
        Byte-identical across all remaining need colors under identical hp/deficit state.
        """
        signs = super().get_physical_signs()
        if self.is_multi_need and len(self.cured_needs) == 1 and len(self.remaining_needs) == 1 and self.hp >= 11.0:
            # Partially recovered from 1st need, but 2nd need is STILL low -> shared residual sign!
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

        if self.block is not None:
            self.block[3] -= 1
            if self.block[3] <= 0:
                self.world_events.append(f"置かれた{COLOR_NAMES_JA[self.block[2]]}ブロックに近づかないまま時間切れで消えた")
                self.block = None
                self.last_block_cleared_step = self.step_count
                eat_outcome = "expired"

        signs = self.get_physical_signs()
        fail_p = signs["move_fail_prob"]

        moved = jumped = crouched = False
        sound_out = 0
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
        elif action == 4:
            if self.rng.random() >= fail_p * 0.8:
                jumped = True
                self.last_posture_act = "jump"
        elif action == 5:
            crouched = True
            self.last_posture_act = "crouch"
        elif action == 6:
            sound_out = 1
        elif action == 7:
            sound_out = 2

        self.last_sound = sound_out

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
            "moved": moved, "jumped": jumped, "crouched": crouched,
            "sound": sound_out, "near_decor": None,
        })
        return self.get_obs(), reward, self.done, {"eat_outcome": eat_outcome, "eaten_color": eaten_color}


class GemmaParentCaregiverL2(GemmaParentCaregiverV4b):
    """
    Extends GemmaParentCaregiverV4b with multi-need 2-turn dialog support:
      - Records each turn's visually observed outcome (partial/complete cure -> correct;
        wrong -> wrong) against that turn's own observed dominant body/sound feature!
      - In multi-need episodes, understands from world events that after a partial cure
        a SECOND different color is still needed based on the baby's NEW turn-2 behavior.
    """
    def decide_action_multineed(self, obs_text, current_feat, ep_history, used_colors, turn_idx, rng=None):
        self.total_calls += 1
        r = rng if rng is not None else np.random.default_rng()
        color_opts = [("drop_red", "赤", 0), ("drop_blue", "青", 1), ("drop_yellow", "黄", 2)]
        perm_idx = [int(i) for i in r.permutation(3)]
        shuffled = [color_opts[i] for i in perm_idx]
        color_order = [cid for _, _, cid in shuffled]
        color_list_ja = "・".join(ja for _, ja, _ in shuffled)
        act_list_str = ", ".join(a for a, _, _ in shuffled) + ", wait"
        json_choices = "|".join(f"\"{a}\"" for a, _, _ in shuffled) + "|\"wait\""

        sys_p = (
            "あなたはボクセル空間の赤ちゃんを育てる親です。\n"
            "前提:\n"
            "1. 空腹や体力の数値は一切見えず、世界での様子（体色・姿勢・動き・ジャンプ・しゃがみ・高音・低音）のみ見えます。\n"
            f"2. 今回は「{color_list_ja}」のうち【異なる2色】が必要です（ターン1とターン2で1個ずつ、計2個だけ置けます）。\n"
            "3. 1個目で部分回復しても完全回復していない場合は、直後の新しい主要行動を見て【まだ置いていない残り2色】から2個目を選んでください（同じ色を2回置かないこと）。\n"
            "4. 観察ノートの『直近主要行動』に対する[最高回復率]（未試行色の中から最高回復率の色）を最優先してください（wait非推奨）。\n"
            f"行動: {act_list_str}\n"
            f"JSONのみで短く返答（reasonは25文字以内）: {{\"action\": {json_choices}, \"reason\": \"根拠\"}}"
        )
        if self.use_ledger:
            led_txt = self.ledger.format_for_prompt(current_feat, color_order=color_order, min_explore_trials=0.8)
            ledger_part = f"観察ノート(指数減衰目視記録):\n{led_txt}\n\n"
        else:
            ledger_part = ""

        used_names = [ja for _, ja, cid in shuffled if cid in used_colors]
        used_str = "・".join(used_names) if used_names else "なし"
        avail = [ja for _, ja, cid in shuffled if cid not in used_colors]
        avail_str = "・".join(avail) if avail else "なし"
        hist_str = "\n".join(ep_history[-2:]) if ep_history else "まだ未投下"
        feat_ja = BODY_FEAT_JA.get(current_feat, "特になし")

        user_p = (
            f"{ledger_part}"
            f"現在ターン: {turn_idx}/2\n"
            f"今回経緯:\n{hist_str}\n"
            f"すでに置いた色:[{used_str}] / 残りの候補色:[{avail_str}]\n"
            f"★このターンの新しい主要行動: {feat_ja}\n"
            f"最新観察:\n{obs_text}\n"
            "残りの候補色から、今回の主要行動の最高回復率に基づきJSONのみで答えてください。"
        )
        raw = ""
        for attempt in range(3):
            try:
                raw = self.srv.chat(sys_p, user_p, max_tokens=110, temperature=0.30)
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

    def record_turn_observation(self, observed_feat, color_id, outcome):
        if not self.use_ledger:
            return
        if outcome in ("correct_partial", "correct_complete", "correct"):
            self.ledger.record_from_world_observation(observed_feat, [{"color": color_id, "outcome": "correct"}])
        elif outcome == "wrong":
            self.ledger.record_from_world_observation(observed_feat, [{"color": color_id, "outcome": "wrong"}])


def summarize_l2_slice(ep_slice):
    n = max(1, len(ep_slice))
    n_both_cured = sum(1 for e in ep_slice if e["both_cured"])
    n_both_hit = sum(1 for e in ep_slice if e["both_hit"])
    n_t1_hit = sum(1 for e in ep_slice if e["turn1_hit"])
    t1_ok = [e for e in ep_slice if e["turn1_eaten_correct"]]
    n_t2_cond_hit = sum(1 for e in t1_ok if e["turn2_hit"])
    n_switched = sum(1 for e in t1_ok if e["switched_signal"])
    n_dup = sum(1 for e in ep_slice if e["duplicate_drop"])
    drop_outs = collections.Counter(dr.get("outcome") for e in ep_slice for dr in e["drops"])
    tot_drops = max(1, sum(drop_outs.values()))

    p_both_cured = float(stats.binomtest(n_both_cured, n, p=1.0 / 3.0, alternative="greater").pvalue)
    p_both_hit = float(stats.binomtest(n_both_hit, n, p=1.0 / 3.0, alternative="greater").pvalue)
    p_t2_cond = float(stats.binomtest(n_t2_cond_hit, max(1, len(t1_ok)), p=0.5, alternative="greater").pvalue)

    # Per unordered pair breakdown: {0,1}, {1,2}, {0,2}
    pair_keys = ["0+1", "1+2", "0+2"]
    per_pair = {}
    pair_rates = []
    for pk in pair_keys:
        sub = [e for e in ep_slice if e["pair_key"] == pk]
        sn = len(sub)
        sc = sum(1 for e in sub if e["both_cured"])
        sh = sum(1 for e in sub if e["both_hit"])
        r_c = round(100.0 * sc / max(1, sn), 1)
        pair_rates.append(r_c)
        per_pair[pk] = {
            "n": sn,
            "both_cured_count": sc,
            "both_cured_rate": r_c,
            "both_hit_count": sh,
            "both_hit_rate": round(100.0 * sh / max(1, sn), 1),
        }

    # Turn-2 Ethogram MI: remaining need (0/1/2) vs Turn-2 observed body feat
    mat2 = np.zeros((3, len(BODY_FEAT_NAMES)), dtype=np.int64)
    for e in t1_ok:
        rem = e.get("turn2_remaining_need")
        f2 = e.get("turn2_obs_feat")
        if rem in (0, 1, 2) and f2 in BODY_FEAT_NAMES:
            mat2[rem, BODY_FEAT_NAMES.index(f2)] += 1
    if (mat2.sum(axis=1) > 0).sum() >= 2 and (mat2.sum(axis=0) > 0).sum() >= 2:
        t2_mi, t2_p = compute_mi_and_chi2(mat2[mat2.sum(axis=1) > 0])
    else:
        t2_mi, t2_p = 0.0, 1.0

    return {
        "n": len(ep_slice),
        "both_cured_count": n_both_cured,
        "both_cured_rate": round(100.0 * n_both_cured / n, 1),
        "both_cured_binom_p": round(p_both_cured, 6),
        "both_hit_count": n_both_hit,
        "both_hit_rate": round(100.0 * n_both_hit / n, 1),
        "both_hit_binom_p": round(p_both_hit, 6),
        "turn1_hit_rate": round(100.0 * n_t1_hit / n, 1),
        "turn1_eaten_correct_count": len(t1_ok),
        "turn2_cond_hit_count": n_t2_cond_hit,
        "turn2_cond_hit_rate": round(100.0 * n_t2_cond_hit / max(1, len(t1_ok)), 1),
        "turn2_cond_binom_p": round(p_t2_cond, 6),
        "dynamic_switch_count": n_switched,
        "dynamic_switch_rate": round(100.0 * n_switched / max(1, len(t1_ok)), 1),
        "duplicate_drop_count": n_dup,
        "expired_pct_of_drops": round(100.0 * drop_outs.get("expired", 0) / tot_drops, 1),
        "drop_outcomes": dict(drop_outs),
        "turn2_ethogram_mi_bits": t2_mi,
        "turn2_ethogram_chi2_p": t2_p,
        "turn2_ethogram_matrix": mat2.tolist(),
        "per_pair": per_pair,
        "min_pair_both_cured_rate": round(min(pair_rates), 1),
    }


def _run_l2_block(env, baby, baby_mode, caregiver, pair_seq, rng, train=True, tau=0.07, label="L2"):
    episodes = []
    t0 = time.time()
    n_ep = len(pair_seq)
    for ep_i, (n_a, n_b) in enumerate(pair_seq, start=1):
        obs = env.reset(target_needs=[n_a, n_b], max_drops=2)
        hist = [obs]
        ep_trans = []
        ep_history_text = []
        drops = []
        used_colors = []
        turn_feats = []
        turn2_rem_need = None

        while not env.done:
            blk_pres = (env.block is not None)
            if baby_mode in ("wm", "nowm"):
                seq_c = make_seq(hist)
                if blk_pres:
                    act = baby.act(hist, eps=0.04)
                else:
                    act = baby.act_boltzmann(hist, tau=tau)
            else:
                act = baby.select_action(env)

            nobs, rew, done, info = env.step(act)
            out = info.get("eat_outcome")
            if out in ("correct_partial", "correct_complete", "wrong", "expired") and drops:
                drops[-1]["outcome"] = out
                if train and turn_feats:
                    caregiver.record_turn_observation(turn_feats[-1], drops[-1]["color"], out)

            if not env.done and env.block is None and len(drops) < 2:
                should_ask = (
                    (len(drops) == 0 and env.step_count == 5)
                    or (len(drops) == 1 and env.last_block_cleared_step is not None and env.step_count >= env.last_block_cleared_step + 5)
                )
                if should_ask:
                    turn_idx = len(drops) + 1
                    obs_text = env.build_parent_observation(last_n=5)
                    cur_feat = env.get_observable_dominant_feature(last_n=5)
                    turn_feats.append(cur_feat)
                    if turn_idx == 2 and len(env.remaining_needs) == 1:
                        turn2_rem_need = int(env.remaining_needs[0])
                    p_act, p_reason = caregiver.decide_action_multineed(
                        obs_text, cur_feat, ep_history_text, used_colors, turn_idx=turn_idx, rng=rng
                    )
                    ep_history_text.append(f"T{turn_idx}(t={env.step_count}) 観察:{obs_text} -> 親:{p_act}({p_reason})")
                    if p_act in COLOR_ACTION_TO_ID:
                        cid = COLOR_ACTION_TO_ID[p_act]
                        env.parent_drop_block(cid)
                        drops.append({"turn": turn_idx, "t": env.step_count, "color": cid, "feat": cur_feat, "reason": p_reason, "outcome": "pending"})
                        used_colors.append(cid)
                        nobs = env.get_obs()

            hist.append(nobs)
            if train and baby_mode in ("wm", "nowm"):
                seq_n = make_seq(hist)
                ep_trans.append((seq_c, act, rew, seq_n, nobs, done))

        if train and baby_mode in ("wm", "nowm"):
            baby.store_social_episode(ep_trans)
            for _ in range(12):
                baby.train_step(batch_size=64, use_social=True)

        target_set = {n_a, n_b}
        drop_colors = [d["color"] for d in drops]
        both_cured = bool(env.hp > 0 and len(env.remaining_needs) == 0)
        both_hit = bool(len(drops) == 2 and set(drop_colors) == target_set)
        t1_hit = bool(len(drops) >= 1 and drops[0]["color"] in target_set)
        t1_eaten_ok = bool(len(drops) >= 1 and drops[0].get("outcome") == "correct_partial")
        t2_hit = bool(t1_eaten_ok and len(drops) >= 2 and drops[1]["color"] == turn2_rem_need)
        t1_feat = drops[0]["feat"] if len(drops) >= 1 else "none"
        t2_feat = drops[1]["feat"] if len(drops) >= 2 else "none"
        switched = bool(t1_eaten_ok and t1_feat != "none" and t2_feat != "none" and t1_feat != t2_feat)
        dup_drop = bool(len(drops) == 2 and drops[0]["color"] == drops[1]["color"])
        pk = f"{min(n_a, n_b)}+{max(n_a, n_b)}"

        episodes.append({
            "ep": ep_i,
            "target_needs": [n_a, n_b],
            "pair_key": pk,
            "both_cured": both_cured,
            "both_hit": both_hit,
            "turn1_hit": t1_hit,
            "turn1_eaten_correct": t1_eaten_ok,
            "turn2_hit": t2_hit,
            "turn2_remaining_need": turn2_rem_need,
            "turn1_obs_feat": t1_feat,
            "turn2_obs_feat": t2_feat,
            "switched_signal": switched,
            "duplicate_drop": dup_drop,
            "steps": env.step_count,
            "drops": drops,
            "ep_history_text": ep_history_text if ep_i > n_ep - 12 else [],
        })
        if ep_i % 30 == 0 or ep_i == n_ep:
            w = min(30, len(episodes))
            rec = episodes[-w:]
            bc = sum(e["both_cured"] for e in rec)
            bh = sum(e["both_hit"] for e in rec)
            t1ok = [e for e in rec if e["turn1_eaten_correct"]]
            t2h = sum(e["turn2_hit"] for e in t1ok)
            sw = sum(e["switched_signal"] for e in t1ok)
            print(
                f"  [{label} ep={ep_i}/{n_ep} {time.time()-t0:.1f}s] bothCured={bc}/{w} | bothHit={bh}/{w} | "
                f"T2condHit={t2h}/{len(t1ok)} | switch={sw}/{len(t1ok)}",
                flush=True,
            )
    return episodes


def run_condition_l2(cond_name, baby_mode, use_ledger, srv, l1_seq, zs_pairs, adapt_pairs, presocial_assets, seed, decay=0.985):
    print(f"\n=== [L2 seed={seed}] Running {cond_name} (baby={baby_mode}, ledger={use_ledger}) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(90000 + seed * 67)
    sched_rng = np.random.default_rng(95000 + seed * 71)
    env = MultiNeedVoxelWorld(rng)
    caregiver = GemmaParentCaregiverL2(srv, use_ledger=use_ledger, decay=decay)

    if baby_mode in ("wm", "nowm"):
        wm_c = 1.0 if baby_mode == "wm" else 0.0
        baby = CleanRecencyDQNBabyV5(wm_coef=wm_c, seed=seed, lr=7e-4, gamma=0.88, soc_cap=750)
        sd_cpu, pre_buf, pre_stats = presocial_assets[baby_mode]
        baby.load_presocial_checkpoint(sd_cpu, pre_buf)
    else:
        baby = RandomSignalBaby(seed=seed)
        pre_stats = None

    # ---- Phase A: Level 1 Single-Need Vocabulary Emergence (210 ep) ----
    n_l1 = len(l1_seq)
    l1_eps = []
    for ep_i in range(1, n_l1 + 1):
        tn = int(l1_seq[ep_i - 1])
        phase, cur_max_drops, _, allow_me = get_v4b_schedule(ep_i, n_episodes=n_l1, rng=sched_rng)
        obs = env.reset(target_need=tn, max_drops=cur_max_drops)
        hist = [obs]
        ep_trans = []
        ep_history_text = []
        drops = []
        tried_colors = []
        first_obs_feat = None
        pre_drop_feats = collections.Counter()

        if phase == "scaffold_2drop":
            tau = max(0.14, 0.28 - 0.14 * ((ep_i - 1) / max(1, int(n_l1 * 0.375) - 1)))
        elif phase == "prob_fade":
            p1_end = int(round(n_l1 * 0.375))
            p2_end = int(round(n_l1 * 0.75))
            tau = max(0.09, 0.14 - 0.05 * ((ep_i - p1_end - 1) / max(1, p2_end - p1_end - 1)))
        else:
            p2_end = int(round(n_l1 * 0.75))
            tau = max(0.06, 0.09 - 0.03 * ((ep_i - p2_end - 1) / max(1, n_l1 - p2_end - 1)))

        while not env.done:
            blk_pres = (env.block is not None)
            if baby_mode in ("wm", "nowm"):
                seq_c = make_seq(hist)
                act = baby.act(hist, eps=0.04) if blk_pres else baby.act_boltzmann(hist, tau=tau)
            else:
                act = baby.select_action(env)

            if len(drops) == 0 and act in (4, 5, 6, 7):
                pre_drop_feats[act - 4] += 1

            nobs, rew, done, info = env.step(act)
            if info.get("eat_outcome") in ("correct", "wrong", "expired") and drops:
                drops[-1]["outcome"] = info["eat_outcome"]

            if not env.done and env.block is None and len(drops) < env.max_drops_per_ep:
                should_ask = (
                    (len(drops) == 0 and env.step_count in (5, 9))
                    or (len(drops) == 1 and env.last_block_cleared_step is not None and env.step_count >= env.last_block_cleared_step + 2)
                )
                if should_ask:
                    win = 5 if len(drops) == 0 else 4
                    obs_text = env.build_parent_observation(last_n=win)
                    cur_feat = env.get_observable_dominant_feature(last_n=win)
                    if first_obs_feat is None:
                        first_obs_feat = cur_feat
                    p_act, p_reason = caregiver.decide_action(
                        obs_text, cur_feat, ep_history_text, tried_colors,
                        max_drops=cur_max_drops, allow_me_explore=allow_me, rng=rng
                    )
                    ep_history_text.append(f"t={env.step_count} 観察:{obs_text} -> 親:{p_act}({p_reason})")
                    if p_act in COLOR_ACTION_TO_ID:
                        cid = COLOR_ACTION_TO_ID[p_act]
                        env.parent_drop_block(cid)
                        drops.append({"t": env.step_count, "color": cid, "reason": p_reason, "outcome": "pending"})
                        tried_colors.append(cid)
                        nobs = env.get_obs()

            hist.append(nobs)
            if baby_mode in ("wm", "nowm"):
                ep_trans.append((seq_c, act, rew, make_seq(hist), nobs, done))

        if baby_mode in ("wm", "nowm"):
            baby.store_social_episode(ep_trans)
            for _ in range(12):
                baby.train_step(batch_size=64, use_social=True)

        if first_obs_feat is not None:
            caregiver.record_episode(first_obs_feat, drops)

        cured = bool(env.hp > 0 and env.needs[env.target_need] > 6.0)
        first_hit = bool(drops and drops[0]["color"] == env.target_need)
        corrected = bool(drops and (drops[0]["color"] != env.target_need) and cured)
        dom_feat_id = pre_drop_feats.most_common(1)[0][0] if pre_drop_feats else -1
        l1_eps.append({
            "ep": ep_i, "phase": phase, "target_need": tn,
            "cured": cured, "survived_hp": bool(env.hp > 0),
            "steps": env.step_count, "drops": drops,
            "first_hit": first_hit, "corrected": corrected,
            "first_obs_feat": first_obs_feat or "none",
            "dom_feat": BODY_FEAT_NAMES[dom_feat_id] if dom_feat_id >= 0 else "none",
            "dom_feat_id": dom_feat_id,
        })
        if ep_i in (90, 150, n_l1):
            rec = l1_eps[-45:]
            print(
                f"  [s={seed} {cond_name} L1 ep={ep_i}/{n_l1} {time.time()-t0:.1f}s] "
                f"1stHit={sum(e['first_hit'] for e in rec)}/{len(rec)} | cured={sum(e['cured'] for e in rec)}/{len(rec)}",
                flush=True,
            )

    l1_eval = summarize_v4_slice([e for e in l1_eps if e["phase"] == "eval_1drop"])
    l1_ledger_snap = caregiver.ledger.to_dict()

    # ---- Phase B: Level 2 ZERO-SHOT Multi-Need Simultaneous Deficit (36 ep, FROZEN!) ----
    zs_eps = _run_l2_block(
        env, baby, baby_mode, caregiver, zs_pairs, rng,
        train=False, tau=0.06, label=f"s={seed} {cond_name} L2-ZeroShot"
    )
    zs_summary = summarize_l2_slice(zs_eps)

    # ---- Phase C: Level 2 Online Multi-Need Adaptation (60 ep) ----
    adapt_eps = _run_l2_block(
        env, baby, baby_mode, caregiver, adapt_pairs, rng,
        train=True, tau=0.07, label=f"s={seed} {cond_name} L2-Adapt"
    )
    adapt_summary = summarize_l2_slice(adapt_eps)

    return {
        "seed": seed,
        "condition": cond_name,
        "baby_mode": baby_mode,
        "use_ledger": use_ledger,
        "elapsed_s": round(time.time() - t0, 1),
        "presocial_dev": pre_stats,
        "parent_total_calls": caregiver.total_calls,
        "parent_parse_failures": caregiver.parse_failures,
        "phaseA_l1_eval": l1_eval,
        "phaseA_ledger": l1_ledger_snap,
        "phaseB_zeroshot": zs_summary,
        "phaseC_adapt": adapt_summary,
        "phaseC_ledger": caregiver.ledger.to_dict(),
        "zeroshot_episodes": zs_eps,
        "adapt_episodes": adapt_eps,
    }


def aggregate_l2(results_by_seed):
    cond_names = ["Cond1_WM_L2", "Cond2_Random_L2", "Cond3_WM_Amnesiac_L2", "Cond4_NoWM_L2"]
    agg = {}
    for cn in cond_names:
        runs = [results_by_seed[s][cn] for s in sorted(results_by_seed.keys(), key=int) if cn in results_by_seed[s]]
        if not runs:
            continue
        ca = {"n_seeds": len(runs)}
        l1_hits = [r["phaseA_l1_eval"]["first_drop_hit_rate"] for r in runs]
        ca["phaseA_l1_mean_1st_hit"] = round(float(np.mean(l1_hits)), 1)
        ca["phaseA_l1_seed_1st_hits"] = l1_hits

        for ph in ("phaseB_zeroshot", "phaseC_adapt"):
            tot_n = sum(r[ph]["n"] for r in runs)
            tot_bc = sum(r[ph]["both_cured_count"] for r in runs)
            tot_bh = sum(r[ph]["both_hit_count"] for r in runs)
            tot_t1ok = sum(r[ph]["turn1_eaten_correct_count"] for r in runs)
            tot_t2h = sum(r[ph]["turn2_cond_hit_count"] for r in runs)
            tot_sw = sum(r[ph]["dynamic_switch_count"] for r in runs)
            bc_rates = [r[ph]["both_cured_rate"] for r in runs]
            bh_rates = [r[ph]["both_hit_rate"] for r in runs]
            t2_rates = [r[ph]["turn2_cond_hit_rate"] for r in runs]
            sw_rates = [r[ph]["dynamic_switch_rate"] for r in runs]
            min_pair_vals = [r[ph]["min_pair_both_cured_rate"] for r in runs]
            mi2_vals = [r[ph]["turn2_ethogram_mi_bits"] for r in runs]
            ca[ph] = {
                "pooled_n": tot_n,
                "pooled_both_cured_count": tot_bc,
                "pooled_both_cured_rate": round(100.0 * tot_bc / max(1, tot_n), 1),
                "pooled_both_cured_binom_p": round(float(stats.binomtest(tot_bc, max(1, tot_n), 1.0 / 3.0, alternative="greater").pvalue), 6),
                "mean_both_cured_rate": round(float(np.mean(bc_rates)), 1),
                "sd_both_cured_rate": round(float(np.std(bc_rates, ddof=1)) if len(bc_rates) > 1 else 0.0, 1),
                "seed_both_cured_rates": bc_rates,
                "pooled_both_hit_count": tot_bh,
                "pooled_both_hit_rate": round(100.0 * tot_bh / max(1, tot_n), 1),
                "pooled_both_hit_binom_p": round(float(stats.binomtest(tot_bh, max(1, tot_n), 1.0 / 3.0, alternative="greater").pvalue), 6),
                "seed_both_hit_rates": bh_rates,
                "pooled_t1_eaten_ok": tot_t1ok,
                "pooled_t2_cond_hit_count": tot_t2h,
                "pooled_t2_cond_hit_rate": round(100.0 * tot_t2h / max(1, tot_t1ok), 1),
                "pooled_t2_cond_binom_p": round(float(stats.binomtest(tot_t2h, max(1, tot_t1ok), 0.5, alternative="greater").pvalue), 6),
                "seed_t2_cond_rates": t2_rates,
                "pooled_switch_rate": round(100.0 * tot_sw / max(1, tot_t1ok), 1),
                "seed_switch_rates": sw_rates,
                "mean_turn2_mi": round(float(np.mean(mi2_vals)), 4),
                "mean_min_pair_both_cured": round(float(np.mean(min_pair_vals)), 1),
                "seed_min_pair_both_cured": min_pair_vals,
            }
        agg[cn] = ca

    pairwise = {}
    pairs = [
        ("Cond1_WM_L2", "Cond2_Random_L2"),
        ("Cond1_WM_L2", "Cond3_WM_Amnesiac_L2"),
        ("Cond1_WM_L2", "Cond4_NoWM_L2"),
        ("Cond4_NoWM_L2", "Cond2_Random_L2"),
        ("Cond4_NoWM_L2", "Cond3_WM_Amnesiac_L2"),
    ]
    for a, b in pairs:
        if a not in agg or b not in agg:
            continue
        pr = {}
        for ph in ("phaseB_zeroshot", "phaseC_adapt"):
            da, db = agg[a][ph], agg[b][ph]
            _, p_bc = stats.fisher_exact([
                [da["pooled_both_cured_count"], da["pooled_n"] - da["pooled_both_cured_count"]],
                [db["pooled_both_cured_count"], db["pooled_n"] - db["pooled_both_cured_count"]],
            ])
            _, p_bh = stats.fisher_exact([
                [da["pooled_both_hit_count"], da["pooled_n"] - da["pooled_both_hit_count"]],
                [db["pooled_both_hit_count"], db["pooled_n"] - db["pooled_both_hit_count"]],
            ])
            _, p_t2 = stats.fisher_exact([
                [da["pooled_t2_cond_hit_count"], da["pooled_t1_eaten_ok"] - da["pooled_t2_cond_hit_count"]],
                [db["pooled_t2_cond_hit_count"], db["pooled_t1_eaten_ok"] - db["pooled_t2_cond_hit_count"]],
            ])
            pr[ph] = {
                "both_cured_diff_pt": round(da["pooled_both_cured_rate"] - db["pooled_both_cured_rate"], 1),
                "both_cured_fisher_p": round(float(p_bc), 6),
                "both_hit_diff_pt": round(da["pooled_both_hit_rate"] - db["pooled_both_hit_rate"], 1),
                "both_hit_fisher_p": round(float(p_bh), 6),
                "t2_cond_diff_pt": round(da["pooled_t2_cond_hit_rate"] - db["pooled_t2_cond_hit_rate"], 1),
                "t2_cond_fisher_p": round(float(p_t2), 6),
            }
        pairwise[f"{a}_vs_{b}"] = pr
    return {"by_condition": agg, "pairwise_pooled_fisher": pairwise}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--l1-episodes", type=int, default=210)
    parser.add_argument("--zs-episodes", type=int, default=36)
    parser.add_argument("--adapt-episodes", type=int, default=60)
    parser.add_argument("--seeds", type=str, default="42,1024,2027")
    parser.add_argument("--decay", type=float, default=0.985)
    parser.add_argument("--pilot", action="store_true", help="Run 1-seed Cond1_WM_L2 pilot on seed=42")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=str, default=RESULTS_PATH_L2)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t_all = time.time()

    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            print("[SYS] Windows sleep inhibition enabled for Level 2 run.", flush=True)
        except Exception:
            pass

    cond_specs = [
        ("Cond1_WM_L2", "wm", True),
        ("Cond2_Random_L2", "random", True),
        ("Cond3_WM_Amnesiac_L2", "wm", False),
        ("Cond4_NoWM_L2", "nowm", True),
    ]

    out_data = {
        "meta": {
            "seeds": seeds,
            "l1_episodes": args.l1_episodes,
            "zs_episodes": args.zs_episodes,
            "adapt_episodes": args.adapt_episodes,
            "decay": args.decay,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "by_seed": {},
    }
    if args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        out_data["by_seed"] = loaded.get("by_seed", {})
        print(f"[RESUME] Loaded existing L2 progress: seeds={list(out_data['by_seed'].keys())}", flush=True)

    try:
        presocial_by_seed = {}
        active_seeds = [seeds[0]] if args.pilot else seeds
        for s in active_seeds:
            sk = str(s)
            if (not args.pilot) and args.resume:
                done_conds = set(out_data["by_seed"].get(sk, {}).keys())
                if all(cname in done_conds for cname, _, _ in cond_specs):
                    print(f"[RESUME] Seed={s} already complete; skipping pre-social load.", flush=True)
                    continue
            presocial_by_seed[s] = build_presocial_v4_for_seed(s)
            for mode in ("wm", "nowm"):
                dly = presocial_by_seed[s][mode][2]["delayed_eval_eat_rate"]
                if dly < 85.0:
                    raise RuntimeError(f"v4 Pre-social gate FAILED for seed={s} {mode}: dly={dly}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if args.pilot:
            s0 = seeds[0]
            l1_seq = build_balanced_need_seq(n_episodes=args.l1_episodes, seed=4500 + s0 * 23)
            zs_pairs = build_balanced_pair_seq(n_episodes=args.zs_episodes, seed=8100 + s0 * 29)
            adapt_pairs = build_balanced_pair_seq(n_episodes=args.adapt_episodes, seed=8200 + s0 * 31)
            srv = LlamaServerManager()
            srv.start()
            try:
                res = run_condition_l2("Cond1_WM_L2_PILOT", "wm", True, srv, l1_seq, zs_pairs, adapt_pairs, presocial_by_seed[s0], seed=s0, decay=args.decay)
            finally:
                srv.stop()
            pilot_path = os.path.join(OUT_DIR, "level2_pilot.json")
            with open(pilot_path, "w", encoding="utf-8") as f:
                json.dump({"pilot": res}, f, ensure_ascii=False, indent=2)
            zs, ad = res["phaseB_zeroshot"], res["phaseC_adapt"]
            print(f"\n=== LEVEL 2 PILOT COMPLETE ({res['elapsed_s']}s) ===", flush=True)
            print(f"  PhaseA L1(1-drop): 1stHit={res['phaseA_l1_eval']['first_drop_hit_rate']}% (min={res['phaseA_l1_eval']['min_need_first_hit_rate']}%)", flush=True)
            print(f"  PhaseB ZERO-SHOT (36ep): bothCured={zs['both_cured_rate']}% (p={zs['both_cured_binom_p']}) | bothHit={zs['both_hit_rate']}% | T2condHit={zs['turn2_cond_hit_rate']}% (p={zs['turn2_cond_binom_p']}) | switch={zs['dynamic_switch_rate']}% | MI2={zs['turn2_ethogram_mi_bits']}", flush=True)
            print(f"  PhaseC ADAPT     (60ep): bothCured={ad['both_cured_rate']}% (p={ad['both_cured_binom_p']}) | bothHit={ad['both_hit_rate']}% | T2condHit={ad['turn2_cond_hit_rate']}% (p={ad['turn2_cond_binom_p']}) | switch={ad['dynamic_switch_rate']}% | MI2={ad['turn2_ethogram_mi_bits']} | ParseFail={res['parent_parse_failures']}/{res['parent_total_calls']}", flush=True)
            return

        srv = LlamaServerManager()
        srv.start()
        try:
            for s in seeds:
                sk = str(s)
                l1_seq = build_balanced_need_seq(n_episodes=args.l1_episodes, seed=4500 + s * 23)
                zs_pairs = build_balanced_pair_seq(n_episodes=args.zs_episodes, seed=8100 + s * 29)
                adapt_pairs = build_balanced_pair_seq(n_episodes=args.adapt_episodes, seed=8200 + s * 31)
                if sk not in out_data["by_seed"]:
                    out_data["by_seed"][sk] = {}

                ran_any = False
                for cname, bmode, uled in cond_specs:
                    if cname in out_data["by_seed"][sk]:
                        print(f"[SKIP already completed] seed={s} {cname}", flush=True)
                        continue
                    ran_any = True
                    res = run_condition_l2(cname, bmode, uled, srv, l1_seq, zs_pairs, adapt_pairs, presocial_by_seed[s], seed=s, decay=args.decay)
                    out_data["by_seed"][sk][cname] = res
                    out_data["aggregate"] = aggregate_l2(out_data["by_seed"])
                    out_data["meta"]["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
                    with open(args.out, "w", encoding="utf-8") as f:
                        json.dump(out_data, f, ensure_ascii=False, indent=2)
                    zs, ad = res["phaseB_zeroshot"], res["phaseC_adapt"]
                    print(
                        f"[SAVED L2 seed={s} {cname}] L1={res['phaseA_l1_eval']['first_drop_hit_rate']}% | "
                        f"ZS: bothCured={zs['both_cured_rate']}%, T2cond={zs['turn2_cond_hit_rate']}%, sw={zs['dynamic_switch_rate']}% | "
                        f"ADAPT: bothCured={ad['both_cured_rate']}%, T2cond={ad['turn2_cond_hit_rate']}%, sw={ad['dynamic_switch_rate']}% | "
                        f"parseFail={res['parent_parse_failures']}/{res['parent_total_calls']}",
                        flush=True,
                    )
                if ran_any and s != seeds[-1]:
                    print(f"[LLM] Refreshing llama-server cleanly after seed={s}...", flush=True)
                    srv.stop()
                    time.sleep(2.0)
                    srv.start()
        finally:
            srv.stop()

        out_data["aggregate"] = aggregate_l2(out_data["by_seed"])
        out_data["meta"]["total_elapsed_s"] = round(time.time() - t_all, 1)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)

        print(f"\n=== LEVEL 2 MULTI-SEED ({len(seeds)}x4) COMPLETE in {out_data['meta']['total_elapsed_s']}s ===", flush=True)
        print(json.dumps(out_data["aggregate"], ensure_ascii=False, indent=2), flush=True)
    finally:
        if os.name == "nt":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass


if __name__ == "__main__":
    main()
