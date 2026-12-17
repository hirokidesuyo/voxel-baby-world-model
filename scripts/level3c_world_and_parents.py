"""
Track 1 (Level 3c) Phase 1: Turn-Invariant Voxel World & 3-Stage Reduced Parent Caregiver
Implements:
  - TurnInvariantPhonemeWorldL3c: inherits MultiNeedPhonemeWorldL3b, replaces global episode
    step ratio `obs[204]` with turn-local `min(1.0, turn_step / 6.0)` that resets cleanly on
    episode reset and on block clearance / partial recovery (`reset_turn_utterance`).
  - ReducedLedgerCaregiverL3c: supports `parent_mode` in {"P0", "P1", "P2"}:
      * P0 (FullLedger): DynamicVocalLedger with % rates, hints, unassigned alert & word-match note.
      * P1 (NoHints_RawCounts): Parent native words + raw utterance outcome counts ONLY (NO %, NO hints,
        NO unassigned alert, NO explicit word-match notification).
      * P2 (Unstructured_RawWindow): Parent native words + unstructured raw text window of last K=12
        episodes ONLY (NO DynamicVocalLedger, NO count aggregation table, NO hints, NO match note).
"""
import collections
import json
import re
import time
import numpy as np

from level1_embodied_baby import COLOR_NAMES_JA
from level3_phoneme_first_words import DynamicVocalLedger, word_tuple_to_str
from level3b_spoken_multineed_eval import MultiNeedPhonemeWorldL3b


class TurnInvariantPhonemeWorldL3c(MultiNeedPhonemeWorldL3b):
    """
    Replaces global episode time `obs[204] = step_count / max_steps` with turn-local
    `min(1.0, turn_step / 6.0)` so Turn 2 (after partial recovery) starts with identical time
    encoding to Turn 1. Preserves OBS_DIM_L3 == 221 and 100% of zero-gauge-leak invariants.
    """
    def reset(self, target_need=None, target_needs=None, max_drops=2):
        self.turn_step = 0
        super().reset(target_need=target_need, target_needs=target_needs, max_drops=max_drops)
        return self.get_obs()

    def reset_turn_utterance(self):
        super().reset_turn_utterance()
        self.turn_step = 0

    def get_obs(self):
        obs = super().get_obs()
        obs[204] = min(1.0, float(getattr(self, "turn_step", 0)) / 6.0)
        return obs

    def step(self, action):
        if self.done:
            return self.get_obs(), 0.0, True, {"eat_outcome": None, "eaten_color": None}
        self.turn_step = getattr(self, "turn_step", 0) + 1
        return super().step(action)


class ReducedLedgerCaregiverL3c:
    """
    3-Stage Parent Assistance Reduction Ladder (`P0` -> `P1` -> `P2`) under strict zero-gauge-leak.
    """
    VALID_MODES = ("P0", "P1", "P2")

    def __init__(self, srv, parent_words, parent_mode="P0", decay=0.985, raw_window_len=12):
        if parent_mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported parent_mode={parent_mode}; expected {self.VALID_MODES}")
        self.srv = srv
        self.parent_words = list(parent_words)
        self.parent_word_strs = [word_tuple_to_str(w) for w in self.parent_words]
        self.parent_mode = parent_mode
        self.ledger = DynamicVocalLedger(decay=decay)
        self.raw_window = collections.deque(maxlen=int(raw_window_len))
        self.parse_failures = 0
        self.total_calls = 0

    def _format_p1_raw_counts(self, current_utt_str):
        keys = sorted(
            self.ledger.raw_cured.keys(),
            key=lambda k: sum(self.ledger.raw_cured[k]) + sum(self.ledger.raw_wrong[k]),
            reverse=True,
        )[:8]
        if current_utt_str and current_utt_str != "none" and current_utt_str in self.ledger.raw_cured and current_utt_str not in keys:
            keys.insert(0, current_utt_str)
        if not keys:
            return "（まだ記録はありません）"
        cname = {0: "赤", 1: "青", 2: "黄"}
        lines = []
        for k in keys:
            rc = self.ledger.raw_cured[k]
            rw = self.ledger.raw_wrong[k]
            stats_s = ", ".join(f"{cname[c]}(回復{rc[c]}/外れ{rw[c]})" for c in (0, 1, 2))
            mark = " [今回]" if k == current_utt_str else ""
            lines.append(f"- {k}{mark}: {stats_s}")
        return "\n".join(lines)

    def _format_p2_raw_window(self):
        if not self.raw_window:
            return "（まだ直近エピソード記録はありません）"
        return "\n".join(self.raw_window)

    def build_prompts(
        self,
        obs_text,
        current_utt_str,
        ep_history,
        used_or_tried_colors,
        max_drops=2,
        rng=None,
        multi_need=False,
        turn_idx=1,
    ):
        r = rng if rng is not None else np.random.default_rng()
        color_opts = [("drop_red", "赤", 0), ("drop_blue", "青", 1), ("drop_yellow", "黄", 2)]
        perm_idx = [int(i) for i in r.permutation(3)]
        shuffled = [color_opts[i] for i in perm_idx]
        color_order = [cid for _, _, cid in shuffled]
        color_list_ja = "・".join(ja for _, ja, _ in shuffled)
        native_desc = ", ".join(f"{ja}=「{self.parent_word_strs[cid]}」" for _, ja, cid in shuffled)
        act_list_str = ", ".join(a for a, _, _ in shuffled) + ", wait"
        json_choices = "|".join(f"\"{a}\"" for a, _, _ in shuffled) + "|\"wait\""

        used_names = [ja for _, ja, cid in shuffled if cid in used_or_tried_colors]
        avail_names = [ja for _, ja, cid in shuffled if cid not in used_or_tried_colors]
        hist_str = "\n".join(ep_history[-2:]) if ep_history else "まだ未投下"

        if multi_need:
            goal_line = f"2. 今回は「{color_list_ja}」のうち異なる2色が必要です（計2個）。親語彙は {native_desc} です。"
            drop_rule = "3. 1個目で部分回復後は新しい発声を見て残り2色から選んでください（同じ色を2回置かないこと）。"
            turn_line = f"現在ターン: {turn_idx}/2\nすでに置いた色:[{'・'.join(used_names) if used_names else 'なし'}] / 残りの候補色:[{'・'.join(avail_names) if avail_names else 'なし'}]\n"
        else:
            goal_line = f"2. 毎回回復に必要なのは「{color_list_ja}」のどれか1色のみ。親語彙は {native_desc} です。"
            if max_drops <= 1:
                drop_rule = "3. 今回は1回だけ置けます（やり直し不可、wait非推奨）。"
            else:
                drop_rule = "3. 今回は最大2回まで置けます。外れたら2回目は未試行の色へ切替してください。"
            turn_line = f"試行済外れ:[{'・'.join(used_names) if used_names else 'なし'}] / 未試行:[{'・'.join(avail_names) if avail_names else 'なし'}]\n"

        if self.parent_mode == "P0":
            min_tr = 0.8 if (max_drops <= 1 or multi_need) else 1.5
            led_txt = self.ledger.format_for_prompt(current_utt_str, color_order=color_order, min_explore_trials=min_tr)
            mem_block = f"観察ノート(発声別・指数減衰記録):\n{led_txt}\n\n"
            rule4 = "4. 赤ちゃんの発声が親語彙と一致しノートで否定されていなければその色を優先。そうでなければノートの[最高回復率]や未割当色アラートに従ってください。"
            match_note = "なし"
            for _, ja, cid in shuffled:
                if current_utt_str == self.parent_word_strs[cid]:
                    match_note = f"親語彙「{self.parent_word_strs[cid]}」({ja})と完全一致!"
                    break
            utt_line = f"赤ちゃんの2音節発声: [{current_utt_str}] (親語彙一致: {match_note})\n"
        elif self.parent_mode == "P1":
            mem_block = f"過去の回数メモ:\n{self._format_p1_raw_counts(current_utt_str)}\n\n"
            rule4 = "4. 赤ちゃんの2音節発声と過去の回復・外れ回数および自分の親語彙を見比べて判断してください（wait非推奨）。"
            utt_line = f"赤ちゃんの2音節発声: [{current_utt_str}]\n"
        else:  # P2: strictly unstructured raw window ONLY
            mem_block = f"直近のそのままの記録:\n{self._format_p2_raw_window()}\n\n"
            rule4 = "4. 直近のそのままの記録を読み取り、赤ちゃんの2音節発声と自分の親語彙を見比べて判断してください（wait非推奨）。"
            utt_line = f"赤ちゃんの2音節発声: [{current_utt_str}]\n"

        sys_p = (
            "あなたはボクセル空間の赤ちゃんを育てる親です。\n"
            "前提:\n"
            "1. 空腹や体力の数値は一切見えず、世界での様子（体色・姿勢・2音節発声・出来事）のみ見えます。\n"
            f"{goal_line}\n"
            f"{drop_rule}\n"
            f"{rule4}\n"
            f"行動: {act_list_str}\n"
            f"JSONのみで短く返答（reasonは25文字以内）: {{\"action\": {json_choices}, \"reason\": \"根拠\"}}"
        )
        user_p = (
            f"{mem_block}"
            f"今回経緯:\n{hist_str}\n"
            f"{turn_line}"
            f"{utt_line}"
            f"最新観察:\n{obs_text}\n"
            "JSONのみで答えてください。"
        )
        return sys_p, user_p

    def _call_llm_and_parse(self, sys_p, user_p, temp=0.30):
        raw = ""
        for attempt in range(3):
            try:
                raw = self.srv.chat(sys_p, user_p, max_tokens=110, temperature=temp)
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

    def decide_action(self, obs_text, current_utt_str, ep_history, tried_colors, max_drops=2, rng=None):
        self.total_calls += 1
        sys_p, user_p = self.build_prompts(
            obs_text, current_utt_str, ep_history, tried_colors, max_drops=max_drops, rng=rng, multi_need=False
        )
        return self._call_llm_and_parse(sys_p, user_p, temp=0.30)

    def decide_action_multineed(self, obs_text, current_utt_str, ep_history, used_colors, turn_idx, rng=None):
        self.total_calls += 1
        sys_p, user_p = self.build_prompts(
            obs_text, current_utt_str, ep_history, used_colors, max_drops=2, rng=rng, multi_need=True, turn_idx=turn_idx
        )
        return self._call_llm_and_parse(sys_p, user_p, temp=0.25)

    def record_episode(self, utt_str, drops, obs_text=None, ep_i=None, cured=None):
        if utt_str and utt_str != "none":
            self.ledger.record_from_world_observation(utt_str, drops)
        if ep_i is not None:
            out_map = {"correct": "回復", "wrong": "悪化", "expired": "時間切れ", "pending": "未判定"}
            d_str = "→".join(
                f"{COLOR_NAMES_JA[int(d['color'])]}({out_map.get(d.get('outcome', 'pending'), '未判定')})"
                for d in drops
            ) if drops else "投下なし"
            res_str = "回復" if cured else "未回復"
            short_obs = (obs_text or "")[:95]
            self.raw_window.append(f"[Ep{ep_i}] {short_obs} | 結果=[{d_str} -> {res_str}]")
