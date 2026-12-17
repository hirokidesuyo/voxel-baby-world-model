"""
Track 2 (Level 4) Phase 1: Non-Cheat Compositional Voxel World (3 Objects x 3 Physical Actions = 9),
Variable-Length EOS Vocalization (1..4 syllables), Prefix-Free 8-Syllable Lexicon, and P2 Caregiver.

Anti-Cheat Guarantees:
  1. Parent observation text is strictly byte-identical across ALL 9 (object, action) target pairs.
  2. Visual decor channel [3] is strictly 0.0 everywhere.
  3. Parent sees ONLY 6 separate native tokens (3 objects + 3 actions) — ZERO 9-pair lookup table —
     plus an unstructured raw-episode sliding window (24 or 12 episodes), NO structured ledger or hints.
  4. Outcome logs reveal only "回復 / 悪化 / 時間切れ" (NEVER leaking wrong_object vs wrong_action).
  5. Holdout 2 pairs (3-syllable and 4-syllable) have ZERO occurrence in training sequences.
"""
import collections
import json
import re
import time
import numpy as np

from level1_v4_zero_prior_fading import EmbodiedVoxelWorldV4

SYLLABLES_L4 = ["pa", "mo", "nu", "te", "lo", "sa", "ki", "ra"]
N_SYLLABLES_L4 = len(SYLLABLES_L4)  # 8
EOS_TOK_L4 = N_SYLLABLES_L4  # 8
VOCAB_SIZE_L4 = N_SYLLABLES_L4 + 1  # 9 (0..7 phonemes + 8 EOS)

N_MOVES = 4
ACT_VOCAL_START = N_MOVES  # 4..11
ACT_EOS_L4 = ACT_VOCAL_START + N_SYLLABLES_L4  # 12
N_ACTIONS_L4 = ACT_EOS_L4 + 1  # 13
MAX_UTT_LEN_L4 = 4
SEQ_LEN_L4 = 10

OBJ_NAMES_EN = ["red", "blue", "yellow"]
OBJ_NAMES_JA = ["赤", "青", "黄"]
OBJ_EN_TO_ID = {name: i for i, name in enumerate(OBJ_NAMES_EN)}

PROC_NAMES_EN = ["raw", "crack", "warm"]
PROC_NAMES_JA = ["生置き", "砕き", "加熱"]
PROC_EN_TO_ID = {name: i for i, name in enumerate(PROC_NAMES_EN)}

# Observation layout (OBS_DIM_L4 = 309):
#   0..275   : 5x5x11 grid
#              [0]=wall, [1]=baby, [2]=unused/parent(0), [3]=decor(STRICTLY 0.0),
#              [4..6]=block object color one-hot, [7]=block present flag, [8..10]=block action state
#   275..278 : object internal deficiency gauges [need0/20, need1/20, need2/20]
#   278..281 : action internal somatic state one-hot [raw, crack, warm]
#   281      : hp / 20.0
#   282      : turn-local step ratio min(1.0, turn_step / 8.0)
#   283..292 : aud_cur (9 one-hot: 8 syllables + EOS; strictly 0 if deaf or silent)
#   292..294 : aud_speaker ([1,0]=self, [0,1]=parent; strictly 0 if deaf or silent)
#   294..303 : aud_prev (9 one-hot; strictly 0 if deaf)
#   303..308 : vocal_pos one-hot (0..3 current syllable count, 4 finalized or block present)
#   308      : vocal_active flag (1.0 if awaiting utterance, else 0.0)
GRID_CH_L4 = 11
GRID_FLAT_L4 = 5 * 5 * GRID_CH_L4  # 275
OBJ_NEED_START, OBJ_NEED_END = 275, 278
ACT_NEED_START, ACT_NEED_END = 278, 281
HP_IDX_L4 = 281
TURN_STEP_IDX_L4 = 282
AUD_CUR_START, AUD_CUR_END = 283, 292
AUD_SPK_START, AUD_SPK_END = 292, 294
AUD_PREV_START, AUD_PREV_END = 294, 303
VOCAL_POS_START, VOCAL_POS_END = 303, 308
VOCAL_ACTIVE_IDX = 308
OBS_DIM_L4 = 309


def get_seed_l4_config(seed):
    """
    Generate deterministic, zero-prior:
      - motor_to_syl: non-identity permutation mapping vocal cmd 0..7 -> syllable 0..7
      - obj_words: 3 words (one 1-syllable, two 2-syllable) with unique heads
      - act_words: 3 words (one 1-syllable, two 2-syllable) with unique heads (disjoint from obj_words)
    """
    kin_rng = np.random.default_rng(130000 + int(seed) * 13)
    motor_to_syl = [int(x) for x in kin_rng.permutation(N_SYLLABLES_L4)]
    if motor_to_syl == list(range(N_SYLLABLES_L4)):
        motor_to_syl[0], motor_to_syl[1] = motor_to_syl[1], motor_to_syl[0]

    lex_rng = np.random.default_rng(140000 + int(seed) * 19)
    perm = [int(x) for x in lex_rng.permutation(N_SYLLABLES_L4)]
    base_obj = [(perm[0],), (perm[1], perm[6]), (perm[2], perm[7])]
    base_act = [(perm[3],), (perm[4], perm[6]), (perm[5], perm[7])]

    obj_words = [None, None, None]
    for src_i, dst_i in enumerate(lex_rng.permutation(3)):
        obj_words[int(dst_i)] = base_obj[src_i]

    act_words = [None, None, None]
    for src_i, dst_i in enumerate(lex_rng.permutation(3)):
        act_words[int(dst_i)] = base_act[src_i]

    return motor_to_syl, obj_words, act_words


def split_seen7_holdout2(obj_words, act_words):
    """
    Deterministic compositional split into 7 training pairs and 2 unseen holdout pairs:
      - H1 = (o2a, a2_same) -> 4-syllable unseen pair (selects the same-tail 2-syl action
        so training keeps o2a paired only with the different-tail 2-syl action, enforcing
        strict slot separation between `m_obj_2` and `m_act_2` across ALL seeds)
      - H2 = (o2b, a1) -> 3-syllable unseen pair
    Guarantees every object (0..2) and action (0..2) appears >= 2 times in seen7,
    and both holdout actions appear after BOTH 1-syl and 2-syl objects in seen7.
    """
    o2_ids = [i for i, w in enumerate(obj_words) if len(w) == 2]
    a1_ids = [i for i, w in enumerate(act_words) if len(w) == 1]
    a2_ids = [i for i, w in enumerate(act_words) if len(w) == 2]
    o2a = int(o2_ids[0])
    tail_a = obj_words[o2a][1]
    a2_same = next((int(a) for a in a2_ids if act_words[a][1] == tail_a), int(a2_ids[0]))
    h1 = (o2a, a2_same)
    h2 = (int(o2_ids[1]), int(a1_ids[0]))
    holdout2 = [h1, h2]
    seen7 = [(o, a) for o in range(3) for a in range(3) if (o, a) not in holdout2]
    return seen7, holdout2


def phrase_tuple_to_str(toks):
    if toks is None or len(toks) == 0:
        return "none"
    return "-".join(SYLLABLES_L4[int(t)] for t in toks if 0 <= int(t) < N_SYLLABLES_L4) or "none"


def parse_phrase_to_pair(toks, obj_words, act_words):
    """Decode prefix-free syllable sequence uniquely back to (obj_id, act_id), or None."""
    if not toks or len(toks) < 2 or len(toks) > MAX_UTT_LEN_L4:
        return None
    t_tup = tuple(int(x) for x in toks)
    matched_obj = None
    rest = None
    for o_id, w in enumerate(obj_words):
        if len(t_tup) > len(w) and t_tup[: len(w)] == tuple(w):
            matched_obj = o_id
            rest = t_tup[len(w) :]
            break
    if matched_obj is None:
        return None
    for a_id, w in enumerate(act_words):
        if rest == tuple(w):
            return (matched_obj, a_id)
    return None


def make_seq_l4(obs_hist, seq_len=SEQ_LEN_L4):
    arr = np.stack(obs_hist[-seq_len:], axis=0)
    if len(arr) < seq_len:
        pad = np.repeat(arr[:1], seq_len - len(arr), axis=0)
        arr = np.concatenate([pad, arr], axis=0)
    return arr.astype(np.float32)


def build_balanced_pair_seq_l4(pairs, n_episodes, seed):
    rng = np.random.default_rng(seed)
    pool = [tuple(p) for p in pairs]
    seq = []
    while len(seq) < n_episodes:
        order = rng.permutation(len(pool))
        for idx in order:
            seq.append(pool[int(idx)])
            if len(seq) >= n_episodes:
                break
    return seq


class CompositionalVoxelWorldL4(EmbodiedVoxelWorldV4):
    """
    Non-cheat 5x5 world supporting 3 Objects x 3 Physical Actions = 9 target combinations
    and variable-length EOS vocalizations (1..4 syllables).
    """

    def __init__(self, rng, motor_to_syl=None, obj_words=None, act_words=None, deaf=False):
        self.motor_to_syl = list(motor_to_syl) if motor_to_syl is not None else list(range(N_SYLLABLES_L4))
        self.obj_words = list(obj_words) if obj_words is not None else [(0,), (1, 6), (2, 7)]
        self.act_words = list(act_words) if act_words is not None else [(3,), (4, 6), (5, 7)]
        self.deaf = bool(deaf)
        self.target_obj = 0
        self.target_act = 0
        self.turn_step = 0
        self.aud_cur = None
        self.aud_speaker = 0  # 0:none, 1:self, 2:parent
        self.aud_prev = None
        self.parent_speech_queue = collections.deque()
        self.turn_utterance = []
        self.vocal_finalized = False
        super().__init__(rng)
        self.max_steps = 40

    def reset(self, target_obj=0, target_act=0, max_drops=4, target_need=None):
        if target_need is not None:
            target_obj = int(target_need)
        self.target_obj = int(target_obj)
        self.target_act = int(target_act)
        self.turn_step = 0
        self.aud_cur = None
        self.aud_speaker = 0
        self.aud_prev = None
        self.parent_speech_queue = collections.deque()
        self.turn_utterance = []
        self.vocal_finalized = False
        super().reset(target_need=self.target_obj, max_drops=max_drops)
        self.needs[self.target_obj] = 5.5
        self.hp = 16.0
        self.max_steps = 40
        self.target_need = self.target_obj
        return self.get_obs()

    def reset_turn_utterance(self):
        self.turn_utterance = []
        self.vocal_finalized = False
        self.turn_step = 0

    def get_obs(self):
        grid = np.zeros((self.H, self.W, GRID_CH_L4), dtype=np.float32)
        grid[0, :, 0] = 1.0  # North boundary wall (decor channel [3] strictly zero!)
        grid[self.y, self.x, 1] = 1.0
        if self.block is not None:
            bx, by, b_obj, b_act, _ = self.block
            grid[by, bx, 4 + int(b_obj)] = 1.0
            grid[by, bx, 7] = 1.0
            grid[by, bx, 8 + int(b_act)] = 1.0
        flat = grid.reshape(-1)  # 275

        obj_need = np.array(
            [self.needs[0] / 20.0, self.needs[1] / 20.0, self.needs[2] / 20.0],
            dtype=np.float32,
        )
        act_need = np.zeros(3, dtype=np.float32)
        act_need[self.target_act] = 1.0
        hp_t = np.array(
            [self.hp / 20.0, min(1.0, float(self.turn_step) / 8.0)],
            dtype=np.float32,
        )

        aud_cur_v = np.zeros(VOCAB_SIZE_L4, dtype=np.float32)
        aud_spk_v = np.zeros(2, dtype=np.float32)
        aud_prv_v = np.zeros(VOCAB_SIZE_L4, dtype=np.float32)
        if not self.deaf:
            if self.aud_cur is not None and 0 <= int(self.aud_cur) < VOCAB_SIZE_L4:
                aud_cur_v[int(self.aud_cur)] = 1.0
            if self.aud_speaker == 1:
                aud_spk_v[0] = 1.0
            elif self.aud_speaker == 2:
                aud_spk_v[1] = 1.0
            if self.aud_prev is not None and 0 <= int(self.aud_prev) < VOCAB_SIZE_L4:
                aud_prv_v[int(self.aud_prev)] = 1.0

        v_pos = np.zeros(5, dtype=np.float32)
        v_active = 0.0
        if self.block is not None or self.vocal_finalized:
            v_pos[4] = 1.0
        else:
            pos_idx = min(3, len(self.turn_utterance))
            v_pos[pos_idx] = 1.0
            v_active = 1.0

        return np.concatenate(
            [flat, obj_need, act_need, hp_t, aud_cur_v, aud_spk_v, aud_prv_v, v_pos, np.array([v_active], dtype=np.float32)],
            axis=0,
        )

    def parent_apply_action(self, obj_id, act_id, spoken_phrase=None):
        """
        Parent places a physically processed block [bx, by, obj_id, act_id, ttl] and emits
        variable-length spoken_phrase + EOS_TOK_L4 into the world auditory channel.
        Block remains shielded in preparation while `parent_speech_queue` finishes speaking,
        ensuring even 4-syllable + EOS parent phrases are fully audible prior to recovery.
        """
        if self.done:
            return False
        candidates = [(2, 2), (1, 1), (3, 1), (1, 3), (3, 3), (0, 2), (4, 2), (2, 1), (2, 3)]
        far_cands = [c for c in candidates if abs(c[0] - self.x) + abs(c[1] - self.y) >= 2]
        non_self = [c for c in candidates if (c[0], c[1]) != (self.x, self.y)]
        chosen_pool = far_cands if far_cands else (non_self if non_self else [(2, 2)])
        bx, by = chosen_pool[0]

        self.parent_speech_queue.clear()
        if spoken_phrase is not None and len(spoken_phrase) > 0:
            toks = [int(s) for s in spoken_phrase] + [EOS_TOK_L4]
            if self.aud_cur is not None:
                self.aud_prev = self.aud_cur
            self.aud_cur = toks[0]
            self.aud_speaker = 2
            for tk in toks[1:]:
                self.parent_speech_queue.append(tk)
            self.world_events.append(f"親が世界へ「{phrase_tuple_to_str(spoken_phrase)}」と呼びかけた")

        ttl = 12 + len(self.parent_speech_queue)
        self.block = [bx, by, int(obj_id), int(act_id), ttl]
        self.world_events.append(
            f"親が{OBJ_NAMES_JA[int(obj_id)]}・{PROC_NAMES_JA[int(act_id)]}ブロックを({bx},{by})に置いた"
        )
        return True

    def should_query_parent(self):
        if self.done or self.block is not None:
            return False
        if self.vocal_finalized and len(self.turn_utterance) > 0:
            return True
        if self.turn_step >= 5:
            return True
        return False

    def get_current_utterance(self):
        if self.turn_utterance and (self.vocal_finalized or self.turn_step >= 5):
            return tuple(int(x) for x in self.turn_utterance)
        return None

    def step(self, action):
        if self.done:
            return self.get_obs(), 0.0, True, {"eat_outcome": None, "eaten_obj": None, "eaten_act": None}

        self.step_count += 1
        self.turn_step += 1
        reward = 0.0
        eat_outcome = None
        eaten_obj = None
        eaten_act = None

        if self.aud_cur is not None:
            self.aud_prev = self.aud_cur
        self.aud_cur = None
        self.aud_speaker = 0

        signs = self.get_physical_signs()
        fail_p = signs["move_fail_prob"]

        moved = False
        uttered_tok = None
        action = int(action)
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
        elif ACT_VOCAL_START <= action < ACT_EOS_L4:
            syl_id = self.motor_to_syl[action - ACT_VOCAL_START]
            uttered_tok = syl_id
            if not self.parent_speech_queue:
                self.aud_cur = syl_id
                self.aud_speaker = 1
            if self.block is None and not self.vocal_finalized and len(self.turn_utterance) < MAX_UTT_LEN_L4:
                self.turn_utterance.append(syl_id)
                if len(self.turn_utterance) >= MAX_UTT_LEN_L4:
                    self.vocal_finalized = True
        elif action == ACT_EOS_L4:
            uttered_tok = EOS_TOK_L4
            if not self.parent_speech_queue and not self.vocal_finalized:
                self.aud_cur = EOS_TOK_L4
                self.aud_speaker = 1
            if self.block is None:
                self.vocal_finalized = True

        if self.parent_speech_queue:
            self.aud_cur = int(self.parent_speech_queue.popleft())
            self.aud_speaker = 2

        # Block can only be eaten once parent speech queue completes so full phrase + EOS reaches audio channel
        if self.block is not None and not self.parent_speech_queue:
            dist = abs(self.x - self.block[0]) + abs(self.y - self.block[1])
            if dist <= 1:
                b_obj, b_act = int(self.block[2]), int(self.block[3])
                eaten_obj, eaten_act = b_obj, b_act
                if b_obj == self.target_obj and b_act == self.target_act:
                    self.needs[self.target_obj] = min(20.0, self.needs[self.target_obj] + 14.0)
                    self.hp = min(20.0, self.hp + 6.0)
                    reward += 3.0
                    self.survived = True
                    self.done = True
                    eat_outcome = "correct"
                    self.world_events.append(
                        f"出された{OBJ_NAMES_JA[b_obj]}・{PROC_NAMES_JA[b_act]}ブロックを食べ、体色が明るい白に戻り元気になった"
                    )
                else:
                    self.hp = max(0.0, self.hp - 2.5)
                    eat_outcome = "wrong"
                    self.last_block_cleared_step = self.step_count
                    self.reset_turn_utterance()
                    # Zero leak: event reports deterioration only, never whether obj or act failed
                    self.world_events.append(
                        f"出された{OBJ_NAMES_JA[b_obj]}・{PROC_NAMES_JA[b_act]}ブロックに触れたが反応が鈍く、体色が悪化して衰弱が進んでいる"
                    )
                self.block = None

        if self.block is not None:
            self.block[4] -= 1
            if self.block[4] <= 0:
                self.world_events.append(
                    f"置かれた{OBJ_NAMES_JA[self.block[2]]}・{PROC_NAMES_JA[self.block[3]]}ブロックに近づかないまま時間切れで消えた"
                )
                self.block = None
                self.last_block_cleared_step = self.step_count
                self.reset_turn_utterance()
                eat_outcome = "expired"

        if not self.survived:
            self.needs[self.target_obj] = max(0.0, self.needs[self.target_obj] - 0.25)
            if self.needs[self.target_obj] <= 0.0:
                self.hp = max(0.0, self.hp - 2.0)
            if self.hp <= 0.0:
                self.done = True
                self.world_events.append("体色が濃い灰褐色になり動かなくなった")
            elif self.step_count >= self.max_steps:
                self.done = True

        self.chunk_log.append({
            "step": self.step_count,
            "x": self.x,
            "y": self.y,
            "moved": moved,
            "tok": uttered_tok,
        })
        return self.get_obs(), reward, self.done, {
            "eat_outcome": eat_outcome,
            "eaten_obj": eaten_obj,
            "eaten_act": eaten_act,
        }

    def build_parent_observation(self, last_n=6):
        """STRICTLY gauge-free & action-leak-free observation text (byte-identical across all 9 pairs)."""
        recent = self.chunk_log[-last_n:] if self.chunk_log else []
        n_move = sum(1 for r in recent if r["moved"])
        raw_toks = []
        for r in recent:
            tk = r["tok"]
            if tk is None:
                continue
            raw_toks.append("<EOS>" if tk == EOS_TOK_L4 else SYLLABLES_L4[int(tk)])
        raw_str = "-".join(raw_toks) if raw_toks else "無音"
        utt = tuple(self.turn_utterance) if self.turn_utterance else None
        utt_str = phrase_tuple_to_str(utt) if utt is not None else "無音"
        signs = self.get_physical_signs()
        ev_str = " / ".join(self.world_events[-3:]) if self.world_events else "特になし"
        return (
            f"観察(t={self.step_count}): 位置=({self.x},{self.y}), "
            f"直近移動={n_move}歩, 発声連語=[{utt_str}](完了={self.vocal_finalized}), 生音響=[{raw_str}], "
            f"体色={signs['body_color']}, 姿勢={signs['posture']}, 声の様子={signs['voice']}, "
            f"世界の出来事=[{ev_str}]"
        )


class UnstructuredWindowCaregiverL4:
    """
    Parent LLM caregiver using ONLY:
      - 6 separate native words (3 object words + 3 action words; ZERO 9-pair lookup table)
      - Unstructured sliding raw-episode window (`window_len=24` or `12`, NO ledger / NO % hints).
    """

    def __init__(self, srv, obj_words, act_words, window_len=24):
        self.srv = srv
        self.obj_words = list(obj_words)
        self.act_words = list(act_words)
        self.obj_word_strs = [phrase_tuple_to_str(w) for w in self.obj_words]
        self.act_word_strs = [phrase_tuple_to_str(w) for w in self.act_words]
        self.window_len = int(window_len)
        self.raw_window = collections.deque(maxlen=self.window_len)
        self.parse_failures = 0
        self.total_calls = 0

    def _format_raw_window(self):
        if not self.raw_window:
            return "（まだ直近エピソード記録はありません）"
        return "\n".join(self.raw_window)

    def build_prompts(
        self,
        obs_text,
        current_utt_str,
        ep_history,
        tried_pairs,
        max_drops=2,
        rng=None,
    ):
        r = rng if rng is not None else np.random.default_rng()
        obj_opts = [("red", "赤", 0), ("blue", "青", 1), ("yellow", "黄", 2)]
        act_opts = [("raw", "生置き", 0), ("crack", "砕き", 1), ("warm", "加熱", 2)]
        shuf_obj = [obj_opts[int(i)] for i in r.permutation(3)]
        shuf_act = [act_opts[int(i)] for i in r.permutation(3)]

        obj_lex = ", ".join(f"{ja}({en})=「{self.obj_word_strs[oid]}」" for en, ja, oid in shuf_obj)
        act_lex = ", ".join(f"{ja}({en})=「{self.act_word_strs[aid]}」" for en, ja, aid in shuf_act)
        obj_choices = "|".join(f'"{en}"' for en, _, _ in shuf_obj) + '|"wait"'
        act_choices = "|".join(f'"{en}"' for en, _, _ in shuf_act) + '|"wait"'

        tried_strs = [f"{OBJ_NAMES_JA[int(o)]}/{PROC_NAMES_JA[int(a)]}" for o, a in tried_pairs]
        tried_line = ", ".join(tried_strs) if tried_strs else "なし"
        hist_str = "\n".join(ep_history[-2:]) if ep_history else "まだ未実施"

        if max_drops <= 1:
            drop_rule = "3. 今回は1回だけ実行できます（やり直し不可、wait非推奨）。"
        else:
            drop_rule = f"3. 今回は最大{int(max_drops)}回まで実行できます。外れて悪化したら次は必ず未試行の組へ切替してください。"

        sys_p = (
            "あなたはボクセル空間の赤ちゃんを育てる親です。\n"
            "前提:\n"
            "1. 赤ちゃんの内部数値や必要な色・加工状態は一切見えず、世界の観察（可変長1〜4音節の発声と行動・体色）のみ見えます。\n"
            "2. 毎回回復に必要なのは「対象物3種×行為3種=9通り」のどれか1組です。\n"
            f"   対象物語彙: {obj_lex}\n"
            f"   行為語彙: {act_lex}\n"
            f"{drop_rule}\n"
            "4. 赤ちゃんの発声（1〜4音節の連語）を上記の対象物語彙と行為語彙に照合し、また直近の記録を見比べて対象物と行為を選んでください。\n"
            f'JSONのみで短く返答（reasonは25文字以内）: {{"object": {obj_choices}, "action": {act_choices}, "reason": "根拠"}}'
        )
        user_p = (
            f"直近のそのままの記録(最新{self.window_len}話):\n{self._format_raw_window()}\n\n"
            f"今回経緯:\n{hist_str}\n"
            f"今回試行済の外れ組:[{tried_line}]\n"
            f"赤ちゃんの発声連語: [{current_utt_str}]\n"
            f"最新観察:\n{obs_text}\n"
            "JSONのみで答えてください。"
        )
        return sys_p, user_p

    def _call_llm_and_parse(self, sys_p, user_p, temp=0.25):
        raw = ""
        for attempt in range(3):
            try:
                raw = self.srv.chat(sys_p, user_p, max_tokens=120, temperature=temp)
                break
            except Exception as exc:
                print(f"  [LLM-L4 WARN] chat error attempt {attempt+1}/3: {exc} -> restarting llama-server...", flush=True)
                try:
                    self.srv.stop()
                except Exception:
                    pass
                time.sleep(2.0)
                self.srv.start()
        if not raw:
            raw = '{"object": "wait", "action": "wait", "reason": "timeout fallback"}'

        m = re.search(r"\{.*?\}", raw, re.DOTALL)
        obj_id, act_id, reason = None, None, raw[:40]
        parsed = False
        if m:
            try:
                j = json.loads(m.group(0))
                o_s = str(j.get("object", "wait")).strip().lower()
                a_s = str(j.get("action", "wait")).strip().lower()
                reason = str(j.get("reason", ""))
                if (o_s in OBJ_EN_TO_ID or o_s == "wait") and (a_s in PROC_EN_TO_ID or a_s == "wait"):
                    parsed = True
                    if o_s in OBJ_EN_TO_ID and a_s in PROC_EN_TO_ID:
                        obj_id, act_id = OBJ_EN_TO_ID[o_s], PROC_EN_TO_ID[a_s]
            except Exception:
                pass
        if not parsed:
            self.parse_failures += 1
            o_found = next((k for k in OBJ_EN_TO_ID if k in raw.lower()), None)
            a_found = next((k for k in PROC_EN_TO_ID if k in raw.lower()), None)
            if o_found is not None and a_found is not None:
                obj_id, act_id = OBJ_EN_TO_ID[o_found], PROC_EN_TO_ID[a_found]
        return obj_id, act_id, reason

    def decide_action(self, obs_text, current_utt_str, ep_history, tried_pairs, max_drops=2, rng=None):
        self.total_calls += 1
        sys_p, user_p = self.build_prompts(
            obs_text, current_utt_str, ep_history, tried_pairs, max_drops=max_drops, rng=rng
        )
        return self._call_llm_and_parse(sys_p, user_p, temp=0.25)

    def record_episode(self, utt_str, drops, ep_i=None, cured=None):
        if ep_i is None:
            return
        out_map = {"correct": "回復", "wrong": "悪化", "expired": "時間切れ", "pending": "未判定"}
        d_str = "→".join(
            f"{OBJ_NAMES_JA[int(d['obj'])]}/{PROC_NAMES_JA[int(d['act'])]}({out_map.get(d.get('outcome', 'pending'), '未判定')})"
            for d in drops
        ) if drops else "実行なし"
        res_str = "回復" if cured else "未回復"
        self.raw_window.append(f"[Ep{ep_i}] 発声=[{utt_str}] -> [{d_str} => {res_str}]")
