"""
Rigorous Audit Runner for Voxel Baby Experiments
Phases:
  --phase reeval              : Re-evaluate existing Stage 1.5 / 3.6 / 4e / 5g checkpoints without leaks
  --phase stage36_multiseed   : 5-seed Pure_RL vs WM_4step validation on Stage 3.6 (with scipy stats)
  --phase stage4e_clean       : Train & evaluate leak-free Stage 4e (train-only CharVocab, cross-corpus probe, no-coord live)
  --phase stage5g_echo_ablation : 3-seed WM_4step ablation on Stage 5g (no_echo vs with_echo)
  --phase report              : Generate rigorous_audit_report.md from audit_*.json
"""
import argparse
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

from stage3_vocab_3d_concepts import (
    Stage3WorldModelNet, OBS_DIM, N_ACTIONS, TOK_NAMES,
    TRAIN_CELLS, HOLDOUT_CELLS, eval_stage3
)
from stage3_6_single_word_grounding import Voxel3DStage36World, train_stage36
from stage4_llm_parent_grounding import LlamaServerManager, CharVocab, eval_stage36_retention, parse_ja_lines, OUT_DIR
from stage4b_llm_parent_grounding import ZONE_PROMPT_SPEC, has_zone_cue
from stage4c_grounded_char_cnn import Stage4cMaskedCharWMNet
from stage4e_unified_3axis import (
    Voxel3DStage4eWorld, compute_cross_corpus_t0_probe, eval_guidance_4e, train_stage4e
)
from stage5g_english_zeroshot_breakthrough import (
    EN_TOK_NAMES, Voxel3DStage5gWorld, eval_stage5g_silent, train_stage5g
)

# OOV & Surface-Form Variation Test Set (6 utterances per zone, emphasizing unseen phrasing & kanji/kana variance)
OOV_JAPANESE_TEST = {
    "0": [
        "うえのだんに、おやつがあるよ",
        "いちばんたかいばしょだよ",
        "きたのうえで、ごはんみつけて",
        "たかいところへ、のぼってみよう",
        "うえのほうに、おやつおいたよ",
        "のぼったさきに、おいしいもの",
    ],
    "1": [
        "ひだりのすみっこに、おやつだよ",
        "にしがわの、ゆかをみてね",
        "ひだりしたに、おやつがあるよ",
        "ひだりてのほうに、おいたからね",
        "にしへすすむと、ごはんがあるよ",
        "ひだりのばしょに、どうぞ",
    ],
    "2": [
        "みぎのすみっこに、おやつだよ",
        "ひがしがわの、ゆかをみてね",
        "みぎしたに、おやつがあるよ",
        "みぎてのほうに、おいたからね",
        "ひがしへすすむと、ごはんがあるよ",
        "みぎのばしょに、どうぞ",
    ],
}


def bootstrap_ci_mean(vals, n_boot=2000, seed=42):
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def summarize_two_groups(vals_a, vals_b, label_a="Pure_RL", label_b="WM_4step"):
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = b - a
    t_welch, p_welch = stats.ttest_ind(b, a, equal_var=False)
    t_pair, p_pair = stats.ttest_rel(b, a)
    u_stat, p_mwu = stats.mannwhitneyu(b, a, alternative="two-sided")
    pooled_sd = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / max(1, len(a) + len(b) - 2))
    cohen_d = float((np.mean(b) - np.mean(a)) / (pooled_sd + 1e-12))
    return {
        label_a: {
            "values": [round(float(x), 2) for x in a],
            "mean": round(float(np.mean(a)), 2),
            "sd": round(float(np.std(a, ddof=1)), 2),
            "min": round(float(np.min(a)), 2),
            "max": round(float(np.max(a)), 2),
            "ci95_boot": bootstrap_ci_mean(a),
        },
        label_b: {
            "values": [round(float(x), 2) for x in b],
            "mean": round(float(np.mean(b)), 2),
            "sd": round(float(np.std(b, ddof=1)), 2),
            "min": round(float(np.min(b)), 2),
            "max": round(float(np.max(b)), 2),
            "ci95_boot": bootstrap_ci_mean(b),
        },
        "diff_mean": round(float(np.mean(diff)), 2),
        "p_welch": round(float(p_welch), 4),
        "p_paired": round(float(p_pair), 4),
        "p_mannwhitney": round(float(p_mwu), 4),
        "cohen_d": round(float(cohen_d), 3),
    }


def eval_stage36_unified(model, device, n_trials_per_cell=200, seed=8080):
    intact = eval_stage3(model, device, n_trials_per_cell=n_trials_per_cell, seed=seed, mute_self_audio=False)
    muted = eval_stage3(model, device, n_trials_per_cell=n_trials_per_cell, seed=seed, mute_self_audio=True)
    return {"intact": intact, "muted": muted}


def run_live_baby_to_parent_no_coord(model, device, cells=None, repeats=2):
    """Live Gemma-4-E4B-it evaluation WITHOUT passing (x,y,z) coordinates to Parent LLM."""
    if cells is None:
        cells = list(range(9))
    cpu = torch.device("cpu")
    model_cpu = model.to(cpu)
    model_cpu.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    srv = LlamaServerManager()
    srv.start()
    transcripts = []
    hits, ho_hits, ho_total = 0, 0, 0
    try:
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
        for rep in range(repeats):
            for cell in cells:
                true_need, true_zone = cell // 3, cell % 3
                obs = env36.reset(force_cell=cell)
                h = torch.zeros(1, 1, model_cpu.d_model, device=cpu)
                emitted = []
                with torch.no_grad():
                    for _ in range(25):
                        obs_t = torch.tensor(obs, dtype=torch.float32, device=cpu).unsqueeze(0)
                        logits, _, _, h = model_cpu.step_gru(obs_t, h, None)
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
                pred_need, pred_zone, ja_reply = -1, -1, raw_reply[:40]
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
                    hits += 1
                if cell in HOLDOUT_CELLS:
                    ho_total += 1
                    if ok:
                        ho_hits += 1
                transcripts.append({
                    "rep": rep, "cell": cell,
                    "tag": "HOLDOUT" if cell in HOLDOUT_CELLS else "TRAIN",
                    "true_need": true_need, "true_zone": true_zone,
                    "baby_spoken": spoken, "llm_pred_need": pred_need,
                    "llm_pred_zone": pred_zone, "llm_reply_ja": ja_reply, "success": ok,
                })
        total = len(cells) * repeats
        return {
            "total": total,
            "hits": hits,
            "acc": round(100.0 * hits / max(1, total), 1),
            "holdout_total": ho_total,
            "holdout_hits": ho_hits,
            "holdout_acc": round(100.0 * ho_hits / max(1, ho_total), 1),
            "transcripts": transcripts,
        }
    finally:
        srv.stop()


def phase_reeval():
    print("\n================ PHASE 1: RIGOROUS RE-EVALUATION OF EXISTING CHECKPOINTS ================", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Stage 1.5 full un-cherrypicked audit from stage1_5_results.json
    with open(os.path.join(OUT_DIR, "stage1_5_results.json"), "r", encoding="utf-8") as f:
        s15 = json.load(f)
    s15_audit = {}
    for k in ("pure_rl_gru", "wm_1step_gru", "wm_4step_gru"):
        d = s15[k]
        s15_audit[k] = {
            "surv_rate": d["policy"]["surv_rate"],
            "signal_acc": d["policy"]["signal_acc"],
            "mi_bits": d["policy"]["mi_bits"],
            "object_permanence_color_acc": d["dissection"]["object_permanence_color_acc"],
            "imagination_mse": d["dissection"]["imagination_mse"],
            "physics_mse": d["dissection"]["physics_mse"],
            "geometry": d["dissection"]["geometry"],
        }

    # 2. Existing Stage 3.6 checkpoints under unified denominator evaluator
    s36_audit = {}
    for label, ckpt in [("pure_rl", "stage3_6_pure_rl_stage36.pt"), ("wm_4step", "stage3_6_wm_4step_stage36.pt")]:
        m = Stage3WorldModelNet(obs_dim=OBS_DIM, n_actions=N_ACTIONS, d_model=128).to(device)
        m.load_state_dict(torch.load(os.path.join(OUT_DIR, ckpt), map_location=device, weights_only=True))
        s36_audit[label] = eval_stage36_unified(m, device, n_trials_per_cell=200, seed=8080)
        print(f"  [Reeval Stage3.6 {label}] Tr7={s36_audit[label]['intact']['train7_avg_exact']}% | Ho2={s36_audit[label]['intact']['holdout2_avg_exact']}% (any={s36_audit[label]['intact']['holdout2_avg_any_order']}%, stut={s36_audit[label]['intact']['holdout2_stutter_rate']}%)", flush=True)

    # 3. Existing Stage 4e checkpoints (loaded with legacy 65-char vocab)
    with open(os.path.join(OUT_DIR, "stage4b_llm_utterances.json"), "r", encoding="utf-8") as f:
        corpus = json.load(f)
    legacy_vocab = CharVocab(sum(corpus["train"].values(), []) + sum(corpus["unseen"].values(), []))
    s4e_audit = {}
    for label, ckpt in [("pure_rl", "stage4e_pure_rl_stage4e.pt"), ("wm_4step", "stage4e_wm_4step_stage4e.pt")]:
        m = Stage4cMaskedCharWMNet(legacy_vocab.size).to(device)
        m.load_state_dict(torch.load(os.path.join(OUT_DIR, ckpt), map_location=device, weights_only=True))
        unseen_ev = eval_guidance_4e(m, corpus["unseen"], legacy_vocab, device, n_per_zone=60, seed=8200, train_utterances=corpus["train"])
        oov_ev = eval_guidance_4e(m, OOV_JAPANESE_TEST, legacy_vocab, device, n_per_zone=60, seed=8500, train_utterances=corpus["train"])
        probe = compute_cross_corpus_t0_probe(m, corpus["train"], corpus["unseen"], legacy_vocab, device, seed=123)
        s4e_audit[label] = {"unseen_jp": unseen_ev, "oov_jp": oov_ev, "cross_corpus_probe": probe}
        print(f"  [Reeval Stage4e {label}] UnseenJP={unseen_ev['overall']}% | OOV={oov_ev['overall']}% | CrossProbe(h={probe['h_t0_acc']}%, lang={probe['lang_feat_acc']}%, shuf={probe['shuffle_acc']}%)", flush=True)

    # Untrained u=0 baseline for cross-corpus probe comparison
    torch.manual_seed(42)
    rand4e = Stage4cMaskedCharWMNet(legacy_vocab.size).to(device)
    rand4e.warm_start_from_stage36(os.path.join(OUT_DIR, "stage3_6_wm_4step_stage36.pt"), device)
    u0_probe = compute_cross_corpus_t0_probe(rand4e, corpus["train"], corpus["unseen"], legacy_vocab, device, seed=123)
    s4e_audit["u0_random_cnn_probe"] = u0_probe
    print(f"  [Reeval Stage4e u=0 Random CNN] CrossProbe(h={u0_probe['h_t0_acc']}%, lang={u0_probe['lang_feat_acc']}%, shuf={u0_probe['shuffle_acc']}%)", flush=True)

    # 4. Existing Stage 5g checkpoints under strict unified evaluator
    s5g_audit = {}
    for label, ckpt in [("pure_rl", "stage5g_pure_rl_stage5g.pt"), ("wm_4step", "stage5g_wm_4step_stage5g.pt")]:
        m = Stage3WorldModelNet(obs_dim=OBS_DIM, n_actions=N_ACTIONS, d_model=128).to(device)
        m.load_state_dict(torch.load(os.path.join(OUT_DIR, ckpt), map_location=device, weights_only=True))
        intact = eval_stage5g_silent(m, device, n_trials_per_cell=200, mute_self_audio=False, seed=8080)
        muted = eval_stage5g_silent(m, device, n_trials_per_cell=200, mute_self_audio=True, seed=8080)
        s5g_audit[label] = {"intact": intact, "muted": muted}
        print(f"  [Reeval Stage5g {label}] Tr7={intact['train7']}% | Ho2={intact['holdout2']}% (any={intact['holdout2_any_order']}%, slot1={intact['holdout2_slot1_need']}%, slot2={intact['holdout2_slot2_zone']}%, stut={intact['holdout2_stutter_rate']}%)", flush=True)

    # 5. Live Baby->Parent NO-COORD test on existing WM_4step_Stage4e
    wm4e = Stage4cMaskedCharWMNet(legacy_vocab.size)
    wm4e.load_state_dict(torch.load(os.path.join(OUT_DIR, "stage4e_wm_4step_stage4e.pt"), map_location="cpu", weights_only=True))
    live_no_coord = run_live_baby_to_parent_no_coord(wm4e, torch.device("cpu"), cells=list(range(9)), repeats=2)
    print(f"  [Reeval Stage4e Live Baby->Parent NO-COORD] {live_no_coord['hits']}/{live_no_coord['total']} ({live_no_coord['acc']}%) | Holdout={live_no_coord['holdout_hits']}/{live_no_coord['holdout_total']} ({live_no_coord['holdout_acc']}%)", flush=True)

    out = {
        "stage1_5_full": s15_audit,
        "stage3_6_existing": s36_audit,
        "stage4e_existing": s4e_audit,
        "stage4e_live_baby_to_parent_no_coord": live_no_coord,
        "stage5g_existing": s5g_audit,
    }
    path = os.path.join(OUT_DIR, "audit_reeval.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved {path}", flush=True)


def phase_stage36_multiseed():
    print("\n================ PHASE 2: STAGE 3.6 5-SEED STATISTICAL VALIDATION ================", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [11, 22, 33, 44, 55]
    path = os.path.join(OUT_DIR, "audit_stage36_multiseed.json")

    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {
            "seeds": seeds,
            "note": "Warm-started from single Stage 1.5 checkpoints (stage1_5_pure_rl_gru.pt / stage1_5_wm_4step_gru.pt).",
            "per_seed": {},
        }

    for s in seeds:
        sk = str(s)
        if sk in data["per_seed"] and "wm_4step" in data["per_seed"][sk]:
            print(f"  [Seed {s}] Already completed, skipping.", flush=True)
            continue
        t0 = time.time()
        print(f"\n>>> Stage 3.6 Multi-Seed s={s} <<<", flush=True)
        res_rl = train_stage36(f"Audit_RL_s{s}", os.path.join(OUT_DIR, "stage1_5_pure_rl_gru.pt"), wm_coef=0.0, rollout_horizon=0, device=device, n_updates=750, seed=s)
        os.replace(os.path.join(OUT_DIR, f"stage3_6_audit_rl_s{s}.pt"), os.path.join(OUT_DIR, f"audit_s36_rl_seed{s}.pt"))
        res_wm = train_stage36(f"Audit_WM_s{s}", os.path.join(OUT_DIR, "stage1_5_wm_4step_gru.pt"), wm_coef=1.5, rollout_horizon=4, device=device, n_updates=750, seed=s)
        os.replace(os.path.join(OUT_DIR, f"stage3_6_audit_wm_s{s}.pt"), os.path.join(OUT_DIR, f"audit_s36_wm_seed{s}.pt"))

        data["per_seed"][sk] = {
            "pure_rl": {
                "u0_holdout2": res_rl["u0_check"]["holdout2_avg_exact"],
                "final_intact": res_rl["final_intact"],
                "final_muted": res_rl["final_muted"],
            },
            "wm_4step": {
                "u0_holdout2": res_wm["u0_check"]["holdout2_avg_exact"],
                "final_intact": res_wm["final_intact"],
                "final_muted": res_wm["final_muted"],
            },
            "elapsed_s": round(time.time() - t0, 1),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"  [Seed {s} saved]", flush=True)

    # Statistical aggregation
    metrics = [
        ("train7_exact", lambda d: d["final_intact"]["train7_avg_exact"]),
        ("holdout2_exact", lambda d: d["final_intact"]["holdout2_avg_exact"]),
        ("holdout2_any_order", lambda d: d["final_intact"]["holdout2_avg_any_order"]),
        ("holdout2_slot1_need", lambda d: d["final_intact"]["holdout2_need_acc"]),
        ("holdout2_slot2_zone", lambda d: d["final_intact"]["holdout2_zone_acc"]),
        ("holdout2_stutter_rate", lambda d: d["final_intact"]["holdout2_stutter_rate"]),
        ("muted_holdout2_exact", lambda d: d["final_muted"]["holdout2_avg_exact"]),
    ]
    stats_summary = {}
    for m_name, getter in metrics:
        vals_rl = [getter(data["per_seed"][str(s)]["pure_rl"]) for s in seeds]
        vals_wm = [getter(data["per_seed"][str(s)]["wm_4step"]) for s in seeds]
        stats_summary[m_name] = summarize_two_groups(vals_rl, vals_wm, "Pure_RL", "WM_4step")

    data["stats_summary"] = stats_summary
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {path}", flush=True)
    for m_name, st in stats_summary.items():
        print(
            f"  {m_name:22s}: RL={st['Pure_RL']['mean']:5.1f}±{st['Pure_RL']['sd']:4.1f}% | "
            f"WM={st['WM_4step']['mean']:5.1f}±{st['WM_4step']['sd']:4.1f}% | "
            f"diff={st['diff_mean']:+5.1f} | p_welch={st['p_welch']} p_pair={st['p_paired']} d={st['cohen_d']}",
            flush=True,
        )


def phase_stage4e_clean():
    print("\n================ PHASE 3: LEAK-FREE STAGE 4e RE-TRAINING & EVALUATION ================", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(OUT_DIR, "stage4b_llm_utterances.json"), "r", encoding="utf-8") as f:
        corpus = json.load(f)

    # STRICT Train-Only CharVocab (56 chars; unseen-only chars map to <UNK>=1)
    train_texts = sum(corpus["train"].values(), [])
    vocab = CharVocab(train_texts)
    print(f"  Train-Only CharVocab size={vocab.size} (9 unseen-only chars map to <UNK>=1)", flush=True)

    rl_res, rl_ckpt = train_stage4e(
        "Audit_Pure_RL_4eClean",
        os.path.join(OUT_DIR, "stage3_6_pure_rl_stage36.pt"),
        wm_weight=0.0, corpus=corpus, vocab=vocab, device=device, n_updates=700, seed=42,
    )
    wm_res, wm_ckpt = train_stage4e(
        "Audit_WM_4step_4eClean",
        os.path.join(OUT_DIR, "stage3_6_wm_4step_stage36.pt"),
        wm_weight=1.5, corpus=corpus, vocab=vocab, device=device, n_updates=700, seed=42,
    )
    rl_dst = os.path.join(OUT_DIR, "audit_stage4e_rl.pt")
    wm_dst = os.path.join(OUT_DIR, "audit_stage4e_wm.pt")
    os.replace(rl_ckpt, rl_dst)
    os.replace(wm_ckpt, wm_dst)

    # OOV + Unified Stage 3.6 retention + Cross-Corpus Probe checks
    extra = {}
    for label, ckpt in [("pure_rl", rl_dst), ("wm_4step", wm_dst)]:
        m = Stage4cMaskedCharWMNet(vocab.size).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        oov_ev = eval_guidance_4e(m, OOV_JAPANESE_TEST, vocab, device, n_per_zone=60, seed=8500, train_utterances=corpus["train"])
        # Unified retention (exact / any_order / stutter via eval_stage3-style loop)
        rng = np.random.default_rng(8400)
        env36 = Voxel3DStage36World(rng, allowed_cells=list(range(9)), single_word_prob=0.0)
        tr_ex, ho_ex, ho_any, ho_stut = [], [], [], []
        m.eval()
        with torch.no_grad():
            for cell in range(9):
                need, zone = cell // 3, cell % 3
                tgt, rev = (need + 1, zone + 4), (zone + 4, need + 1)
                ex, ao, stut, em = 0, 0, 0, 0
                n_tr = 120
                for _ in range(n_tr):
                    obs = env36.reset(force_cell=cell)
                    h = torch.zeros(1, 1, m.d_model, device=device)
                    emitted = []
                    for _ in range(28):
                        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                        logits, _, _, h = m.step_gru(obs_t, h, None)
                        act = int(torch.distributions.Categorical(logits=logits).sample().item())
                        obs, _, done = env36.step(act)
                        if act >= 7:
                            emitted.append(act - 6)
                            if len(emitted) >= 2:
                                break
                        if done:
                            break
                    if len(emitted) >= 2:
                        em += 1
                        p = (emitted[0], emitted[1])
                        if p[0] == p[1]: stut += 1
                        if p == tgt: ex += 1
                        if p in (tgt, rev): ao += 1
                if cell in TRAIN_CELLS:
                    tr_ex.append(100.0 * ex / n_tr)
                else:
                    ho_ex.append(100.0 * ex / n_tr)
                    ho_any.append(100.0 * ao / n_tr)
                    ho_stut.append(100.0 * stut / max(1, em))
        extra[label] = {
            "oov_jp": oov_ev,
            "retention_unified": {
                "train7_exact": round(float(np.mean(tr_ex)), 1),
                "holdout2_exact": round(float(np.mean(ho_ex)), 1),
                "holdout2_any_order": round(float(np.mean(ho_any)), 1),
                "holdout2_stutter": round(float(np.mean(ho_stut)), 1),
            },
        }

    # Live dialogue (Parent->Baby 9 eps, Baby->Parent 18 eps NO-COORD)
    wm_cpu = Stage4cMaskedCharWMNet(vocab.size)
    wm_cpu.load_state_dict(torch.load(wm_dst, map_location="cpu", weights_only=True))
    wm_cpu.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    srv = LlamaServerManager()
    srv.start()
    p2b_hits, p2b_logs = 0, []
    try:
        env = Voxel3DStage4eWorld(np.random.default_rng(9999), corpus["unseen"], vocab, guidance_prob=1.0)
        for ep in range(9):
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
            h = torch.zeros(1, 1, wm_cpu.d_model)
            with torch.no_grad():
                lf = wm_cpu.encode_lang(torch.tensor([env.parent_ids], dtype=torch.long))
                for step_i in range(22):
                    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                    logits, _, _, h = wm_cpu.step_gru(obs_t, h, lf if step_i < 6 else None)
                    act = int(torch.argmax(logits, dim=-1).item())
                    obs, _, done = env.step(act)
                    if done:
                        break
            ok = bool(env.guidance_ate)
            if ok:
                p2b_hits += 1
            n_unk = sum(1 for c in live_ja if c not in vocab.c2i)
            p2b_logs.append({"zone": z, "live_ja": live_ja, "n_unk_chars": n_unk, "success": ok})
    finally:
        srv.stop()

    b2p_res = run_live_baby_to_parent_no_coord(wm_cpu, torch.device("cpu"), cells=list(range(9)), repeats=2)

    out = {
        "vocab_size": vocab.size,
        "pure_rl": rl_res,
        "wm_4step": wm_res,
        "extra": extra,
        "live_parent_to_baby": {"hits": p2b_hits, "total": 9, "acc": round(100.0 * p2b_hits / 9.0, 1), "logs": p2b_logs},
        "live_baby_to_parent_no_coord": b2p_res,
    }
    path = os.path.join(OUT_DIR, "audit_stage4e_clean.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved {path}", flush=True)


def phase_stage5g_echo_ablation():
    print("\n================ PHASE 4: STAGE 5g ECHO ABLATION (3 SEEDS) ================", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [11, 22, 33]
    path = os.path.join(OUT_DIR, "audit_stage5g_echo_ablation.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"seeds": seeds, "per_seed": {}}

    for s in seeds:
        sk = str(s)
        if sk in data["per_seed"] and "with_echo" in data["per_seed"][sk]:
            print(f"  [Seed {s}] Already completed, skipping.", flush=True)
            continue
        res_no, p_no = train_stage5g(
            f"NoEcho_s{s}", os.path.join(OUT_DIR, "stage1_5_wm_4step_gru.pt"),
            wm_coef=1.5, rollout_horizon=4, device=device, n_updates=750, seed=s,
            echo_weight_init=0.0, parent_model_prob_init=0.0, save_prefix="audit_s5g",
        )
        res_yes, p_yes = train_stage5g(
            f"WithEcho_s{s}", os.path.join(OUT_DIR, "stage1_5_wm_4step_gru.pt"),
            wm_coef=1.5, rollout_horizon=4, device=device, n_updates=750, seed=s,
            echo_weight_init=0.25, parent_model_prob_init=0.50, save_prefix="audit_s5g",
        )
        data["per_seed"][sk] = {"no_echo": res_no, "with_echo": res_yes}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"  [Stage 5g Seed {s} saved]", flush=True)

    metrics = [
        ("train7", lambda d: d["final"]["train7"]),
        ("holdout2_exact", lambda d: d["final"]["holdout2"]),
        ("holdout2_any_order", lambda d: d["final"]["holdout2_any_order"]),
        ("holdout2_slot1_need", lambda d: d["final"]["holdout2_slot1_need"]),
        ("holdout2_slot2_zone", lambda d: d["final"]["holdout2_slot2_zone"]),
        ("holdout2_stutter_rate", lambda d: d["final"]["holdout2_stutter_rate"]),
    ]
    stats_summary = {}
    for m_name, getter in metrics:
        v_no = [getter(data["per_seed"][str(s)]["no_echo"]) for s in seeds]
        v_yes = [getter(data["per_seed"][str(s)]["with_echo"]) for s in seeds]
        stats_summary[m_name] = summarize_two_groups(v_no, v_yes, "no_echo", "with_echo")
    data["stats_summary"] = stats_summary
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=["reeval", "stage36_multiseed", "stage4e_clean", "stage5g_echo_ablation"])
    args = parser.parse_args()
    if args.phase == "reeval":
        phase_reeval()
    elif args.phase == "stage36_multiseed":
        phase_stage36_multiseed()
    elif args.phase == "stage4e_clean":
        phase_stage4e_clean()
    elif args.phase == "stage5g_echo_ablation":
        phase_stage5g_echo_ablation()


if __name__ == "__main__":
    main()
