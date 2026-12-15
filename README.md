# Voxel Baby 3D World Model (`Stage 1 → Stage 5g + Rigorous Audit + Level 1 Embodied Co-Evolution`)

**3Dボクセル空間におけるマルチステップ世界モデル補助損失（`GRU, H=4`）と 6 離散シンボル組み合わせ汎化・3クラス日本語誘導の原理検証＆厳密監査リポジトリ**  
*Empirical Evaluation and Audit of Multi-Step 3D World Model Auxiliary Loss for Combinatorial Symbol Generalization and 3-Zone Japanese Grounding*

> [!IMPORTANT]
> **2026-12-14 厳密監査について**：初期版実験のコード監査・データリーク除去・マルチシード再検証を実施し、過大評価や評価バグを修正しました。詳細は [`docs/rigorous_audit_report.md`](docs/rigorous_audit_report.md) を参照してください。

---

## 概要 / Overview

本リポジトリは、`5×5×3` の離散3Dボクセル空間（重力・登段・視線遮蔽あり）で、再帰型ニューラルネットワーク＋マルチステップ世界モデル補助損失（`GRU + H=4` latent imagination）が **離散6シンボル（欲求3種 × 3D区画3種）の組み合わせ汎化** や **3クラス日本語テキスト誘導** にどのような影響を与えるかを、単一 GPU（Windows / RTX 3060 6GB VRAM）上で検証・監査したコードと実験結果一式です。

### 監査後の主要結論（支持された知見 vs 棄却・訂正された主張）

1. **支持された知見（5シード・言語教師なしで再現）**
   - **Stage 3.6（5シード検証、`Pure_RL` vs `WM_4step`）**: 学習済み7組（`Train7`）の精度は両者同等（`48.6 ± 3.9%` vs `48.7 ± 3.1%`, `p_welch=0.965`）である一方、学習時露出0回の未見2組（`Holdout2`）において **2音目（場所シンボル）の一致率（`holdout2_slot2_zone`）で `WM_4step: 28.3 ± 5.2%` が `Pure_RL: 14.2 ± 5.4%` を全5シードで上回る有意差** が確認されました（`p_welch=0.0029`, Cohen's `d=2.666`）。
   - 語順不問一致（`holdout2_any_order`）でも `28.2 ± 7.9%` vs `16.9 ± 5.7%`（`p_welch=0.0333`）、語順厳密一致（`holdout2_exact`）は `15.9 ± 4.5%` vs `9.9 ± 3.7%`（`p_welch=0.0520`, `p_paired=0.0470`, 期待値 `2.8%`）でした。
   - **Stage 4e マルチタスク時の忘却耐性**: 日本語誘導の追加学習後、Stage 3.6 の未見2組保持率は `WM_4step: 21.2%`（語順不問 `46.2%`）に対し `Pure_RL: 10.4%`（語順不問 `17.5%`）でした。

2. **棄却・訂正された主張**
   - **「純粋英語獲得 / Stage 5g ブレークスルー」は非支持**: `EN_TOK_NAMES` は Stage 3.6 の離散6行動 `7..12` の表示ラベルを英語に貼り替えただけであり、音韻・綴り・語彙の習得ではありません。さらに `u=1..250` に直接教師あり交差エントロピー `loss_echo` が入っていたため「言語教師なし」ではなく、3シードのアブレーション（`no_echo` vs `with_echo`）でも `Holdout2` 厳密一致に統計的有意差はありませんでした（`13.90 ± 0.72%` vs `18.53 ± 8.80%`, `p_welch=0.4583`）。
   - **「自然言語理解（Stage 4e）」は3クラス・キーワードバイグラム分類の範囲**: 語彙リーク（`train` のみ56文字）・`t0_Probe` 複製リーク・ライブ対話座標リークの3点を除去して再学習したところ、`UnseenJP` は **`Pure_RL (95.6%) > WM_4step (87.8%)`** であり、未知の言い回しや表記揺れ（`OOV_JP`）では両者とも **`44.4% 〜 50.0%`** へ急落しました。また未学習（`u=0`）ランダム初期化 CNN の時点でも Cross-Corpus `t0_Probe` は `62.5〜70.8%` 出ており、文字バイグラム共有のみで線形分離できていました。
   - **「言語創発」ではない**: Stage 2〜3.6 は環境側がハードコード辞書テーブルで報酬源ブロックを出現させる固定ルール環境であり、双方学習による言語創発ではありません。
   - **Stage 1.5 の不利指標**: `WM_4step` は生存率（`98.3%`）や4歩開ループ MSE（`0.0156→0.0181`）で良好な一方、**Object Permanence (`lag=8`) では `68.3%` と `Pure_RL` (`85.8%`) に -17.5pt 負け**、**段差登り予測 MSE (`climb_z0_to_z1`) も `0.2150` と `WM_1step` (`0.0288`) より悪化**していました。

---

## 監査済み定量結果サマリー / Audited Results

### 1. Stage 3.6：6離散シンボル組み合わせ汎化（5シード・言語教師なし）

シード `11, 22, 33, 44, 55`（各 `750 updates`, `n_trials_per_cell=150`, 全試行分母, 期待値 `2.78%`）。既存 Stage 1.5 チェックポイント（`seed=42`）から warm-start。

| 指標 | `Pure_RL` (平均±SD) | `WM_4step` (平均±SD) | 差 (`WM - RL`) | `p_welch` | `p_paired` | Cohen's `d` |
|---|---:|---:|---:|---:|---:|---:|
| `train7_exact` | 48.6 ± 3.9% | 48.7 ± 3.1% | +0.1pt | 0.9653 | 0.9600 | 0.028 |
| `holdout2_exact` | 9.9 ± 3.7% | 15.9 ± 4.5% | +6.0pt | 0.0520 | 0.0470 | 1.452 |
| `holdout2_any_order` | 16.9 ± 5.7% | 28.2 ± 7.9% | +11.4pt | 0.0333 | 0.0625 | 1.657 |
| `holdout2_slot1_need` | 61.5 ± 5.8% | 56.7 ± 9.9% | -4.8pt | 0.3833 | 0.4960 | -0.592 |
| **`holdout2_slot2_zone`** | 14.2 ± 5.4% | **28.3 ± 5.2%** | **+14.1pt** | **0.0029** | **0.0389** | **2.666** |
| `holdout2_stutter_rate` | 37.6 ± 11.0% | 34.8 ± 4.3% | -2.8pt | 0.6183 | 0.6631 | -0.335 |
| `muted_holdout2_exact` | 3.6 ± 1.5% | 8.3 ± 3.1% | +4.7pt | 0.0239 | 0.0209 | 1.925 |

### 2. Stage 4e リーク除去版（Train-Only 56文字語彙・Cross-Corpus Probe・座標なしライブ対話）

| モデル (`seed=42, 700u`) | `SeenJP` | `UnseenJP` | **`OOV_JP`** | `MutedParent` | Cross-Corpus `t0_Probe` (`u=0 → 最終`, shuf) | Stage 3.6 統一保持 (`Tr7 / Ho2 / any`) |
|---|---:|---:|---:|---:|---|---|
| `Pure_RL_4eClean` | **100.0%** | **95.6%** | 44.4% | 32.2% | `70.8% → 95.8%` (`shuf 32.7%`) | `57.7% / 10.4% / 17.5%` |
| `WM_4step_4eClean` | 99.4% | 87.8% | **50.0%** | 34.4% | `62.5% → 91.7%` (`shuf 34.3%`) | **`63.8% / 21.2% / 46.2%`** |

- **ライブ対話（`WM_4step_4eClean` ↔ `Gemma-4-E4B-it`）**:
  - `Parent→Baby`（9ep）: `8/9 (88.9%)`（`<UNK>` 1〜3文字含む発話あり）
  - `Baby→Parent`（座標なし・18ep）: **`12/18 (66.7%)`**、Holdout `3/4 (75.0%)`（※既存リーク版モデルを座標なしで再評価すると `9/18 = 50.0%`）

### 3. Stage 5g `loss_echo` アブレーション（`WM_4step`, 3シード: `11, 22, 33`）

| 指標 | `no_echo` (`echo=0`) | `with_echo` (`echo=0.25`) | 差 (`with - no`) | `p_welch` |
|---|---:|---:|---:|---:|
| `train7` | 50.83 ± 1.88% | 56.87 ± 1.96% | +6.03pt | 0.0183 |
| **`holdout2_exact`** | 13.90 ± 0.72% | 18.53 ± 8.80% | +4.63pt | **0.4583（有意差なし）** |
| `holdout2_any_order` | 26.03 ± 1.19% | 23.60 ± 9.20% | -2.43pt | 0.6928 |
| `holdout2_stutter_rate` | 33.03 ± 1.23% | 46.67 ± 13.01% | +13.63pt | 0.2103 |

### 4. Level 1（v1 → v3 マルチシード）：ゼロ辞書・ゲージ秘匿・直接チャネルゼロにおける親子共進化

Stage 2〜5 の「固定ルール自販機問題」を克服するため、**行動辞書ゼロ・親LLMへの内部ゲージ完全秘匿・直接チャネルゼロ（5×5ボクセル世界の状態変化のみを介した相互作用）・言語報酬ゼロ**の条件で、空の Transformer ベビーとローカル親 LLM（`Gemma-4-E4B-it`）の双方向共進化を段階検証しました（詳細は [`docs/level1_v3_multiseed_report.md`](docs/level1_v3_multiseed_report.md)）。

**3シード独立（`42, 1024, 2027`）× 4条件 × 201エピソード（計2,412ep, JSON パース失敗 `2/3,998 = 0.050%`）統合結果**:

| 条件 | 全体初手的中 (`n=603`, p値) | 後半初手的中 (`n=201`, p値) | 純粋身体・発声のみ 中盤+後半 (`PureBody/Sound`) | 全体回復率 | `expired%` | 全体 Ethogram MI |
|---|---:|---:|---:|---:|---:|---:|
| **`Cond1_WM_Ledger`** (WMあり子+スライディング台帳親) | **39.1%** (p=0.0016) | **39.8%** (p=0.0320) | **45.8%** (110/240, p=0.00004) | 61.5% | 9.1% | 0.1554 (3/3有意) |
| **`Cond4_NoWM_Ledger`** (WMなし子+スライディング台帳親) | **37.6%** (p=0.0144) | **41.8%** (p=0.0075) | **41.8%** (87/208, p=0.0064) | 62.5% | 9.5% | 0.2060 (2/3有意) |
| `Cond3_WM_Amnesiac` (WMあり子+記憶なし親) | 38.3% (p=0.0058) | 37.3% (p=0.1313) | 36.0% (85/236, p=0.2095 非有意) | 64.0% | 10.3% | 0.1199 (3/3有意) |
| `Cond2_RandomSignal_Ledger` (ランダム子+台帳親) | 32.2% (p=0.7406) | 31.3% (p=0.7481) | 27.9% (61/219, p=0.9650 非有意) | 65.3% | 0.0% | 0.0535 (0/3有意) |

- **確認された知見**:
  - 対ランダム子（`Cond2`）を有意に上回る共進化が3シードで再現（全体 `Cond1 vs Cond2: +6.9pt, p=0.0137`、後半 `Cond4 vs Cond2: +10.5pt, p=0.0382`）。特に親の事前知識が効かない純粋身体・発声行動（`jump / crouch / sound_low / sound_high`）では **`Cond1 (45.8%)` が `Cond2 (27.9%, p=0.00007)` および `Cond3 (36.0%, p=0.0322)` の双方を有意に上回り**、シードごとに真逆の恣意方言（例：`jump→黄86% / 青93% / 赤100%`）が自発創発しました。
- **率直な限界・未達点**:
  - **WM あり vs なしは有意差なし**: 3シード統合では `Cond1` と `Cond4` の初手的中率・回復率に有意差なし（`p=0.6358`）。ただし Pre-social 収束率・MI有意シード数・3色最小的中率では WM 側がやや安定。
  - **3色完全分化（全3色とも50%超）は未達（0/6実行）**: 固定窓（60ep）による方言ドリフトと2手目訂正での報酬飽和がボトルネック。
  - **色オブジェ交絡の露見**: 記憶なし親（`Cond3`）でも色オブジェ近接には **99.6% (232/233)** で同色投下する事前言語知識が働き、`seed=1024` のベビーがそれを逆利用して空間的指差しを獲得しました。

---

## 限界と今後の課題 / Limitations

1. **固定ルール自販機問題**: 親がハードコード辞書テーブルでブロックを出現させる設定であり、双方学習エージェント間の言語創発ではありません。
2. **Stage 1.5 単一シード warm-start 依存**: Stage 3.6（5シード）および Stage 5g（3シード）は既存の単一 Stage 1.5 チェックポイント（`seed=42`）からの warm-start であり、Stage 1.5 自体からの完全独立マルチシードは未実施です。
3. **高い同音反復率と失敗率**: Stage 3.6 5シード平均でも、未見組み合わせ時の約 `34.8%` が同音反復（吃音）となり、厳密一致の失敗率は約 `84%` です。
4. **世界モデルの役割**: `imagine_step` は表現学習の補助損失としてのみ機能しており、行動選択時の想像ロールアウト・プランニングには使っていません。
5. **トイ環境・3クラス分類**: `5×5×3` グリッドおよび文字バイグラム分類に依存し、未知表現（`OOV_JP`）では `44.4〜50.0%` へ低下します。

---

## ディレクトリ構成 / Repository Structure

```text
.
├── scripts/
│   ├── stage1_3d_world_model.py ... stage5g_english_zeroshot_breakthrough.py
│   ├── rigorous_audit.py         # 再評価・5シード検証・リーク除去Stage4e・echoアブレーション
│   ├── test_audit_fixes.py       # リーク除去・統一評価器・構文の自動ユニットテスト
│   ├── level1_embodied_baby.py / level1_v2_embodied_baby.py / level1_v3_coevolution.py
│   ├── level1_v3_multiseed_200ep.py  # ゼロ辞書・ゲージ秘匿・3シード×201ep親子共進化実験
│   └── test_level1_embodied.py ... test_level1_v3_multiseed.py
├── results/
│   ├── audit_reeval.json / .log
│   ├── audit_stage36_multiseed.json / .log
│   ├── audit_stage4e_clean.json / .log
│   ├── audit_stage5g_echo_ablation.json / .log
│   ├── stage1_3d_results_1000u.json ... stage5g_summary.json
│   └── level1_embodied_results.json ... level1_v3_multiseed_200ep_results.json
├── docs/
│   ├── rigorous_audit_report.md             # Stage 1-5g 監査・再検証レポート
│   ├── level1_ethogram_report.md / level1_v2_ethogram_report.md / level1_v3_report.md
│   ├── level1_v3_multiseed_report.md        # Level 1 3シード×201ep 再現性・分離分析レポート
│   ├── complete_report_stage1_to_4e.md      # 当時の実験ログ（冒頭に訂正注記あり）
│   └── stage5_english_acquisition_report.md # 当時のStage 5ログ（冒頭に訂正注記あり）
├── requirements.txt
└── LICENSE
```

---

## 再現方法 / Reproduction

```bash
pip install -r requirements.txt

# 修正・リーク非存在のユニットテスト
python scripts/test_audit_fixes.py

# 厳密監査パイプライン（--phase で段階実行可能）
python scripts/rigorous_audit.py --phase reeval
python scripts/rigorous_audit.py --phase stage36_multiseed
python scripts/rigorous_audit.py --phase stage4e_clean
python scripts/rigorous_audit.py --phase stage5g_echo_ablation

# Level 1 v3 マルチシード（3シード×201ep）ユニットテスト＆実行
python scripts/test_level1_v3_multiseed.py
python scripts/level1_v3_multiseed_200ep.py --episodes 201 --seeds 42,1024,2027
```

※ `reeval` / `stage4e_clean` のライブ対話フェーズを実行する場合は、ローカルで `llama-server.exe`（`Gemma-4-E4B-it-Q4_K_M.gguf`）を利用できる環境が必要です。スクリプト内の `OUT_DIR` および `llama-server` パスは環境に合わせて調整してください。

## License

MIT License
