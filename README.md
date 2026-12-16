# Voxel Baby 3D World Model (`Stage 1 → Stage 5g + Rigorous Audit + Level 1 v1–v5 + Level 2 + Level 3a/3b`)

**3Dボクセル空間におけるマルチステップ世界モデル補助損失（`GRU, H=4`）の厳密監査、ゼロ辞書・ゲージ秘匿・直接チャネルゼロにおける親子共進化（Level 1–2）、および聴覚音素受容・世界モデル発声想像による2音節初語創発＆凍結2ターン音声対話（Level 3a/3b）の実証リポジトリ**  
*Empirical Evaluation and Audit of Multi-Step 3D World Model Auxiliary Loss, Zero-Dictionary Embodied Co-Evolution (Level 1–2), and Auditory First-Word Emergence (Level 3a/3b)*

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

### 5. Level 1 v4 → v4b → v5：色オブジェ完全撤廃・足場かけ漸減・Clean Recency-DQN による 3/3 全シード3色完全分化

v3 の3つのボトルネック（色オブジェ事前知識交絡・固定窓ドリフト・2色ロックイン）を段階的に除去し、**ゼロ辞書・ゲージ完全秘匿・直接チャネルゼロ・色オブジェゼロ（純粋4身体表現 `jump / crouch / sound_low / sound_high` のみ）** で検証を進めました（各 3シード `42, 1024, 2027`）。

| 実験版 | 主な改良点 | 条件 | 評価 1-drop 初手的中 | 評価 1-drop 回復率 | 評価 `minNeed` | 全3色 `>=50%` 達成数 | `Cond1` vs `Cond4 (NoWM)` |
|---|---|---|---:|---:|---:|---:|---|
| **v4** (`210ep×4条件`) | 色オブジェ完全撤廃＋ステップ漸減 (`2→1`)＋指数減衰台帳 (`0.985`) | `Cond1_WM_Fade` (`n=270`) | **57.8%** (`p<1e-6`) | **55.6%** | 28.9% | `1 / 3` (`seed=1024` `[70/60/70]`) | **+12.6pt (`p=0.00445`)** / 回復 `+13.0pt (p=0.00339)` |
| ([`docs/level1_v4_report.md`](docs/level1_v4_report.md)) | `ParseFail 0/3,551` (`Cond3_Amnesiac=33.7%` で交絡完全消滅) | `Cond4_NoWM_Fade` (`n=270`) | 45.2% (`p=0.000035`) | 42.6% | — | `0 / 3` | — |
| **v4b** (`240ep×3条件`) | 確率的漸減 (`p_1drop: 0.2→0.8`)＋`MutualExclusivityLedger` | `Cond1_WM_ProbFade` (`n=180`) | **55.6%** (`p<1e-6`) | **53.9%** | **36.7%** (`0%`崩壊解消) | `1 / 3` (`seed=42` `[75/65/70]`) | **+12.3pt (`p=0.0267`)** / 回復 `+13.9pt (p=0.0112)` |
| ([`docs/level1_v4b_report.md`](docs/level1_v4b_report.md)) | `ParseFail 0/3,015` | `Cond4_NoWM_ProbFade` (`n=180`) | 43.3% (`p=0.00327`) | 40.0% | 13.3% | `0 / 3` | — |
| **v5 Clean Recency-DQN** (`240ep×3条件`) | 純粋ブロック存在Pre-socialリハーサル＋短期社会バッファ (`soc_cap=750`)＋Boltzmann (`tau: 0.28→0.06`) | **`Cond1_WM_CleanDQN`** (`n=180`) | **83.3%** (`p<1e-6`, `MI=1.0730`) | **82.2%** | **71.7%** | **`3 / 3` 全シード!** (`[88.3, 75.0, 86.7%]`) | +4.4pt (`p=0.3460`, 単一ニーズでは非有意へ縮小) |
| ([`docs/level1_v5_report.md`](docs/level1_v5_report.md)) | `ParseFail 1/2,920 (0.0342%)` / 対 `Cond2_Random (38.9%)`: **`+44.4pt (p<1e-6)`** | **`Cond4_NoWM_CleanDQN`** (`n=180`) | **78.9%** (`p<1e-6`, `MI=0.9763`) | **75.6%** | **71.7%** | **`3 / 3` 全シード!** (`[80.0, 75.0, 81.7%]`) | — |

- **重要な設計上の知見（負の結果を含む）**:
  - **t=0..5 偽報酬汚染の除去が決定的**: 従来の Pre-social リプレイの約 47% はブロック未出現時の探索ステップ（何をしても `t=5` で正解ブロックが自動投下される）であり、社会表現の Q 値学習を汚染していました。ブロック物理存在遷移のみ（`filter_block_present_transitions`）へ純化＋時間スケール同期（`soc_cap=750`）＋Boltzmann 探索により、**6/6 全実行（`Cond1` 3シード＋`Cond4` 3シード）で3色完全分化** を達成しました。
  - **オンポリシー PPO は低サンプル環境で崩壊**: 並行して検証したオンポリシー Actor-Critic（`level1_v5_actor_critic.py`）は、摂食 KL 保護で `expired=5.0%` まで抑制できたものの、1ニーズ約 80ep 規模・高分散の非定常環境では 3 回の修正パイロットすべてで `MI = 0.0375〜0.3127` に留まり不安定でした。
  - **単一ニーズ Level 1 での WM 効果の変化**: クリーンな v5 環境では `NoWM` も `78.9%` に到達し、`WM` との差は `+4.4pt (p=0.3460)` へ縮小しました（ノイズ耐性が不要になるほど単一ニーズ課題は単純化したため）。

### 6. Level 2：複数ニーズ同時欠乏における Zero-Shot 2ターン構成的対話と世界モデルの決定的優位性

単一ニーズ Level 1 の達成を受け、**1エピソード中に異なる2つのニーズが同時に低下し、1個目を食べた直後の5ステップ間に内部感覚の変化に応じて2つ目の身体表現へ動的に切り替えて要求する「Level 2（複数ニーズ2ターン対話）」** を検証しました（3シード × 4条件 × 306ep = **3,672エピソード**, `ParseFail 2/5,960 = 0.0336%`, 詳細は [`docs/level2_multineed_report.md`](docs/level2_multineed_report.md)）。親へのゲージ秘匿および部分回復後の残存ニーズ間のテキストバイト完全一致はユニットテスト済みです（ランダム偶然期待値：`bothCured = 33.3%`, `T2condHit = 50.0%`）。

| 条件 | Phase A L1 (`1-drop`) | フェーズ | 両色完全回復率 `bothCured` (vs 33.3%) | 2色ペア的中 `bothHit` | **ターン2条件付き的中 `T2condHit` (vs 50.0%)** | `MI2` |
|---|---:|---|---:|---:|---:|---:|
| **`Cond1_WM_L2`** | 74.4% | **Phase B Zero-Shot (`n=108`, 重み・台帳完全凍結)** | **52.8%** (**p=0.000025**) | **60.2%** (**p<1e-6**) | **65.3%** (64/98, **p=0.00159**) | **0.3707** |
| | | **Phase C オンライン適応 (`n=180`)** | **49.4%** (**p=0.000006**) | **58.3%** (**p<1e-6**) | **61.6%** (98/159, **p=0.00208**) | **0.2053** |
| **`Cond4_NoWM_L2`** | 77.6% | **Phase B Zero-Shot (`n=108`)** | 39.8% (p=0.0935) | 50.9% (p=0.00012) | 53.6% (p=0.2713) | 0.2581 |
| | | **Phase C オンライン適応 (`n=180`)** | **33.9%** (p=0.4650 **偶然水準へ崩壊**) | 45.0% (p=0.00075) | 52.5% (p=0.3055) | 0.1396 |
| `Cond2_Random_L2` | 35.9% | Phase B (ZS) / Phase C (ADAPT) | 30.6% / 36.7% | 30.6% / 36.7% | 46.5% / 56.4% | 0.1703 / 0.1487 |
| `Cond3_WM_Amnesiac_L2` | 33.3% | Phase B (ZS) / Phase C (ADAPT) | 22.2% / 27.2% | 29.6% / 34.4% | 43.1% / 54.1% | 0.3199 / 0.1918 |

- **確認された科学的結論**:
  - **Zero-Shot 2ターン構成的対話の成立**: 単一ニーズしか学んでいない親子ペアが、重み・台帳完全凍結のまま `bothCured = 52.8% (p=0.000025)`・`T2condHit = 65.3% (p=0.00159)` を達成し、対 `Cond2`（`30.6%, p=0.00144`）および対 `Cond3`（`22.2%, p=0.000006`）を有意に上回りました。
  - **複雑・非定常な複数ニーズ適応下での世界モデル（WM）の決定的優位（`p=0.00383`）**: Level 1（`Phase A`）で `77.6%` だった `Cond4_NoWM_L2` は、部分回復と複数ターン遷移が混在する複数ニーズ適応（`Phase C`）に入ると `bothCured = 33.9%`（ランダム子未満）へ崩壊した一方、世界モデル補助損失を持つ `Cond1_WM_L2` は `49.4%` を安定保持し、**`Cond1` vs `Cond4` で `bothCured +15.5pt (Fisher p=0.00383, 3/3全シード勝利)` / `bothHit +13.3pt (p=0.01516)`** の統計的有意差を示しました。
- **率直な限界点**:
  - Phase C（オンライン適応）で `Cond1_WM_L2` 全体平均が Zero-Shot（`52.8%`）から上積みされず微減（`49.4%`）しており、部分回復（`+1.5`）と完全回復（`+3.5`）混在下での時間的信用割当に課題が残ります。
  - 親の観察台帳は4行動別の指数集計を外部補助構造として持っており、無構造生テキストのみでの長期相関マイニングや音素レベルの語彙獲得は続く Level 3a/3b で検証しました。

### 7. Level 3a：聴覚音素受容＋世界モデル発声想像による2音節初語創発と二重解離

Level 1–2 の 2 音種から踏み込み、**言語教師損失ゼロ（`loss_echo=0`）・ゲージ完全秘匿・直接チャネルゼロ・色連想ゼロの 6 音節（`["pa", "mo", "nu", "te", "lo", "sa"]`、36 通りの2音節空間・偶然 `2.78%`）** で、親がブロック投下時に世界へ発声するシード別ランダム 2 音節無意味語を聞き取り、シード別ランダム声道マッピング `motor_to_syl`（6行動→6音節）を世界モデル順予測（全非 deaf WM 3/3 で **`vocal_wm_correct = 6/6`**）のみで自力習得したうえで親語彙へ収束できるか検証しました（3 シード `42, 1024, 2027` × 4 条件 × 240ep = **2,880エピソード**, `ParseFail = 0/3,736 = 0.0000%`, 詳細は [`docs/level3_first_words_report.md`](docs/level3_first_words_report.md)）。最終評価 Phase 3 (`eval_1drop`, `n=180`) では想像足場かけを **`beta_img = 0.0` に完全遮断**し、純粋 `Q(z, a)` ポリシーのみで比較しました。

| 条件 | フェーズ | 親2音節完全一致 `ExactWord` (`p vs 2.78%`, シード別) | 初手的中 `1stHit` (`p vs 33.3%`, シード別) | 回復率 `cured` | `expired%` | 発声 MI |
|---|---|---:|---:|---:|---:|---:|
| **`Cond1_WM_Auditory`** | 確率漸減 (`beta>0, n=270`) | **94.8%** (`256/270, p<1e-16`) `[91.1, 94.4, 98.9]` | **96.7%** `[92.2, 97.8, 100.0]` | **94.4%** | 3.2% | 1.4631 |
| (WM あり＋聴覚あり) | **最終 1-drop (`beta=0.0` 純粋Q, `n=180`)** | **47.8%** (`86/180, p<1e-16`) `[46.7, 55.0, 41.7]` | **73.9%** (`p<1e-16`) `[81.7, 71.7, 68.3]` | **72.2%** | **4.5%** | **1.2185** |
| **`Cond3_WM_Deaf`** (WM＋無聴覚) | **最終 1-drop (`n=180`)** | **2.8%** (`5/180, p=0.562` 偶然同等) `[3.3, 3.3, 1.7]` | **60.6%** (独自反復方言) `[68.3, 73.3, 40.0]` | 55.6% | 23.7% | 1.0206 |
| **`Cond4_NoWM_Auditory`** (WMなし＋聴覚) | **最終 1-drop (`n=180`)** | **2.8%** (`5/180, p=0.562` `[8.3, 0.0, 0.0]`) | 50.0% `[43.3, 48.3, 58.3]` | 43.3% | 20.5% | 0.9926 |
| `Cond2_Random_Auditory` | **最終 1-drop (`n=180`)** | 1.7% (`3/180, p=0.879`) `[3.3, 1.7, 0.0]` | 30.6% `[31.7, 35.0, 25.0]` | 30.6% | 0.0% | 0.6640 |

- **確認された科学的結論（「耳」と「世界モデル」の完全な二重解離）**:
  - **Fisher 両側検定 (`eval_1drop`, `beta=0.0`)**: `Cond1 vs Cond3` で `ExactWord +45.0pt (p<1e-16)` / `1stHit +13.3pt (p=0.00966)`、`Cond1 vs Cond4` で `ExactWord +45.0pt (p<1e-16)` / `1stHit +23.9pt (p=0.000005)`、`Cond1 vs Cond2` で `ExactWord +46.1pt (p<1e-16)` / `1stHit +43.3pt (p<1e-16)`。
  - 世界モデルだけでも聴覚がなければ親語彙は学べず独自反復方言（`lo-lo, te-te, sa-sa`）になり（`Cond3`）、逆に耳から親語彙が入っても声道順モデルがなければ模倣創発できない（`Cond4`: `seed=1024/2027` で `0.0%`）という **二重解離** が成立しました。
- **率直な限界点**:
  - `beta > 0`（`94.8%`）から `beta = 0.0`（`47.8%`）へ切替時に一致率が半減しました（想像足場かけ中の誤経験不足により Q マージンが薄く、一部の語が部分一致方言へドリフト）。
  - 回復直前の親聴覚を予測する `rec_audio_head`（`z.detach()` で Q 勾配分離済み）および親プロンプト側の母語 3 語事前保持（全条件共通の親設定）を用いており、完全無事前知識の親＋純粋無補助探索での音韻創発とは区別が必要です。空間も離散 6 音節・2 スロット固定枠に限定されます。

### 8. Level 3b：完全凍結 Zero-Shot 複数ニーズ2ターン音声対話とテスト時 WM 想像の決定的効果

Level 3a で育成した最終エージェントの重みと親台帳を **完全凍結（追加学習・台帳更新ゼロ）** したまま、Level 2 と同一の複数ニーズ同時欠乏環境（6 順序対 × 36ep × 3 シード × 5 条件 = **540エピソード**, `ParseFail = 0/1,079 = 0.0000%`, 詳細は [`docs/level3b_spoken_multineed_report.md`](docs/level3b_spoken_multineed_report.md)）へ投入し、**同一の凍結重み** で純粋 `Q`（`PureQ`, `beta_img=0.0`）とテスト時世界モデル音響想像（`WMImg`, `beta_img=1.0`）を比較しました。

| 条件 (`n=108` / 条件) | 両色完全回復 `bothCured` (偶然 `33.3%`, シード別) | 2色的中 `bothHit` | **T2条件付き的中 `T2condHit` (偶然 `50.0%`)** | T1 有効親語 `T1Word` (偶然 `5.56%`) | T2 有効親語 `T2Word` (偶然 `2.78%`) | **2語連続完全一致 `BOTH_WORDS` (偶然 `0.154%`, シード別)** |
|---|---:|---:|---:|---:|---:|---:|
| **`Cond1_WM_Auditory_WMImg`** (`beta=1.0` 凍結) | **67.6%** (`73/108, p<1e-16`) `[77.8, 63.9, 61.1]` | **80.6%** | **82.1%** (`87/106, p<1e-16`) | **82.4%** | **54.7%** | **46.3%** (`50/108, p<1e-16`) `[33.3, 55.6, 50.0]` |
| **`Cond1_WM_Auditory_PureQ`** (`beta=0.0` 同一重み) | 44.4% (`48/108, p=0.0105`) `[33.3, 52.8, 47.2]` | 51.9% | 53.8% (p=0.246) | 64.8% | **6.7%** (OOD崩壊) | **4.6%** (`5/108, p=8.5e-7`) `[8.3, 2.8, 2.8]` |
| `Cond3_WM_Deaf` (`beta=0.0` 凍結) | 42.6% (`46/108, p=0.0278`) | 49.1% | 54.6% | 4.6% | 1.0% | **0.0%** (`0/108`) |
| `Cond4_NoWM_Auditory` (`beta=0.0` 凍結) | 24.1% (`26/108, p=0.986`) | 33.3% | 41.9% | 5.6% | 1.2% | **0.0%** (`0/108`) |
| `Cond2_Random_Auditory` | 35.2% (`38/108, p=0.376`) | 35.2% | 58.5% | 3.7% | 0.0% | **0.0%** (`0/108`) |

- **確認された結論と限界**:
  - **同一重みでのテスト時想像の決定的効果**: `Cond1_WMImg` vs `Cond1_PureQ` の Fisher 検定で `bothCured +23.2pt (p=0.000955)`、`BOTH_WORDS +41.7pt (p<1e-16)`、`T2condHit +28.3pt (p=0.000014)`。単一ニーズのみの `Q(seq, a)` は Turn 1 部分回復後の Turn 2 履歴を分布外（OOD）として `6.7%` へ崩落した一方、世界モデル音響想像は潜在状態 `z` と順予測 `predict_next(z, a)` により OOD の Turn 2 にも汎化し、全 3 シードの `ep=1` から 2 語連続切替発話を実証しました。
  - **限界**: `Cond1_WMImg` でも `T2Word = 54.7%` / `BOTH_WORDS = 46.3%` であり、約半数は Turn 2 で履歴干渉等により失敗しています。また `PureQ` 単独では OOD 連続対話を維持できません。

---

## 限界と今後の課題 / Limitations

1. **固定ルール自販機問題（Stage 2〜5）と親台帳の構造化補助（Level 1–3）**: Stage 2〜5 は固定辞書テーブル環境でした。Level 1–3 ではゼロ行動辞書・ゲージ秘匿・直接チャネルゼロを達成しましたが、4B モデル（`Gemma-4-E4B-it`）の制約上、親の短期記憶には `MutualExclusivityLedger` / `DynamicVocalLedger` を、Level 3 親プロンプトには母語 3 語認識を組み込んでいます。
2. **純粋 `Q` 単独での定着低下と OOD 連続対話崩壊**: Level 3a では `beta=0.0` で `94.8% → 47.8%` へ半減し、Level 3b の `PureQ` は Turn 2 で `6.7%` に崩壊しました（テスト時世界モデル音響想像 `WMImg` で `BOTH_WORDS = 46.3%` まで改善するものの依然約半数が失敗）。Level 2 オンライン適応（`Phase C 49.4%`）でも微減が見られます。
3. **離散音韻・固定2音節枠・限定語彙（連続音声・文法未着手）**: Level 3a/3b の音素は `6` 離散シンボル（2 音節固定長・3 語のみ）であり、連続音響波形・可変長発話・文法・開いた一般語彙には未到達です。
4. **Stage 1.5 単一シード warm-start 依存・低レベル指標**: Stage 3.6（5シード）および Stage 5g（3シード）は単一チェックポイント（`seed=42`）からの warm-start であり、Stage 1.5 の Object Permanence (`lag=8`, `68.3% < 85.8%`) や段差登り MSE では不利指標が残っています。
5. **トイ環境・世界モデル用途の境界**: `5×5` / `5×5×3` 離散グリッドです。Level 1–2 では `predict_next` が表現補助損失として、Level 3a/3b では声道順モデル＋テスト時能動的想像に拡張されましたが、長期モデルベース・ツリープランニングには未対応です。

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
│   ├── level1_v4_zero_prior_fading.py / level1_v4b_prob_fading.py
│   ├── level1_v5_clean_dqn.py        # 6/6 全シード3色完全分化 (Clean Recency-DQN)
│   ├── level2_multineed_dialog.py    # 複数ニーズ同時欠乏 Zero-Shot 2ターン構成的対話
│   ├── level3_phoneme_first_words.py # 聴覚音素受容＋WM発声想像による2音節初語創発と二重解離
│   ├── level3b_spoken_multineed_eval.py # 完全凍結 Zero-Shot 複数ニーズ2語連続対話評価
│   └── test_level1_embodied.py ... test_level3b_spoken_multineed_eval.py
├── results/
│   ├── audit_reeval.json / .log
│   ├── audit_stage36_multiseed.json / .log
│   ├── audit_stage4e_clean.json / .log
│   ├── audit_stage5g_echo_ablation.json / .log
│   ├── stage1_3d_results_1000u.json ... stage5g_summary.json
│   └── level1_embodied_results.json ... level3b_spoken_multineed_results.json
├── docs/
│   ├── rigorous_audit_report.md             # Stage 1-5g 監査・再検証レポート
│   ├── level1_ethogram_report.md ... level1_v3_multiseed_report.md
│   ├── level1_v4_report.md / level1_v4b_report.md
│   ├── level1_v5_report.md                  # Level 1 v5 Clean Recency-DQN (83.3%) レポート
│   ├── level2_multineed_report.md           # Level 2 Zero-Shot 対話 & WM優位性レポート
│   ├── level3_first_words_report.md         # Level 3a 2音節初語創発 & 二重解離レポート
│   ├── level3b_spoken_multineed_report.md   # Level 3b 凍結 Zero-Shot 2語対話レポート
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

# Level 1 v4 / v4b / v5 (Clean Recency-DQN) ユニットテスト＆実行
python scripts/test_level1_v4_zero_prior_fading.py
python scripts/test_level1_v4b_prob_fading.py
python scripts/test_level1_v5_clean_dqn.py
python scripts/level1_v5_clean_dqn.py --episodes 240 --seeds 42,1024,2027

# Level 2 複数ニーズ同時欠乏 2ターン対話 ユニットテスト＆実行
python scripts/test_level2_multineed_dialog.py
python scripts/level2_multineed_dialog.py --seeds 42,1024,2027

# Level 3a 聴覚音素受容・2音節初語創発 ユニットテスト＆実行
python scripts/test_level3_phoneme_first_words.py
python scripts/level3_phoneme_first_words.py --episodes 240 --seeds 42,1024,2027

# Level 3b 完全凍結 Zero-Shot 複数ニーズ2語対話 ユニットテスト＆実行（Level 3a 最終 .pt 生成後に実行）
python scripts/test_level3b_spoken_multineed_eval.py
python scripts/level3b_spoken_multineed_eval.py --episodes 36 --seeds 42,1024,2027
```

※ `reeval` / `stage4e_clean` のライブ対話フェーズを実行する場合は、ローカルで `llama-server.exe`（`Gemma-4-E4B-it-Q4_K_M.gguf`）を利用できる環境が必要です。スクリプト内の `OUT_DIR` および `llama-server` パスは環境に合わせて調整してください。

## License

MIT License
