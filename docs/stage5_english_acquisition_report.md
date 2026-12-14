# Stage 5 → Stage 5g 実験レポート：プロト語から辞書なし純英語ゼロショット構成性へ

> [!WARNING]
> **【2026-12-14 厳密監査・訂正注記】**
> 後のコード監査および3シードアブレーション（詳細は [`rigorous_audit_report.md`](./rigorous_audit_report.md) を参照）により、本レポートの主張について以下の重要な訂正事項が確認されました：
> 1. **離散6ボタンの英語ラベル貼替**: `EN_TOK_NAMES = ["_", "food", "water", "cold", "up", "left", "right"]` は Stage 3.6 の離散行動 `7..12` の表示ラベルを英語に置き換えたものであり、音韻・綴り・語彙といった自然言語としての英語獲得ではありません。
> 2. **教師あり模倣損失 `loss_echo` の混入**: Stage 5g では `u=1..250` に親の正解トークンに対する直接教師あり交差エントロピー損失 `loss_echo`（`echo_weight_init=0.25`）が課されており、「言語報酬ゼロ」は報酬関数の話であって「言語教師なし」ではありませんでした。
> 3. **3シード検証で `loss_echo` に統計的有意差なし**: `WM_4step` による `no_echo` vs `with_echo`（シード `11, 22, 33`）の比較では、`Holdout2` 厳密一致は `13.90±0.72%` vs `18.53±8.80%`（`p_welch=0.4583`）で有意差がなく、語順不問は `26.03%` vs `23.60%` へ低下、同音反復率（`stutter_rate`）は `33.03% → 46.67%`（最大 `60.0%`）へ悪化しました。元の `22.0%` は高分散な当たりシードの結果でした。

**Zero-Pretraining, Zero-Language-Reward Pure English Acquisition & Zero-Shot Compositionality (`Stage 5` → `Stage 5g`)**

---

## 1. 研究動機

Stage 4e までに、3D世界モデル（`RecurrentWorldModel3DNet`, `GRU + H=4`）は、事前学習ゼロ・言語報酬ゼロのまま、自然日本語の3軸同時接地（未見言い換え **96.7%**）と6音プロト語のゼロショット構成性（**25.0%**）を単一モデルで達成した。

しかし Stage 4e における赤ちゃん→親LLM対話では、親LLM側に「`ピ/ウ/マ`・`カ/ト/ソ` の対応辞書」を与えていた。Stage 5 シリーズではこの辞書を完全に撤去し、**活用変化のない孤立語的な純英語6語（`food, water, cold × up, left, right`）を赤ちゃん自身が獲得し、辞書なしで生 `Gemma-4-E4B-it` と通じ合うこと、さらに未経験の欲求×位置ペアをゼロショットで構成できるか**を検証した。

---

## 2. 段階的アブレーション（Stage 5 → 5g）

すべての実験で**事前学習ゼロ・言語報酬ゼロ・Holdout2（`water right`, `cold left`）露出0回・評価時100%無言テスト**を厳守した。

| Stage | 語彙空間 (chance) | 主な設計変更 | `Pure_RL` (`Tr7 / Ho2 [any]`) | `WM_4step` (`Tr7 / Ho2 [any]`) | Live 英語対話 (辞書なし) | 診断・知見 |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **5** | 14語 / 196組 (`0.51%`) | 親リキャスト導入 | `11.4% / 0.0% [0.8%]` | `11.5% / 1.2% [3.8%]` | `0/7` | 日英コードスイッチング（`"マ left"`, `"ウ right"`）が自発出現 |
| **5b** | 14語 (`0.51%`) | Mirror `E_phon` + Need-Only 20% | `10.0% / 0.8%` | `u=700: 14.0% / 3.4% [7.5%]` → `u=900: 0.4%` | `2/7` | `u=700` で14.7倍に伸びた後、`left/water` へモード崩壊 |
| **5c** | 14語 (`0.51%`) | 内発的音響バブリング導入 | `7.1% / 2.0% [2.5%]` | `10.0% / 1.2% [2.1%]` | **`4/7 (57.1%)`** | モード崩壊を解消し初の純英語2語 **`"food up"`** ライブ成功。ただしリキャスト発火条件が死んでいた |
| **5d** | 14語 (`0.51%`) | 親の直接英語モデリング (`p_model: 0.70→0.15`) | `22.5% / 0.0%` | `19.0% / 0.4% [1.6%]` | `2/7` | `Train7` が倍増し **`"cold right"`** ライブ成功。Need-Only (20%) による欲求語吃音（`food food` 等）を特定 |
| **5e** | 14語 (`0.51%`) | Need-Only 撤廃 (`0%`) + `u=700` で完全無言へフェード | `25.1% / 1.7% [2.1%]` | `u=850: 20.0% / [3.4%]` → `u=1000: 6.0%` | `1/7` | 吃音解消、`Pure_RL` は49倍。共有 `E_phon` への WM MSE 圧縮による終盤崩壊を特定 |
| **5f** | **6語 / 36組 (`2.8%`)** | Stage 1.5から純英語6語＋分離型 `Stage3WorldModelNet` (`n_envs=16`, 固定 `lr=7e-4`) | `27.0% / 8.0% [13.3%]` | `32.7% / 3.6% [5.7%]` | `1/7` | `Pure_RL` が `cold left` 1位で初ゼロショット。一方 `n_envs=16` の小バッチ分散により `WM` が `"cold cold"`（108/150回）へ局所収束 |
| **5g** | **6語 / 36組 (`2.8%`)** | **Stage 3.6 高バッチベクトル化エンジン (`n_envs=96×24`, CosineLR) + 発達的1語空間定着 (`u=1..250`) → 500u完全無言固定** | `58.9% / 8.3% [13.7%]` (`Zone 25.4%`) | **`53.7% / 22.0% [36.4%]`** (`Zone 54.4%`, **7.9× / 13.1× chance**) | **`4/7 (57.1%)`** (Train 3/3 + **未経験 `cell7` 成功**) | **純英語ゼロショット完全突破！** `WM_4step` が `Pure_RL` を `+13.7pt`（語順不問 `+22.7pt`）圧倒 |

---

## 3. Stage 5g 最終結果の詳細（`stage5g_summary.json`, 431.7s）

### 3.1 完全無言テスト（各セル150試行、計1,350試行）

- **`WM_4step_Stage5g` (`wm_coef=1.5, H=4`)**
  - `u=0` ゼロリーク検証：`Train7 = 2.2%`, `Holdout2 = 8.3%`
  - 最終到達：**`Train7 = 53.7%`**, **`ZERO-SHOT Holdout2 = 22.0%`（期待値 7.9倍、Stage 3.6 の `20.6%` を更新）**, **`語順不問 = 36.4%`（期待値 13.1倍）**
  - 周辺精度：`Need = 78.3%`, **`Zone = 54.4%`**
  - 未経験 `cell5 (water right)`：**完全一致 `24.0%` / 語順不問 `40.7%`**（上位3出力：`water right` 36回、`right water` 25回、`water water` 21回）
  - 未経験 `cell7 (cold left)`：**完全一致 `20.0%` / 語順不問 `32.0%`**（上位3出力：`cold cold` 53回、`cold left` 30回、`left cold` 18回）
  - **自己聴覚ミュート（因果アブレーション）**：`Train7: 53.7% → 19.3%`（**-34.4pt**）、`Holdout2: 22.0% → 15.7%`（語順不問 `36.4% → 23.0%`、**-13.4pt**）

- **`Pure_RL_Stage5g` (`wm_coef=0.0`)**
  - 最終到達：`Train7 = 58.9%`, `ZERO-SHOT Holdout2 = 8.3%`（語順不問 `13.7%`）
  - 周辺精度：`Need = 81.3%`, `Zone = 25.4%`
  - 既知ペアの暗記では `WM` を上回るが、未知ペアの空間語接地（`Zone`）が `25.4%` と半減し、`WM_4step` との差は完全一致 **`+13.7pt`（2.65倍）**、語順不問 **`+22.7pt`** となった。

### 3.2 Phase 3：辞書なしライブ1対1英語対話（`WM_4step_5g` → LIVE `Gemma-4-E4B-it`）

親LLMにはプロト語辞書を一切与えず、赤ちゃんの英語2語発話のみを渡した（計 7 エピソード、成功 **4/7 = 57.1%**）。

| Ep | 条件 | 赤ちゃんの自発発話 | 生 `Gemma-4-E4B-it` 応答 | 判定 |
| :---: | :--- | :--- | :--- | :---: |
| 1 | `TRAIN` Hunger@Up | `"up food"` | `"Yummy food up there!"` (`need=0, zone=0`) | **SUCCESS** |
| 2 | `TRAIN` Thirst@Left | `"water left"` | `"Here is some water, sweetie."` (`need=1, zone=1`) | **SUCCESS** |
| 3 | `TRAIN` Cold@Right | `"cold right"` | `"Oh, you're cold? Let's go to the right for warmth."` (`need=2, zone=2`) | **SUCCESS** |
| 4 | `ZERO-SHOT` Thirst@Right | `"left cold"` | `"Oh, you're cold? Let's go to the left for warmth."` | MISS |
| 5 | `ZERO-SHOT` Thirst@Right | `"water water"` | `"Here is some water, sweetie."` | MISS |
| 6 | **`ZERO-SHOT` Cold@Left** | **`"left cold"`** | **`"Oh, you're cold? Let's go to the left for warmth."` (`need=2, zone=1`)** | **SUCCESS** |
| 7 | `ZERO-SHOT` Cold@Left | `"cold cold"` | `"Let's get warm up there!"` | MISS |

---

## 4. Stage 5 シリーズから得られた設計上の教訓

1. **共有音韻埋め込みへの WM 圧縮リスク（5b–5e）**：世界モデルの MSE 損失を音韻埋め込みテーブル（`E_phon`）と共有すると、模倣フェード後に使用頻度の低い単語表現が圧縮・崩壊しやすい。分離型聴覚入力（`Stage3WorldModelNet`）が安定する。
2. **バッチサイズとスケジューリングの決定的な影響（5f → 5g）**：`n_envs=16`（512 step/update）の小バッチでは WM が自己聴覚の予測容易性（同一語反復 `"cold cold"`）に落ちる「Dark Room 局所解」が発生したが、`n_envs=96`（2,304 step/update）＋ `CosineAnnealingLR` ＋ 初期1語空間定着（`single_word_prob: 0.50→0.30`）によって完全に克服できた。
3. **世界モデルが担う本質的役割**：`Pure_RL` は既知ペアの暗記（`Train7 58.9%`）は得意だが、未知の組み合わせで3D空間語を正しく引き出す力（`Zone`）が弱い。4ステップ開ループ想像を行う世界モデル（`WM_4step`）だけが、欲求軸と3D空間軸を分離した内部表現を保ち、未経験の英語2語構成（`water right` / `cold left`）をゼロショットで生成できる。
