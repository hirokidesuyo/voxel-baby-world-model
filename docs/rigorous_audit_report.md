# Voxel Baby 実験 厳密監査・再検証レポート

- **作成日**: 2026年12月14日
- **対象**: Stage 1.5 / Stage 3.6 / Stage 4e / Stage 5g
- **実行スクリプト**: [`scripts/rigorous_audit.py`](../scripts/rigorous_audit.py) / [`scripts/test_audit_fixes.py`](../scripts/test_audit_fixes.py)
- **根拠データ**: [`results/audit_reeval.json`](../results/audit_reeval.json), [`results/audit_stage36_multiseed.json`](../results/audit_stage36_multiseed.json), [`results/audit_stage4e_clean.json`](../results/audit_stage4e_clean.json), [`results/audit_stage5g_echo_ablation.json`](../results/audit_stage5g_echo_ablation.json)

---

## 1. 塞いだ7つの設計・評価上の穴（Before / After）

| # | 特定された穴 | 修正前（Before） | 修正後（After） | 対象ファイル |
|---|---|---|---|---|
| 1 | **`t0_Probe` の文複製リーク** | 24文を60回複製（180件）し70/30分割。同一文がtrain/test両方に混入し、`u=0` 未学習でも `96.4%〜100.0%` と出ていた | 複製を廃止し、ユニーク文30件（train）で学習・ユニーク文24件（unseen）で評価する Cross-Corpus Probe＋100回ラベルシャッフル対照を実装 | [`stage4e_unified_3axis.py`](../scripts/stage4e_unified_3axis.py) |
| 2 | **`CharVocab` の語彙リーク** | `corpus["train"]` と `corpus["unseen"]` の両方から文字語彙（65文字）を構築していた | `corpus["train"]` のみで構築（56文字）。`unseen` のみに出現する9文字（`え,く,ご,ば,ほ,み,ら,場,隅`）は `<UNK>=1` に変換 | [`stage4e_unified_3axis.py`](../scripts/stage4e_unified_3axis.py) |
| 3 | **ライブ `Baby→Parent` 座標リーク** | 親LLMプロンプトに `赤ちゃんの現在位置: (x,y,z)` を渡しており、発声が「ウウ」（場所欠損）でも位置情報から正解扱いされていた | 座標情報を完全削除し発声のみを提示。欠損時は推測せず `-1` を返すよう指示を明記 | [`stage4e_unified_3axis.py`](../scripts/stage4e_unified_3axis.py) |
| 4 | **Stage 5g の「言語報酬ゼロ / Pure English」誇張** | 離散6ボタンの英語ラベル貼替を「Pure English 獲得」と表現し、`u=1..250` の直接教師あり交差エントロピー `loss_echo` の存在を隠蔽 | ラベル貼替である事実と `loss_echo` の存在を明記し、`echo_weight_init=0.0` との比較を可能化 | [`stage5g_english_zeroshot_breakthrough.py`](../scripts/stage5g_english_zeroshot_breakthrough.py) |
| 5 | **評価分母・スロット定義の不統一** | `eval_stage3` は無発声試行を分母から除外。Stage 5g の `Need`/`Zone` は語順不問の包含率で厳密スロット一致ではなかった | 全試行数分母に統一し、`emission_rate`, `stutter_rate`, `any_order`, 厳密 `slot1_need` / `slot2_zone` を併記 | [`stage3_vocab_3d_concepts.py`](../scripts/stage3_vocab_3d_concepts.py), [`stage5g_english_zeroshot_breakthrough.py`](../scripts/stage5g_english_zeroshot_breakthrough.py) |
| 6 | **単一シード依存の主張** | 全ステージが1シードのみの計測で「優位性」「ブレークスルー」と断定 | Stage 3.6 を5シード（`11,22,33,44,55`）、Stage 5g echo有無を3シード（`11,22,33`）で検証し平均±SD・95% CI・p値を算出 | [`rigorous_audit.py`](../scripts/rigorous_audit.py) |
| 7 | **Stage 1.5 不利指標の記載漏れ** | まとめログで `OP lag=8` や `climb_z0_to_z1` の悪化など不利な結果が省略されていた | 既存結果の全指標（有利・不利双方）を監査レポートと訂正注記に明記 | [`complete_report_stage1_to_4e.md`](./complete_report_stage1_to_4e.md) |

ユニットテスト [`scripts/test_audit_fixes.py`](../scripts/test_audit_fixes.py) は全5項目 PASS（exit code 0）を確認済み。

---

## 2. Phase 1：既存モデルの厳密再評価（[`results/audit_reeval.json`](../results/audit_reeval.json)）

### 2.1 Stage 1.5（[`results/stage1_5_results.json`](../results/stage1_5_results.json) の全指標監査）
有利な側面だけでなく不利な指標も並記する：

| 指標 | `Pure_RL_GRU` | `WM_1step_GRU` | `WM_4step_GRU` | 評価（客観的事実） |
|---|---:|---:|---:|---|
| 生存率 (`surv_rate`) | 96.7% | 51.7% | **98.3%** | `WM_4step` は `WM_1step` の崩壊を回避 |
| 4歩開ループ予測MSE (`k=1→4`) | 0.178 → 0.178 | 0.0116 → 0.0397 | **0.0156 → 0.0181** | 補助損失として予測誤差を抑制 |
| **Object Permanence (`lag=8`)** | **85.8%** | 69.2% | **68.3%** | **不利**: `WM_4step` は `Pure_RL` に **-17.5pt 負け** |
| **段差登り予測MSE (`climb_z0_to_z1`)** | 0.22464 | **0.02877** | **0.21504** | **不利**: `WM_4step` は `WM_1step` より大幅悪化 |
| 重力落下 / 衝突 / 摂食 MSE | 0.290 / 0.190 / 0.532 | **0.018** / 0.013 / **0.054** | 0.021 / **0.011** / 0.055 | 物理予測全般は `WM` 系が低い |

### 2.2 既存チェックポイント統一再評価（`n_trials_per_cell=200`）
- **既存 Stage 3.6**:
  - `Pure_RL`: `Train7 = 44.4%`, `Holdout2 = 12.2%` (`anyOrder=22.8%`, `stutter=30.8%`)
  - `WM_4step`: `Train7 = 52.7%`, `Holdout2 = 15.5%` (`anyOrder=33.8%`, `stutter=33.8%`) ※旧ログの `20.6%` は評価シード・試行数の揺れの範囲内
- **既存 Stage 4e（旧65文字語彙）**:
  - `Pure_RL`: `UnseenJP = 97.2%`, **`OOV_JP = 34.4%`**, `CrossProbe(h=100.0%, lang=100.0%, shuffle=35.0%)`
  - `WM_4step`: `UnseenJP = 96.7%`, **`OOV_JP = 45.0%`**, `CrossProbe(h=95.8%, lang=91.7%, shuffle=35.0%)`
  - **`u=0` ランダム初期化 CNN（旧語彙）**: `CrossProbe(h=75.0%, lang=70.8%, shuffle=32.0%)` — 文字CNNが未学習でも、文字バイグラム特徴のランダム射影だけで30文→24文が70〜75%分離できていた。
  - **座標なしライブ `Baby→Parent`（18エピソード）**: **`9/18 (50.0%)`**, Holdout `2/4 (50.0%)`（旧ログの座標付き `5/6=83.3%` から大幅低下）。
- **既存 Stage 5g（`n_trials_per_cell=200`）**:
  - `Pure_RL`: `Train7 = 59.7%`, `Holdout2 = 7.2%` (`anyOrder=13.2%`, `slot1_need=58.8%`, `slot2_zone=17.2%`, `stutter=42.8%`)
  - `WM_4step`: `Train7 = 53.2%`, `Holdout2 = 24.0%` (`anyOrder=36.8%`, `slot1_need=55.8%`, `slot2_zone=39.8%`, `stutter=28.8%`)

---

## 3. Phase 2：Stage 3.6（言語教師なし）5シード統計検証（[`results/audit_stage36_multiseed.json`](../results/audit_stage36_multiseed.json)）

シード `11, 22, 33, 44, 55` の5回実行（各750u、既存 Stage 1.5 チェックポイントから warm-start）。

| 指標 | `Pure_RL` (平均±SD) | `WM_4step` (平均±SD) | 差 (`WM - RL`) | `p_welch` | `p_paired` | `p_MWU` | Cohen's `d` | 95% Bootstrap CI (`RL` / `WM`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `train7_exact` | 48.6 ± 3.9% | 48.7 ± 3.1% | +0.1pt | 0.9653 | 0.9600 | 1.0000 | 0.028 | [45.7, 51.7] / [46.1, 50.7] |
| `holdout2_exact` | 9.9 ± 3.7% | 15.9 ± 4.5% | **+6.0pt** | 0.0520 | **0.0470** | 0.0952 | 1.452 | [7.1, 12.7] / [12.0, 19.2] |
| `holdout2_any_order` | 16.9 ± 5.7% | 28.2 ± 7.9% | **+11.4pt** | **0.0333** | 0.0625 | 0.0556 | 1.657 | [12.7, 21.3] / [22.1, 34.4] |
| `holdout2_slot1_need` | **61.5 ± 5.8%** | 56.7 ± 9.9% | -4.8pt | 0.3833 | 0.4960 | 0.4206 | -0.592 | [56.7, 65.6] / [47.8, 63.6] |
| **`holdout2_slot2_zone`** | 14.2 ± 5.4% | **28.3 ± 5.2%** | **+14.1pt** | **0.0029** | **0.0389** | **0.0079** | **2.666** | [10.4, 18.5] / [24.5, 32.0] |
| `holdout2_stutter_rate` | 37.6 ± 11.0% | 34.8 ± 4.3% | -2.8pt | 0.6183 | 0.6631 | 0.9166 | -0.335 | [29.0, 45.8] / [31.9, 38.5] |
| `muted_holdout2_exact` | 3.6 ± 1.5% | 8.3 ± 3.1% | +4.7pt | **0.0239** | **0.0209** | **0.0278** | 1.925 | [2.5, 4.8] / [5.8, 10.7] |

**各シード生値（`holdout2_exact`）**:
- `Pure_RL`: `[11.7, 11.3, 6.7, 14.3, 5.3]`
- `WM_4step`: `[18.6, 13.0, 9.3, 19.6, 19.0]`

**客観的解釈**:
- `WM_4step` の効果は「語順厳密な完全一致 (`holdout2_exact`)」では 5 シードで `15.9 ± 4.5%` vs `9.9 ± 3.7%`（`p_welch=0.052`, `p_paired=0.047`）と境界線上であり、旧単一シードの `20.6%` はやや上振れでした。
- 一方で、**場所スロット (`holdout2_slot2_zone`) では `28.3%` vs `14.2%` (`p_welch=0.0029`, `d=2.666`) と明確かつ一貫した優位差**が確認されました（すべてのシードで `WM > RL`）。また `any_order`（`28.2%` vs `16.9%`）も `Pure_RL` を上回ります。
- ただし、両者とも **`stutter_rate` が 34.8〜37.6% と高く**、約7〜8割以上の試行で厳密ペアには失敗している点も事実です。

---

## 4. Phase 3：リーク除去版 Stage 4e の再学習・厳密評価（[`results/audit_stage4e_clean.json`](../results/audit_stage4e_clean.json)）

Train-Only `CharVocab`（56文字、unseen専用9文字は `<UNK>`）で `seed=42`, 700u 再学習。

| 指標 | `Pure_RL_4eClean` | `WM_4step_4eClean` | 備考 |
|---|---:|---:|---|
| `u=0` `UnseenJP_Nav` (chance=33.3%) | 30.0% | 33.3% | リークなし |
| `u=0` Cross-Corpus `t0_Probe` (`h_t0` / `lang` / `shuf`) | 70.8% / 66.7% / 32.6% | 62.5% / 66.7% / 33.3% | 未学習CNNのバイグラム写像ベースライン |
| 最終 `SeenJP_Nav` | **100.0%** | 99.4% | — |
| 最終 `UnseenJP_Nav` | **95.6%** | 87.8% | **`Pure_RL` の方が +7.8pt 高い** |
| 最終 Cross-Corpus `t0_Probe` (`h_t0` / `lang` / `shuf`) | **95.8% / 100.0%** / 32.7% | 91.7% / 91.7% / 34.3% | 学習により `u=0` 比 +25〜29pt 上昇 |
| **`OOV_JP`（表現・表記揺れ）** | 44.4% | **50.0%** | **限界**: Zone 2 が `0.0%〜3.3%` に崩壊 |
| `MutedParent` | 32.2% | 34.4% | 親無言でチャンス付近へ崩壊 |
| Stage 3.6 統一保持 (`Train7` / `Holdout2` / `anyOrder` / `stutter`) | 57.7% / 10.4% / 17.5% / 47.5% | **63.8% / 21.2% / 46.2% / 18.3%** | **3.6保持は `WM` が大きく優位** |
| ライブ `Parent→Baby`（9ep, `WM_4step`） | — | **8/9 (88.9%)** | うち7発話に `<UNK>` 1〜3文字含む |
| ライブ `Baby→Parent` 座標なし（18ep, `WM_4step`） | — | **12/18 (66.7%)** (Holdout **3/4=75.0%**) | 親LLMが `カピ`/`ウト` を誤解釈した例も発生 |

**客観的解釈**:
- 自然言語の3ゾーン誘導タスク単体では `WM` に優位性はなく、`Pure_RL` の方が `UnseenJP`（95.6% vs 87.8%）で上回りました。さらに訓練語彙から離れた言い回し (`OOV_JP`) では両者とも 44〜50%（特に Zone 2 が 0〜3.3%）に急落しており、実態は「3クラス間のキーワード・バイグラム識別」の域を出ていません。
- 一方で、日本語誘導を同時学習しながら Stage 3.6 の2語ゼロショット保持（`21.2%`, `anyOrder=46.2%`）を壊さずに維持できる点は `WM_4step` 側の強みとして残っています。

---

## 5. Phase 4：Stage 5g `loss_echo` 有無 3シードアブレーション（[`results/audit_stage5g_echo_ablation.json`](../results/audit_stage5g_echo_ablation.json)）

`WM_4step`（H=4, n_envs=96, 750u）でシード `11, 22, 33` を比較。

| 指標 | `no_echo` (平均±SD) | `with_echo` (平均±SD) | 差 (`with - no`) | `p_welch` | `p_paired` | Cohen's `d` |
|---|---:|---:|---:|---:|---:|---:|
| `train7` | 50.83 ± 1.88% | **56.87 ± 1.96%** | +6.03pt | **0.0183** | **0.0434** | 3.144 |
| **`holdout2_exact`** | 13.90 ± 0.72% | 18.53 ± 8.80% | +4.63pt | **0.4583** | 0.4777 | 0.742 |
| **`holdout2_any_order`** | **26.03 ± 1.19%** | 23.60 ± 9.20% | -2.43pt | 0.6928 | 0.6569 | -0.371 |
| `holdout2_slot1_need` | 54.67 ± 2.57% | **75.57 ± 5.37%** | +20.90pt | **0.0101** | **0.0312** | 4.964 |
| `holdout2_slot2_zone` | **25.67 ± 1.70%** | 24.30 ± 9.07% | -1.37pt | 0.8202 | 0.7796 | -0.209 |
| `holdout2_stutter_rate` | **33.03 ± 1.23%** | 46.67 ± 13.01% | +13.63pt | 0.2103 | 0.1834 | 1.475 |

**各シード生値（`holdout2_exact`）**:
- `no_echo`: `[14.7, 13.3, 13.7]`（極めて安定）
- `with_echo`: `[14.7, 28.6, 12.3]`（高分散）

**客観的解釈**:
- 元の Stage 5g が記録した `22.0%` は `with_echo` 条件の高分散（`12.3%〜28.6%`）の範囲内であり、3シード平均では **`holdout2_exact` に統計的有意差はありません (`p_welch=0.4583`)**。
- `loss_echo`（`u=1..250` の教師あり模倣）は訓練セット `train7`（`+6.03pt`）と `slot1_need`（`+20.90pt`）を押し上げる一方、未見組み合わせでは同音反復 `stutter_rate` を `33.0% → 46.7%`（最大 `60.0%`）へ悪化させ、語順不問 `any_order` では `no_echo` を下回りました。

---

## 6. 最終総括：支持された主張 vs 支持されなかった主張・残存限界

### 統計的に支持された点
1. **固定ルール環境下における、`WM_4step` 補助損失による場所スロットのゼロショット結合優位性**:
   - Stage 3.6（5シード・言語教師なし）において、未見組み合わせでの場所スロット一致率 `holdout2_slot2_zone` は `WM_4step` (`28.3 ± 5.2%`) が `Pure_RL` (`14.2 ± 5.4%`) を全シードで上回り有意差あり（`p_welch=0.0029`, `d=2.666`）。語順不問でも `28.2%` vs `16.9%`（`p_welch=0.0333`）。
   - Stage 4e のマルチタスク環境下でも Stage 3.6 保持は `WM` 側が優位（`Holdout2: 21.2%` vs `10.4%`, `anyOrder: 46.2%` vs `17.5%`）。

### 支持されなかった点・過大評価の棄却
1. **Stage 5g の「純粋英語獲得」「ブレークスルー」は非支持**: 離散6ボタンの英語ラベル貼替に過ぎず、`loss_echo` の有無で `Holdout2` に統計的有意差なし（`p=0.458`）。
2. **Stage 4e の「自然言語理解」はキーワードバイグラム分類の範囲**: リーク除去後も `UnseenJP` は `Pure_RL (95.6%) > WM_4step (87.8%)` であり、`OOV_JP` では 44〜50% へ急落。
3. **Stage 1.5 の全面優位**: `OP lag=8`（`68.3%` vs `85.8%`）および `climb_z0_to_z1` MSE（`0.215` vs `0.029`）で `WM_4step` が劣る。

### 依然として残る実験設計上の限界
1. **固定ルール自販機問題**: 親がハードコード辞書で報酬源を出す設定であり、真の言語創発（双方学習エージェント間のプロトコル創発）ではない。
2. **Stage 1.5 単一チェックポイント依存**: Stage 3.6（5シード）および Stage 5g（3シード）は既存の単一 Stage 1.5 チェックポイント（`seed=42`）から warm-start しており、Stage 1.5 自体からの完全独立マルチシードではない。
3. **同音反復（stutter）の高さ**: 最良の `WM_4step` でも未見組み合わせ時の約 33〜35% が同音反復になり、厳密一致の失敗率は約 84%（5シード平均 `15.9%`）に留まる。
4. **世界モデルの役割**: `imagine_step` は表現学習の補助損失としてのみ使われており、方策決定時の想像ロールアウト・プランニングには使われていない。
