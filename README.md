# Voxel Baby World Model

**事前学習ゼロの空の Transformer（ベビー）に `5×5` ボクセル世界と身体・聴覚を与え、親 LLM（`Gemma-4-E4B-it`）と「世界の状態変化だけ」を介して生存・やり取りする中で、身体表現・2 音節初語・2 語連続対話から、可変長 `EOS` 発話と「対象物 × 行為」の未見組合せゼロショット構成的汎化（`Level 4`: 3 シード中 2 シードで成立・1 シード失敗を含む）までを検証する実験リポジトリ（単一 GPU：RTX 3060 6GB で再現可能）**  
*An experimental study on embodied symbol grounding, first-word emergence, and compositional Object × Action generalization in a scratch-trained Transformer baby interacting with a caregiver LLM strictly through a discrete voxel world.*

> [!IMPORTANT]
> **収録方針（クリーンラインへの統一）**：本リポジトリの現行ツリーには、無色環境・行動辞書ゼロ・内部ゲージ秘匿・直接チャネルゼロの 4 原則をすべて満たす **`Level 1 (v4/v5) → Level 4`** のみを収録しています。過大評価・リークや環境交絡（壁際の色オブジェ等）が含まれていた旧世代ファイルは誤認防止のため HEAD から完全除去済みです（過去の経緯は Git 履歴にのみ残ります）。

### 目次 / Contents
- [1. この研究のコア設計（4つの厳格ルール）](#1-この研究のコア設計4つの厳格ルール)
- [2. 現在の到達点：できていること / まだできていないこと](#2-現在の到達点できていること--まだできていないこと)
- [3. 発達マイルストーン全体像](#3-発達マイルストーン全体像)
- [4. 主要実験結果ハイライト（Level 1 v4 → Level 4）](#4-主要実験結果ハイライトlevel-1-v4--level-4)
- [5. 率直な限界と今後の課題](#5-率直な限界と今後の課題)
- [6. ドキュメント案内（おすすめ読順）](#6-ドキュメント案内おすすめ読順)
- [7. クイックスタート・再現方法](#7-クイックスタート再現方法)
- [8. ディレクトリ構成 & License](#8-ディレクトリ構成--license)

---

## 1. この研究のコア設計（4つの厳格ルール）

通常の強化学習や LLM ファインチューニングとは異なり、言語創発の「裏口（テレパシー・カンニング）」を塞ぐため以下の 4 原則を設計段階およびユニットテストで強制しています。

1. **直接チャネルゼロ**：親子間に共有メモリ・API 直結・内部トークン受け渡しは一切ありません。親の発話も、子の泣き声・発声も、すべて 5×5 世界の状態として出力・観測されます。
2. **親への内部ゲージ完全秘匿**：親 LLM（`Gemma-4-E4B-it`）には赤ちゃんの「空腹・渇き・温もり・HP」数値は一切見えず、世界から観察できる行動・発声・共有身体兆候（体色・姿勢・よろけ・声の強弱＝全3ニーズでバイト単位完全一致）のみが見えます。
3. **行動辞書・色ヒント・言語教師損失ゼロ**：環境側の装飾・色オブジェを一切置かない完全無色 5×5 空間を採用し、ベビーには教師あり音声模倣損失（`loss_echo`）を入れず、生存・回復という生理的報酬と自己教師あり次観測予測（世界モデル）のみで学習します。
4. **マルチシード＋厳密対照実験**：必ず「ランダム発声」「無聴覚（`Deaf`）」「世界モデルなし（`NoWM`）」「記憶なし親（`Amnesiac`）」の対照群を同一環境で並走させ、Fisher 正確検定・二項検定で統計検証します。

```mermaid
flowchart LR
    Baby["空の Transformer ベビー (事前学習ゼロ / 潜在世界モデル + 可変長 Beam MPC)"] -->|"移動 / 身体表現 / 6〜8音節+EOS発声"| World["5x5 無色ボクセル世界 (視覚・聴覚・身体兆候 / 対象物×加工)"]
    World -->|"観測のみ (文字ラベル・報酬教師なし)"| Baby
    World -->|"観察テキストのみ (内部ゲージ完全秘匿)"| Parent["親 LLM: Gemma-4-E4B-it (P0台帳 → P2無構造12/24話窓)"]
    Parent -->|"ブロック投下・加工 / 2〜4音節語の発声"| World
```

---

## 2. 現在の到達点：できていること / まだできていないこと

> **現在地を一言で表すと**：  
> 「言葉を理解して自由に話す AI」ではなく、**「極小の `5×5` ボクセル世界の中で、世界モデルと聴覚を使って『生き延びるための単語（2 音節名詞から対象物 × 行為を表す可変長 2〜4 音節フレーズまで）』を構造化台帳なしの親から獲得し、訓練で見なかった未見組合せのゼロショット要求や 2 ターン切替も条件付き（3 シード中 2 シード成功・1 シード失敗）で達成し始めた乳児プロトタイプ」** です。

| 今の所 **できていること**（3シード実験で実証済み） | 今の所 **まだできていないこと**（明確な限界と残る壁） |
| :--- | :--- |
| **ゼロ辞書での身体プロト言語創発（Level 1 v5）**：色オブジェ・事前辞書なしで `3/3` 全シード3色完全分化（評価 1-drop 初手的中 `83.3%`, 回復 `82.2%`, 対ランダム `+44.4pt, p<1e-6`）。 | **2語連続対話（Level 3c）におけるシード間安定性**：凍結 Zero-Shot (`MPC_H2`) でもシードにより `BOTH_WORDS` が `41.7%〜91.7%` とばらつき、`seed=1024` では `PureQ (72.2%)` を下回る予測誤差逆転や Turn 2 反復が残存。 |
| **複数ニーズ 2 ターン対話と WM の忘却耐性（Level 2）**：単一ニーズ学習のみから Zero-Shot で両色回復 `52.8%` (`T2condHit 65.3%`)。複数ニーズ適応では `NoWM (33.9%)` に対し `WM (49.4%)` が全3シードで維持（`p=0.00383`）。 | **構成タスク（Level 4）の `seed=2027` 失敗（1/3 シード未汎化）**：ランダム語彙の 2 音節語尾（`-te`, `-lo`）が Object/Action 両軸で重複した `seed=2027` では、睡眠再統合時の同一 `cand_seed` 固定も重なり `[Act→Obj]` 軸逆転局所解に留まり `Holdout2 ExactPhr 0.0%`。 |
| **二重解離に基づく 2 音節初語＋凍結 Zero-Shot 連続切替（Level 3a → 3c）**：Level 3c で純粋 Q 単独 `100.0% (180/180)`（`Deaf 15.6%` / `NoWM 10.6%`）、凍結 L3b `MPC_H2 BOTH_WORDS 65.7%`、無構造 12 話窓 `P2 100.0%` を達成。 | **3 音節フレーズの末尾余剰音節付加（EOS 早止め失敗）**：`Exp 1` の `seed=42, 1024` では 4 音節未見組が `100.0%` な一方、3 音節では正しい 3 音節出力後に `ACT_EOS_L4` で止められず余剰 1 音節が付加された（`len3 24.1%`, ただし接頭語伝達により `1stHit 100%`）。 |
| **可変長 `EOS` 発話と「対象物 × 行為」ゼロショット構成汎化（Level 4 Exp 1, `P2_win24`）**：`3 Object × 3 Action`（Seen 7 組訓練・重複 0 の未見 Holdout 2 組）に対し、台帳なし 24 行生窓親下で凍結 `Holdout2 Cond1_MPC` が **`ExactPhr 45.4% (49/108, p=0.0)`・`1stHit 66.7% (72/108)`**（対 `Deaf/NoWM/Random 0.0%`: Fisher `p=2.87e-18`）を達成。 | **長期非定常・多語彙下での親無構造記憶限界と非言語生存の分離**：`P2_win12` でも `Cond3_Deaf` の独自コードによる `Seen7` 的中が `76.2% → 36.9%` (`p=4.47e-07`) へ崩れ、`Cond1_MPC` 自体も `Holdout2 1stHit` が `66.7% → 47.2%` (`p=5.85e-03`) へ低下。 |
| **親記憶稀少境界（`P2_win12`）でのモデルベース計画の防衛効果（Level 4 Exp 2）**：親記憶を 12 行へ半減させた `win12` 環境で `PureQ` が `Holdout2 ExactPhr 44.4% → 7.4%` (`p=3.34e-10`) へ崩壊する中、`Cond1_MPC` は **`38.9%` (`+31.5pt vs PureQ`, `p=3.78e-08`)** を維持し、潜在世界モデル＋Beam MPC の必要性を分離立証。 | **閉じた固定語彙・固定語順 `[Object + Action]`・連続物理との隔たり**：6 語彙と固定語順を親が仮定する離散 `5×5` グリッド空間であり、自由語順・開語彙創発・連続 3D 物理や実時間音声波形には未対応です。 |

---

## 3. 発達マイルストーン全体像

| 段階 | 解いた問い | 規模・環境 | 代表指標（実測値） | 詳細レポート |
| :--- | :--- | :--- | :--- | :--- |
| **Level 1 (`v4→v5`)** | 行動辞書ゼロ・色ヒントゼロ・ゲージ秘匿・直接チャネルゼロで、親子は3色要求言語を共進化できるか？ | 完全無色 `5×5`、`Gemma-4` 親、3シード (`v4/v4b/v5`) | `Clean Recency-DQN (v5)` で **3/3 全シード完全分化**：`1stHit 83.3%`, `cured 82.2%`（対ランダム `+44.4pt`） | [`level1_v5_report.md`](docs/level1_v5_report.md) |
| **Level 2** | 単一ニーズ学習後、2 ニーズ同時欠乏で Zero-Shot 2 ターン動的切替は起きるか？ | `Level 1` 拡張、3シード (`3,672ep`, 偶然 `33.3%`) | Zero-Shot `bothCured 52.8%` (`T2cond 65.3%`)；適応期 **`WM 49.4% vs NoWM 33.9% (p=0.00383)`** | [`level2_multineed_report.md`](docs/level2_multineed_report.md) |
| **Level 3a** | 言語教師なしで、親の発音（2音節36通り）を聞き取り自分の声道で模倣獲得できるか？ | 6 音節・ランダム声道置換、3シード (`2,880ep`, 偶然 `2.78%`) | 想像併用 `94.8%` → **`beta=0` 純粋 Q `47.8% (p<1e-16)`**（`Deaf 2.8%`・`NoWM 2.8%` と二重解離） | [`level3_first_words_report.md`](docs/level3_first_words_report.md) |
| **Level 3b** | 獲得した初語を凍結したまま、複数ニーズ時に 1 ターン目と 2 ターン目で 2 語を連続スイッチできるか？ | Level 3a 最終チェックポイント完全凍結、3シード (`540ep`) | テスト時 WM 想像で **`BOTH_WORDS 46.3%`（偶然 `0.154%`）, `bothCured 67.6%`**（`PureQ 4.6%`, 他 `0.0%`） | [`level3b_spoken_multineed_report.md`](docs/level3b_spoken_multineed_report.md) |
| **Level 3c** | `H=2` Beam MPC＋遅延弱 CQL＋ターン不変表現で OOD 崩壊と親台帳依存（`P0→P1→P2`）をどこまで除けるか？ | `L3a/L3b` 拡張、3シード (`5,400ep` 本実験, `PF 0/10,190`) | `P0` PureQ **`100.0%`**、L3b **`MPC_H2 65.7%` / `PureQ T2W 47.2%`**；**無構造生窓 `P2 100.0%`** | [`level3c_mb_planning_ledger_reduction_report.md`](docs/level3c_mb_planning_ledger_reduction_report.md) |
| **Level 4** | 構造化台帳なしの親（24/12話生窓）から、可変長 `EOS`（1〜4音節）で「対象物 × 行為」の未見組合せをゼロショット合成できるか？ | `3 Obj × 3 Act` (`Seen7 / Holdout2`)、8音節+`EOS`、3シード (`Exp1+Exp2`, `PF 4/11,398`) | `win24` 凍結 Holdout2 **`45.4% / 1stHit 66.7%`**（`2/3` シード `1stHit 100%`, 対照 `0.0% p=2.87e-18`）；`win12` **`MPC 38.9% vs PureQ 7.4% (p=3.78e-08)`** | [`level4_compositional_object_action_report.md`](docs/level4_compositional_object_action_report.md) |

---

## 4. 主要実験結果ハイライト（Level 1 v4 → Level 4）

### 4.1 Level 1 (`v4 → v5`)：完全無色環境と Clean Recency-DQN による 3/3 全シード完全分化

環境側の色手がかりを一切持たない完全無色 `5×5` ボクセル空間において、`v4` でステップ漸減と指数減衰台帳、`v4b` で確率漸減と相互排他台帳を導入し、さらに `v5` で Pre-social リハーサル中の **`t=0..5` 偽報酬汚染（約 47%）の除去＋短期社会バッファ（`soc_cap=750`）＋Boltzmann 探索** を行った結果、全シード・全実行で 3 色完全分化に到達しました（各 3 シード `42, 1024, 2027` 統合、`ParseFail` 最大 `0.0342%`）。

| 版 | 主な設計変更 | 条件 | 評価 1-drop 初手的中 | 評価 回復率 | 評価 `minNeed` | 全3色 `>=50%` | `Cond1` vs `Cond4 (NoWM)` |
|---|---|---|---:|---:|---:|---:|---|
| **v4** (`210ep`) | 無色空間＋ステップ漸減＋指数台帳 | `Cond1_WM_Fade` (`n=270`) | **57.8%** (`p<1e-6`) | **55.6%** | 28.9% | `1 / 3` | **+12.6pt (`p=0.00445`)** |
| **v4b** (`240ep`) | 確率漸減 (`p_1drop 0.2→0.8`)＋相互排他台帳 | `Cond1_WM_ProbFade` (`n=180`) | **55.6%** (`p<1e-6`) | **53.9%** | 36.7% | `1 / 3` | **+12.3pt (`p=0.0267`)** |
| **v5 Clean DQN** (`240ep`) | ブロック存在遷移のみの純粋リハーサル＋`soc_cap=750` | **`Cond1_WM_CleanDQN`** (`n=180`) | **83.3%** (`p<1e-6`, `MI=1.073`) | **82.2%** | **71.7%** | **`3 / 3` 全シード!** | +4.4pt (`p=0.346` 非有意) |
| (対照: NoWM) | 同上・世界モデル補助損失なし | **`Cond4_NoWM_CleanDQN`** (`n=180`) | **78.9%** (`p<1e-6`, `MI=0.976`) | **75.6%** | **71.7%** | **`3 / 3` 全シード!** | — |

> [!NOTE]
> **負の知見**：並行検証したオンポリシー Actor-Critic は高分散により 3 回の修正パイロットとも崩壊しました（`MI=0.038〜0.313`；詳細：[`docs/level1_v5_report.md`](docs/level1_v5_report.md)）。またクリーン化した単一ニーズ Level 1（v5）では `NoWM` も `78.9%` に達し、世界モデルの決定的な優位性はより複雑な複数ニーズ環境（Level 2 以降）で現れました。

---

### 4.2 Level 2：複数ニーズ同時欠乏 2 ターン対話と世界モデル優位性（3,672 ep）

2 ニーズ同時欠乏（`ParseFail 2/5,960 = 0.0336%`、偶然：`bothCured = 33.3%`, `T2condHit = 50.0%`）：

| 条件 | Phase A L1 | フェーズ | `bothCured` | `bothHit` | **`T2condHit`** |
|---|---:|---|---:|---:|---:|
| **`Cond1_WM_L2`** | 74.4% | **Phase B Zero-Shot (`n=108`, 凍結)** | **52.8%** (`p=0.000025`) | **60.2%** | **65.3%** (`p=0.00159`) |
| | | **Phase C オンライン適応 (`n=180`)** | **49.4%** (`p=0.000006`) | **58.3%** | **61.6%** (`p=0.00208`) |
| **`Cond4_NoWM_L2`** | 77.6% | Phase B Zero-Shot (`n=108`) | 39.8% (`p=0.0935`) | 50.9% | 53.6% |
| | | **Phase C オンライン適応 (`n=180`)** | **33.9%** (**偶然水準へ崩壊**) | 45.0% | 52.5% |
| `Cond2_Random_L2` / `Cond3_Amnesiac` | 35.9% / 33.3% | Phase B (ZS) / Phase C (ADAPT) | `30.6% / 36.7%` / `22.2% / 27.2%` | — | `46.5〜56.4%` |

- **結論**：L1 で `77.6%` だった `NoWM` が部分回復と 2 ターン遷移を含む適応期（Phase C）に入ると `33.9%` へ崩壊したのに対し、`WM` は `49.4%` を維持し **全3シードで勝利（`+15.5pt, Fisher p=0.00383`）**。ただし `Cond1` も Phase B（`52.8%`）から Phase C（`49.4%`）へは伸びておらず信用割当に課題が残ります。

---

### 4.3 Level 3a：聴覚受容＋世界モデル発声想像による2音節初語創発（2,880 ep）

6 音節 `["pa", "mo", "nu", "te", "lo", "sa"]`（36 通り、偶然 `2.78%`）、`ParseFail = 0/3,736 (0.0000%)`。非 deaf WM 3 モデルはすべて Pre-social 時点で声道 6 行動の順音響予測を **`6/6 (100%)`** 習得しました。Phase 3（`eval_1drop`, `n=180`）では想像を **`beta_img = 0.0` に完全遮断** して純粋 `Q(z, a)` を比較しています。

| 条件 | フェーズ | 親語彙完全一致 `ExactWord` (`p vs 2.78%`) | 初手的中 `1stHit` | 回復 `cured` | 発声 MI |
|---|---|---:|---:|---:|---:|
| **`Cond1_WM_Auditory`** (WM＋聴覚) | 確率漸減 (`beta>0, n=270`) | **94.8%** (`[91.1, 94.4, 98.9]`) | **96.7%** | **94.4%** | 1.4631 |
| | **最終 1-drop (`beta=0.0` 純粋Q, `n=180`)** | **47.8%** (`86/180, p<1e-16`) `[46.7, 55.0, 41.7]` | **73.9%** | **72.2%** | **1.2185** |
| **`Cond3_WM_Deaf`** (WM＋無聴覚) | 最終 1-drop (`n=180`) | **2.8%** (`p=0.562` 偶然同等) | **60.6%** (独自反復方言) | 55.6% | 1.0206 |
| **`Cond4_NoWM_Auditory`** (WMなし＋聴覚) | 最終 1-drop (`n=180`) | **2.8%** (`p=0.562` `[8.3, 0.0, 0.0]`) | 50.0% | 43.3% | 0.9926 |
| `Cond2_Random_Auditory` | 最終 1-drop (`n=180`) | 1.7% (`p=0.879`) | 30.6% | 30.6% | 0.6640 |

- **立証された二重解離**：`Cond1 vs Cond3` / `Cond1 vs Cond4` いずれも **`ExactWord +45.0pt (p<1e-16)`**。耳が聞こえても自己声道の世界モデルがない `Cond4`（`seed=1024/2027` は `0.0%`）では模倣不能、耳がない `Cond3` は独自反復方言（`lo-lo, te-te`）となり親語彙へは絶対収束しません。
- **正直な限界**：想像を切る `beta=0.0` 切替時に `94.8% → 47.8%` へ低下（足場かけ中の負例不足により Q マージンが薄く、一部が部分一致方言へ移行）。また `rec_audio_head`（`z.detach()`）による目標音響予測と親側の母語 3 語認識を併用しています。

---

### 4.4 Level 3b：完全凍結 Zero-Shot 複数ニーズ 2 語連続対話（540 ep）

Level 3a 最終チェックポイント（**重み・台帳完全凍結**）を複数ニーズへ初見投入した結果（`n=108/条件`, `ParseFail = 0/1,079 = 0.0000%`, 偶然 `bothCured=33.3%`, `BOTH_WORDS=0.154%`）：

| 条件 (`n=108`) | `bothCured` | `bothHit` | **`T2condHit`** | T1 有効親語 | T2 有効親語 | **`BOTH_WORDS` (2語連続)** |
|---|---:|---:|---:|---:|---:|---:|
| **`Cond1_WM_Auditory_WMImg`** (`beta=1.0` テスト時想像) | **67.6%** (`p<1e-16`) | **80.6%** | **82.1%** (`p<1e-16`) | **82.4%** | **54.7%** | **46.3%** (`50/108, p<1e-16`) |
| **`Cond1_WM_Auditory_PureQ`** (`beta=0.0` 同一重み) | 44.4% (`p=0.0105`) | 51.9% | 53.8% | 64.8% | **6.7%** (OOD崩壊) | **4.6%** (`5/108`) |
| `Cond3_WM_Deaf` / `Cond4_NoWM` / `Cond2_Random` | 42.6% / 24.1% / 35.2% | 49.1 / 33.3 / 35.2% | 54.6 / 41.9 / 58.5% | 3.7〜5.6% | 0.0〜1.2% | **0.0%** (`0/324` 全滅) |

> **実際の Zero-Shot 2 語連続発話ログ例（`seed=42 Cond1_WMImg`, `ep=1` 初見1発目, 複合ニーズ `[黄, 赤]`, 親語彙 `nu-te / pa-lo`）**：
> - `Turn 1 (t=5)`: `発声2音節=[nu-te], 体色=明るい白` → 親 `drop_yellow("発声と一致する黄を優先")` → 黄を食べて部分回復（`体色=ややくすんだ白`）
> - `Turn 2 (t=11)`: `発声2音節=[pa-lo], 体色=ややくすんだ白` → 親 `drop_red("pa-loは赤を優先")` → 赤を食べて完全回復

- **発見**：同じ重みでも `PureQ` は未知の Turn 2 状態で `6.7%` に崩壊したのに対し、テスト時世界モデル音響想像（`WMImg` vs `PureQ`: `BOTH_WORDS +41.7pt p<1e-16`, `bothCured +23.2pt p=0.000955`）が OOD 状態での 2 語連続切替を可能にしました（ただし成功率は `46.3%` であり約半数は失敗します）。

---

### 4.5 Level 3c：モデルベース計画強化（`H=2` Beam MPC＋遅延弱 CQL）と親台帳 3 段階削減（`P0/P1/P2`）

Level 3a/3b で残った「想像を切った純粋 `Q` の低下（`47.8%`）・Turn 2 OOD 崩壊（`6.7%`）」および「親 LLM の構造化台帳（`DynamicVocalLedger`）への依存」を同時に検証するため、ターン不変時刻 `turn_step`（部分回復でリセット）、`prefix_dropout (p=0.35)`、潜在ダイナミクス世界モデル (`H=2` Beam MPC)、および**遅延弱 CQL**（`scaffold_2drop=0.0` → 以降 `0.12`）を導入し、3 シード本実験（`Exp 1 + Exp 2`, 親呼び出し総数 `10,190` 回中 `ParseFail 0/10,190 = 0.000%`）を実施しました。

> **パイロット検証での設計教訓（`seed=42`）**：初期の `dyna_weight=0.15`（ランダム行動 2-step バックアップ）では全 10 行動の Q 値が平坦化し `L3a=16.7%` へ崩壊（Pilot #1）。さらに `ep=1` からの強 CQL (`0.25`) では初期の 1 音節目一致妥協方言が早期ロックインされ `P0=58.3% / L3b MPC_H2=22.2%` に留まりました（Pilot v2）。CQL を `prob_fade` 以降へ遅延（`0.12`）・後期限定 PureQ プローブ・`beta_img=1.4` へ調整した Pilot v3 で全 5 ハードゲートを通過しました。

#### Exp 1：モデルベース計画強化・凍結 Zero-Shot OOD 評価（`P0` 固定, 3 シード）

| 実験フェーズ / 条件 | `overall` 語彙一致 | `eval_1drop` 語彙一致 (vs 旧 L3a `47.8%`) | L3b `bothCured` | L3b `T2Word` | L3b `BOTH_WORDS` (vs 旧 / 対照) |
|---|---:|---:|---:|---:|---:|
| **`Cond1_MPC_CQL` / `MPC_H2`** (`beta=1.4`) | **88.8%** (`639/720`, `p=7.369e-14`) | **100.0%** (`180/180`, 全シード100%, `p=5.337e-36`) | **73.1%** (`79/108`) | **65.7%** | **65.7%** (`71/108`, vs 旧 `46.3% p=0.0060`) |
| **`Cond1_PureQ`** (`beta=0.0` 同一重み) | 同上 | 同上 | 58.3% (`63/108`) | **47.2%** (`p=8.156e-12`) | **47.2%** (`51/108`, vs 旧 `4.6% p=1.658e-13`) |
| `Cond3_WM_Deaf` / `Cond4_NoWM` | 10.4% / 7.2% | 15.6% / 10.6% (`p<1e-72`) | 44.4% / 35.2% | 2.1% / 2.3% | **0.0%** (`0/108`) / **0.9%** (`1/108`) |
| `Cond2_Random` | 2.2% (`16/720`) | 1.1% (`2/180`, `p=3.338e-103`) | 29.6% (`32/108`) | 1.4% | **0.0%** (`0/108`) |

#### Exp 2：親台帳 3 段階削減アブレーション（`P0 → P1 → P2`, 3 シード `n=180`）

| 親プロンプト段階 | 親への提供情報 | `Cond1_MPC_CQL` (`eval_1drop`) | シード別 (`42/1024/2027`) | `Deaf` (`eval_word` / `hit`) | `NoWM` (`eval_word` / `hit`) |
|---|---|---:|---|---:|---:|
| **`P0_FullLedger`** (Exp 1) | 構造化台帳＋比率ヒント・照合通知 | **100.0%** (`180/180`, `cured 98.9%`) | `100.0 / 100.0 / 100.0` | 15.6% / 70.6% | 10.6% / 65.0% |
| **`P1_NoHints_RawCounts`** | ヒント全廃・生カウント集計のみ | **95.6%** (`172/180`, `cured 95.0%`) | `96.7 / 90.0 / 100.0` | 4.4% / 73.3% (`p=1.107e-80`) | 2.2% / 83.9% (`p=2.189e-86`) |
| **`P2_Unstructured_RawWindow`** | 構造化台帳全廃・直近 12 話生文のみ | **100.0%** (`180/180`, `cured 99.4%`) | `100.0 / 100.0 / 100.0` | 7.8% / 74.4% (`p=1.538e-86`) | 7.8% / 71.1% (`p=1.538e-86`) |

- **発見と正直な限界**：同一モデル内でも L3b `Cond1_MPC_H2` (`65.7%`) は `Cond1_PureQ` (`47.2%`) を有意に上回りました（`p=0.0090`）が、シード間分散（`41.7〜91.7%`）があり `seed=1024` では音韻予測誤差が選択を乱して `PureQ (72.2%)` に劣りました（`63.9%`）。また `P1/P2` の `Deaf`・`NoWM` でも独自方言や沈黙により生存的中（`Hit 71〜84%`）自体は成立するため、聴覚と世界モデルは「生き延びる」だけでなく**「親と同じ社会語彙を共有獲得する」ための決定要因**として分離されました。

---

### 4.6 Level 4：可変長発話（`EOS` 1〜4 音節）と「対象物 × 行為」の構成的汎化（`P2_win24 / P2_win12`）

Level 3c までの「2 音節固定枠・3 語名詞課題」を超え、**3 対象物 × 3 物理加工行為（`raw / crack / warm`）＝ 9 通り**を `Seen 7 組`（訓練）と `Holdout 2 組`（3 音節 1 組＋4 音節 1 組、重複 0 件）に分割し、Prefix-Free 8 音節＋`ACT_EOS_L4` の 13 行動空間と Coverage-Gated 因子分解 AR 音響デコーダ `FactorizedARAudioDecoder`（`z.detach()` 強制、語順非依存・対称負荷均衡＋`No-Revisit` 正則化）でゼロショット構成汎化を検証しました。親は構造化台帳を持たない `UnstructuredWindowCaregiverL4`（6 語彙＋直近 24 行 `P2_win24` または 12 行 `P2_win12` の生窓のみ）です。

> **Pilot 反復での原因診断と解消（`seed=42, P2_win24`）**：初期設計（Pilot #1）は WM 音声忘却・ブロック回避餓死・AR ゲート振動等により `Holdout2 ExactPhr 0.0%`、Revision 1（Pilot v2）でも序盤対角 3 ペア偏重に伴う `[Act→Obj]` 軸逆転ロックインで `Holdout2 0.0%` に留まりました。これに対し **鳩の巣原理 `>= 4` 内受容バケット起動ゲート＋節目/高 CE 時の多候補スクラッチ睡眠統合 `consolidate_ar_audio_head`（Revision 2）** を導入した Pilot v3 では `Total ParseFail 0/2,152`、`eval_1drop 75.7% / 1stHit 100.0%`、`Frozen Holdout2 Cond1_MPC ExactPhr 86.1% / 1stHit 100.0%`（`Cond1_PureQ 83.3% / 97.2%` 対 `Deaf/NoWM/Random 0.0%`）を達成し全 4 ハードゲートを通過しました。

#### Exp 1（`P2_win24`, `seeds=42, 1024, 2027`, `ParseFail 0/6,536 [0.000%]`）＆ Exp 2（`P2_win12`, `ParseFail 4/4,862 [0.082%]`）

| 実験 / 評価条件 | 条件 | `ExactPhrase` | `1stHitBoth` | `Obj / Act 語一致` | シード別 `ExactPhr` `[42 / 1024 / 2027]` | `Holdout2` 語長別 `[L3 / L4]` |
|---|---|---:|---:|---:|---:|---:|
| **Exp 1 (`win24`) `Frozen Seen7`** (`n=84`) | `Cond1_MPC` / `PureQ` | **53.6%** / **54.8%** | **98.8%** / **92.9%** | `86.9 / 59.5%` | `75.0 / 57.1 / 28.6` | — |
| **Exp 1 (`win24`) `Frozen Holdout2`** (`n=108`) | **`Cond1_MPC`** | **45.4%** (`49/108, p=0.0`) | **66.7%** (`72/108, p=0.0`) | `66.7 / 65.7%` | **`86.1 / 50.0 / 0.0`** | `24.1% / 66.7%` |
| Exp 1 (`win24`) `Frozen Holdout2` (`n=108`) | `Cond1_PureQ` | **44.4%** (`48/108, p=0.0`) | **59.3%** (`64/108, p=0.0`) | `78.7 / 63.9%` | `83.3 / 50.0 / 0.0` | `24.1% / 64.8%` |
| Exp 1 (`win24`) `Frozen Holdout2` (`n=108`) | `Deaf` / `NoWM` / `Random` | **0.0%** (`0/324` 全滅) | `10.2 / 10.2 / 18.5%` | `<= 0.9 / <= 3.7%` | 全シード `0.0%` | `0.0% / 0.0%` |
| **Exp 2 (`win12`) `Frozen Holdout2`** (`n=108`) | **`Cond1_MPC`** | **38.9%** (`42/108, p=0.0`) | **47.2%** (`51/108, p=0.0`) | `59.3 / 63.0%` | **`61.1 / 55.6 / 0.0`** | `25.9% / 51.9%` |
| Exp 2 (`win12`) `Frozen Holdout2` (`n=108`) | **`Cond1_PureQ`** | **7.4%** (`8/108, p=0.0`) | **20.4%** (`22/108`) | `35.2 / 38.0%` | **`13.9 / 8.3 / 0.0`** | `9.3% / 5.6%` |
| Exp 2 (`win12`) `Frozen Holdout2` (`n=108`) | `Deaf` / `NoWM` | **0.0%** (`0/216` 全滅) | `6.5 / 10.2%` | `0.0 / 12.0〜20.4%` | 全シード `0.0%` | `0.0% / 0.0%` |

- **構成的汎化と記憶崩壊境界の実証**：
  - `Exp 1 (win24)` の未見 `Holdout2` で `Cond1_MPC (45.4%)` は `Deaf / NoWM / Random (0.0%)` を高度に上回りました（両側 Fisher `ExactPhr p = 2.8665e-18`、`1stHit p <= 7.1677e-13`）。`seed=42, 1024` では `Holdout2 1stHit 100.0%`・4 音節 `ExactPhr 100.0%` に達しました。
  - 親記憶窓を 12 行に絞った `Exp 2 (win12)` では `PureQ` が `44.4% → 7.4%`（両側 Fisher `p = 3.3387e-10`）へ急落したのに対し、**`Cond1_MPC` は `38.9%`（`+31.5pt vs PureQ`, `p = 3.7823e-08`）を維持**し、親の記憶が乏しい境界環境ほど潜在世界モデルによる動的探索が不可欠になることが分離されました。また `Cond3_Deaf` の `Seen7 1stHit`（非母語反復コードによる生存）も `76.2% → 36.9%` (`p = 4.4733e-07`) へ崩壊しました。
- **率直な失敗事例**：`seed=2027` では両軸間の 2 音節語尾重複（`sa-te`/`pa-te`, `ki-lo`/`ra-lo`）と再統合時同一 `cand_seed` 固定により両実験とも `Holdout2 ExactPhr 0.0%`（`ar_ce=0.488/0.437`）に終わりました。また `Exp 1` の `seed=42, 1024` における `len3` 誤りの 100%（`5/18`, `18/18`）は正しい 3 音節発声後に `ACT_EOS_L4` で止められず余剰 1 音節を続けたものでした。

---

## 5. 率直な限界と今後の課題

1. **構成タスク（Level 4）におけるシード依存失敗（`seed=2027`）と `EOS` 早止め精度**：`3/3` 全シード成功には至っておらず、`seed=2027` の語尾音素重複語彙では睡眠再統合時の同一 `cand_seed` 再利用により逆転局所解に陥りました（`re-try` 加算・候補数増および文字バイグラム表現強化が未実施の課題）。また `len3` 末尾への余剰音節付加を抑制する長さ 3 終了時の `EOS` コスト較正も残っています。
2. **無構造親メモリ（`P2` 12/24 エピソード窓）と親母語保持の限界**：`P2_win12` は 3 語彙（Level 3c）では `100.0%` 成立しましたが、9 通り構成タスク（Level 4）では `PureQ (7.4%)` や `Deaf Seen7 (36.9%)` が崩壊し、`Cond1_MPC` でも `Holdout2 1stHit` が `66.7% → 47.2%` (`p=5.85e-03`) へ低下しました。また親側の母語語彙（3〜6 語）保持は依然前提となっています。
3. **閉じた固定語順・固定語彙と 2 語連続発話シード分散**：Level 4 は 6 単語・`[Object + Action]` 固定語順を仮定しており、自由語順・開語彙創発は範囲外です。Level 3c の 2 語連続対話でも `seed=1024` における `MPC_H2 (63.9%) < PureQ (72.2%)` の分散が残存します。
4. **トイ環境と単一動機の制約**：空間は `5×5` 離散グリッド、音声は離散 one-hot 音節、動機も生存ゲージ回復のみであり、連続 3D 物理・連続音声・遊びや道具操作による自発的語彙拡張は未実装です。

---

## 6. ドキュメント案内（おすすめ読順）

| 読む順 | ファイル | 内容 |
| :---: | :--- | :--- |
| 1 | [`docs/level1_v5_report.md`](docs/level1_v5_report.md) | ゼロ辞書・色オブジェなし・Clean Recency-DQN による 3/3 全シード3色完全分化（83.3%） |
| 2 | [`docs/level2_multineed_report.md`](docs/level2_multineed_report.md) | 複数ニーズ同時欠乏 Zero-Shot 2 ターン対話と世界モデル優位性（`p=0.00383`） |
| 3 | [`docs/level3_first_words_report.md`](docs/level3_first_words_report.md) | 聴覚音素受容＋世界モデル発声想像による 2 音節初語創発と二重解離 |
| 4 | [`docs/level3b_spoken_multineed_report.md`](docs/level3b_spoken_multineed_report.md) | 完全凍結 Zero-Shot 複数ニーズ 2 語連続対話とテスト時 WM 想像の効果 |
| 5 | [`docs/level3c_mb_planning_ledger_reduction_report.md`](docs/level3c_mb_planning_ledger_reduction_report.md) | 遅延弱 CQL・`H=2` Beam MPC による OOD 改善（L3a `100%` / L3b `65.7%`）および親台帳削減 `P0→P2` |
| 6 | [`docs/level4_compositional_object_action_report.md`](docs/level4_compositional_object_action_report.md) | 可変長 `EOS` 発話と「対象物 × 行為」のゼロショット構成汎化・`win24/win12` 境界・失敗分析 |
| 参考 | [`docs/level1_v4_report.md`](docs/level1_v4_report.md) / [`docs/level1_v4b_report.md`](docs/level1_v4b_report.md) | 無色化とステップ漸減（v4）→ 確率漸減・相互排他台帳（v4b）の検証記録 |

---

## 7. クイックスタート・再現方法

### 必要な環境
- Python 3.11+、PyTorch（CUDA 推奨）、NumPy、SciPy（[`requirements.txt`](requirements.txt)）
- ライブ親 LLM 実験を回す場合：ローカルの `llama-server.exe` と `Gemma-4-E4B-it-Q4_K_M.gguf`（VRAM ~3.4 GB 使用）
  > **環境パスの注記**：ユニットテストはリポジトリ単体で自己完結します。実機実験でローカル `llama-server` を使う場合のみ [`scripts/llm_server_utils.py`](scripts/llm_server_utils.py) のパス定数、または環境変数 `LLAMA_SERVER_BIN` / `LLAMA_MODEL_PATH` / `VOXEL_BABY_OUT_DIR` を環境に合わせて設定してください。

### Step 1：ユニットテスト（CPU のみ・数秒・LLM 不要・リポジトリ単体完結）

ゲージ非漏洩、Deaf 聴覚遮断、無色化、凍結重み不変性、勾配遮断をすぐ確認できます。

```bash
pip install -r requirements.txt

python scripts/test_level1_v4_zero_prior_fading.py
python scripts/test_level1_v4b_prob_fading.py
python scripts/test_level1_v5_clean_dqn.py
python scripts/test_level2_multineed_dialog.py
python scripts/test_level3_phoneme_first_words.py
python scripts/test_level3b_spoken_multineed_eval.py
python scripts/test_level3c_world_and_parents.py
python scripts/test_level3c_latent_planner.py
python scripts/test_level4_compositional_world.py
python scripts/test_level4_comp_planner.py
```

### Step 2：実機実験の再現（要ローカル `llama-server`）

```bash
# Level 1 v5（3シード × 3条件 × 240ep）
python scripts/level1_v5_clean_dqn.py --episodes 240 --seeds 42,1024,2027

# Level 2（複数ニーズ 2ターン対話、3シード × 4条件 × 306ep）
python scripts/level2_multineed_dialog.py --seeds 42,1024,2027

# Level 3a（聴覚音素初語創発、3シード × 4条件 × 240ep → 最終チェックポイント保存）
python scripts/level3_phoneme_first_words.py --episodes 240 --seeds 42,1024,2027

# Level 3b（Level 3a 最終チェックポイント完全凍結での Zero-Shot 2語対話評価）
python scripts/level3b_spoken_multineed_eval.py --episodes 36 --seeds 42,1024,2027

# Level 3c（Pilot v3 / Exp 1 OOD評価 / Exp 2 親台帳削減 P1・P2）
python scripts/level3c_experiment.py --mode pilot --seeds 42 --out results/level3c_pilot_v3_results.json
python scripts/level3c_experiment.py --mode exp1 --seeds 42,1024,2027 --out results/level3c_exp1_results.json
python scripts/level3c_experiment.py --mode exp2 --seeds 42,1024,2027 --out results/level3c_exp2_results.json

# Level 4（Pilot v3 / Exp 1 P2_win24 構成汎化 / Exp 2 P2_win12 親記憶境界アブレーション）
python scripts/level4_experiment.py --mode pilot --seeds 42 --out results/level4_pilot_v3_results.json
python scripts/level4_experiment.py --mode exp1 --seeds 42,1024,2027 --out results/level4_exp1_results.json
python scripts/level4_experiment.py --mode exp2 --seeds 42,1024,2027 --out results/level4_exp2_results.json
```

---

## 8. ディレクトリ構成 & License

```text
.
├── scripts/        # 共通基盤 (llm_server_utils / voxel_baby_core) + Level 1 (v4-v5) 〜 Level 4 本体 ＋ 全10本ユニットテスト
├── results/        # Level 1 v4 〜 Level 4 の生 JSON 集計結果と実行ログ（*.pt チェックポイントは .gitignore 除外）
├── docs/           # Level 1 v4 〜 Level 4 の詳細分析レポート（日本語）
├── requirements.txt
└── LICENSE         # MIT License
```
