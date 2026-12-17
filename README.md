# Voxel Baby World Model

**事前学習ゼロの空の Transformer（ベビー）に `5×5` ボクセル世界と身体・聴覚を与え、親 LLM（`Gemma-4-E4B-it`）と「世界の状態変化だけ」を介して生存・やり取りする中で、身体表現や 2 音節の初語が自発創発するかを検証する実験リポジトリ（単一 GPU：RTX 3060 6GB で再現可能）**  
*An experimental study on embodied symbol grounding and first-word emergence in a scratch-trained Transformer baby interacting with a caregiver LLM strictly through a discrete voxel world.*

> [!IMPORTANT]
> **完全公開と厳密自己監査の方針**：本プロジェクトは初期実験（`Stage 1–5g`）における過大評価やデータリークを自己監査で徹底修正したうえで、非チート原則のもと `Level 1 → Level 3c` を段階構築しています（監査記録：[`docs/rigorous_audit_report.md`](docs/rigorous_audit_report.md)）。

### 目次 / Contents
- [1. この研究のコア設計（4つの厳格ルール）](#1-この研究のコア設計4つの厳格ルール)
- [2. 現在の到達点：できていること / まだできていないこと](#2-現在の到達点できていること--まだできていないこと)
- [3. 発達マイルストーン全体像](#3-発達マイルストーン全体像)
- [4. 主要実験結果ハイライト（Level 1 → Level 3c）](#4-主要実験結果ハイライトlevel-1--level-3c)
- [5. 前史と厳密自己監査（Stage 1–5g）](#5-前史と厳密自己監査stage-15g)
- [6. 率直な限界と今後の課題](#6-率直な限界と今後の課題)
- [7. ドキュメント案内（おすすめ読順）](#7-ドキュメント案内おすすめ読順)
- [8. クイックスタート・再現方法](#8-クイックスタート再現方法)
- [9. ディレクトリ構成 & License](#9-ディレクトリ構成--license)

---

## 1. この研究のコア設計（4つの厳格ルール）

通常の強化学習や LLM ファインチューニングとは異なり、言語創発の「裏口（テレパシー・カンニング）」を塞ぐため以下の 4 原則を設計段階およびユニットテストで強制しています。

1. **直接チャネルゼロ**：親子間に共有メモリ・API 直結・内部トークン受け渡しは一切ありません。親の発話も、子の泣き声・発声も、すべて 5×5 世界の状態として出力・観測されます。
2. **親への内部ゲージ完全秘匿**：親 LLM（`Gemma-4-E4B-it`）には赤ちゃんの「空腹・渇き・温もり・HP」数値は一切見えず、世界から観察できる行動・発声・共有身体兆候（体色・姿勢・よろけ・声の強弱＝全3ニーズでバイト単位完全一致）のみが見えます。
3. **行動辞書・色ヒント・言語教師損失ゼロ**：初期の予備検証後に装飾オブジェも撤廃（`v4` 以降）。ベビーには教師あり音声模倣損失（`loss_echo`）を入れず、生存・回復という生理的報酬と自己教師あり次観測予測（世界モデル）のみで学習します。
4. **マルチシード＋厳密対照実験**：必ず「ランダム発声」「無聴覚（`Deaf`）」「世界モデルなし（`NoWM`）」「記憶なし親（`Amnesiac`）」の対照群を同一環境で並走させ、Fisher 正確検定・二項検定で統計検証します。

```mermaid
flowchart LR
    Baby["空の Transformer ベビー (事前学習ゼロ / 世界モデル予測)"] -->|"移動 / 身体表現 / 6音節発声"| World["5x5 ボクセル世界 (視覚・聴覚・身体兆候)"]
    World -->|"観測のみ (文字ラベル・報酬教師なし)"| Baby
    World -->|"観察テキストのみ (内部ゲージ完全秘匿)"| Parent["親 LLM: Gemma-4-E4B-it (観察台帳付き)"]
    Parent -->|"ブロック投下 / 2音節語の発声"| World
```

---

## 2. 現在の到達点：できていること / まだできていないこと

> **現在地を一言で表すと**：  
> 「言葉を理解して自由に話す AI」ではなく、**「極小の `5×5` ボクセル世界の中で、世界モデルと聴覚を使って『生き延びるための 2 音節の初語 3 つ』を親（構造化台帳なしの直近 12 エピソード観察下でも）から自発獲得し、2 つの不調が同時に起きたときに凍結状態でも 2 ターン続けて使い分け始めた乳児プロトタイプ」** です。

| 今の所 **できていること**（3〜5シード実験で実証済み） | 今の所 **まだできていないこと**（明確な限界と残る壁） |
| :--- | :--- |
| **ゼロ辞書での身体プロト言語創発（Level 1 v5）**：色オブジェ・事前辞書なしで `3/3` 全シード3色完全分化（評価 1-drop 初手的中 `83.3%`, 回復 `82.2%`, 対ランダム `+44.4pt, p<1e-6`）。 | **2語連続対話におけるシード間安定性**：Level 3c 凍結 Zero-Shot (`MPC_H2`) でもシードにより `BOTH_WORDS` が `41.7%〜91.7%` とばらつき、`seed=1024` では `PureQ (72.2%)` を下回る予測誤差逆転や Turn 2 反復（`switched=False`）が残存。 |
| **「耳」と「世界モデル」の二重解離に基づく 2 音節初語創発（Level 3a → 3c）**：36 通り空間（偶然 `2.78%`）で、Level 3c のターン不変表現＋遅延弱 CQL により純粋 Q 単独でも **`100.0% (180/180)`**（従来 `47.8%`）を達成。耳なし（`Deaf: 15.6%`）や WM なし（`NoWM: 10.6%`）とは二重解離が成立。 | **固定 2 音節・3 語名詞枠を超えた構成タスク**：語彙は 3 色の要求を表す「離散 6 音節 × 2 スロット固定枠」の 3 語のみ。「対象物 × 行為」の構成的表現や自由文法・可変長発話は未実装（次期課題）。 |
| **凍結 Zero-Shot 2 語連続発話と OOD 崩壊の大幅軽減（Level 3b → 3c）**：Level 3c で重み・台帳完全凍結のまま `PureQ T2W` を `6.7% → 47.2%` へ改善し、`H=2` Beam MPC 併用では **`BOTH_WORDS 65.7%`, `bothCured 73.1%`, `bothHit 84.3%`** を達成。 | **長期非定常・多語彙下での親 LLM 無構造記憶限界**：`P2`（直近 12 エピソード生ウィンドウ）は 3 語彙タスクで `100.0%` 成立したが、語彙拡張時や希少語彙が 12 話窓外へ流出する環境では機能限界に達する見込み（親母語 3 語もプロンプト保持）。 |
| **親構造化台帳の完全撤廃下での初語創発（Level 3c Exp 2）**：親の比率ヒントを排した `P1` で **`95.6%`**、構造化台帳そのものを撤廃し直近 12 エピソードの生テキストのみを渡した `P2` でも **`100.0% (180/180)`**（`ParseFail 0/10,190`）を達成。 | **本物の連続音声・連続 3D 物理・汎用日本語理解**：音声は離散 one-hot、世界は `5×5` グリッド。初期日本語実験（Stage 4e 監査）でも未知言い回し `OOV_JP` は `44〜50%` に留まりました。 |

---

## 3. 発達マイルストーン全体像

| 段階 | 解いた問い | 規模・環境 | 代表指標（実測値） | 詳細レポート |
| :--- | :--- | :--- | :--- | :--- |
| **前史 + 厳密監査** (`Stage 1–5g`) | `GRU + H=4` 世界モデルで未見組み合わせは汎化するか？初期主張にリークはないか？ | `5×5×3` 離散3D、5シード（固定ルール環境） | `Holdout2` 場所一致 `28.3% vs 14.2% (p=0.0029)`；英語獲得・自然言語理解の誇張を棄却 | [`rigorous_audit_report.md`](docs/rigorous_audit_report.md) |
| **Level 1 (`v1→v5`)** | 行動辞書ゼロ・ゲージ秘匿・直接チャネルゼロで、親子は3色要求言語を共進化できるか？ | `5×5`、色オブジェ撤廃、`Gemma-4` 親、3シード (`2,160ep`) | `Clean Recency-DQN` で **3/3 全シード完全分化**：`1stHit 83.3%`, `cured 82.2%`（対ランダム `+44.4pt`） | [`level1_v5_report.md`](docs/level1_v5_report.md) |
| **Level 2** | 単一ニーズ学習後、2 ニーズ同時欠乏で Zero-Shot 2 ターン動的切替は起きるか？ | `Level 1` 拡張、3シード (`3,672ep`, 偶然 `33.3%`) | Zero-Shot `bothCured 52.8%` (`T2cond 65.3%`)；適応期 **`WM 49.4% vs NoWM 33.9% (p=0.00383)`** | [`level2_multineed_report.md`](docs/level2_multineed_report.md) |
| **Level 3a** | 言語教師なしで、親の発音（2音節36通り）を聞き取り自分の声道で模倣獲得できるか？ | 6 音節・ランダム声道置換、3シード (`2,880ep`, 偶然 `2.78%`) | 想像併用 `94.8%` → **`beta=0` 純粋 Q `47.8% (p<1e-16)`**（`Deaf 2.8%`・`NoWM 2.8%` と二重解離） | [`level3_first_words_report.md`](docs/level3_first_words_report.md) |
| **Level 3b** | 獲得した初語を凍結したまま、複数ニーズ時に 1 ターン目と 2 ターン目で 2 語を連続スイッチできるか？ | Level 3a 最終チェックポイント完全凍結、3シード (`540ep`) | テスト時 WM 想像で **`BOTH_WORDS 46.3%`（偶然 `0.154%`）, `bothCured 67.6%`**（`PureQ 4.6%`, 他 `0.0%`） | [`level3b_spoken_multineed_report.md`](docs/level3b_spoken_multineed_report.md) |
| **Level 3c** | `H=2` Beam MPC＋遅延弱 CQL＋ターン不変表現で OOD 崩壊と親台帳依存（`P0→P1→P2`）をどこまで除けるか？ | `L3a/L3b` 拡張、3シード (`5,400ep` 本実験, `PF 0/10,190`) | `P0` PureQ **`100.0%`**、L3b **`MPC_H2 65.7%` / `PureQ T2W 47.2%`**；**無構造生窓 `P2 100.0%`** | [`level3c_mb_planning_ledger_reduction_report.md`](docs/level3c_mb_planning_ledger_reduction_report.md) |

---

## 4. 主要実験結果ハイライト（Level 1 → Level 3c）

### 4.1 Level 1 (`v3 → v5`)：交絡除去と Clean Recency-DQN による 3/3 全シード完全分化

v3 では壁際の色オブジェに対し記憶なし親（`Cond3`）が 99.6% で反応する事前知識交絡が見つかりましたが、v4 で色オブジェを完全撤廃し、v5 で Pre-social リハーサル中の **`t=0..5` 偽報酬汚染（約 47%）の除去＋短期社会バッファ（`soc_cap=750`）＋Boltzmann 探索** を行った結果、6/6 全実行で 3 色完全分化に到達しました（各 3 シード `42, 1024, 2027` 統合、`ParseFail` 最大 `0.0342%`）。

| 版 | 主な設計変更 | 条件 | 評価 1-drop 初手的中 | 評価 回復率 | 評価 `minNeed` | 全3色 `>=50%` | `Cond1` vs `Cond4 (NoWM)` |
|---|---|---|---:|---:|---:|---:|---|
| **v3** (`201ep`) | 60ep窓台帳＋色オブジェあり（交絡発見版） | `Cond1_WM_Ledger` | 39.8% (後半, `n=201`) | 61.5% (全体) | — | `0 / 6` (L1全体) | 非有意 (`p=0.636`) |
| **v4** (`210ep`) | 色オブジェ完全撤廃＋ステップ漸減＋指数台帳 | `Cond1_WM_Fade` (`n=270`) | **57.8%** (`p<1e-6`) | **55.6%** | 28.9% | `1 / 3` | **+12.6pt (`p=0.00445`)** |
| **v4b** (`240ep`) | 確率漸減 (`p_1drop 0.2→0.8`)＋相互排他台帳 | `Cond1_WM_ProbFade` (`n=180`) | **55.6%** (`p<1e-6`) | **53.9%** | 36.7% | `1 / 3` | **+12.3pt (`p=0.0267`)** |
| **v5 Clean DQN** (`240ep`) | ブロック存在遷移のみの純粋リハーサル＋`soc_cap=750` | **`Cond1_WM_CleanDQN`** (`n=180`) | **83.3%** (`p<1e-6`, `MI=1.073`) | **82.2%** | **71.7%** | **`3 / 3` 全シード!** | +4.4pt (`p=0.346` 非有意) |
| (対照: NoWM) | 同上・世界モデル補助損失なし | **`Cond4_NoWM_CleanDQN`** (`n=180`) | **78.9%** (`p<1e-6`, `MI=0.976`) | **75.6%** | **71.7%** | **`3 / 3` 全シード!** | — |

> [!NOTE]
> **負の知見**：並行検証したオンポリシー Actor-Critic（`level1_v5_actor_critic.py`）は高分散により 3 回の修正パイロットとも崩壊（`MI=0.038〜0.313`）。またクリーン化した単一ニーズ L1（v5）では `NoWM` も `78.9%` に達し、WM の差はより複雑な複数ニーズ環境（Level 2）で再び決定的に開きました。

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

## 5. 前史と厳密自己監査（Stage 1–5g）

Level 1–3 着手前に実施した固定ルール 3D 環境（`5×5×3`）の監査結果の要約です（詳細：[`docs/rigorous_audit_report.md`](docs/rigorous_audit_report.md)）。

- **支持された知見（5 シード・言語教師なし）**：`Stage 3.6` にて、学習済み 7 組は同等（`48.6% vs 48.7%`）ながら、未見 2 組（`Holdout2`）の 2 音目場所一致率で `WM_4step (28.3 ± 5.2%) > Pure_RL (14.2 ± 5.4%)`（`p_welch=0.0029`, `d=2.666`）。`Stage 4e` 追加学習後も未見 2 組保持は `21.2% vs 10.4%`。
- **棄却・訂正された初期主張**：
  - **「英語獲得（Stage 5g）」は非支持**：英語ラベルの貼り替え＋教師あり `loss_echo` 混入であり、3 シード `no_echo vs with_echo` に有意差なし（`p_welch=0.4583`）。
  - **「自然言語理解（Stage 4e）」は 3 クラス文字バイグラム分類**：リーク除去後の `UnseenJP` は `Pure_RL (95.6%) > WM (87.8%)`、未知表現 `OOV_JP` では **`44.4〜50.0%`** へ急落。
  - **「固定ルール自販機問題」**：Stage 2–3.6 は環境辞書が固定でブロックを出す構造だったため、双方学習を検証する **Level 1–3** へ移行しました。
  - **Stage 1.5 不利指標**：`WM_4step` は Object Permanence (`lag=8`) で `68.3% < Pure_RL 85.8%`、段差登り予測 MSE でも `WM_1step` より悪化（`0.2150 vs 0.0288`）。

<details>
<summary>Stage 1–5g 監査済み定量テーブルを展開する</summary>

#### Stage 3.6：6 離散シンボル組み合わせ汎化（5 シード `11,22,33,44,55`, 言語教師なし）

| 指標 | `Pure_RL` (平均±SD) | `WM_4step` (平均±SD) | 差 (`WM - RL`) | `p_welch` | `p_paired` | Cohen's `d` |
|---|---:|---:|---:|---:|---:|---:|
| `train7_exact` | 48.6 ± 3.9% | 48.7 ± 3.1% | +0.1pt | 0.9653 | 0.9600 | 0.028 |
| `holdout2_exact` | 9.9 ± 3.7% | 15.9 ± 4.5% | +6.0pt | 0.0520 | 0.0470 | 1.452 |
| `holdout2_any_order` | 16.9 ± 5.7% | 28.2 ± 7.9% | +11.4pt | 0.0333 | 0.0625 | 1.657 |
| `holdout2_slot1_need` | 61.5 ± 5.8% | 56.7 ± 9.9% | -4.8pt | 0.3833 | 0.4960 | -0.592 |
| **`holdout2_slot2_zone`** | 14.2 ± 5.4% | **28.3 ± 5.2%** | **+14.1pt** | **0.0029** | **0.0389** | **2.666** |
| `holdout2_stutter_rate` | 37.6 ± 11.0% | 34.8 ± 4.3% | -2.8pt | 0.6183 | 0.6631 | -0.335 |
| `muted_holdout2_exact` | 3.6 ± 1.5% | 8.3 ± 3.1% | +4.7pt | 0.0239 | 0.0209 | 1.925 |

#### Stage 4e リーク除去版（Train-Only 56 文字・座標なしライブ対話）

| モデル (`seed=42, 700u`) | `SeenJP` | `UnseenJP` | **`OOV_JP`** | `MutedParent` | Cross-Corpus `t0_Probe` (`u=0 → 最終`, shuf) | Stage 3.6 保持 (`Tr7 / Ho2 / any`) |
|---|---:|---:|---:|---:|---|---|
| `Pure_RL_4eClean` | **100.0%** | **95.6%** | 44.4% | 32.2% | `70.8% → 95.8%` (`shuf 32.7%`) | `57.7% / 10.4% / 17.5%` |
| `WM_4step_4eClean` | 99.4% | 87.8% | **50.0%** | 34.4% | `62.5% → 91.7%` (`shuf 34.3%`) | **`63.8% / 21.2% / 46.2%`** |

- ライブ対話（`WM_4step_4eClean` ↔ `Gemma-4-E4B-it`）：`Parent→Baby 8/9 (88.9%)`, `Baby→Parent`（座標なし）`12/18 (66.7%)`, Holdout `3/4 (75.0%)`。

#### Stage 5g `loss_echo` アブレーション（`WM_4step`, 3 シード `11,22,33`）

| 指標 | `no_echo` (`echo=0`) | `with_echo` (`echo=0.25`) | 差 (`with - no`) | `p_welch` |
|---|---:|---:|---:|---:|
| `train7` | 50.83 ± 1.88% | 56.87 ± 1.96% | +6.03pt | 0.0183 |
| **`holdout2_exact`** | 13.90 ± 0.72% | 18.53 ± 8.80% | +4.63pt | **0.4583（有意差なし）** |
| `holdout2_any_order` | 26.03 ± 1.19% | 23.60 ± 9.20% | -2.43pt | 0.6928 |

</details>

---

## 6. 率直な限界と今後の課題

1. **L3b 2語連続対話におけるシード分散と反復エラー**：Level 3c で平均 `BOTH_WORDS` は `65.7%`（`PureQ` の Turn 2 も `6.7% → 47.2%`）まで改善しましたが、`seed=42` で Turn 1 と同じ語を繰り返す `switched=False` 例や、`seed=1024` で `MPC_H2 (63.9%) < PureQ (72.2%)` とモデル予測誤差が足を引っ張るケースが残っています。
2. **無構造親メモリ（`P2` 12 エピソード窓）と親母語保持の限界**：3 語彙（2 音節固定枠）の範囲では `P2` でも `100.0%`・`ParseFail 0/10,190` で成立しましたが、12 話窓外へ稀少語彙が流出する多語彙・長期非定常タスクでは記憶限界に達します。また親側の母語 3 語保持自体は依然として残っています。
3. **離散・固定枠の音韻と「対象物 × 行為」構成タスクへの未到達**：音声は 6 音節 one-hot・2 スロット固定長・3 語の名詞的ラベルのみであり、対象物×行為の組み合わせ・動詞や修飾語・連続音声波形はまだ扱っていません（次期 Track 2 で設計予定）。
4. **トイ環境と単一動機の制約**：空間は `5×5` / `5×5×3` の離散グリッドで、動機も生存ゲージ回復のみです（Stage 1.5 の Object Permanence や段差登り MSE にも課題あり）。遊び・道具操作による自発的語彙拡張は未実装です。
5. **Stage 1.5 単一シード warm-start 依存**：初期 Stage 3.6 / 5g は単一シード `42` の Stage 1.5 チェックポイントから warm-start しています（Level 1–3c は全シード独立ゼロ初期化で検証済み）。

---

## 7. ドキュメント案内（おすすめ読順）

| 読む順 | ファイル | 内容 |
| :---: | :--- | :--- |
| 1 | [`docs/level1_v5_report.md`](docs/level1_v5_report.md) | ゼロ辞書・色オブジェ撤廃・Clean Recency-DQN による 3/3 全シード3色完全分化（83.3%） |
| 2 | [`docs/level2_multineed_report.md`](docs/level2_multineed_report.md) | 複数ニーズ同時欠乏 Zero-Shot 2 ターン対話と世界モデル優位性（`p=0.00383`） |
| 3 | [`docs/level3_first_words_report.md`](docs/level3_first_words_report.md) | 聴覚音素受容＋世界モデル発声想像による 2 音節初語創発と二重解離 |
| 4 | [`docs/level3b_spoken_multineed_report.md`](docs/level3b_spoken_multineed_report.md) | 完全凍結 Zero-Shot 複数ニーズ 2 語連続対話とテスト時 WM 想像の効果 |
| 5 | [`docs/level3c_mb_planning_ledger_reduction_report.md`](docs/level3c_mb_planning_ledger_reduction_report.md) | 遅延弱 CQL・`H=2` Beam MPC による OOD 改善（L3a `100%` / L3b `65.7%`）および親台帳削減 `P0→P2` |
| 参考 | [`docs/rigorous_audit_report.md`](docs/rigorous_audit_report.md) | Stage 1–5g 初期版実験の厳密監査・リーク除去・主張訂正レポート |
| 参考 | [`docs/level1_v3_multiseed_report.md`](docs/level1_v3_multiseed_report.md) / [`docs/level1_v4_report.md`](docs/level1_v4_report.md) / [`docs/level1_v4b_report.md`](docs/level1_v4b_report.md) | v3 交絡発見から v4 / v4b 漸減改良までの検証経緯 |

---

## 8. クイックスタート・再現方法

### 必要な環境
- Python 3.11+、PyTorch（CUDA 推奨）、NumPy、SciPy（[`requirements.txt`](requirements.txt)）
- ライブ親 LLM 実験を回す場合：ローカルの `llama-server.exe` と `Gemma-4-E4B-it-Q4_K_M.gguf`（VRAM ~3.4 GB 使用）
  > **環境パスの注記**：一部スクリプトは著者環境（`D:/voxel_baby_exp` への `sys.path.insert` / `OUT_DIR` / `llama-server.exe` パス）を参照しています。別環境で直接実行する場合は、各スクリプト冒頭のパス定義をリポジトリ内の `scripts/` とローカルモデル配置先に合わせて調整してください。

### Step 1：ユニットテスト（CPU のみ・数秒・LLM 不要）

ゲージ非漏洩、Deaf 聴覚遮断、データリーク非存在をすぐ確認できます。

```bash
pip install -r requirements.txt

python scripts/test_audit_fixes.py
python scripts/test_level1_v5_clean_dqn.py
python scripts/test_level2_multineed_dialog.py
python scripts/test_level3_phoneme_first_words.py
python scripts/test_level3b_spoken_multineed_eval.py
python scripts/test_level3c_world_and_parents.py
python scripts/test_level3c_latent_planner.py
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

# 前史：Stage 1–5g 厳密監査パイプライン
python scripts/rigorous_audit.py --phase stage36_multiseed
python scripts/rigorous_audit.py --phase stage4e_clean
python scripts/rigorous_audit.py --phase stage5g_echo_ablation
```

---

## 9. ディレクトリ構成 & License

```text
.
├── scripts/        # Stage 1-5g / 厳密監査 / Level 1(v1-v5) / Level 2 / Level 3a・3b・3c ＋ 各ユニットテスト
├── results/        # 各実験の生 JSON 集計結果と実行ログ（*.pt チェックポイントは .gitignore 除外）
├── docs/           # 監査レポートおよび Level 1–3c の詳細分析レポート（日本語）
├── requirements.txt
└── LICENSE         # MIT License
```
