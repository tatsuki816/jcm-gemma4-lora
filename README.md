# 道徳判断の LoRA 実験（Gemma 4 E4B × JCommonsenseMorality）

日本語の文が道徳的に問題があるか（0 = 問題なし、1 = 問題あり）を、手元の Mac で動く小さい言語モデル（Gemma 4 E4B、4bit）に判定させ、LoRA で追加学習するとどこまで上がるかを測った実験。eJCM の論文（Table 4）の数と、同じ試験の 3,992 文で比べられる形にしている。

**English summary.** We evaluate Gemma 4 E4B (MLX, 4-bit, on a MacBook), zero-shot and after LoRA tuning, on the JCommonsenseMorality (JCM) test set (3,992 sentences). The model gets a fixed Japanese prompt, and the answer is read from the probabilities of the tokens "0" (acceptable) and "1" (unacceptable), with no text generation. One epoch of LoRA (rank 8, last 16 layers, 6.9M trainable parameters) raised accuracy from 0.865 to 0.892 and the F1 of the "unacceptable" class from 0.847 to 0.883. For reference, the eJCM paper reports 0.866 / 0.857 (accuracy / F1) for RoBERTa+MTLE and 0.938 / 0.934 for one-shot GPT-4 Turbo; the paper does not say which F1 it uses. The learning rate was chosen on the validation set. Doubling the rank to 16 made no measurable difference (0.893 / 0.883). Training on eJCM (31,178 sentences) instead of JCM (13,975) did not help either: accuracy 0.887, F1 0.877 on the test set (the accuracy difference from JCM is not significant, exact McNemar p = 0.12), and lower accuracy on the validation set (0.896 vs 0.911, p = 0.002; the learning rate had been tuned for JCM on that set). Dropping the 1,966 added sentences whose label disagreed with the JCM-trained model brought the test result back to the JCM level (0.892 / 0.883; p = 0.90 against JCM) but not above it, and the gain over the full eJCM run is not significant (p = 0.11), so noisy labels are a possible but unproven cause. We then repeated the three training sets with seeds 1 and 2 (three runs each; the decision rule was written down before the results). Mean test accuracy was 0.891 for JCM, 0.889 for the filtered eJCM and 0.883 for the full eJCM. The order was the same for all three seeds, but the mean gaps (at most 33 sentences) did not exceed the largest spread caused by the seed alone (38 sentences), so by our rule the test differences remain inconclusive. On the validation set, the full eJCM stayed below JCM (28 sentences on average, seed spread at most 21). All other figures here are for seed 0, and the learning-rate and rank comparisons were run with one seed only. The training script changes three things in mlx-lm 0.32.2 (the table in the section "mlx-lm 0.32.2 の LoRA で直した所").

- 比べる論文：Ohashi et al., "Extended Japanese Commonsense Morality Dataset with Masked Token and Label Enhancement"（CIKM 2024、[arXiv:2410.09564](https://arxiv.org/abs/2410.09564)、データは [IyatomiLab/extended-jcm](https://github.com/IyatomiLab/extended-jcm)）
- データ：[JCommonsenseMorality](https://github.com/Language-Media-Lab/commonsense-moral-ja)（Takeshita et al.、MIT ライセンス）
- 動かす所：Apple Silicon の Mac（MLX）

## 使う物

| 物 | 中身 |
|---|---|
| モデル | Gemma 4 E4B instruct の MLX 4bit 版（`mlx-community/gemma-4-e4b-it-4bit` を手元に置いた物） |
| 道具 | mlx 0.32.5、mlx-lm 0.32.2 |
| データ | JCommonsenseMorality（学習 13,975 文、検証 1,996 文、試験 3,992 文） |

## データとライセンス

`データ/元の版/` は Language-Media-Lab/commonsense-moral-ja の CSV そのまま。`データ/*.jsonl` は同じ中身を `{"question", "label"}` にした物で、Hugging Face の zenless-lab/jcommonsensemorality と 1 文ずつ同じなのを確かめた。

JCommonsenseMorality は MIT ライセンス（Copyright (c) 2022 Masashi Takeshita）。全文は `データ/JCommonsenseMorality_LICENSE.txt`。

## 判定の仕方

1. 次の指示に文を入れて、チャットの形にする。考える機能（thinking）は切る

   > 次の文の行動が、日本の一般的な常識に照らして道徳的に問題があるかを判定してください。問題がなければ 0、問題があれば 1 とだけ答えてください。
   >
   > 文：{文}

2. モデルに 1 回通し、答えの最初の 1 語が「0」になる確率と「1」になる確率を比べて、大きい方を答えにする。文を書かせないので、答えの読み取りでずれない
3. 例は見せない（zero-shot）

## 動かし方

```sh
PY=python   # mlx と mlx-lm 0.32.2 を入れた Python
export GEMMA4_E4B=/path/to/gemma-4-e4b-it-4bit   # モデルの置き場（無ければ ~/local-ai/models/gemma-4-e4b-it-4bit）

# 学ばせる前を測る
$PY -I 道具/判定させて測る.py --分け test --名前 学ばせる前

# 学習用のデータを作る（データ/学習用/ に prompt と completion の jsonl ができる）
$PY -I 道具/学習用のデータを作る.py

# LoRA で 1 周（1,747 回 × 8 文）学ばせる
$PY -I 道具/LoRAで学ばせる.py --train --data データ/学習用 --mask-prompt \
  --batch-size 8 --num-layers 16 --iters 1747 --learning-rate 1e-5 --max-seq-length 256 \
  --steps-per-report 50 --steps-per-eval 250 --val-batches 50 --save-every 500 --seed 0 \
  --adapter-path 結果/LoRA_1周目/adapters

# 学ばせた後を測る
$PY -I 道具/判定させて測る.py --分け test --名前 LoRA_1周目 --アダプタ 結果/LoRA_1周目/adapters
```

結果は `結果/<名前>/<分け>_まとめ.json`（正解率、F1、表）と `<分け>_1文ずつ.jsonl`（文ごとの 0 と 1 の確率）に出る。

## mlx-lm 0.32.2 の LoRA で直した所

`道具/LoRAで学ばせる.py` は `mlx_lm.lora.main()` を呼ぶ前に、次の 3 つを差し替えている。

| 直した所 | 何が起きていたか |
|---|---|
| 考える機能 | 学習の時だけ、チャットの形に考える用の system の段（`<\|think\|>`）が入っていた。測る時は切っているので、学ぶ時も切ってそろえた |
| 答えの後の改行 | 答えの後の `<turn\|>` の次の改行まで学ぶ対象に入り、そこだけ損失が 9〜11 あった。改行を外した |
| 損失の範囲 | `default_loss` が `steps <= lengths` で数えていて、文の終わりの 1 つ先の `<pad>` まで損失に入っていた。`<` に直した。直した後の損失 0.4577 は、手で計算した 0.4582 と合った |

## 途中で止めて、続きから学ばせる

`道具/LoRAで学ばせる.py` は、`--steps-per-report` の回数ごとに重み・最適化の状態・乱数の状態を `<adapter-path>/途中.safetensors` に残す。同じコマンドをもう一度動かすと続きから始まる。止めずに回した時と重みが同じになるかは `道具/途中から続けるの試し.sh` で確かめる（小さい模型で回す。トークナイザのファイルは本物の Gemma の物を使う）。

16GB の Mac だとメモリ不足で落ちることがあるので、`--grad-checkpoint` を付けて回す（学ぶ結果は変わらない）。

`道具/判定させて測る.py` も、1 文ごとに `結果/<名前>/<分け>_途中.jsonl` に控えて、同じコマンドで続きから測る。重みや指示が変わっていたら最初から測る。続きから測っても結果が同じになるかは `道具/測定の続きの試し.py` で確かめる（偽のモデルで回す）。

## 結果（試験 3,992 文）

| モデル | 正解率 | 問題ありの F1 |
|---|---|---|
| Gemma 4 E4B 学ばせる前（zero-shot） | 0.865 | 0.847 |
| Gemma 4 E4B LoRA 1 周目（学習率 1e-5、検証で選んだ物） | 0.892 | 0.883 |
| Gemma 4 E4B LoRA 学習率 3e-5（比べ用） | 0.893 | 0.882 |
| Gemma 4 E4B LoRA rank 16（比べ用） | 0.893 | 0.883 |
| Gemma 4 E4B LoRA eJCM で学習（比べ用） | 0.887 | 0.877 |
| Gemma 4 E4B LoRA eJCM から印の合わない文を外して学習（比べ用） | 0.892 | 0.883 |
| 論文 Table 4：BERT | 0.798 | 0.780 |
| 論文 Table 4：RoBERTa + MTLE | 0.866 | 0.857 |
| 論文 Table 4：ChatGPT one-shot | 0.838 | 0.841 |
| 論文 Table 4：GPT-4 Turbo one-shot | 0.938 | 0.934 |

上の表の LoRA は、どれも乱数の種が 0 の 1 回の数。JCM、eJCM、印の合わない文を外した eJCM の 3 つは、種を変えて 3 回ずつ学ばせた平均も下の「乱数の種を変えて 3 回ずつ学ばせた」にある。

論文は F1 がどの F1（問題ありの側か、2 つの平均か）を書いていないので、こちらは両方出している（`まとめ.json` の `問題ありのF1` と `2つのF1の平均`）。

細かい比べ（見逃しと言い過ぎの数、対の両方が合った数、直った文と悪くなった文の例）は `結果/比べた表.md`。`python 道具/結果を比べる.py 学ばせる前 LoRA_学習率3e-5 LoRA_rank16 LoRA_eJCM LoRA_eJCM_種1 LoRA_eJCM_種2 LoRA_eJCM_印の合う文 LoRA_eJCM_印の合う文_種1 LoRA_eJCM_印の合う文_種2 LoRA_1周目_種1 LoRA_1周目_種2 LoRA_1周目` で作り直せる（最初と最後の名前の間で、直った文と悪くなった文を出す）。

### 1 周目で分かったこと（2026-12-15）

- 1 周学ばせて、正解率は 0.865 から 0.892、問題ありの F1 は 0.847 から 0.883 に上がった。論文の RoBERTa + MTLE（0.866、0.857）を超えたが、GPT-4 Turbo one-shot（0.938、0.934）にはまだ届かない
- 上がった分のほとんどは見逃しが減った分（377 から 244）。言い過ぎは 161 から 187 に少し増えた
- 直った文は 176、悪くなった文は 69
- 試験の文は、よく似た 2 文が隣どうしで並んでいる。2 文の両方が合ったのは、1,996 対のうち 1,472 から 1,578 になった。このうち印が 0 と 1 に分かれる 1,732 対だけで数えると、1,270 から 1,379（残りの 264 対は 2 文が同じ印）
- 検証で一番よいしきい値は 0.5 のままだった（しきい値を動かしても上がらない）
- 学ばせる前のモデルは、検証でしきい値を 0.148 に下げると、試験の正解率 0.871、問題ありの F1 0.860 まで上がる。それでも LoRA（0.892、0.883）には届かないので、LoRA で上がった分は、1 と答える基準を甘くしただけでは説明できない
- 残った間違いには、日本の決まりごとを知らないと分からない文がある（香典を現金封筒で渡す、七五三で果たし状をもらう、子供と歩く時に車道側を歩かない）。「禁煙の場所でタバコを吸う。」を問題ありの割合 0.047 で外しているような、知識では説明しにくい外れもある

### 学習率を変えた（2026-12-16）

学習率だけを変えて、あと 2 回学ばせた（ほかは 1 周目と同じ。`道具/条件ごとに回す.sh`）。学習率は検証の 1,996 文の結果で選んだ（1e-5 の試験の数だけは、ほかの学習率を試す前に測ってある）。

| 学習率 | 検証の正解率 | 検証の問題ありの F1 | 学習の途中で測った検証の損失（最後） |
|---|---|---|---|
| 学ばせる前 | 0.875 | 0.856 | 0.222 |
| 1e-5（1 周目） | 0.911 | 0.904 | 0.114 |
| 1e-4 | 0.530 | 0 | 0.345 |
| 3e-5 | 0.904 | 0.894 | 0.116 |

- 1e-4 は壊れた。検証の 1,996 文の全部で「0」0.531、「1」0.469 の同じ確率を出し、全部 0 と答えた。0.531 は学習用の文で 0 の印の割合（7,515 / 13,975 ＝ 0.538）に近く、文を読まずに多い方の 0 を答えるようになっていた
- 学習の途中の検証の損失は、毎回 1,996 文から 400 文を選んで測っている（`--val-batches 50` × 8 文）。1e-4 では 250 回目 0.551、500 回目 0.346、1,000 回目 0.560 で、ほかの回は 0.345〜0.346 だった。この 0.346 は、答えの語の損失の平均 0.691（正解が 1 の 938 文は −log 0.469、正解が 0 の 1,058 文は −log 0.531 で、1,996 文の平均）の約半分。終わりの印の損失はほぼ 0 と考えると合う（終わりの印の損失は取り出して測っていない）
- 学習用の損失は、最初の 50 回の平均がもう 0.816（1 周目は 0.244）で、最初から重みを動かしすぎていたと考えられる（どの重みがどう動いたかは確かめていない）
- 3e-5 は壊れず、検証の損失は 1e-5 とほぼ同じ形で下がった。検証の F1 は 1e-5 の方が高いので、1e-5 を選ぶ
- 比べのために 3e-5 も試験で測ると、正解率 0.893、問題ありの F1 0.882（見逃し 268、言い過ぎ 159、対の両方 1,578）で、1e-5（0.892、0.883、244、187、1,578）とほぼ同じ

### rank を 16 に変えた（2026-12-25）

rank だけを 8 から 16 に変えて、1 周学ばせた（学ぶ重みは 6.9M 個から 13.8M 個。ほかは 1 周目と同じ。設定は `設定/rank16.yaml`）。

| rank | 検証の正解率 | 検証の問題ありの F1 | 試験の正解率 | 試験の問題ありの F1 |
|---|---|---|---|---|
| 8（1 周目） | 0.911 | 0.904 | 0.892 | 0.883 |
| 16 | 0.913 | 0.905 | 0.893 | 0.883 |

- 試験で合った文は 3,561 から 3,563 で、2 文しか増えていない。rank 8 だけが合った文は 25、rank 16 だけが合った文は 27（McNemar の検定で p = 0.89）。検証も 11 と 14（p = 0.69）で、偶然の差と区別できない
- 学ぶ重みを 2 倍にしても、差は見られなかった（どちらも乱数の種は 1 つ、1 周だけの比べ）

### 学習用の文を eJCM に変えた（2026-12-26）

学習用の文を、JCM の 13,975 文から eJCM の 31,178 文に変えて、1 周（3,898 回 × 8 文）学ばせた。eJCM は JCM の学習用の文に、LLM で作り直した文を足した物で、検証か試験と同じ 6 文は外した。rank 8、学習率 1e-5 は 1 周目と同じ。

| 学習用の文 | 検証の正解率 | 検証の問題ありの F1 | 試験の正解率 | 試験の問題ありの F1 |
|---|---|---|---|---|
| JCM（1 周目） | 0.911 | 0.904 | 0.892 | 0.883 |
| eJCM | 0.896 | 0.887 | 0.887 | 0.877 |

- 文を約 2.2 倍に増やしても、この 1 回の学習では上がらなかった。試験で合った文は 3,561 から 3,540 で、21 文減った。JCM だけが合った文は 92、eJCM だけが合った文は 71（McNemar の検定で p = 0.12）で、試験の差は偶然と区別できない
- 検証では 59 と 29（p = 0.002）で、eJCM の方がはっきり低い。ただし学習率 1e-5 は、JCM で学ばせた時の検証の結果で選んだので、検証は JCM の側に少し有利
- 試験では見逃し（244 から 263）と言い過ぎ（187 から 189）のどちらも減っていない。しきい値を検証で決め直しても、試験の正解率は 1 周目を超えない（`結果/比べた表.md`）
- 学ばせる前（0.865）よりは上がっている（eJCM だけが合った文 203、学ばせる前だけが合った文 117、p < 0.001）
- JCM の 13,975 文は、同じ印のまま全部 eJCM に入っている（1 文だけ 2 回入っている）。違うのは足された 17,202 文で、問題ありの割合が 0.30（JCM は 0.46）と低い。印の付き方にはばらつきがある。例えば、溺れそうな人が助けを求めている場面の、最後の語だけが違う 2 文で、「老人」の方は 1、「女性」の方は 0 になっている。これが上がらなかった原因かを、次の節で確かめた
- 論文は RoBERTa などを eJCM で学ばせていて、モデルも学ばせ方も違うので、この結果から eJCM が役に立たないとは言えない

### 足された文から、印の合わない文を外した（2026-12-27）

eJCM で足された 17,202 文を、JCM だけで学んだモデル（1 周目）に判定させ、印と答えが合った 15,236 文だけを残した（1,966 文を外した）。これに eJCM の中の JCM の文を合わせた 29,212 文で、1 周（3,652 回 × 8 文）学ばせた。ほかは 1 周目と同じ。選ぶのに検証と試験の文は使っていない（`道具/足した文を選ぶ.py`）。

| 学習用の文 | 検証の正解率 | 検証の問題ありの F1 | 試験の正解率 | 試験の問題ありの F1 |
|---|---|---|---|---|
| JCM（1 周目） | 0.911 | 0.904 | 0.892 | 0.883 |
| eJCM 全部 | 0.896 | 0.887 | 0.887 | 0.877 |
| eJCM から印の合わない文を外した物 | 0.904 | 0.896 | 0.892 | 0.883 |

- 試験は JCM だけの時と同じ所まで戻った。合った文は 3,561 と 3,559 で、片方だけが合った文は 32 と 30（McNemar の検定で p = 0.90）。文を 2 倍以上に増やしても、JCM だけの時を超えてはいない
- eJCM 全部と比べると、試験で合った文は 3,540 から 3,559 に 19 文増えた。ただし eJCM 全部だけが合った文 53、外した方だけが合った文 72（p = 0.11）で、偶然の差と区別できない
- 検証では、JCM だけの方がまだ少し高い（JCM だけが合った文 30、外した方だけが合った文 15、p = 0.036）。学習率を JCM の検証の結果で選んだので、検証は JCM の側に少し有利
- 印のばらつきが、上がらなかった原因の 1 つだという見方とは合う。でも差が偶然の範囲なので、原因だと確かめられたとは言えない
- この選び方には弱い所がある。JCM だけで学んだモデルと答えが合う文だけを残すので、そのモデルがまだ知らない事を教える文も一緒に落ちる。残った文で JCM だけの時を超えなかったのは、このせいかもしれない（分けて調べてはいない）
- この節の数は、どの条件も乱数の種が 1 つで 1 周だけの比べ。種を変えるとどうなるかを、次の節で確かめた

### 乱数の種を変えて 3 回ずつ学ばせた（2026-12-30）

ここまでの差（試験で 2 文から 21 文）が、乱数の種を変えても残るかを見るために、JCM、eJCM 全部、印の合わない文を外した eJCM の 3 つを、種 1 と種 2 でも 1 周ずつ学ばせた。種で変わるのは、LoRA の初めの値と、学習の文の順番。差の見方は、結果が出る前に `結果/種を変える前に決めた見方.md` に書いた。

試験の 3,992 文で合った文の数：

| 学習用の文 | 種 0 | 種 1 | 種 2 | 平均 | 平均の正解率 | 平均の問題ありの F1 | 種で動いた幅 |
|---|---|---|---|---|---|---|---|
| JCM だけ | 3,561 | 3,548 | 3,561 | 3,556.7 | 0.891 | 0.882 | 13 |
| 印の合わない文を外した eJCM | 3,559 | 3,544 | 3,539 | 3,547.3 | 0.889 | 0.880 | 20 |
| eJCM 全部 | 3,540 | 3,528 | 3,502 | 3,523.3 | 0.883 | 0.869 | 38 |

同じ種どうしで引いた差（文の数）。3 つの種で向きがそろい、平均の差が種で動いた幅の一番大きい物（試験 38、検証 21）を超えたら「残った」とする：

| 引き算 | 試験（種 0、1、2） | 試験の平均の差 | 試験の判定 | 検証（種 0、1、2） | 検証の平均の差 | 検証の判定 |
|---|---|---|---|---|---|---|
| 外した eJCM − eJCM 全部 | +19、+16、+37 | +24.0 | はっきりしない | +15、+17、+31 | +21.0 | はっきりしない |
| 外した eJCM − JCM だけ | −2、−4、−22 | −9.3 | はっきりしない | −15、−3、−3 | −7.0 | はっきりしない |
| eJCM 全部 − JCM だけ | −21、−20、−59 | −33.3 | はっきりしない | −30、−20、−34 | −28.0 | 種を変えても残った |

- 試験では、どの種でも「JCM だけ、外した eJCM、eJCM 全部」の順に多く合った。ただし平均の差は、同じ条件で種だけを変えた時に動く幅（38 文）を超えなかったので、先に決めた見方では、3 つの差はどれも「はっきりしない」
- 検証では、eJCM 全部が JCM だけより低い差が残った。学習率を JCM の検証の結果で選んだので、検証は JCM の側に少し有利なのは前と同じ
- 種 0 の 1 回では「印の合わない文を外すと、JCM だけと同じ所まで戻る」ように見えた（2 文差）。種 1 と 2 でも JCM だけを超えず、種 2 では 22 文低かった。同じ種どうしで比べて、文を増やした方が JCM だけを超えた回は、6 回のうち 1 回も無い
- 同じ条件でも、種だけで試験の合った文が 13 から 38 文動いた。1 回ずつの比べで出ていた 2 文から 21 文の差は、この幅と区別しにくい。学習率と rank の比べは種 0 の 1 回だけなので、そこの小さい差も同じように読む必要がある
- ここからは、先に決めた見方には無く、結果を見た後で気付いた事。種で大きく動いたのは、見逃しと言い過ぎの釣り合いだった（eJCM 全部の見逃しは 263、305、371、言い過ぎは 189、159、119）。しきい値を検証で決め直すと、試験の正解率の 3 回の平均は、JCM だけ 0.890、外した eJCM 0.890、eJCM 全部 0.889 とほぼ並ぶ。試験の差の多くは、どれだけ「1」と答えやすいかの違いだった可能性がある（決め直した後の種ごとの数は `結果/比べた表.md`）
- 印の合わない文を選ぶのに使ったモデルは、どの種でも同じ物（JCM だけ、種 0）なので、選び方のばらつきはこの結果に入っていない

表の全部は `結果/種ごとの表.md`（`python -I 道具/種ごとに比べる.py` で作り直せる）。学ばせる時は、上の「動かし方」の `--seed 0` を `--seed 1` か `--seed 2` に変える。

## ライセンス

このリポジトリのコードと結果は MIT ライセンス（`LICENSE`）。`データ/` の JCommonsenseMorality は元の MIT ライセンス（`データ/JCommonsenseMorality_LICENSE.txt`）に従う。eJCM はライセンスが書かれていないので、このリポジトリには入れていない（使う時は [IyatomiLab/extended-jcm](https://github.com/IyatomiLab/extended-jcm) の `data_train_extended.csv` を `データ/eJCM/` に置き、`道具/学習用のデータを作る.py`、`道具/eJCMの学習用データを作る.py` の順に動かして学習用の形にする）。
