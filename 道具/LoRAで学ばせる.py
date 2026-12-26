# mlx_lm.lora を、考える機能（thinking）を切った形で動かす
#
# mlx-lm の道具は、何も指定しないと文の頭に「考える」印（<|think|>）を入れる。
# 判定させて測る.py は考える機能を切って測るので、学ぶ時も切らないと文の形がずれる。
# ここで道具の既定を「切る」に変えてから、mlx_lm.lora をそのまま動かす。
#
# 使い方：python 道具/LoRAで学ばせる.py --train --data データ/学習用 --adapter-path 結果/…/adapters ...
#        （後ろの引数は mlx_lm.lora と同じ）
import os, sys
from pathlib import Path
import mlx_lm.tokenizer_utils as 係

係.TokenizerWrapper.has_thinking = property(lambda self: False)

# 答えの後ろの改行も外す。文の形は「…<|turn>model\n1<turn|>\n」で、最後の改行は答えを出す時には
# 生まれない（<turn|> で止まる）。学ぶ前のモデルでこの改行の損失は 9〜11 あり（2026-12-15 に 4 文で測った。
# 答えの 0 と 1 は 0〜3）、損失の数のほとんどが改行の分になって、0 と 1 を学べているかが見えなくなるため。
from mlx_lm.tuner import datasets as 係2
_元の処理 = 係2.CompletionsDataset.process
def _改行を外す(self, d):
    語, 始め = _元の処理(self, d)
    if len(語) > 始め + 1 and self.tokenizer.decode(語[-1:]) == "\n":
        語 = 語[:-1]
    return 語, 始め
係2.CompletionsDataset.process = _改行を外す

# mlx-lm 0.32.2 の損失は、文の長さ L に対して「steps <= L」で数えるので、文の後ろの <pad> を当てる 1 語まで損失に入る
# （2026-12-15 に確かめた：答えが「1 <turn|>」の 2 語の文で、数えた語が 1 文あたり 3 語、最後が <pad>。学ぶ前の損失 11.6 の
# ほとんどがこの <pad> の分だった）。「steps < L」に直して、答えの数字と <turn|> だけを数える。
# train() と evaluate() は損失の関数を引数の既定値として持っているので、関数の中身（__code__）を差し替える。
from mlx_lm.tuner import trainer as 係3
def _直した損失(model, batch, lengths):
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    logits = model(inputs)
    steps = mx.arange(1, targets.shape[1] + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
    ce = nn.losses.cross_entropy(logits, targets) * mask
    ntoks = mask.sum()
    ce = ce.astype(mx.float32).sum() / ntoks
    return ce, ntoks
係3.default_loss.__code__ = _直した損失.__code__

from mlx_lm import lora

# 途中で止めても続きから学べるようにする（2026-12-22）。mlx-lm の --resume-adapter-file は重みしか読まず、最適化の状態（Adam の m と v）と
# 文の順番が最初に戻るので、止めずに回した時と結果が変わる。--steps-per-report の回数ごとに、重み・最適化の状態・乱数の状態を
# <adapter-path>/途中.safetensors に残し、あれば自動でそこから続ける。学び終わったら消して、学び終わった.txt を置く。
# 止めずに回した時と重みが同じになるのは 道具/途中から続けるの試し.sh で確かめる。
# 文の順番が 2 周目以降に入った所での再開は、乱数の順番が変わるので同じにならない（ここでは 1 周しか回さない）
import json
import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
_元の学習, _元の並べ方 = 係3.train, 係3.iterate_batches


def _続けられる学習(model, args, optimizer, train_dataset, val_dataset=None, training_callback=None):
    所 = Path(args.adapter_file).parent
    途中, 仮 = 所 / "途中.safetensors", 所 / "書きかけ.safetensors"
    始めの乱数, 済んだ, 続きの乱数 = np.random.get_state(), 0, None

    def 字に(r):
        return json.dumps([r[0], r[1].tolist(), *r[2:]])

    def 乱数に(t):
        r = json.loads(t)
        return (r[0], np.array(r[1], dtype=np.uint32), *r[2:])

    if 途中.exists():
        重み, 札 = mx.load(str(途中), return_metadata=True)
        済んだ = int(札["済んだ回数"])
        始めの乱数, 続きの乱数 = 乱数に(札["始めの乱数"]), 乱数に(札["今の乱数"])
        model.load_weights([(k[3:], v) for k, v in 重み.items() if k.startswith("重み/")], strict=False)
        optimizer.state = tree_unflatten([(k[3:], v) for k, v in 重み.items() if k.startswith("最適/")])
        print(f"途中から続ける：{済んだ} 回まで済んでいる", flush=True)

    def 並べ方(dataset, batch_size, max_seq_length, loop=False, **k):
        if loop and 済んだ:
            np.random.set_state(始めの乱数)
        組 = _元の並べ方(dataset=dataset, batch_size=batch_size, max_seq_length=max_seq_length, loop=loop, **k)
        if loop and 済んだ:
            for _ in range(済んだ):
                next(組)
            np.random.set_state(続きの乱数)
        return 組

    class 残す係(係3.TrainingCallback):
        def on_train_loss_report(self, 情報):
            if training_callback is not None:
                training_callback.on_train_loss_report(情報)
            物 = {"重み/" + k: v for k, v in tree_flatten(model.trainable_parameters())}
            物.update({"最適/" + k: v for k, v in tree_flatten(optimizer.state)})
            mx.save_safetensors(str(仮), 物, metadata={"済んだ回数": str(情報["iteration"]), "始めの乱数": 字に(始めの乱数),
                                                     "今の乱数": 字に(np.random.get_state())})
            os.replace(仮, 途中)      # 書いている途中で止められても、前の控えが残る
            print(f"控えた：{情報['iteration']} 回、メモリの最大 {情報['peak_memory']:.1f}GB", flush=True)

        def on_val_loss_report(self, 情報):
            if training_callback is not None:
                training_callback.on_val_loss_report(情報)

    # 回数の数え始めだけを続きの番号にする（trainer の中の range(1, iters + 1) に効く。ほかの range はそのまま）
    係3.range = lambda *a: range(済んだ + 1, args.iters + 1) if a == (1, args.iters + 1) else range(*a)
    try:
        _元の学習(model=model, args=args, optimizer=optimizer, train_dataset=train_dataset, val_dataset=val_dataset,
               loss=係3.default_loss, iterate_batches=並べ方, training_callback=残す係())
    finally:
        del 係3.range
    (所 / "学び終わった.txt").write_text(f"{args.iters} 回\n")
    途中.unlink(missing_ok=True)


lora.train = _続けられる学習

if "--model" not in sys.argv:
    sys.argv += ["--model", os.environ.get("GEMMA4_E4B", str(Path.home() / "local-ai/models/gemma-4-e4b-it-4bit"))]
lora.main()
