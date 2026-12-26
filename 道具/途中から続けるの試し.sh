#!/bin/bash
# 「止めずに回した時」と「何回も止めて続きから回した時」で、学んだ重みが同じになるかを確かめる。
# 切れ切れの方は、本番と同じ --grad-checkpoint（メモリを減らす）を付けて回し、付けない通しと同じになるかも一緒に見る（2026-12-23）
# 本物のモデルは使わない（形だけ同じ流れの、とても小さい模型を作って回す。メモリは 1GB ほど）
set -e
cd "$(dirname "$0")/.."
PY=~/local-ai/mlx-env/bin/python; W=$(mktemp -d)
$PY - "$W" <<'P'
import json, shutil, sys
from pathlib import Path
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models import llama
w = Path(sys.argv[1]); m = w / "模型"; m.mkdir()
元 = Path.home() / "local-ai/models/gemma-4-e4b-it-4bit"
for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    shutil.copy(元 / n, m / n)
c = dict(model_type="llama", hidden_size=16, num_hidden_layers=2, intermediate_size=32, num_attention_heads=2,
         rms_norm_eps=1e-5, vocab_size=262144, tie_word_embeddings=True)
(m / "config.json").write_text(json.dumps(c))
mx.random.seed(1)
mx.save_safetensors(str(m / "model.safetensors"), dict(tree_flatten(llama.Model(llama.ModelArgs.from_dict(c)).parameters())))
d = w / "データ"; d.mkdir()
for n, k in (("train", 640), ("valid", 64)):
    行 = open("データ/学習用/%s.jsonl" % n).read().splitlines()[:k]
    (d / (n + ".jsonl")).write_text("\n".join(行) + "\n")
P
学ぶ() { GEMMA4_E4B="$W/模型" $PY -I 道具/LoRAで学ばせる.py --train --data "$W/データ" --mask-prompt -c 設定/rank16.yaml \
  --batch-size 8 --num-layers 2 --iters 81 --learning-rate 1e-2 --max-seq-length 256 --steps-per-report 10 \
  --steps-per-eval 20 --val-batches 4 --save-every 30 --seed 0 --adapter-path "$1" "${@:2}" >> "$1.log" 2>&1; }
学ぶ "$W/通し"
# 控えが増えるたびに、いきなり殺す（3 回）。その後は最後まで
for n in 1 2 3; do
  before=$(grep -c 控えた "$W/切れ切れ.log" 2>/dev/null || true); before=${before:-0}
  学ぶ "$W/切れ切れ" --grad-checkpoint & sh=$!
  while kill -0 $sh 2>/dev/null; do
    now=$(grep -c 控えた "$W/切れ切れ.log" 2>/dev/null || true)
    if [ "${now:-0}" -ge $((before + 2)) ]; then pkill -9 -f "adapter-path $W/切れ切れ"; break; fi; sleep 0.02
  done
  wait $sh 2>/dev/null || true
done
[ -e "$W/切れ切れ/学び終わった.txt" ] || 学ぶ "$W/切れ切れ" --grad-checkpoint
grep -h 途中から "$W/切れ切れ.log" || { echo "× 1 回も途中から続いていない"; exit 1; }
$PY - "$W" <<'P'
import sys, mlx.core as mx
w = sys.argv[1]
a, b = (mx.load(f"{w}/{n}/adapters.safetensors") for n in ("通し", "切れ切れ"))
差 = max(mx.abs(a[k] - b[k]).max().item() for k in a); 動 = max(mx.abs(v).max().item() for v in a.values())
ok = a.keys() == b.keys() and 差 == 0
print(("○" if ok else "×"), f"重みの差の最大 {差:g}（重みの大きさの最大 {動:.3g}、{len(a)} 個の行列）"); sys.exit(not ok)
P
rm -rf "$W"
