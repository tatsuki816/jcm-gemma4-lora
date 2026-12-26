#!/bin/bash
# 条件を 1 つだけ変えて 1 周学ばせ、検証と試験で測る。変えない所は 1 周目と同じ（rank 8、学習率 1e-5、8 文ずつ、後ろの 16 層、seed 0）
# 使い方: PY=python bash 道具/条件ごとに回す.sh [1周目 | 学習率1e-4 | 学習率3e-5 | rank16 | eJCM]
set -eo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}; NAME=LoRA_$1; DATA=データ/学習用; ITERS=1747; LR=1e-5; EVAL=250; EXTRA=()
case "$1" in
  1周目) ;;
  学習率1e-4) LR=1e-4 ;;
  学習率3e-5) LR=3e-5 ;;
  rank16) EXTRA=(-c 設定/rank16.yaml) ;;
  eJCM) DATA=データ/学習用_eJCM; ITERS=3898; EVAL=500 ;;      # 31,178 文 ÷ 8 ＝ 3,897.25 → 3,898 回。先に 道具/eJCMの学習用データを作る.py を通す
  *) sed -n 3p "$0"; exit 2 ;;
esac
OUT=結果/${NAME}; mkdir -p "${OUT}"
"$PY" -I 道具/LoRAで学ばせる.py --train --data "${DATA}" --mask-prompt ${EXTRA[@]+"${EXTRA[@]}"} \
  --batch-size 8 --num-layers 16 --iters "${ITERS}" --learning-rate "${LR}" --max-seq-length 256 \
  --steps-per-report 50 --steps-per-eval "${EVAL}" --val-batches 50 --save-every 500 --seed 0 --grad-checkpoint \
  --adapter-path "${OUT}/adapters" 2>&1 | tee "${OUT}/学習の記録.log"
for split in validation test; do
  "$PY" -I 道具/判定させて測る.py --分け "${split}" --名前 "${NAME}" --アダプタ "${OUT}/adapters" 2>&1 | tee "${OUT}/測った記録_${split}.log"
done
