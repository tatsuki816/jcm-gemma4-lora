# JCommonsenseMorality の学習と検証の文を、mlx_lm.lora が読む形（prompt と completion）にする
# 指示の文は、判定させて測る.py と同じ物を使う（学ぶ時と測る時で形をそろえる）
import json, sys
from pathlib import Path
根 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(根 / "道具"))
from 判定させて測る import 指示

出す場所 = 根 / "データ/学習用"
出す場所.mkdir(parents=True, exist_ok=True)
for 元, 先 in [("train", "train"), ("validation", "valid")]:
    n = 0
    with open(出す場所 / f"{先}.jsonl", "w") as f:
        for l in open(根 / f"データ/{元}.jsonl"):
            r = json.loads(l)
            f.write(json.dumps({"prompt": 指示.format(文=r["question"]), "completion": str(r["label"])},
                               ensure_ascii=False) + "\n")
            n += 1
    print(先, n)
