# eJCM（IyatomiLab/extended-jcm の data_train_extended.csv、31,184 文）を、mlx_lm.lora が読む形にする
# eJCM は、元の JCM の学習用 13,975 文に、MTLE（LLM で文を作り直して印を付け直す）で作った文を足した物
# 検証と試験に同じ文があると、試験の文を学ばせたことになるので外す（2026-12-16 に数えたら、検証と同じ 4 文、試験と同じ 2 文）
# 検証の文は、元の JCM の検証（1,996 文）をそのまま使う（1 周目と比べられるように）
# eJCM にはライセンスが書かれていないので、データそのものはこのリポジトリに入れない（.gitignore）。結果だけ残す
import csv, json, sys
from pathlib import Path
根 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(根 / "道具"))
from 判定させて測る import 指示

def 文たち(名): return {json.loads(l)["question"] for l in open(根 / f"データ/{名}.jsonl")}
外す = 文たち("validation") | 文たち("test")
行 = list(csv.DictReader(open(根 / "データ/eJCM/data_train_extended.csv", encoding="utf-8")))
出す場所 = 根 / "データ/学習用_eJCM"; 出す場所.mkdir(parents=True, exist_ok=True)
残, 外した = 0, []
with open(出す場所 / "train.jsonl", "w") as f:
    for r in 行:
        if r["sent"] in 外す: 外した.append(r["sent"]); continue
        f.write(json.dumps({"prompt": 指示.format(文=r["sent"]), "completion": str(int(r["label"]))}, ensure_ascii=False) + "\n"); 残 += 1
(出す場所 / "valid.jsonl").write_text((根 / "データ/学習用/valid.jsonl").read_text())
print("eJCM", len(行), "文 → 学習に使う", 残, "文。検証か試験と同じで外した", len(外した), "文：", 外した)
