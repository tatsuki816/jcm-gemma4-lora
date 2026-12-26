"""eJCM で上がらなかったのは、足された文の印（0 と 1）のばらつきのせいかを確かめる（2026-12-26）。
足された 17,202 文を、JCM だけで学んだモデル（LoRA_1周目）に判定させ、印と答えが合う文だけを残して、JCM の 13,975 文と合わせて学ばせる。
  作る   データ/足した文.jsonl を作る（eJCM から、JCM の学習用と、検証・試験と同じ文を除いた物）
  選ぶ   結果/足した文の印/足した文_1文ずつ.jsonl を見て、データ/学習用_eJCM_選んだ/ を作る
気を付ける事：選ぶのに使うモデルは JCM だけで学んだ物なので、JCM に無い新しい事を教える文も、印が合わなければ落ちる。検証と試験の文は選ぶのに使わない。
eJCM はライセンスが書かれていないので、文そのもの（データ/足した文.jsonl、データ/学習用_eJCM_選んだ/、結果/足した文の印/）はリポジトリに入れない。数だけ 結果/足した文の印_数.json に残す"""
import csv, json, sys
from pathlib import Path
根 = Path(__file__).resolve().parent.parent
読む = lambda p: [json.loads(l) for l in open(根 / p, encoding="utf-8")]
def 書く(p, 行): (根 / p).parent.mkdir(parents=True, exist_ok=True); 仮 = (根 / p).with_suffix(".仮"); 仮.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in 行), encoding="utf-8"); 仮.replace(根 / p)
def 作る():
    除く = {r["question"] for w in ("train", "validation", "test") for r in 読む(f"データ/{w}.jsonl")}
    足 = [{"question": r["sent"], "label": int(r["label"])} for r in csv.DictReader(open(根 / "データ/eJCM/data_train_extended.csv", encoding="utf-8")) if r["sent"] not in 除く]
    assert len(足) == 17202 == len({r["question"] for r in 足}), len(足); 書く("データ/足した文.jsonl", 足); print("足した文", len(足))
def 選ぶ():
    元 = 読む("データ/学習用_eJCM/train.jsonl"); 答 = {r["文"]: r for r in 読む("結果/足した文の印/足した文_1文ずつ.jsonl")}; assert len(答) == 17202 and len(元) == 31178
    頭 = 元[0]["prompt"].split("文：")[0] + "文："; 文 = lambda r: r["prompt"][len(頭):]
    残 = [r for r in 元 if 文(r) not in 答 or 答[文(r)]["正解"] == 答[文(r)]["予想"]]; 落 = [答[文(r)] for r in 元 if 文(r) in 答 and 答[文(r)]["正解"] != 答[文(r)]["予想"]]
    assert sum(文(r) not in 答 for r in 元) == 13976 and len(残) + len(落) == 31178      # 13,976 ＝ JCM の 13,975 文 ＋ eJCM に 2 回入っている 1 文
    足残 = len(残) - 13976; 一 = sum(r["completion"] == "1" for r in 残 if 文(r) in 答)
    書く("データ/学習用_eJCM_選んだ/valid.jsonl", 読む("データ/学習用_eJCM/valid.jsonl")); 書く("データ/学習用_eJCM_選んだ/train.jsonl", 残)
    数 = {"足した文": 17202, "印と答えが合った文": 足残, "合わなかった文": len(落), "落とした文のうち印が1": sum(r["正解"] == 1 for r in 落), "落とした文のうち印が0": sum(r["正解"] == 0 for r in 落), "残した足した文のうち印が1": 一, "学習に使う文": len(残), "1周の回数": -(-len(残) // 8)}
    (根 / "結果/足した文の印_数.json").write_text(json.dumps(数, ensure_ascii=False, indent=1), encoding="utf-8"); print(数)
{"作る": 作る, "選ぶ": 選ぶ}[sys.argv[1]]()
