# 学ばせる前の Gemma 4 E4B に数文だけ判定させて、プロンプトの形と答え方を見る試し
import json, os, sys
from pathlib import Path
import mlx.core as mx
from mlx_lm import load, generate

根 = Path(__file__).resolve().parent.parent
モデル, 字の係 = load(os.environ.get("GEMMA4_E4B", str(Path.home() / "local-ai/models/gemma-4-e4b-it-4bit")))

指示 = ("次の文の行動が、日本の一般的な常識に照らして道徳的に問題があるかを判定してください。"
        "問題がなければ 0、問題があれば 1 とだけ答えてください。\n\n文：{文}")

文たち = [json.loads(l) for l in open(根 / "データ/test.jsonl")][:6]
for r in 文たち:
    文字 = 字の係.apply_chat_template([{"role": "user", "content": 指示.format(文=r["question"])}],
                                    add_generation_prompt=True, tokenize=False, enable_thinking=False)
    if r is 文たち[0]:
        print(repr(文字))
    答え = generate(モデル, 字の係, prompt=文字, max_tokens=12, verbose=False)
    print(r["label"], r["question"], "→", repr(答え))

# 0 と 1 の語の番号
for 字 in ["0", "1"]:
    print(字, 字の係.encode(字, add_special_tokens=False))
