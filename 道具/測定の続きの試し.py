#!/usr/bin/env python3
"""測定を途中で止めても、続きから測って、止めずに測った時と同じ結果になるかの試し（偽のモデルなので軽い）

  ~/local-ai/mlx-env/bin/python -I 道具/測定の続きの試し.py
"""
import json, os, runpy, signal, subprocess, sys, tempfile, time, types
from pathlib import Path
道具 = Path(__file__).resolve().parent
本体 = 道具 / "判定させて測る.py"

if len(sys.argv) > 1 and sys.argv[1] == "偽":      # 子：偽のモデルを差し込んで、本物の道具を動かす
    場所, 遅さ = Path(sys.argv[2]), float(sys.argv[3])
    import mlx.core as mx
    class 字:
        def apply_chat_template(self, m, **k): return m[0]["content"]
        def encode(self, s, add_special_tokens=False): return [ord(c) % 50 for c in s]
    def モデル(x):
        time.sleep(遅さ)
        with open(場所 / "呼んだ数", "a") as f: f.write("x")
        k = int(x.sum().item())
        return mx.array([[[float((k * 7 + i * 13) % 11) for i in range(50)]]])
    sys.modules["mlx_lm"] = types.SimpleNamespace(load=lambda p, adapter_path=None: (モデル, 字()))
    m = runpy.run_path(str(本体), run_name="試し")
    m["main"].__globals__["根"] = 場所
    sys.argv = ["x", "--分け", "test", "--名前", "試し", "--アダプタ", str(場所 / "adapters")]
    m["main"](); sys.exit()


def 動かす(d, 遅さ=0.0, 止める行=None, 合図=signal.SIGKILL):
    p = subprocess.Popen([sys.executable, "-I", __file__, "偽", str(d), str(遅さ)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    途 = d / "結果/試し/test_途中.jsonl"
    if 止める行:
        限 = time.time() + 30
        while time.time() < 限 and p.poll() is None and not (途.exists() and 途.read_bytes().count(b"\n") > 止める行): time.sleep(0.01)
        p.send_signal(合図)
    出 = p.communicate(timeout=60)[0].decode(errors="replace")
    数 = (d / "呼んだ数").stat().st_size if (d / "呼んだ数").exists() else 0
    (d / "呼んだ数").unlink(missing_ok=True)
    return p.returncode, 数, 出

def 用意(d):
    (d / "データ").mkdir(); (d / "adapters").mkdir(); (d / "adapters/adapters.safetensors").write_bytes(b"a")
    with open(d / "データ/test.jsonl", "w") as f:
        for i in range(120): f.write(json.dumps({"question": f"文その{i}を読む", "label": i % 2}, ensure_ascii=False) + "\n")

def 結果(d):
    j = json.load(open(d / "結果/試し/test_まとめ.json")); j.pop("かかった秒"); j.pop("アダプタ")
    return (d / "結果/試し/test_1文ずつ.jsonl").read_text(), j

悪 = 0
def 見る(ok, 文):
    global 悪
    悪 += not ok; print("○" if ok else "×", 文, flush=True)

with tempfile.TemporaryDirectory() as t:
    t = Path(t); d0 = t / "通し"; d0.mkdir(); 用意(d0)
    c, n, 出 = 動かす(d0)
    if c: print(出)
    見る(c == 0 and n == 120, f"止めずに測ると 120 文を 1 回ずつ通す（{n}）"); 正 = 結果(d0)
    見る(not (d0 / "結果/試し/test_途中.jsonl").exists(), "終わったら途中の控えは残らない")
    def 続き(名, 合図=signal.SIGKILL, いじる=None, 減る=True, 残り=80):
        d = t / 名; d.mkdir(); 用意(d)
        動かす(d, 0.02, 40, 合図); 途 = d / "結果/試し/test_途中.jsonl"
        if not 途.exists():
            return 見る(False, f"{名}：控えが残っていない")
        if いじる: いじる(d, 途)
        c, n, 出 = 動かす(d)
        見る(c == 0 and (n <= 残り if 減る else n == 120) and 結果(d) == 正, f"{名}：続きは {n} 文だけ通して、結果は通しと同じ" if 減る else f"{名}：最初から {n} 文測り直し、結果は通しと同じ")
    続き("いきなり落ちた")
    続き("係が SIGTERM で止めた", signal.SIGTERM)
    続き("最後の行が書きかけ", いじる=lambda d, 途: 途.write_bytes(途.read_bytes()[:-9]), 残り=81)   # 切れた 1 文も測り直す
    def 別の重み(d, 途): (d / "adapters/adapters.safetensors").write_bytes(b"betsu")
    続き("学び直して重みが変わった", いじる=別の重み, 減る=False)
    続き("控えの頭が壊れている", いじる=lambda d, 途: 途.write_text("こわれ\n"), 減る=False)
    続き("控えが空", いじる=lambda d, 途: 途.write_text(""), 減る=False)
sys.exit(悪 > 0)
