# musev: global-KV quality probe against a live server (run once per MUSE_GLOBAL_KV mode, compare the outputs):
# needles at several context lengths and depths, plus short greedy text answers.
#   kv_quality.py http://127.0.0.1:8042 out.json [max_tokens_ctx]
import os
import json, sys, time, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gatelib.corpus import context

URL = sys.argv[1] + "/v1/chat/completions"
CTX_MAX = int(sys.argv[3]) if len(sys.argv) > 3 else 120000


def ask(msgs, mt=300):
    body = {"model": "m", "messages": msgs, "max_tokens": mt, "temperature": 0, "seed": 1, "reasoning_effort": "low"}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    m = r["choices"][0]["message"]
    return m.get("content") or "", r["usage"]["prompt_tokens"], time.time() - t


out = {"needles": [], "short": []}
codes = ["7319-KESTREL", "4482-MARIGOLD", "9051-TUNDRA", "2667-OBSIDIAN", "8130-LANTERN", "5574-HARBOR"]
k = 0
for n in [8000, 32000, 64000, 120000]:
    if n > CTX_MAX:
        continue
    for depth in [0.1, 0.5, 0.9]:
        hay = context(n, "prose", f"needle{n}")
        cut = hay.rfind("\n", 0, int(len(hay) * depth)) + 1
        code = codes[k % len(codes)]
        k += 1
        doc = hay[:cut] + f"The archive passcode for vault {k} is {code}.\n" + hay[cut:]
        a, pt, dt = ask([{"role": "user", "content": doc + f"\n\nWhat is the archive passcode for vault {k}? Reply with the passcode only."}], 200)
        ok = code in a
        out["needles"].append({"n": n, "depth": depth, "prompt": pt, "ok": ok, "answer": a[:80], "s": round(dt, 1)})
        print(f"needle {n:6d} depth {depth}: prompt {pt}, {dt:.1f} s, {'OK ' if ok else 'MISS'} {a[:60]!r}", flush=True)
SHORT = [
    "Write a Python function that returns the n-th Fibonacci number iteratively. Code only.",
    "Explain in three sentences why the sky is blue.",
    "List the first ten prime numbers, comma separated.",
    "Translate to French: The library opens at nine in the morning and closes at six in the evening.",
]
for q in SHORT:
    a, pt, dt = ask([{"role": "user", "content": q}], 400)
    out["short"].append({"q": q, "answer": a})
    print(f"short: {a[:100]!r}", flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("needles", sum(x["ok"] for x in out["needles"]), "of", len(out["needles"]))
