# musev: decode tok/s, 1 stream and 4 streams, at a short prompt and after a ~30K-token prefix.  dec_speed.py URL
import os
import json, sys, time, http.client, urllib.parse, concurrent.futures as cf
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gatelib.corpus import context
u = urllib.parse.urlparse(sys.argv[1])


def run(msgs, mt):
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=1800)
    body = {"model": "m", "messages": msgs, "max_tokens": mt, "temperature": 0, "seed": 1, "reasoning_effort": "low", "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": True}
    t0 = time.time(); c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); first = None; n = 0; text = ""
    for line in r:
        line = line.strip()
        if not line.startswith(b"data: ") or line == b"data: [DONE]":
            continue
        d = json.loads(line[6:])
        if d.get("usage"):
            n = d["usage"]["completion_tokens"]
        for ch in d.get("choices", []):
            dl = ch.get("delta", {})
            piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
            if piece and first is None:
                first = time.time()
            text += piece
    end = time.time()
    return n / (end - first), end - t0, text


code = "Write a complete Python module implementing a red-black tree with insert, delete, search and in-order iteration, with docstrings."
long = context(30000, "code", "decspeed") + "\n\nWrite a detailed review of the code above: for every function, what it does and one improvement."
for name, msgs in [("short", [{"role": "user", "content": code}]), ("30K", [{"role": "user", "content": long}])]:
    run(msgs, 16)  # warm the prompt cache
    tps, _, text = run(msgs, 512)
    with cf.ThreadPoolExecutor(4) as ex:
        rs = list(ex.map(lambda i: run([{"role": "user", "content": msgs[0]["content"] + f"\n(variant {i})"}], 512), range(4)))
    print(f"{name}: 1 stream {tps:.1f} tok/s; 4 streams {sum(r[0] for r in rs):.1f} tok/s total; {text[:60]!r}", flush=True)
