# musev: one ~100K-token prompt with a question about its content: prefill time, decode tok/s, the answer.  long_speed.py URL
import os
import json, sys, time, http.client, urllib.parse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gatelib.corpus import context
u = urllib.parse.urlparse(sys.argv[1])
hay = context(116000, "prose", "long100k")
cut = hay.rfind("\n", 0, len(hay) * 2 // 5) + 1
doc = hay[:cut] + "Note for the auditors: the reactor maintenance window was moved from 14 March to 22 April, and the person to call is the night supervisor on extension 4417.\n" + hay[cut:]
q = doc + "\n\nAccording to the text, to which date was the reactor maintenance window moved, and which extension should be called? Then write a 300-word summary of the document's main themes."
c = http.client.HTTPConnection(u.hostname, u.port, timeout=3600)
body = {"model": "m", "messages": [{"role": "user", "content": q}], "max_tokens": 1500, "temperature": 0, "seed": 1, "reasoning_effort": "low",
        "stream": True, "stream_options": {"include_usage": True}}
t0 = time.time(); c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
r = c.getresponse(); first = None; usage = None; ans = ""
for line in r:
    line = line.strip()
    if not line.startswith(b"data: ") or line == b"data: [DONE]":
        continue
    d = json.loads(line[6:])
    usage = d.get("usage") or usage
    for ch in d.get("choices", []):
        dl = ch.get("delta", {})
        p = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
        if p and first is None:
            first = time.time()
        ans += dl.get("content") or ""
end = time.time()
pt, ct = usage["prompt_tokens"], usage["completion_tokens"]
print(f"prompt {pt} tokens: first token {first - t0:.1f} s ({pt / (first - t0):.0f} tok/s prefill); {ct} tokens in {end - first:.1f} s = {ct / (end - first):.1f} tok/s decode")
print("correct:", "22 April" in ans and "4417" in ans)
print(ans[:700])
