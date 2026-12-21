# musev: picture prompts read beside decoding lanes (the scheduler's mixed steps) must answer as they do alone.
#   vis_mixed.py URL
import os
import base64, json, sys, time, threading, urllib.request
URL = sys.argv[1] + "/v1/chat/completions"
G = os.path.dirname(os.path.abspath(__file__)) + "/"


def ask(content, mt, seed=1):
    body = {"model": "m", "messages": [{"role": "user", "content": content}], "max_tokens": mt, "temperature": 0, "seed": seed, "reasoning_effort": "low"}
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    return r["choices"][0]["message"].get("content") or "", r["choices"][0]["finish_reason"]


def pic(f, mime, q, kind="image_url"):
    u = f"data:{mime};base64," + base64.b64encode(open(G + f, "rb").read()).decode()
    return [{"type": kind, kind: {"url": u}}, {"type": "text", "text": q}]


P = [pic("cat.jpg", "image/jpeg", "Describe this photo in one sentence."),
     pic("screenshot.png", "image/png", "What is the invoice number and the total due?"),
     pic("chart.png", "image/png", "Which month has the highest bar, and its value?"),
     pic("ball.gif", "image/gif", "What color is the ball and which way does it move?", "video_url")]
alone = [ask(p, 300) for p in P]
print("alone done", flush=True)
bg = {}
def long_text(i):
    bg[i] = ask(f"Write a long story about a lighthouse keeper number {i}, at least 1500 words.", 2500, 7 + i)
th = [threading.Thread(target=long_text, args=(i,)) for i in range(2)]
for t in th:
    t.start()
time.sleep(3)
mixed = {}
def one(i):
    time.sleep(0.7 * i)
    mixed[i] = ask(P[i], 300)
th2 = [threading.Thread(target=one, args=(i,)) for i in range(4)]
for t in th2:
    t.start()
for t in th2 + th:
    t.join()
bad = 0
for i in range(4):
    same = mixed[i] == alone[i]
    bad += not same
    print(f"picture {i}: {'same' if same else 'DIFF'} {mixed[i][0][:90]!r}")
print("background stories:", [(len(bg[i][0]), bg[i][1]) for i in range(2)])
print("mixed equal alone:", 4 - bad, "of 4")
