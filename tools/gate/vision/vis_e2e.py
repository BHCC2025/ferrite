# musev end-to-end vision checks against a live server: multi-turn text + image chat with the prompt cache, two
# same-size pictures (no cache aliasing), 4 concurrent 4096-token pictures.   vis_e2e.py http://127.0.0.1:8042
import os
import base64, io, json, sys, time, urllib.request, concurrent.futures as cf
from PIL import Image
URL = sys.argv[1] + "/v1/chat/completions"
G = os.path.dirname(os.path.abspath(__file__)) + "/"


def durl(img, fmt="PNG"):
    b = io.BytesIO(); img.save(b, fmt); return f"data:image/{fmt.lower()};base64," + base64.b64encode(b.getvalue()).decode()


def ask(msgs, mt=400):
    body = {"model": "m", "messages": msgs, "max_tokens": mt, "temperature": 0, "seed": 1, "reasoning_effort": "low"}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    m = r["choices"][0]["message"]; u = r["usage"]
    return m.get("content") or "", u["prompt_tokens"], (u.get("prompt_tokens_details") or {}).get("cached_tokens"), time.time() - t


cat, chart = Image.open(G + "cat.jpg").convert("RGB"), Image.open(G + "chart.png").convert("RGB")
img = lambda im, q: {"role": "user", "content": [{"type": "image_url", "image_url": {"url": durl(im)}}, {"type": "text", "text": q}]}
print("== multi-turn")
msgs = [img(cat, "What animal is in this photo? One word.")]
for q in [None, "What color are its eyes? One word.", ("chart", "Now this chart: which month has the highest bar? Month name only."),
          "Going back to the first picture: what is the animal looking at, roughly? One short sentence."]:
    if q is not None:
        msgs.append({"role": "user", "content": q} if isinstance(q, str) else img(chart, q[1]))
    a, pt, ct, dt = ask(msgs)
    print(f"turn {len([m for m in msgs if m['role'] == 'user'])}: prompt {pt}, cached {ct}, {dt:.1f} s: {a!r}")
    msgs.append({"role": "assistant", "content": a})
print("== same-size pictures, same prompt (no aliasing)")
w, h = cat.size
c2 = chart.resize((w, h))
for name, im in [("cat", cat), ("chart resized to the cat size", c2), ("cat again", cat)]:
    a, pt, ct, dt = ask([img(im, "Describe this picture in five words.")], 300)
    print(f"{name}: prompt {pt}, cached {ct}: {a!r}")
print("== 4 lanes x 4096-token pictures")
big = [cat.resize((1792, 1792)), cat.transpose(Image.FLIP_LEFT_RIGHT).resize((1792, 1792)), chart.resize((1792, 1792)),
       Image.open(G + "screenshot.png").convert("RGB").resize((1792, 1792))]
qs = ["What animal is this? One word.", "What animal is this, and which way is it facing? Short.", "Which month has the highest bar? Month only.",
      "What is the total due on this invoice? Amount only."]
t0 = time.time()
with cf.ThreadPoolExecutor(4) as ex:
    res = list(ex.map(lambda i: ask([img(big[i], qs[i])], 400), range(4)))
for i, (a, pt, ct, dt) in enumerate(res):
    print(f"lane {i}: prompt {pt}, {dt:.1f} s: {a!r}")
print(f"4 concurrent in {time.time() - t0:.1f} s")
