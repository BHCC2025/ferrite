"""Vision checks: image and video chat requests through the OpenAI API of a running server (image_url / video_url parts).

Cell:
  {"check": "vision", "name": "vision-images", "variant": "default", "tier": "quick", "est_s": 90,
   "items": [{"file": "{suite}/vision/cat.jpg", "as": "data", "prompt": "What animal is this? One word.",
              "expect": ["\\\\b(cat|kitten)\\\\b"], "max_tokens": 64}, ...]}

Item fields:
  file        image or video file (profile variables allowed: {suite} is tools/gate)
  as          "data": a base64 data: URL; "url": the file is served by a local http server on 127.0.0.1 that this check
              starts, and the request carries its http URL, so the server's own fetch path is tested without the internet
  kind        "image" (default) or "video" (a video_url part)
  text_first  the text part before the picture (default after); stream: false for a non-streamed request;
  model_defaults  sample with the model defaults (default greedy, seed 1)
  prompt      the text part, after the media part
  expect      regexes (case-insensitive) that must all be in the answer; reject: regexes that must not be
  max_tokens  default 256; request: the profile's request setting to start from (default "exact")
The cell passes when every item's answer matches and finishes with stop or length. The summary gives each item's prompt
tokens (the image's run of placeholder rows shows there) and first-token time.

Register in run.py:  from gatelib import checks_vision as V  ...  API["vision"] = V.vision
"""
import base64, functools, http.server, mimetypes, os, re, threading

CHAT = "/v1/chat/completions"
MIME = {".gif": "image/gif", ".webp": "image/webp", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".mp4": "video/mp4", ".webm": "video/webm"}


def _serve_dir(d):
    class H(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a, **k):
            pass
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(H, directory=d))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def _answer(text):
    """the answer pieces of a streamed text key, whole (client.answer drops the first character of each piece)"""
    return "".join(p.split("")[0].split("")[0] for p in text.split("")[1:])


def _fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def vision(ctx, cell, srv):
    c = srv.client
    httpd, rows, bad = {}, [], []
    try:
        for it in cell["items"]:
            f = ctx.prof.sub(it["file"])
            how, kind = it.get("as", "data"), it.get("kind", "image")
            if how == "url":
                d = os.path.dirname(os.path.abspath(f))
                if d not in httpd:
                    httpd[d] = _serve_dir(d)
                url = f"http://127.0.0.1:{httpd[d].server_address[1]}/{os.path.basename(f)}"
            else:
                mt = MIME.get(os.path.splitext(f)[1].lower()) or mimetypes.guess_type(f)[0] or "application/octet-stream"
                with open(f, "rb") as fh:
                    url = f"data:{mt};base64," + base64.b64encode(fh.read()).decode()
            part = {"type": "video_url", "video_url": {"url": url}} if kind == "video" else \
                {"type": "image_url", "image_url": {"url": url}}
            txt = {"type": "text", "text": it["prompt"]}
            msgs = [{"role": "user", "content": [txt, part] if it.get("text_first") else [part, txt]}]
            body = dict(ctx.prof.req(cell.get("request", "exact")), messages=msgs, max_tokens=it.get("max_tokens", 256))
            if not it.get("model_defaults"):
                body.update(temperature=0, seed=1)
            if it.get("stream", True):
                r = c.stream(CHAT, body)
                ans = _answer(r["text"])
            else:
                d = c.post(CHAT, body)
                ch = (d.get("choices") or [{}])[0]
                ans = (ch.get("message") or {}).get("content") or ""
                r = {"finish": ch.get("finish_reason") or d.get("error", {}).get("message", "error"),
                     "pt": (d.get("usage") or {}).get("prompt_tokens"), "ttft": d["_wall"]}
            miss = [p for p in it.get("expect", []) if not re.search(p, ans, re.I)]
            hit = [p for p in it.get("reject", []) if re.search(p, ans, re.I)]
            ok = not miss and not hit and r["finish"] in ("stop", "length")
            name = f"{os.path.basename(f)}/{how}" + ("/text-first-nostream" if it.get("text_first") else "")
            rows.append({"item": name, "ok": ok, "prompt_tokens": r.get("pt"), "ttft": r.get("ttft"), "answer": ans[:600],
                         "missing": miss, "rejected": hit, "finish": r["finish"]})
            if not ok:
                bad.append(f"{name}: missing {miss} rejected {hit} finish {r['finish']}: {ans[:160]!r}")
    finally:
        for s in httpd.values():
            s.shutdown()
    s = f"{len(rows) - len(bad)} of {len(rows)} answers as expected; " + ", ".join(
        f"{x['item']} {x['prompt_tokens']} prompt tok, first token {_fmt(x['ttft'])} s" for x in rows)
    if bad:
        s += " | " + " | ".join(bad)
    return not bad, s, {"items": rows}
