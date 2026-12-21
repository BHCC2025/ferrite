"""OpenAI-compatible HTTP client (standard library only): streamed and plain requests, with the server's request id, time to
first token, decode rate and a text key that covers reasoning, answer and tool calls."""
import json, time, http.client, urllib.parse, hashlib


class Client:
    def __init__(self, base, model):
        u = urllib.parse.urlparse(base)
        self.host, self.port, self.model = u.hostname, u.port or 80, model

    def _conn(self, timeout=7200):
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def get(self, path, timeout=5):
        c = self._conn(timeout)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        finally:
            c.close()

    def post(self, path, body, timeout=7200):
        c = self._conn(timeout)
        b = dict(body, model=self.model)
        t0 = time.time()
        c.request("POST", path, json.dumps(b), {"Content-Type": "application/json"})
        r = c.getresponse()
        d = json.loads(r.read())
        c.close()
        d["_wall"] = time.time() - t0
        return d

    def stream(self, path, body, drop_tokens=None, drop_s=None, stamps=None, timeout=7200):
        """One streamed request. Returns text (\\x01 reasoning, \\x02 answer, \\x03 tool call pieces, in arrival order), finish, id,
        ttft and wall (s), deltas, completion tokens, client decode tok/s, usage and the server's timings. drop_tokens / drop_s close
        the connection early (a client that goes away); stamps collects the arrival time of every piece."""
        b = dict(body, model=self.model, stream=True, stream_options={"include_usage": True})
        c = self._conn(timeout)
        t0 = time.time()
        r = {"text": "", "finish": None, "id": None, "ttft": None, "deltas": 0, "usage": None, "timings": None, "dropped": False}
        tl = None
        try:
            c.request("POST", path, json.dumps(b), {"Content-Type": "application/json"})
            if drop_s is not None:
                c.sock.settimeout(drop_s)
            resp = c.getresponse()
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    j = json.loads(d)
                except ValueError:
                    continue
                r["id"] = r["id"] or j.get("id")
                if j.get("usage"):
                    r["usage"] = j["usage"]
                if j.get("timings"):
                    r["timings"] = j["timings"]
                for ch in j.get("choices") or []:
                    dl = ch.get("delta") or {}
                    piece = ""
                    if dl.get("reasoning_content"):
                        piece += "\x01" + dl["reasoning_content"]
                    if dl.get("content"):
                        piece += "\x02" + dl["content"]
                    if ch.get("text"):
                        piece += "\x02" + ch["text"]
                    if dl.get("tool_calls"):
                        piece += "\x03" + json.dumps([{k: v for k, v in tc.items() if k != "id"} for tc in dl["tool_calls"]], sort_keys=True)
                    if piece:
                        now = time.time()
                        if r["ttft"] is None:
                            r["ttft"] = now - t0
                        tl = now
                        r["text"] += piece
                        r["deltas"] += 1
                        if stamps is not None:
                            stamps.append(now)
                    if ch.get("finish_reason"):
                        r["finish"] = ch["finish_reason"]
                if drop_tokens is not None and r["deltas"] >= drop_tokens:
                    r["dropped"] = True
                    break
        except (TimeoutError, OSError):
            r["dropped"] = True
        finally:
            c.close()
        r["wall"] = time.time() - t0
        ct = (r["usage"] or {}).get("completion_tokens")
        r["ct"] = ct
        r["pt"] = (r["usage"] or {}).get("prompt_tokens")
        r["cached"] = ((r["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        r["dec"] = (ct - 1) / (tl - (t0 + r["ttft"])) if ct and ct > 1 and tl and r["ttft"] is not None and tl > t0 + r["ttft"] else None
        return r


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def answer(text):
    """the answer part of a text key (for building the next turn of a conversation)"""
    # each piece after a \x02 marker is answer text up to the next marker, starting right after the marker
    return "".join(p.split("\x01")[0].split("\x03")[0] for p in text.split("\x02")[1:])


def message(d):
    """text key of a non-streamed chat reply, in the streamed form's order (reasoning, answer, tool calls)"""
    m = d["choices"][0]["message"]
    t = ""
    if m.get("reasoning_content"):
        t += "\x01" + m["reasoning_content"]
    if m.get("content"):
        t += "\x02" + m["content"]
    for tc in m.get("tool_calls") or []:
        t += "\x03" + json.dumps({k: v for k, v in tc.items() if k != "id"}, sort_keys=True)
    return t
