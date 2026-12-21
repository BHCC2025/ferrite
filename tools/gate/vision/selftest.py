# Self-test of checks_vision against a mock OpenAI streaming server that checks the media bytes it receives.
import base64, json, sys, threading, http.server, urllib.request, os
sys.path.insert(0, sys.argv[1])
from gatelib import checks_vision as V
from gatelib.client import Client
from gatelib.profile import SUITE
seen = []
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        part = b["messages"][0]["content"][0]
        url = part[part["type"]]["url"]
        data = base64.b64decode(url.split(",", 1)[1]) if url.startswith("data:") else urllib.request.urlopen(url).read()
        name = [f for f in os.listdir(os.path.join(SUITE, "vision")) if open(os.path.join(SUITE, "vision", f), "rb").read() == data]
        seen.append((part["type"], url[:30], name))
        txt = "a red ball rolls right; sign says STOP then GO; a cat; total due $422.00 billed to Harbor Street Bakery; INV-4821; June 90" if name else "nothing"
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for d in ({"choices": [{"delta": {"content": txt}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 777, "completion_tokens": 9}}):
            self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=s.serve_forever, daemon=True).start()
class P(dict):
    def sub(self, x): return x.replace("{suite}", SUITE)
    def req(self, k): return {}
class Ctx: prof = P()
class Srv: client = Client(f"http://127.0.0.1:{s.server_address[1]}", "m")
cell = json.load(open(sys.argv[2]))
ok, summ, d = V.vision(Ctx, cell, Srv)
print("ok", ok); print(summ); print(seen)
cell["items"][0]["reject"] = ["cat"]
ok2, summ2, _ = V.vision(Ctx, cell, Srv)
print("planted reject ->", ok2, summ2[:200])
assert ok and not ok2 and all(x[2] for x in seen)
print("SELFTEST OK")
