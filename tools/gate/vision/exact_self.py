# musev: the gate's exact check against references made by the same server (e.g. a K / V format change, where the
# release references no longer apply): every stream of the scenarios must equal the same request alone.
#   exact_self.py http://127.0.0.1:8042 MODEL_ID [scenarios,comma,separated]
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gatelib import checks_api as A
from gatelib.client import Client
from gatelib.profile import SUITE

PROF = json.load(open(os.path.join(SUITE, "profiles", "muse-rtxpro4000.json")))


class P(dict):
    def sub(self, x): return x.replace("{suite}", SUITE)
    def req(self, k): return dict(PROF.get("request", {}).get(k, {}))


class Ctx:
    prof = P()
    refs = {}
    def log(self, m): print(m, flush=True)


class Srv: client = Client(sys.argv[1], sys.argv[2])


scen = sys.argv[3].split(",") if len(sys.argv) > 3 else ["diff4", "stagger", "drop", "evict", "park8"]
ctx = Ctx()
ctx.refs = {"exact-greedy": A.exact_refs(ctx, Srv, "greedy")}
print("refs made", flush=True)
ok, summ, d = A.exact(ctx, {"mode": "greedy", "scenarios": scen}, Srv)
print("ok", ok)
print(summ)
