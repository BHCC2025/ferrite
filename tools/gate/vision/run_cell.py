# Run the vision cell (gatelib.checks_vision) against a live server, without run.py:
#   python3 tools/gate/vision/run_cell.py http://127.0.0.1:8042 MODEL_ID [cells.json] [profile.json]
# The request settings come from the profile (default profiles/muse-rtxpro4000.json).
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(here))
from gatelib import checks_vision as V
from gatelib.client import Client
from gatelib.profile import SUITE


PROF = json.load(open(sys.argv[4] if len(sys.argv) > 4 else os.path.join(SUITE, "profiles", "muse-rtxpro4000.json")))


class P(dict):
    def sub(self, x): return x.replace("{suite}", SUITE)
    def req(self, k): return dict(PROF.get("request", {}).get(k, {}))


class Ctx: prof = P()


class Srv: client = Client(sys.argv[1], sys.argv[2])


cell = json.load(open(sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "cells.json")))
ok, summ, d = V.vision(Ctx, cell, Srv)
print("ok", ok)
print(summ)
for r in d["items"]:
    print(json.dumps(r))
