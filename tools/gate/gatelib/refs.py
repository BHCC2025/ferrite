"""References: what a named release gives, stored per profile and release tag (GATE_REFS, default tools/gate/refs/PROFILE/TAG/).
They are written only by run.py --make-refs, which refuses to overwrite a tag unless --force is given: a check never makes or
replaces a reference on its own. Each file records the corpus digest it was made with; a different corpus stops the run."""
import json, os, time
from . import corpus
from .profile import SUITE


class Refs:
    def __init__(self, profile, tag, base=None):
        self.base = base or os.environ.get("GATE_REFS") or os.path.join(SUITE, "refs")
        self.dir = os.path.join(self.base, profile, tag) if tag else None
        self.tag = tag
        self._c = {}

    def path(self, name):
        return os.path.join(self.dir, name + ".json")

    def get(self, name):
        if name in self._c:
            return self._c[name]
        if not self.dir or not os.path.exists(self.path(name)):
            raise RuntimeError(f"no reference {name!r} for release {self.tag!r} in {self.dir}: make it with run.py --make-refs --release TAG --build <release build>")
        d = json.load(open(self.path(name)))
        ok, dig = corpus.check()
        if d["meta"].get("corpus") != dig:
            raise RuntimeError(f"reference {name} was made with another prompt corpus ({d['meta'].get('corpus', '?')[:12]} vs {dig[:12]})")
        self._c[name] = d["data"]
        return d["data"]

    def put(self, name, data, meta):
        os.makedirs(self.dir, exist_ok=True)
        meta = dict(meta, corpus=corpus.check()[1], made=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        json.dump({"meta": meta, "data": data}, open(self.path(name), "w"), indent=1)
        self._c[name] = data
