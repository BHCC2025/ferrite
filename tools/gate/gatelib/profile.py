"""Profiles: one JSON file per engine and hardware in profiles/, plus optional machine files merged over it (model folder,
port, anything machine-specific): first the host's ~/.config/ferrite-gate/NAME.local.json (GATE_LOCAL_DIR overrides the
folder; one copy per machine, so a fresh worktree needs nothing), then the checkout's git-ignored profiles/NAME.local.json. Strings may use {root} (the checkout whose launcher runs),
{build} (the build under test), {suite} (tools/gate), {port}, {model_dir} and any other key of the "paths" table.
Environment overrides: GATE_MODEL_DIR, GATE_PORT."""
import json, os

SUITE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(SUITE))


def merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def local_files(path):
    """The machine files of a profile, in merge order: the host's, then the checkout's (the later wins)."""
    name = os.path.basename(path)[:-5]
    host = os.environ.get("GATE_LOCAL_DIR") or os.path.join(os.path.expanduser("~"), ".config", "ferrite-gate")
    return [os.path.join(host, name + ".local.json"), path[:-5] + ".local.json"]


class Profile(dict):
    def __init__(self, name, build=None):
        path = name if name.endswith(".json") else os.path.join(SUITE, "profiles", name + ".json")
        d = json.load(open(path))
        found = []
        for local in local_files(path):
            if os.path.exists(local):
                d = merge(d, json.load(open(local)))
                found.append(local)
        if found:
            d["_local"] = ", ".join(found)
        super().__init__(d)
        self.path = path
        paths = dict(d.get("paths", {}))
        if os.environ.get("GATE_MODEL_DIR"):
            paths["model_dir"] = os.environ["GATE_MODEL_DIR"]
        self["port"] = int(os.environ.get("GATE_PORT", d.get("port", 8031)))
        self.vars = dict(paths, root=ROOT, suite=SUITE, port=str(self["port"]), build=os.path.abspath(build or ROOT))

    def sub(self, s, **over):
        if not isinstance(s, str):
            return s
        v = dict(self.vars, **over)
        for _ in range(3):
            if "{" not in s:
                break
            for k, x in v.items():
                s = s.replace("{" + k + "}", str(x))
        if "{model_dir}" in s:
            raise SystemExit(f"profile {self['name']}: no model folder; set GATE_MODEL_DIR or paths.model_dir in "
                             f"{local_files(self.path)[0]} (this machine) or {self.path[:-5]}.local.json (this checkout)")
        for k in self.get("paths", {}):
            if "{" + k + "}" in s:
                raise SystemExit(f"profile {self['name']}: paths.{k} is not set; put it in {local_files(self.path)[0]} "
                                 f"(this machine) or {self.path[:-5]}.local.json (this checkout)")
        return s

    def variant(self, name):
        if name not in self["variants"]:
            raise SystemExit(f"profile {self['name']}: no variant {name!r} (has {sorted(self['variants'])})")
        return self["variants"][name]

    def req(self, kind):
        """request fields for a named setting (thinking_off / thinking_low / ...)"""
        return dict(self.get("request", {}).get(kind, {}))
