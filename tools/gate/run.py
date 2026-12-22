#!/usr/bin/env python3
"""Gate suite: start a server through its normal launcher, run the profile's cells against it, stop it, write one report.

  run.py --profile inkling-gb10 --tier quick|release|full [--build DIR] [--refs TAG] [--ref-build DIR] [--only RX] [--skip RX]
         [--param KEY=JSON]
  run.py --profile inkling-gb10 --make-refs --release TAG --build DIR [--force]
  run.py --profile inkling-gb10 --list [--tier release|full]     the cells of a tier and its estimated wall time

--build is the Ferrite checkout whose binaries are tested (default: this checkout); the launcher always comes from this
checkout. --refs names the release whose references the exactness cells compare with (default: the profile's "refs").
--ref-build is that release's build, for the A B B A speed cells. Output: out/PROFILE-TIER-TIME/report.md, results.jsonl and every
server and engine log. Exit status 0 only when nothing failed: a planted fault that does not turn its check red is a failure.
See README.md."""
import argparse, hashlib, json, os, re, signal, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gatelib import corpus, checks_api as A, checks_engine as E
from gatelib import checks_vision as V
from gatelib import checks_tools as T
from gatelib.profile import Profile, SUITE
from gatelib.refs import Refs
from gatelib.server import Server

TIERS = ["quick", "release", "full"]
START_S = 12  # a server start and stop, for the estimate of --list
API = {"exact": A.exact, "seeded": A.seeded, "streams": A.streams, "pcache_chat": A.pcache_chat, "alternating": A.alternating, "longmid": A.longmid, "runaway": A.runaway, "vision": V.vision, "tools": T.tools}


class Ctx:
    def __init__(self, prof, refs, out, build, ref_build, tier):
        self.prof, self.refs, self.out, self.build, self.ref_build, self.tier = prof, refs, out, build, ref_build, tier
        self.store, self.results, self.nstart, self.mem = {}, [], 0, []
        self.logf = open(os.path.join(out, "run.log"), "a")
        self.jl = open(os.path.join(out, "results.jsonl"), "a")

    def log(self, s):
        line = time.strftime("%H:%M:%S ") + s
        print(line, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def record(self, r):
        self.results.append(r)
        self.jl.write(json.dumps(r, default=str) + "\n")
        self.jl.flush()
        self.log(f"{r['result']:8} {r['kind']}/{r['name']} [{r.get('variant', '-')}] {r['seconds']:.0f} s: {r['summary']}")


def verdict(ok, expect):
    if expect == "info":
        return "INFO"
    if expect == "red":
        return "RED" if ok is False else ("NOT-RED" if ok else "INFO")
    return {True: "PASS", False: "FAIL", None: "INFO"}[ok]


def sha(p):
    try:
        return hashlib.sha256(open(p, "rb").read()).hexdigest()
    except OSError:
        return None


def build_info(prof, build):
    info = {"build": build, "binaries": {}}
    for b in prof.get("binaries", []):
        p = prof.sub(b, build=build)
        info["binaries"][os.path.basename(p)] = sha(p)
    try:
        info["head"] = subprocess.run(["git", "-C", build, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    except OSError:
        info["head"] = None
    return info


def missing_requires(prof, build, cell):
    """the first path a cell (or the profile's launcher, launch.requires) needs that does not exist yet, else None"""
    import glob
    need = list(prof.get("launch", {}).get("requires", []))
    r = cell.get("requires")
    need += [r] if isinstance(r, str) else (r or [])
    for x in need:
        if not glob.glob(prof.sub(x, build=build)):
            return f"{x} ({prof.sub(x, build=build)})"
    return None


def selected(item, a):
    name = item["name"]
    t = item.get("tier", "full")
    if isinstance(t, list):  # a list: exactly these tiers (a smaller form of a cell that the full tier runs whole)
        if a.tier not in t:
            return False
    elif TIERS.index(t) > TIERS.index(a.tier):  # a name: that tier and the larger ones
        return False
    if a.only and not re.search(a.only, name):
        return False
    if a.skip and re.search(a.skip, name):
        return False
    return True


class Servers:
    """one server at a time; consecutive cells on the same (build, variant) share it"""
    def __init__(self, ctx):
        self.ctx, self.cur, self.key = ctx, None, None

    def get(self, variant, build=None, extra=None):
        build = build or self.ctx.build
        k = (build, variant, json.dumps(extra or {}, sort_keys=True))
        if self.key == k and self.cur:
            return self.cur
        self.stop()
        env = dict(self.ctx.prof.variant(variant), **(extra or {}))
        self.ctx.nstart += 1
        log = os.path.join(self.ctx.out, f"server-{self.ctx.nstart:02d}-{variant}.log")
        s = Server(self.ctx.prof, variant, env, log, build=build)
        t0 = time.time()
        h = s.start()
        self.cur, self.key = s, k
        self.ctx.log(f"server {self.ctx.nstart} up in {time.time() - t0:.0f} s: variant {variant} {env or ''}, version {h.get('version')}, "
                     f"{h.get('max_batch_size')} at once; " + " | ".join(s.startup())[:600])
        return s

    def stop(self):
        if self.cur:
            self.cur.stop()
            m = getattr(self.cur, "mem_low", None)
            if m and (m["here"] is not None or m["peer"] is not None):
                f = lambda v: f"{v:.2f} GiB" if v is not None else "-"
                self.ctx.mem.append((self.ctx.nstart, self.cur.variant, m["here"], m["peer"]))
                self.ctx.log(f"server {self.ctx.nstart} ({self.cur.variant}) memory low point: here {f(m['here'])}, peer {f(m['peer'])}")
        self.cur, self.key = None, None


def run_speed(ctx, cell, servers):
    arms = cell.get("arms", {"B": {"build": "test", "variant": cell.get("variant", "default")}})
    order = cell.get("order", ["A", "B", "B", "A"])
    if "A" in arms and arms["A"].get("build") == "ref" and not ctx.ref_build:
        ctx.log("    speed: no --ref-build, so arm A is left out (B twice)")
        order = [x for x in order if x != "A"]
    order = [x for x in order if x in arms]  # a cell with arm B only runs B (its drafts are the comparison)
    rows = []
    for dname, denv in cell.get("drafts", {"on": {}}).items():
        for leg, arm in enumerate(order):
            spec = arms[arm]
            build = ctx.ref_build if spec.get("build") == "ref" else ctx.build
            srv = servers.get(spec["variant"], build=build, extra=denv)
            for r in A.speed_leg(ctx, cell, srv):
                rows.append(dict(r, draft=dname, arm=arm, leg=leg))
            servers.stop()
    tab = []
    for dname in cell.get("drafts", {"on": {}}):
        for c in cell.get("contexts", ["short", "8k", "32k"]):
            for k in cell.get("kinds", ["code", "prose"]):
                row = {"draft": dname, "ctx": c, "kind": k}
                for arm in sorted(set(order)):
                    rr = [r for r in rows if r["draft"] == dname and r["ctx"] == c and r["kind"] == k and r["arm"] == arm]
                    for m in ("decode", "prefill", "first"):
                        xs = [r[m] for r in rr]
                        row[f"{arm}_{m}"] = A.med(xs)
                        row[f"{arm}_{m}_range"] = A.spread(xs)
                    row[f"{arm}_prompt"] = A.med([r["prompt"] for r in rr])
                    lm = [A.med([r["decode"] for r in rr if r["leg"] == g]) for g in sorted(set(r["leg"] for r in rr))]
                    pm = [A.med([r["prefill"] for r in rr if r["leg"] == g]) for g in sorted(set(r["leg"] for r in rr))]
                    row[f"{arm}_legs"] = lm
                    # a short prompt's prefill is a few milliseconds: too noisy to judge the machine by
                    if any(len(x) > 1 and None not in x and max(x) > 1.10 * min(x) for x in ((lm,) if c == "short" else (lm, pm))):
                        row["unsteady"] = row.get("unsteady", "") + arm
                    row[f"{arm}_texts"] = max([r["texts"] for r in rr] or [0])
                tab.append(row)
    uns = sum(1 for t in tab if t.get("unsteady"))
    s = f"{len(tab)} cells x {len(set(order))} arm(s), {len(order)} legs a drafting mode"
    worst = max([r.get("repeat", 0.0) for r in rows] or [0.0])
    bad = sorted({f"{r['ctx']} {r['kind']}" for r in rows if r.get("repeat", 0.0) > A.DEGEN_MAX})
    s += f"; replies repeat at most {worst * 100:.0f}% of their 8-grams"
    if uns:
        s += f"; in {uns} cells the two legs of one build differ by more than 10%: the machine was not steady, measure those again (--only, --param)"
    if bad:
        s = (f"DEGENERATE replies in {', '.join(bad)} (up to {worst * 100:.0f}% of 8-grams repeat, limit {A.DEGEN_MAX * 100:.0f}%): "
             "these speeds are not valid; " + s)
        return False, s, {"rows": rows, "table": tab, "arms": arms, "order": order, "repeat_max": worst, "degenerate": True}
    return None, s, {"rows": rows, "table": tab, "arms": arms, "order": order, "repeat_max": worst, "degenerate": False}


def refs_note(ctx, r):
    """The reference release an exactness cell compared with, for the report row."""
    return f" (refs {ctx.refs.tag or '-'})" if r["kind"] in ("exact", "seeded") else ""


def write_report(ctx, a, info, t_start):
    R = ctx.results
    bad = [r for r in R if r["result"] in ("FAIL", "NOT-RED", "ERROR")]
    L = [f"# Gate report: {ctx.prof['name']}, {a.tier} tier", "",
         f"- Result: **{'PASS' if not bad else 'FAIL'}** ({len(R)} cells: " + ", ".join(f"{sum(1 for r in R if r['result'] == x)} {x}" for x in ("PASS", "RED", "INFO", "SKIP", "FAIL", "NOT-RED", "ERROR") if any(r["result"] == x for r in R)) + ")",
         f"- Profile: {ctx.prof['name']} ({ctx.prof.get('hardware', '')}){'; untested profile' if not ctx.prof.get('tested') else ''}",
         f"- Build: head {info.get('head') or '-'}; " + ", ".join(f"{k} {v[:16] if v else 'missing'}" for k, v in info["binaries"].items()),
         f"- References: release {ctx.refs.tag or '-'}; reference build for A B B A: {'yes' if ctx.ref_build else 'no'}",
         f"- Corpus: {corpus.check()[1][:16]}",
         *( [f"- Note: {ctx.prof['report_note']}"] if ctx.prof.get("report_note") else [] ),
         f"- Wall time: {(time.time() - t_start) / 60:.1f} min ({time.strftime('%Y-%m-%d %H:%M', time.gmtime(t_start))} UTC start), {ctx.nstart} server starts", "",
         "| # | kind | cell | variant | expect | result | detail | s |", "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(R, 1):
        L.append(f"| {i} | {r['kind']} | {r['name']} | {r.get('variant', '-')} | {r.get('expect', 'pass')} | {r['result']} | {r['summary'].replace('|', '/')}{refs_note(ctx, r)} | {r['seconds']:.0f} |")
    for r in R:
        if r["kind"] == "speed" and r.get("data", {}).get("table"):
            d = r["data"]
            arms = sorted(set(d["order"]))
            L += ["", f"## Speed: {r['name']} (median of the scored runs, min-max; arms: " + "; ".join(f"{k} = {v.get('build', 'test')} build, variant {v['variant']}" for k, v in d["arms"].items() if k in arms) + ")", ""]
            hdr = "| drafting | context | kind | prompt tokens | " + " | ".join(f"{x} decode | {x} prefill | {x} first token s" for x in arms) + (" | decode B/A | prefill B/A |" if len(arms) == 2 else " |") + " decode by leg | steady |"
            L += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
            for t in d["table"]:
                cells = []
                for x in arms:
                    cells += [f"{A.fmt(t[x + '_decode'])} ({A.fmt(t[x + '_decode_range'][0])}-{A.fmt(t[x + '_decode_range'][1])})",
                              f"{A.fmt(t[x + '_prefill'], 0)} ({A.fmt(t[x + '_prefill_range'][0], 0)}-{A.fmt(t[x + '_prefill_range'][1], 0)})", A.fmt(t[x + "_first"], 2)]
                ratio = ""
                if len(arms) == 2:
                    q = lambda m: f"{(t['B_' + m] / t['A_' + m] - 1) * 100:+.1f}%" if t.get("A_" + m) and t.get("B_" + m) else "-"
                    ratio = f" {q('decode')} | {q('prefill')} |"
                legs = "; ".join(x + " " + " / ".join(A.fmt(v) for v in t.get(x + "_legs", [])) for x in arms)
                L.append(f"| {t['draft']} | {t['ctx']} | {t['kind']} | {A.fmt(t.get(arms[-1] + '_prompt'), 0)} | " + " | ".join(cells) + (" |" + ratio if ratio else " |")
                         + f" {legs} | {'NO (' + t['unsteady'] + ')' if t.get('unsteady') else 'yes'} |")
        if r["kind"] == "streams" and r.get("data", {}).get("table"):
            L += ["", f"## Streams: {r['name']} (variant {r.get('variant')})", "", "| at once | total tok/s, median (min-max) | per stream, median (min-max) | TTFT median / max s |", "|---|---|---|---|"]
            for t in r["data"]["table"]:
                L.append(f"| {t['conc']} | {A.fmt(t['agg'])} ({A.fmt(t['agg_range'][0])}-{A.fmt(t['agg_range'][1])}) | {A.fmt(t['stream'])} ({A.fmt(t['stream_range'][0])}-{A.fmt(t['stream_range'][1])}) | {A.fmt(t['ttft_med'], 2)} / {A.fmt(t['ttft_max'], 2)} |")
    if getattr(ctx, "mem", None):
        L += ["", "## Memory low points (MemAvailable while each server ran)", "", "| start | variant | this node GiB | peer GiB |", "|---|---|---|---|"]
        for n, v, h, p in ctx.mem:
            L.append(f"| {n} | {v} | {'-' if h is None else f'{h:.2f}'} | {'-' if p is None else f'{p:.2f}'} |")
    open(os.path.join(ctx.out, "report.md"), "w").write("\n".join(L) + "\n")
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--tier", default="quick", choices=TIERS)
    ap.add_argument("--build")
    ap.add_argument("--refs")
    ap.add_argument("--ref-build")
    ap.add_argument("--out")
    ap.add_argument("--only")
    ap.add_argument("--skip")
    ap.add_argument("--param", action="append", default=[], metavar="KEY=JSON", help="override a key of every selected cell")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--make-refs", action="store_true")
    ap.add_argument("--release")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    def term(sig, frm):  # a killed run still stops its server (the cells run inside try / finally)
        raise SystemExit(f"stopped by signal {sig}")
    for sg in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sg, term)
    prof = Profile(a.profile, build=a.build)
    build = os.path.abspath(a.build) if a.build else prof.vars["build"]
    ok, dig = corpus.check()
    if not ok:
        sys.exit(f"the prompt corpus changed (digest {dig}): update corpus.MANIFEST and make new references")
    A.degen_selfcheck()
    if a.list:
        tot, unknown, starts, last = 0, 0, 0, None
        est = lambda c: f"{c['est_s']:5d} s" if "est_s" in c else "      ?"
        for c in prof["engine"].get("checks", []):
            if selected(c, a):
                print(f"engine       {c['name']:30} {est(c)}  expect {c.get('expect', 'pass')}")
                tot, unknown = tot + c.get("est_s", 0), unknown + ("est_s" not in c)
        for c in prof.get("cells", []):
            if selected(c, a):
                print(f"{c['check']:12} {c['name']:30} {est(c)}  expect {c.get('expect', 'pass'):4}  variant {c.get('variant', '-')}")
                tot, unknown = tot + c.get("est_s", 0), unknown + ("est_s" not in c)
                if c["check"] == "speed":
                    starts, last = starts + len(c.get("order", "ABBA")) * len(c.get("drafts", {"on": {}})), None
                elif c.get("variant") != last:
                    starts, last = starts + 1, c.get("variant")
        tot += starts * START_S
        print(f"{a.tier} tier of {prof['name']}: about {tot / 60:.0f} min ({starts} server starts)"
              + (f"; {unknown} cells have no estimate yet (est_s in the profile, from a measured run)" if unknown else "")
              + ("" if prof.get("tested") else "; untested profile"))
        return 0
    tag = a.release if a.make_refs else (a.refs or prof.get("refs"))
    refs = Refs(prof["name"], tag)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    out = a.out or os.path.join(SUITE, "out", f"{prof['name']}-{'refs-' + str(tag) if a.make_refs else a.tier}-{stamp}")
    os.makedirs(out, exist_ok=True)
    ctx = Ctx(prof, refs, out, build, os.path.abspath(a.ref_build) if a.ref_build else None, a.tier)
    info = build_info(prof, build)
    ctx.log(f"profile {prof['name']}, build {info.get('head') or build}, out {out}")
    t_start = time.time()
    servers = Servers(ctx)
    if a.make_refs:
        if not a.release or not a.build:
            sys.exit("--make-refs needs --release TAG and --build <that release's build>")
        if os.path.exists(refs.dir) and not a.force:
            sys.exit(f"references for {tag} exist ({refs.dir}); they are never replaced silently (--force replaces them)")
        meta = {"release": tag, "profile": prof["name"], **info}
        for c in prof["engine"].get("checks", []):
            if c.get("make_ref"):
                ok, s, d = E.engine_check(ctx, dict(c, compare=None, pass_=None), os.path.join(out, f"engine-{c['name']}.log"))
                pr = E.pairs(open(os.path.join(out, f"engine-{c['name']}.log"), errors="replace").read(), c["compare"]["key"])
                ctx.store.setdefault("engine-refs", {})[c.get("ref_name", c["name"])] = pr
                ctx.log(f"engine reference {c['name']}: {len(pr)} values")
        if ctx.store.get("engine-refs"):
            refs.put("engine", ctx.store["engine-refs"], meta)
        R = prof["refs_make"]
        try:
            for mode in ("greedy", "sampled"):
                srv = servers.get(R[mode])
                t0 = time.time()
                refs.put(f"exact-{mode}", A.exact_refs(ctx, srv, mode), dict(meta, variant=R[mode], version=srv.health.get("version")))
                ctx.log(f"references exact-{mode}: {time.time() - t0:.0f} s")
                if mode == "sampled":
                    refs.put("seeded", A.seeded_run(ctx, srv, 1), dict(meta, variant=R[mode], version=srv.health.get("version")))
                    ctx.log("references seeded: done")
        finally:
            servers.stop()
        ctx.log(f"references for {tag} written to {refs.dir} in {(time.time() - t_start) / 60:.1f} min")
        return 0
    # engine checks first: nothing else runs on the machine meanwhile
    for c in prof["engine"].get("checks", []):
        if not selected(c, a):
            continue
        t0 = time.time()
        try:
            ok, s, d = E.engine_check(ctx, c, os.path.join(out, f"engine-{c['name']}.log"))
        except Exception as e:
            ok, s, d = False, f"error: {e}", {}
        exp = c.get("expect", "pass")
        res = "ERROR" if s.startswith("error:") else "SKIP" if d.get("skipped") else verdict(ok, exp)
        ctx.record({"kind": "engine", "name": c["name"], "expect": exp, "result": res, "summary": s, "seconds": time.time() - t0, "data": d})
    try:
        for c in prof.get("cells", []):
            if not selected(c, a):
                continue
            for kv in a.param:
                c[kv.split("=", 1)[0]] = json.loads(kv.split("=", 1)[1])
            t0 = time.time()
            exp = c.get("expect", "pass")
            missing = missing_requires(prof, build, c)
            if missing:
                ctx.record({"kind": c["check"], "name": c["name"], "variant": c.get("variant"), "expect": exp, "result": "SKIP",
                            "summary": f"skipped: {missing} not found", "seconds": 0, "data": {}})
                continue
            need = max(c.get("depth", 0), c.get("tokens", 0) if c["check"] in ("alternating", "longmid") else 0)
            if prof.get("context") and need > prof["context"]:
                ctx.record({"kind": c["check"], "name": c["name"], "variant": c.get("variant"), "expect": exp, "result": "SKIP",
                            "summary": f"needs {need} tokens of context, the profile has {prof['context']}", "seconds": 0, "data": {}})
                continue
            try:
                if c["check"] == "speed":
                    ok, s, d = run_speed(ctx, c, servers)
                else:
                    srv = servers.get(c["variant"])
                    ok, s, d = API[c["check"]](ctx, c, srv)
                res = verdict(ok, exp)
                if isinstance(d, dict) and d.get("degenerate"):
                    res = "FAIL"  # a speed on a repeating reply is never a result, whatever the cell expects
            except Exception as e:
                servers.stop()
                ok, s, d, res = False, f"error: {type(e).__name__}: {e}"[:600], {}, "ERROR"
            ctx.record({"kind": c["check"], "name": c["name"], "variant": c.get("variant"), "expect": exp, "result": res, "summary": s,
                        "seconds": time.time() - t0, "data": d})
    finally:
        servers.stop()
    good = write_report(ctx, a, info, t_start)
    ctx.log(f"{'PASS' if good else 'FAIL'}: report {os.path.join(out, 'report.md')}, {(time.time() - t_start) / 60:.1f} min")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
