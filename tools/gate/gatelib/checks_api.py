"""Model-neutral checks, all through the OpenAI API of a running server. Each takes (ctx, cell, srv) and returns
(ok, summary, data); ok None means informational (measured, nothing to fail)."""
import threading, time, statistics as st
from . import prompts as PR
from .client import key, answer, message

CHAT, COMP = "/v1/chat/completions", "/v1/completions"


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def spread(xs):
    xs = [x for x in xs if x is not None]
    return (min(xs), max(xs)) if xs else (None, None)


def fmt(x, nd=1):
    return "-" if x is None else f"{x:,.{nd}f}"


def together(fn, specs, delays=None):
    out = [None] * len(specs)

    def run(i):
        if delays:
            time.sleep(delays[i])
        out[i] = fn(*specs[i])
    th = [threading.Thread(target=run, args=(i,)) for i in range(len(specs))]
    for t in th:
        t.start()
        time.sleep(0.02)
    for t in th:
        t.join()
    return out


# ------------------------------------------------------------------ exact: every stream equals the same request alone

def exact_body(ctx, mode, msgs, maxt, seed):
    b = dict(ctx.prof.req("exact"), messages=msgs, max_tokens=maxt)
    b.update({"temperature": 0, "seed": seed} if mode == "greedy" else {"temperature": 0.8, "top_p": 0.95, "seed": seed})
    return b


def exact_refs(ctx, srv, mode):
    """each request of every scenario alone, one after the other (conversation turns built from the reference answers)"""
    c, P, R = srv.client, PR.exact_prompts(), {}
    one = lambda msgs, mt, sd: c.stream(CHAT, exact_body(ctx, mode, msgs, mt, sd))
    for k in P:
        R[k] = one(P[k], PR.MAXT[k], PR.SEED[k])
    for i in range(5):
        R[f"c{i}t1"] = one(PR.conv(i, 1), 80, 2000 + i)
        R[f"c{i}t2"] = one(PR.conv(i, 2, answer(R[f"c{i}t1"]["text"])), 80, 3000 + i)
    for i in range(8):
        ans = []
        for t in (1, 2, 3):
            R[f"p{i}t{t}"] = one(PR.pconv(i, t, ans), 60, 4000 + 10 * i + t)
            ans.append(answer(R[f"p{i}t{t}"]["text"]))
    return {k: {"text": v["text"], "finish": v["finish"], "deltas": v["deltas"]} for k, v in R.items()}


SCENARIOS = ["diff4", "diff8", "same4", "stagger", "longmid", "drop", "evict", "park8"]


def exact(ctx, cell, srv):
    mode = cell.get("mode", "greedy")
    ref = ctx.refs.get(f"exact-{mode}")
    c, P = srv.client, PR.exact_prompts()
    checks = []

    def go(k, drop_tokens=None, drop_s=None):
        return c.stream(CHAT, exact_body(ctx, mode, P[k], PR.MAXT[k], PR.SEED[k]), drop_tokens, drop_s)

    def chk(scen, k, got, want_key=None):
        w = ref[want_key or k]
        ok = got["text"] == w["text"] and got["finish"] == w["finish"]
        t = got.get("timings") or {}
        checks.append({"scen": scen, "key": k, "ok": ok, "deltas": got["deltas"], "want": w["deltas"], "ttft": got["ttft"], "cached": got["cached"],
                       "drafts": [t.get("draft_n"), t.get("draft_n_accepted")]})
        if not ok:
            ctx.log(f"    {scen} {k}: DIFF ({got['deltas']} / {w['deltas']} deltas, finish {got['finish']} / {w['finish']})")
    scen = cell.get("scenarios", SCENARIOS)
    if "diff4" in scen:
        ks = ["code", "prose", "k8", "list"]
        for k, r in zip(ks, together(go, [(k,) for k in ks])):
            chk("diff4", k, r)
    if "diff8" in scen:
        ks = ["code", "prose", "k8", "list", "q5", "r6", "r7", "r8"]
        for k, r in zip(ks, together(go, [(k,) for k in ks])):
            chk("diff8", k, r)
    if "same4" in scen:
        for i, r in enumerate(together(go, [("list",)] * 4)):
            chk("same4", f"list#{i}", r, "list")
    if "stagger" in scen:
        ks = ["prose", "code", "q5", "k8"]
        for k, r in zip(ks, together(go, [(k,) for k in ks], delays=[0, 0.7, 1.4, 2.1])):
            chk("stagger", k, r)
    if "longmid" in scen:
        ks = ["list", "code", "prose", "k30"]
        for k, r in zip(ks, together(go, [(k,) for k in ks], delays=[0, 0, 0, 2.0])):
            chk("longmid", k, r)
    if "drop" in scen:
        rs = together(go, [("code",), ("prose", 30), ("k8",), ("list",), ("q5", None, 0.3)], delays=[0, 0, 0, 0, 0.1])
        for k, r in zip(["code", "k8", "list"], [rs[0], rs[2], rs[3]]):
            chk("drop", k, r)
        for k in ("q5", "prose"):
            chk("drop", k + "-again", go(k), k)
    if "evict" in scen:
        for i in range(5):
            chk("evict", f"c{i}t1", c.stream(CHAT, exact_body(ctx, mode, PR.conv(i, 1), 80, 2000 + i)))
        for i in range(5):
            chk("evict", f"c{i}t2", c.stream(CHAT, exact_body(ctx, mode, PR.conv(i, 2, answer(ref[f"c{i}t1"]["text"])), 80, 3000 + i)))
    if "park8" in scen:
        ans = [[answer(ref[f"p{i}t{t}"]["text"]) for t in (1, 2, 3)] for i in range(8)]
        for t in (1, 2, 3):
            for i in range(8):
                chk("park8", f"p{i}t{t}", c.stream(CHAT, exact_body(ctx, mode, PR.pconv(i, t, ans[i]), 60, 4000 + 10 * i + t)))
    bad = [f"{x['scen']}/{x['key']}" for x in checks if not x["ok"]]
    resumed = sum(1 for x in checks if x["scen"] == "park8" and x["key"][-1] != "1" and (x["cached"] or 0) > 0)
    s = f"{len(checks) - len(bad)} of {len(checks)} streams equal their reference" + (f"; park8 later turns resumed {resumed} of 16" if "park8" in scen else "")
    if bad:
        s += "; differ: " + ", ".join(bad[:12]) + (" ..." if len(bad) > 12 else "")
    ok = not bad
    # drafts_save_as / drafts_compare_to: each one-at-a-time request's drafting (drafted, accepted; evict and park8, where
    # nothing else runs beside it) against another cell's, e.g. a drafter-state change that must draft exactly as before
    dr = {f"{x['scen']}/{x['key']}": x["drafts"] for x in checks if x["scen"] in ("evict", "park8")}
    if cell.get("drafts_save_as"):
        ctx.store[cell["drafts_save_as"]] = dr
    if cell.get("drafts_compare_to"):
        other = ctx.store.get(cell["drafts_compare_to"])
        diff = [k for k in dr if other is None or other.get(k) != dr[k]]
        same = other is not None and bool(dr) and not diff
        acc = sum((v[1] or 0) for v in dr.values())
        s += f"; drafting equal to {cell['drafts_compare_to']}: " + (f"all {len(dr)} ({acc} drafts accepted)" if same else
             "NO " + ("(not run)" if other is None else f"{len(diff)} of {len(dr)}: " + ", ".join(f"{k} {dr[k]} vs {other.get(k)}" for k in diff[:6])))
        ok = ok and same
    return ok, s, {"checks": checks}


# ------------------------------------------------------------------ seeded sampling: same tokens whatever the drafting

def seeded_jobs():
    return [(f"p{i}s{j}", PR.PEN_PROMPTS[i], PR.PEN_PARAMS[j], 77 + 10 * i + j) for i in range(4) for j in range(4)]


def seeded_run(ctx, srv, conc):
    out = {}

    def go(k, p, prm, seed):
        body = dict(ctx.prof.req("exact"), messages=PR.user(p), max_tokens=220, seed=seed, **prm)
        out[k] = key(message(srv.client.post(CHAT, body)))
    jobs = seeded_jobs()
    if conc <= 1:
        for j in jobs:
            go(*j)
    else:
        for g in range(0, len(jobs), conc):
            together(go, jobs[g:g + conc])
    return out


def seeded(ctx, cell, srv):
    ref = ctx.refs.get("seeded")
    res = {}
    for conc in cell.get("conc", [1, 4]):
        got = seeded_run(ctx, srv, conc)
        res[conc] = [k for k in ref if got.get(k) != ref[k]]
    n = len(ref)
    s = "; ".join(f"{n - len(b)} of {n} equal the reference ({'alone' if c == 1 else f'{c} at once'})" for c, b in res.items())
    return all(not b for b in res.values()), s, {"differ": {str(c): b for c, b in res.items()}}


# ------------------------------------------------------------------ degenerate replies

# A speed measured on a reply that repeats itself is not a speed: drafting (copy drafts above all) accepts a repeating
# reply almost whole. Every speed and streams cell measures the share of each reply's word 8-grams that repeat an
# earlier 8-gram of the same reply, and fails above DEGEN_MAX whatever its expect says. Measured on Qwen4-35B (2026-12-07):
# real replies to the speed prompts repeat 0-1% (short, 8K and 32K tasks, code and prose); the old bare-continuation
# 8K / 32K prompts repeated 54-94% (prose) and up to 56% (code).
DEGEN_MAX = 0.10


def self_repeat(text, n=8):
    ws = (text or "").split()
    seen, rep = set(), 0
    for i in range(len(ws) - n + 1):
        g = tuple(ws[i:i + n])
        rep += g in seen
        seen.add(g)
    return rep / max(1, len(ws) - n + 1)


def degen_selfcheck():
    """the guard itself, checked at every start: a looping reply trips it, an ordinary one does not"""
    loop = "## The stone valley\n\n" + "The shepherd kept a list of every island that was lowered that winter. " * 20
    fresh = ("Tea began in southwest China, where leaves were first chewed or boiled as medicine. Under the Tang "
             "dynasty it became a daily drink, pressed into cakes and whisked into hot water; Lu Yu wrote the first "
             "book about it. Monks carried it to Japan, Dutch and Portuguese ships brought it to Europe, and by the "
             "eighteenth century it was taxed, smuggled and fought over across the British Empire.")
    a, b = self_repeat(loop), self_repeat(fresh)
    if not (a > DEGEN_MAX >= b):
        raise SystemExit(f"degenerate-reply guard broken: looping text {a:.2f}, ordinary text {b:.2f}, limit {DEGEN_MAX}")


# ------------------------------------------------------------------ streams: 1 / 2 / 4 / 8 at once

def streams(ctx, cell, srv):
    c, kind, cellk = srv.client, cell.get("kind", "code"), cell.get("cell", "short")
    ntok, runs = cell.get("tokens", 256), cell.get("runs", 3)
    if cellk == "short":
        bodies = [(CHAT, dict(ctx.prof.req("thinking_off"), messages=PR.user(p), max_tokens=ntok, temperature=0)) for p in PR.BENCH_SHORT[kind]]
    else:
        n = int(cellk.rstrip("k")) * 1024
        bodies = [(CHAT, dict(ctx.prof.req("thinking_off"), messages=PR.bench_task(n, kind, i), max_tokens=ntok, temperature=0)) for i in range(8)]
    rows, single, mismatch, worst = [], {}, 0, 0.0
    # "warmup": false records the first request too (a fresh prompt: no warm-up run that would put it in the prompt cache)
    first = 1 if cell.get("warmup", True) else 0
    for conc in cell.get("conc", [1, 2, 4]):
        idx = list(range(conc))
        groups = [[j] for j in range(max(cell.get("conc", [1, 2, 4])))] if conc == 1 else [idx]
        for g in groups:
            for run in range(runs + 1):
                t0 = time.time()
                rs = together(lambda j: c.stream(*bodies[j]), [(j,) for j in g])
                wall = max(t0 + r["wall"] for r in rs) - t0
                tok = sum(r["ct"] or 0 for r in rs)
                for j, r in zip(g, rs):
                    k = key(r["text"])
                    worst = max(worst, self_repeat(r["text"]))
                    if conc == 1 and run >= first:
                        single.setdefault(j, set()).add(k)
                    elif conc > 1 and j in single and k not in single[j]:
                        mismatch += 1
                if run >= first:
                    rows.append({"conc": conc, "agg": tok / wall, "dec": [r["dec"] for r in rs], "ttft": [r["ttft"] for r in rs], "cached": [r["cached"] for r in rs]})
    table = []
    for conc in cell.get("conc", [1, 2, 4]):
        rr = [r for r in rows if r["conc"] == conc]
        if conc == 1:
            agg = [r["agg"] for r in rr]
        else:
            agg = [r["agg"] for r in rr]
        dec = [d for r in rr for d in r["dec"]]
        tt = [t for r in rr for t in r["ttft"]]
        table.append({"conc": conc, "agg": med(agg), "agg_range": spread(agg), "stream": med(dec), "stream_range": spread(dec), "ttft_max": max(t for t in tt if t is not None), "ttft_med": med(tt)})
    nondet = sum(1 for v in single.values() if len(v) > 1)
    s = " | ".join(f"{t['conc']}: {fmt(t['agg'])} tok/s ({fmt(t['agg_range'][0])}-{fmt(t['agg_range'][1])}), per stream {fmt(t['stream'])}, TTFT max {fmt(t['ttft_max'], 2)} s" for t in table)
    ok = mismatch == 0 and nondet == 0
    if not ok:
        s += f"; TEXT: {mismatch} streams differ from the same prompt alone, {nondet} prompts gave two texts alone"
    s += f"; replies repeat at most {worst * 100:.0f}% of their 8-grams"
    degenerate = worst > DEGEN_MAX
    if degenerate:
        s = f"DEGENERATE reply ({worst * 100:.0f}% of its 8-grams repeat, limit {DEGEN_MAX * 100:.0f}%): the speed is not valid; " + s
        ok = False
    # save_as / compare_to: the replies alone (one text a prompt) against another cell's, e.g. drafting on against off
    texts = {j: sorted(v)[0] for j, v in single.items()}
    if cell.get("save_as"):
        ctx.store[cell["save_as"]] = texts
    if cell.get("compare_to"):
        other = ctx.store.get(cell["compare_to"])
        diff = [j for j in texts if other is None or other.get(j) != texts[j]]
        same = other is not None and not diff
        s += f"; replies equal to {cell['compare_to']}: {'all ' + str(len(texts)) if same else 'NO ' + ('(not run)' if other is None else str(diff))}"
        ok = ok and same
    return ok, s, {"table": table, "rows": rows, "repeat_max": worst, "degenerate": degenerate}


# ------------------------------------------------------------------ runaway: real tasks with the model's own defaults end

RUNAWAY_EXTRA = ["A bat and a ball cost 1.10 in total. The bat costs 1.00 more than the ball. How much does the ball cost?",
                 "How many times does the letter r occur in the word strawberry? Explain briefly.",
                 "Is 221 a prime number? Show your reasoning briefly.",
                 "Plan a three-day trip to Lisbon for someone who likes museums and food."]


def _parts(text):
    """(reasoning, answer, tool calls) of a streamed text (client.stream markers)"""
    out = {"\x01": "", "\x02": "", "\x03": ""}
    cur = None
    for ch in text or "":
        if ch in out:
            cur = ch
        elif cur:
            out[cur] += ch
    return out["\x01"], out["\x02"], out["\x03"]


def runaway(ctx, cell, srv):
    """`n` real tasks (code, prose, short reasoning) sent `conc` at once with the request the profile names (`request`, default
    the model's own sampling and reasoning defaults) and a `max_tokens` budget. Passes when every reply ends by itself (finish
    stop or tool_calls, not length), has an answer, and neither its reasoning nor its answer loops (8-gram repeat share at most
    DEGEN_MAX). A cell with a small max_tokens and "expect": "red" checks that the check sees a reply that does not end."""
    c = srv.client
    tasks = (PR.BENCH_SHORT["code"][:3] + PR.BENCH_SHORT["prose"][:3] + RUNAWAY_EXTRA)[:cell.get("n", 8)]
    req = ctx.prof.req(cell.get("request", "runaway"))
    maxt, conc = cell.get("max_tokens", 8192), cell.get("conc", 4)
    bodies = [(CHAT, dict(req, messages=PR.user(t), max_tokens=maxt)) for t in tasks]
    res = []
    for i in range(0, len(bodies), conc):
        res += together(lambda j: c.stream(*bodies[j]), [(j,) for j in range(i, min(len(bodies), i + conc))])
    bad, toks, rtoks = [], [], []
    for t, r in zip(tasks, res):
        rs, ans, calls = _parts(r["text"])
        u = r["usage"] or {}
        toks.append(u.get("completion_tokens") or 0)
        rtoks.append((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        why = []
        if r["finish"] not in ("stop", "tool_calls"):
            why.append(f"finish {r['finish']}")
        if not ans.strip() and not calls:
            why.append("no answer")
        for name, part in (("reasoning", rs), ("answer", ans)):
            rep = self_repeat(part)
            if rep > DEGEN_MAX:
                why.append(f"{name} loops ({rep * 100:.0f}% of its 8-grams repeat)")
        if why:
            bad.append(f"'{t[:40]}': " + ", ".join(why))
    ok = not bad
    s = (f"{len(tasks) - len(bad)}/{len(tasks)} replies ended by themselves within {maxt} tokens; completion tokens median "
         f"{fmt(med(toks), 0)} (max {max(toks)}), reasoning median {fmt(med(rtoks), 0)} (max {max(rtoks)})")
    if bad:
        s += "; " + "; ".join(bad)
    return ok, s, {"tokens": toks, "reasoning_tokens": rtoks, "bad": bad}


# ------------------------------------------------------------------ multi-turn chat at depth (prompt cache)

TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a text file of the project.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def pcache_chat(ctx, cell, srv):
    """a chat at `depth` tokens with thinking and a tool; each turn resends the history. Saved under save_as; compare_to checks
    every turn's reply against another run (the same chat on a server with the cache off)."""
    depth, nturns = cell.get("depth", 88000), cell.get("turns", 5)
    doc = PR.context(depth, "code", f"chat{depth}")
    msgs = [{"role": "system", "content": "You are a careful coding assistant. You can read files with read_file."},
            {"role": "user", "content": "Here is a long excerpt of a project.\n\n" + doc + "\n\nIn two sentences: what kind of project is this?"}]
    follow = [{"role": "user", "content": "Open the file docs/NOTES.md with read_file and tell me what it says."},
              {"role": "user", "content": "Thanks. Name one function from the excerpt above that handles errors, in one line."},
              {"role": "user", "content": "Summarise our conversation in one sentence."}]
    turns = []
    while len(turns) < nturns:
        r = srv.client.stream(CHAT, dict(ctx.prof.req("thinking_low"), messages=msgs, tools=TOOLS, max_tokens=600, temperature=0, seed=7))
        turns.append({"turn": len(turns) + 1, "id": r["id"], "prompt": r["pt"], "cached": r["cached"], "key": key(r["text"]), "finish": r["finish"],
                      "tool_call": "\x03" in r["text"], "ttft": r["ttft"]})
        am = {"role": "assistant", "content": answer(r["text"])}
        if "\x03" in r["text"]:
            msgs.append(am)
            am["tool_calls"] = [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"docs/NOTES.md\"}"}}]
            msgs.append({"role": "tool", "tool_call_id": "call_1", "content": "# NOTES\n\nBuild with the release profile. Settings come from the environment.\n"})
            if follow and follow[0]["content"].startswith("Open"):
                follow.pop(0)
            continue
        msgs.append(am)
        if not follow:
            break
        msgs.append(follow.pop(0))
    done = srv.done()
    for t in turns:
        t["first_s"] = (done.get(t["id"]) or {}).get("first")
    if cell.get("save_as"):
        ctx.store[cell["save_as"]] = turns
    s = "turns: " + ", ".join(f"{t['turn']}: {t['prompt']} tok, cached {t['cached']}, first token {fmt(t['first_s'], 2)} s" for t in turns)
    ok = None
    if cell.get("compare_to"):
        other = ctx.store.get(cell["compare_to"])
        if other is None:
            return False, "nothing to compare with (run the cell it names first)", {"turns": turns}
        diff = [t["turn"] for t, o in zip(turns, other) if t["key"] != o["key"] or t["finish"] != o["finish"]]
        ok = not diff and len(turns) == len(other)
        s += f"; replies equal to {cell['compare_to']}: {'all ' + str(len(turns)) if ok else 'NO, turns ' + str(diff)}"
    if cell.get("expect_cached"):
        later = [t for t in turns[1:] if not t["cached"]]
        ok = (ok is not False) and not later
        if later:
            s += f"; turns without cached tokens: {[t['turn'] for t in later]}"
    if cell.get("expect_cached_prev"):
        # every later turn resumes the whole previous prompt (all but its last token, rounded down to the engine's
        # snapshot grid `cached_grid`): a resume that falls back to an earlier cut is a cache fault even when the replies
        # stay equal
        g = cell.get("cached_grid", 1)
        short = [t["turn"] for p, t in zip(turns, turns[1:]) if t["cached"] < (p["prompt"] - 1) // g * g]
        ok = (ok is not False) and not short
        if short:
            s += f"; turns that did not resume the previous prompt: {short}"
    if cell.get("expect_log"):
        # a server log line the cell must have caused (e.g. a shared K / V pool giving pages back)
        import re
        n = len(re.findall(cell["expect_log"], open(srv.logpath, errors="replace").read()))
        ok = (ok is not False) and n > 0
        s += f"; server log /{cell['expect_log']}/: {n} line(s) so far"
    s += "; a tool call was made" if any(t["tool_call"] for t in turns) else "; the model made no tool call"
    return ok, s, {"turns": turns}


# ------------------------------------------------------------------ alternating conversations (park pool / lane switch)

def alternating(ctx, cell, srv):
    n, rounds, tokens = cell.get("conversations", 8), cell.get("rounds", 2), cell.get("tokens", 10000)
    convs = [PR.user(f"Document {i}:\n" + PR.context(tokens, "code" if i % 2 == 0 else "prose", f"alt{tokens}-{i}") + "\nWhat is this document about? One sentence.")
             for i in range(n)]
    recs = []
    for rd in range(rounds):
        for i in range(n):
            r = srv.client.stream(CHAT, dict(ctx.prof.req("thinking_none"), messages=convs[i], max_tokens=64, temperature=0, seed=5))
            recs.append({"round": rd, "conv": i, "id": r["id"], "prompt": r["pt"], "cached": r["cached"], "key": key(r["text"]), "ttft": r["ttft"]})
            convs[i] = convs[i] + [{"role": "assistant", "content": answer(r["text"])},
                                   {"role": "user", "content": f"Thanks. Question {rd + 1}: what else does it contain? One sentence."}]
    done = srv.done()
    for x in recs:
        x["first_s"] = (done.get(x["id"]) or {}).get("first")
    later = [x for x in recs if x["round"] > 0]
    fs = [x["first_s"] for x in later]
    lo, hi = spread(fs)
    ptok = med([x["prompt"] for x in later])
    s = f"{n} conversations of ~{fmt(ptok, 0)} tokens, {rounds} rounds: a switch back answers after {fmt(med(fs), 2)} s (median; {fmt(lo, 2)}-{fmt(hi, 2)}), first round {fmt(med([x['first_s'] for x in recs if x['round'] == 0]), 2)} s"
    s += f", resumed {sum(1 for x in later if (x['cached'] or 0) > 0)} of {len(later)}"
    ok = None
    if cell.get("save_as"):
        ctx.store[cell["save_as"]] = recs
    if cell.get("compare_to"):
        other = ctx.store.get(cell["compare_to"]) or []
        diff = [(a["round"], a["conv"]) for a, b in zip(recs, other) if a["key"] != b["key"]]
        ok = bool(other) and not diff
        s += f"; replies equal to {cell['compare_to']}: {'yes' if ok else 'NO ' + str(diff[:6])}"
    return ok, s, {"turns": recs}


# ------------------------------------------------------------------ a long prompt arriving beside decoding streams

def longmid(ctx, cell, srv):
    ndec, tokens, after = cell.get("decoders", 3), cell.get("tokens", 30000), cell.get("after_s", 4.0)
    stamps = [[] for _ in range(ndec)]

    def dec(i):
        srv.client.stream(CHAT, dict(ctx.prof.req("thinking_none"), messages=PR.user(f"Write a long story about a lighthouse keeper number {i}, at least 1500 words."),
                                     max_tokens=1400, temperature=0), stamps=stamps[i])
    th = [threading.Thread(target=dec, args=(i,)) for i in range(ndec)]
    for t in th:
        t.start()
    time.sleep(after)
    ta = time.time()
    big = PR.user(f"Run {ta}. Here is a large source file:\n" + PR.context(tokens, "code", f"longmid{tokens}") + "\nName three functions in it.")
    r = srv.client.stream(CHAT, dict(ctx.prof.req("thinking_none"), messages=big, max_tokens=32, temperature=0))
    for t in th:
        t.join()
    ttft = r["ttft"]
    rate = lambda s, a, b: sum(1 for x in s if a <= x < b) / (b - a) if b > a else 0
    before = [rate(s, ta - 3.0, ta) for s in stamps]
    during = [rate(s, ta + 0.5, ta + ttft) for s in stamps]
    first = (srv.done().get(r["id"]) or {}).get("first")
    # the pauses a decoding stream sees while the long prompt is read (gaps between its streamed chunks)
    gaps = sorted(b - a for st in stamps for a, b in zip([x for x in st if ta - 0.5 <= x <= ta + ttft + 0.5],
                                                          [x for x in st if ta - 0.5 <= x <= ta + ttft + 0.5][1:]))
    gmax = gaps[-1] if gaps else None
    gp95 = gaps[int(len(gaps) * 0.95)] if gaps else None
    s = (f"{fmt(r['pt'], 0)}-token prompt beside {ndec} decoding streams: first token after {fmt(ttft, 1)} s (server {fmt(first, 1)} s); "
         f"the streams {fmt(min(before))}-{fmt(max(before))} tok/s before, {fmt(min(during))}-{fmt(max(during))} during; "
         f"pause p95 {fmt(gp95, 2)} s, longest {fmt(gmax, 2)} s")
    return None, s, {"ttft": ttft, "server_first": first, "prompt": r["pt"], "before": before, "during": during, "gap_p95": gp95, "gap_max": gmax}


# ------------------------------------------------------------------ speed cells (one leg = one server start)

def speed_leg(ctx, cell, srv):
    """every (context, kind) cell: one unscored request, then `runs` scored ones; cold unless the variant keeps a cache"""
    out = []
    ntok = cell.get("tokens", 256)
    for ctxk in cell.get("contexts", ["short", "8k", "32k"]):
        for kind in cell.get("kinds", ["code", "prose"]):
            if ctxk == "short":
                # "<kind>+think": the same prompt with thinking (low effort); kind "tool" offers the suite's read_file tool
                base = kind.split("+")[0]
                rq = "thinking_low" if kind.endswith("+think") else "thinking_off"
                body, path = dict(ctx.prof.req(rq), messages=PR.user(PR.BENCH_SHORT[base][0]), max_tokens=ntok, temperature=0), CHAT
                if base == "tool":
                    body["tools"] = TOOLS
            else:
                rq = "thinking_low" if kind.endswith("+think") else "thinking_off"
                body, path = dict(ctx.prof.req(rq), messages=PR.bench_task(int(ctxk.rstrip("k")) * 1024, kind, 0), max_tokens=ntok, temperature=0), CHAT
            ids, keys, worst = [], set(), 0.0
            for run in range(cell.get("runs", 3) + 1):
                r = srv.client.stream(path, body)
                worst = max(worst, self_repeat(r["text"]))
                if run > 0:
                    ids.append((r["id"], r["dec"], r["pt"]))
                    keys.add(key(r["text"]))
            done = srv.done()
            for i, dcl, pt in ids:
                d = done.get(i) or {}
                pre = (d["prompt"] - d["cached"]) / d["first"] if d.get("first") else None
                out.append({"ctx": ctxk, "kind": kind, "prompt": pt, "decode": d.get("tps"), "decode_client": dcl, "first": d.get("first"),
                            "prefill": pre, "texts": len(keys), "repeat": worst})
    return out
