"""Tool-use check: a model behind this server can call tools the way a coding agent (pi and the like) needs.

Cell:
  {"check": "tools", "name": "tools-quick", "tier": "quick", "variant": "default", "n": 32, "conc": 4, "est_s": 90}

  n           single requests (the eight TASKS in turn, other seeds; every second one not streamed); conc: at once
  min_called  share of them that must call a tool (default 0.9)
  max_tokens  default 4096; request: a profile request setting to start from (default none: the model's own settings)
  plant       "name" / "args" / "result": spoils one thing on the client side; such a cell has "expect": "red"

It fails when, in any reply, a call names a tool that was not offered (Muse wrote `bash.exec` for `bash` in 42 of 67 calls and every
other check passed), the arguments are not a JSON object with the required keys and the schema's types, a call has no id, the finish
reason of a reply with calls is not tool_calls, or call markup shows in the answer. Then two conversations go on with a tool result: the
answer must hold the value that only the right call's result has. Sampled, no references: it checks the form of a call, not its wording.
"""
import json, re
from collections import Counter

CHAT = "/v1/chat/completions"
S, N = {"type": "string"}, {"type": "integer"}


def _tool(name, text, props, need):
    return {"type": "function", "function": {"name": name, "description": text,
            "parameters": {"type": "object", "properties": props, "required": need}}}


TOOLS = [
    _tool("read", "Read the contents of a file. Supports text files and images.", {"path": S, "offset": N, "limit": N}, ["path"]),
    _tool("bash", "Execute a bash command in the current working directory. Returns stdout and stderr.", {"command": S, "timeout": N}, ["command"]),
    _tool("edit", "Edit a file using exact text replacement.", {"path": S, "edits": {"type": "array", "items": {"type": "object",
          "properties": {"oldText": S, "newText": S}, "required": ["oldText", "newText"]}}}, ["path", "edits"]),
    _tool("write", "Write content to a file, creating it if needed.", {"path": S, "content": S}, ["path", "content"]),
]
SYSTEM = ("You are an expert coding assistant in a coding agent harness. You help users by reading files, executing commands, editing code "
          "and writing new files. You know nothing about the user's files until you use a tool.")
TASKS = ["List the files here and tell me what this project is.", "Run the tests and report the result.",
         "Read README.md and summarise it.", "Show me lines 200 to 240 of src/server.py.",
         "Find out why logs/app.log has errors at 14:10.", "Write a hello world script to hello.py.",
         "Check the free disk space, with a timeout of 20 seconds on the command.", "In config.ini, replace the text port=80 with port=8080."]
# (question, what the right call's arguments hold, its result, what the answer must hold); any other call gets a file list
FOLLOW = [("What is the door code in notes.txt?", r"notes\.txt", "Meeting moved to Tuesday.\nThe door code is 47193.\n", r"47193"),
          ("Run `make test` once, nothing else, and tell me how many tests fail.", r"make\b.*\btest", "ran 312 tests in 8.1s\n295 passed, 17 failed\n", r"\b(17|seventeen)\b")]
LISTING = "Makefile\nREADME.md\nnotes.txt\nsrc\ntests\n"
MARKUP = re.compile(r"<\|[a-z_]+\|>|</?atem:|</?tool_calls?>|<function=|<parameter=|<｜|｜DSML｜|<arg_key>")
TYPES = {"string": str, "integer": int, "array": list, "object": dict}


def _fits(v, schema):
    t = TYPES.get(schema.get("type"))
    if t and (not isinstance(v, t) or (t is int and isinstance(v, bool))):
        return False
    if t is list:
        return all(_fits(x, schema.get("items", {})) for x in v)
    if t is dict:
        return all(k in v for k in schema.get("required", [])) and all(_fits(v[k], s) for k, s in schema.get("properties", {}).items() if k in v)
    return True


def _streamed(r):
    """answer text and calls ([name, arguments]) of a streamed reply's text key"""
    text, calls = "", {}
    for mark, piece in re.findall(r"([\x01\x02\x03])([^\x01\x02\x03]*)", r["text"]):
        if mark == "\x02":
            text += piece
        elif mark == "\x03":
            for tc in json.loads(piece):
                f, c = tc.get("function") or {}, calls.setdefault(tc.get("index", 0), ["", ""])
                c[0] += f.get("name") or ""
                c[1] += f.get("arguments") or ""
    return text, [calls[i] for i in sorted(calls)]


def _ask(c, body, stream):
    """-> answer, calls, finish, message problems"""
    if stream:
        r = c.stream(CHAT, body)
        text, calls = _streamed(r)
        return text, calls, r["finish"], []
    d = c.post(CHAT, body)
    ch = (d.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    tcs = m.get("tool_calls") or []
    bad = ["a call without an id"] if any(not t.get("id") for t in tcs) else []
    if "error" in d:
        bad.append(f"server error {str(d['error'])[:200]}")
    return m.get("content") or "", [[t["function"].get("name"), t["function"].get("arguments")] for t in tcs], ch.get("finish_reason"), bad


def problems(text, calls, finish):
    """what is wrong with one reply (a list of short texts)"""
    offered, out = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}, []
    for name, args in calls:
        if name not in offered:
            out.append(f"tool {name!r} was not offered")
            continue
        try:
            a = json.loads(args)
        except (TypeError, ValueError):
            out.append(f"{name}: arguments are not JSON: {str(args)[:80]!r}")
            continue
        if not _fits(a, offered[name]):
            out.append(f"{name}: arguments do not fit the schema: {str(args)[:120]}")
    if calls and finish != "tool_calls":
        out.append(f"finish {finish!r} on a reply with calls")
    if MARKUP.search(text):
        out.append(f"call markup in the answer: {MARKUP.search(text).group(0)!r}")
    return out


def tools(ctx, cell, srv):
    from .checks_api import together
    c, plant, n, conc = srv.client, cell.get("plant"), cell.get("n", 32), cell.get("conc", 4)
    base = dict(ctx.prof.req(cell["request"]) if cell.get("request") else {}, tools=TOOLS, max_tokens=cell.get("max_tokens", 4096))
    msgs = lambda q: [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    rows, names = [], Counter()

    def one(i):
        # the stream half alternates between rounds of TASKS, so every task runs both ways
        stream = (i + i // len(TASKS)) % 2 == 0
        text, calls, fin, bad = _ask(c, dict(base, messages=msgs(TASKS[i % len(TASKS)]), seed=1000 + i), stream)
        if plant == "name" and i == 0 and calls:
            calls[0][0] = f"{calls[0][0]}.exec"
        if plant == "args" and i == 0 and calls:
            calls[0][1] = calls[0][1][:-1]
        return {"task": TASKS[i % len(TASKS)], "stream": stream, "calls": calls, "finish": fin, "answer": text[:300], "bad": bad + problems(text, calls, fin)}

    for k in range(0, n, conc):
        rows += together(one, [(i,) for i in range(k, min(n, k + conc))])
    for r in rows:
        if r is None:
            raise RuntimeError("a tool request failed (see the traceback above)")
        names.update(x[0] for x in r["calls"])
    called = sum(1 for r in rows if r["calls"])
    bad = [f"{r['task'][:40]!r}: {'; '.join(r['bad'])}" for r in rows if r["bad"]]
    # a call, its result, the answer
    follow = []
    for j, (q, right, result, want) in enumerate(FOLLOW):
        m = msgs(q)
        text, calls, fin, b = _ask(c, dict(base, messages=m, seed=2000 + j), False)
        b += problems(text, calls, fin)
        for step in range(6):
            if not calls or b:
                break
            tcs = [{"id": f"call_{j}_{step}_{x}", "type": "function", "function": {"name": a, "arguments": g}} for x, (a, g) in enumerate(calls)]
            m.append({"role": "assistant", "content": text or None, "tool_calls": tcs})
            m += [{"role": "tool", "tool_call_id": t["id"], "content": LISTING if not re.search(right, t["function"]["arguments"])
                   else "(no output)" if plant == "result" else result} for t in tcs]
            text, calls, fin, b = _ask(c, dict(base, messages=m, seed=2000 + j), step % 2 == 0)
            b += problems(text, calls, fin)
        if not b and not re.search(want, text):
            b = [f"the answer does not hold the tool's result: {text[:160]!r}"]
        follow.append({"task": q, "answer": text[:300], "bad": b})
        bad += [f"{q[:40]!r} with the result: {'; '.join(b)}"] if b else []
    low = called < cell.get("min_called", 0.9) * n
    s = (f"{n - sum(1 for r in rows if r['bad'])} of {n} replies well formed, {called} called a tool ({', '.join(f'{k} {v}' for k, v in names.most_common())}); "
         f"{sum(1 for f in follow if not f['bad'])} of {len(follow)} used the tool's result")
    if low:
        s += f" | too few replies called a tool (at least {cell.get('min_called', 0.9) * 100:.0f}%)"
    if bad:
        s += " | " + " | ".join(bad[:6]) + (f" | and {len(bad) - 6} more" if len(bad) > 6 else "")
    return not bad and not low, s, {"replies": rows, "follow": follow, "names": dict(names)}
