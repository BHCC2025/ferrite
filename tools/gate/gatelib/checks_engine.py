"""Engine self-tests: commands from the profile ("engine.checks"), run with no server up. A check passes when its output matches
`pass` and does not match `fail`; with `compare` it also extracts (key, value) pairs by a regex and compares them with another
check's run ("with": a name) or with the references of the release ("with": "refs"). `save` keeps a run for later compares.

More keys (all optional):
- `requires`: a path or a list of paths; a missing one reports the check as SKIP (an engine piece or a fixture not there yet).
- `bounds`: [{"rx": REGEX with one number group, "max": X, "min": Y, "label": TEXT}]: every match must lie inside; no match
  fails the check (a number the tool stopped printing is not a pass).
- `tp2`: true runs the command on both nodes: rank 1 on the profile's `peer` over ssh (same paths; the tool binary must be
  byte-identical there), rank 0 here; `{rank}` in the command and env is 0 / 1. The check passes only when both ranks exit
  0 and rank 0's output passes. Both GPUs must be idle at the start (no locks are taken: the tools do not lock, and a
  profile never wraps a tool in flock). `timeout_s` (default 1800) bounds each rank.
Strings may use {out} (this run's output folder) besides the profile's variables.

Engine lock (opt-in): with `"engine_lock": true` in the profile's `engine` block, every local (non-tp2) engine command
runs holding the node's GPU lock (FERRITE_GPU_LOCK, default /var/tmp/ferrite-gpu.lock) exclusively, so nothing else
model-sized starts beside it. It waits for the lock (`engine_lock_wait_s`, default 3600; then the check fails). A tool
that takes the lock itself (kl.sh, tp2.sh, the serve scripts) must be marked `"self_locks": true` on its check: it is
never wrapped, because holding the lock around a tool that locks again deadlocks (the 0.9.8 round hung on it)."""
import os, re, glob, shlex, subprocess, time, hashlib, fcntl


def _subst(ctx, s, rank=None):
    prof, E = ctx.prof, ctx.prof["engine"]
    over = {"build": ctx.build, "out": ctx.out}
    if rank is not None:
        over["rank"] = str(rank)
    tool = prof.sub(E.get("tool", ""), **over)
    return prof.sub(s, tool=tool, **over)


def _env_cmd(ctx, chk, rank=None):
    E = ctx.prof["engine"]
    sub = lambda s: _subst(ctx, s, rank)
    extra = {k: sub(v) for k, v in E.get("env", {}).items()}
    extra.update({k: sub(v) for k, v in chk.get("env", {}).items()})
    cmd = [sub(x) for x in E.get("prefix", [])] + [sub(x) for x in chk["cmd"]]
    cmd = [y for x in cmd for y in (sorted(glob.glob(x[5:])) if x.startswith("glob:") else [x])]
    return extra, cmd


def _remote_line(ctx, extra, cmd, unset, pidfile=None, timeout_s=None):
    pre = "cd /tmp && " + ("echo $$ > " + shlex.quote(pidfile) + " && " if pidfile else "")
    un = ("unset " + " ".join(shlex.quote(u) for u in unset) + " && ") if unset else ""
    envs = " ".join(f"{k}={shlex.quote(v)}" for k, v in extra.items())
    to = f"timeout {int(timeout_s)} " if timeout_s else ""
    return pre + un + "exec " + to + "env " + envs + " " + shlex.join(cmd)


def _gpu_apps(host=None):
    q = ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]
    try:
        if host:
            p = subprocess.run(["ssh", "-o", "BatchMode=yes", host, shlex.join(q) + "; true"], capture_output=True, text=True,
                               stdin=subprocess.DEVNULL, timeout=60)
        else:
            p = subprocess.run(q, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
        return p.stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"(nvidia-smi failed: {e})"


def _sha(path, host=None):
    if host:
        p = subprocess.run(["ssh", "-o", "BatchMode=yes", host, "sha256sum < " + shlex.quote(path) + "; true"], capture_output=True,
                           text=True, stdin=subprocess.DEVNULL, timeout=120)
        return p.stdout.split()[0] if p.stdout.strip() else None
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()
    except OSError:
        return None


def _gpu_lock(E, chk, f):
    """The node's GPU lock held exclusively for one engine command (profile engine_lock, not for self_locks tools);
    returns the open lock file (closing it releases the lock) or None when not wanted; raises on a wait timeout."""
    if not E.get("engine_lock") or chk.get("self_locks"):
        return None
    path = os.environ.get("FERRITE_GPU_LOCK", "/var/tmp/ferrite-gpu.lock")
    lf = open(path, "a")
    t0, said = time.time(), False
    while True:
        try:
            fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lf
        except BlockingIOError:
            if not said:
                f.write(f"gate: waiting for the GPU lock {path}\n")
                f.flush()
                said = True
            if time.time() - t0 > E.get("engine_lock_wait_s", 3600):
                lf.close()
                raise TimeoutError(f"GPU lock {path} not free after {E.get('engine_lock_wait_s', 3600)} s")
            time.sleep(5)


def run_cmd(ctx, chk, logpath):
    E = ctx.prof["engine"]
    unset = E.get("unset", [])
    extra, cmd = _env_cmd(ctx, chk)
    t0 = time.time()
    with open(logpath, "w") as f:
        env = dict(os.environ)
        for k in unset:
            env.pop(k, None)
        env.update(extra)
        try:
            lk = _gpu_lock(E, chk, f)
        except TimeoutError as e:
            f.write(f"gate: {e}\n")
            f.close()
            return 1, open(logpath, errors="replace").read(), time.time() - t0
        try:
            p = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd="/tmp")
        finally:
            if lk:
                lk.close()
    return p.returncode, open(logpath, errors="replace").read(), time.time() - t0


def run_tp2(ctx, chk, logpath):
    """rank 1 on the peer (detached ssh), rank 0 here; returns (rc, rank 0's output, seconds, rank 1's rc, note)"""
    E = ctx.prof["engine"]
    unset = E.get("unset", [])
    peer = ctx.prof.sub("{peer}")
    tmo = chk.get("timeout_s", 1800)
    ex0, cmd0 = _env_cmd(ctx, chk, 0)
    ex1, cmd1 = _env_cmd(ctx, chk, 1)
    n = len(E.get("prefix", []))
    tool = cmd0[n] if len(cmd0) > n else None
    if tool and tool.startswith("/"):
        a, b = _sha(tool), _sha(tool, peer)
        if not a or a != b:
            return None, "", 0, None, f"error: {tool} is {'missing' if not a else 'missing' if not b else 'different'} on {peer if a else 'this node'}: both nodes need the same build at the same path"
    busy = [h or "this node" for h in (None, peer) if _gpu_apps(h)]
    if busy:
        return None, "", 0, None, "error: GPU busy on " + ", ".join(busy) + " (a TP2 check needs both nodes idle)"
    pidf = f"/tmp/gate-r1-{os.getpid()}-{int(time.time())}.pid"
    log1 = logpath[:-4] + ".rank1.log" if logpath.endswith(".log") else logpath + ".rank1"
    t0 = time.time()
    f1 = open(log1, "w")
    p1 = subprocess.Popen(["ssh", "-o", "BatchMode=yes", peer, _remote_line(ctx, ex1, cmd1, unset, pidf, tmo)], stdout=f1,
                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    time.sleep(chk.get("rank1_head_start_s", 2))
    env = dict(os.environ)
    for k in unset:
        env.pop(k, None)
    env.update(ex0)
    with open(logpath, "w") as f:
        try:
            p0 = subprocess.run(cmd0, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd="/tmp", timeout=tmo)
            rc0 = p0.returncode
        except subprocess.TimeoutExpired:
            rc0 = 124
    try:
        rc1 = p1.wait(120 if rc0 == 0 else 20)
    except subprocess.TimeoutExpired:
        rc1 = None
    # never leave rank 1 behind: kill it by its recorded pid (not by a pattern)
    subprocess.run(["ssh", "-o", "BatchMode=yes", peer, f"kill $(cat {pidf} 2>/dev/null) 2>/dev/null; rm -f {pidf}; true"],
                   stdin=subprocess.DEVNULL, capture_output=True)
    if p1.poll() is None:
        p1.kill()
    f1.close()
    return rc0, open(logpath, errors="replace").read(), time.time() - t0, rc1, f"rank 1 exit {rc1} (log {os.path.basename(log1)})"


def pairs(text, rx):
    out = {}
    for m in re.finditer(rx, text, re.M):
        out[m.group(1)] = m.group(2)
    return out


def engine_check(ctx, chk, logpath):
    """returns (ok, summary, data); data["skipped"] marks a check whose engine piece or fixture is not there yet"""
    need = chk.get("requires")
    for r in ([need] if isinstance(need, str) else (need or [])):
        p = _subst(ctx, r)
        if not glob.glob(p):
            return None, f"skipped: {r} not found ({p})", {"skipped": True}
    why = []
    if chk.get("tp2"):
        rc, out, secs, rc1, note = run_tp2(ctx, chk, logpath)
        if rc is None:
            return False, note, {}
        why_r1 = [] if rc1 == 0 else [note]
    else:
        rc, out, secs = run_cmd(ctx, chk, logpath)
        why_r1 = []
    ok = True
    if chk.get("rc0", True) and rc != 0 and chk.get("expect", "pass") == "pass":
        ok = False
        why.append(f"exit {rc}")
    if why_r1 and chk.get("expect", "pass") == "pass":
        ok = False
        why += why_r1
    if chk.get("pass") and not re.search(chk["pass"], out, re.M):
        ok = False
        why.append(f"no line matching {chk['pass']!r}")
    if chk.get("fail") and re.search(chk["fail"], out, re.M):
        ok = False
        why.append("found " + re.search(chk["fail"], out, re.M).group(0)[:120])
    data = {"rc": rc, "seconds": secs}
    summ = []
    for rx in chk.get("show", []):
        summ += [m.group(0)[:160] for m in re.finditer(rx, out, re.M)][:4]
    for b in chk.get("bounds", []):
        vals = [float(m.group(1)) for m in re.finditer(b["rx"], out, re.M)]
        lab = b.get("label", b["rx"][:40])
        if not vals:
            ok = False
            why.append(f"{lab}: no value printed")
            continue
        bad = [v for v in vals if ("max" in b and v > b["max"]) or ("min" in b and v < b["min"])]
        data.setdefault("bounds", {})[lab] = vals
        lim = " ".join(x for x in (f"min {b['min']}" if "min" in b else "", f"max {b['max']}" if "max" in b else "") if x)
        if bad:
            ok = False
            why.append(f"{lab}: {len(bad)} of {len(vals)} outside {lim} (worst {max(bad, key=lambda v: abs(v)):.4g})")
        elif b.get("summary", True):
            summ.append(f"{lab} {max(vals):.4g} ({lim})" if len(vals) == 1 else f"{lab} worst {max(vals):.4g} of {len(vals)} ({lim})")
    cmp = chk.get("compare")
    if cmp:
        got = pairs(out, cmp["key"])
        data["pairs"] = got
        if cmp["with"] == "refs":
            want = ctx.refs.get("engine").get(chk.get("ref_name", chk["name"]), {})
        else:
            want = ctx.store.get("engine:" + cmp["with"], {})
        if chk.get("expect") == "red" and (not want or not got):
            # a planted fault only counts as seen when the check really ran and had something to differ from
            return False, f"error: the planted check did not run ({len(got)} values, {len(want)} to compare with from {cmp['with']})", data
        if not want:
            ok = False
            why.append(f"nothing to compare with ({cmp['with']})")
        else:
            keys = [k for k in want if k in got] if cmp.get("subset") else list(want)
            same = sum(1 for k in keys if got.get(k) == want[k])
            summ.append(f"{same} of {len(keys)} equal {cmp['with']}")
            if same != len(keys) or not keys:
                ok = False
    if chk.get("save"):
        ctx.store["engine:" + chk["name"]] = pairs(out, chk["save"]) if isinstance(chk["save"], str) else data.get("pairs", {})
    s = "; ".join(summ) if summ else ("passed" if ok else "")
    if why:
        s += ("; " if s else "") + "; ".join(why)
    return ok, s, data
