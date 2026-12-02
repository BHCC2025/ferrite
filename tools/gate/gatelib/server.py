"""Start and stop a server through its normal launcher, wait for /health, read its log (startup lines, and the per-request
"done:" line with the time to first token the server measured)."""
import os, re, signal, subprocess, threading, time
from .client import Client

DONE = re.compile(r"(\S+) done: prompt (\d+) \(cached (\d+)\), output (\d+) \[(\w+)\], first token ([\d.]+)s, ([\d.]+) tok/s")


def mem_available_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return None


class Server:
    def __init__(self, prof, variant, env_extra, logpath, build=None):
        self.prof, self.variant, self.logpath = prof, variant, logpath
        L = prof["launch"]
        self.port = int(prof["port"])
        self.base = f"http://127.0.0.1:{self.port}"
        env = dict(os.environ)
        for k in L.get("unset", []):
            env.pop(k, None)
        sub = prof.sub
        if build:
            sub = lambda s: prof.sub(s, build=build)
        env.update({k: sub(v) for k, v in L.get("env", {}).items()})
        env.update({k: sub(v) for k, v in env_extra.items()})
        self.env = env
        self.cmd = [sub(x) for x in L.get("prefix", [])] + [sub(x) for x in L["cmd"]]
        self.proc = None
        self.client = Client(self.base, prof["model"])

    def start(self):
        L = self.prof["launch"]
        need = L.get("min_mem_available_gb")
        have = mem_available_gb()
        if need and have is not None and have < need:
            raise RuntimeError(f"only {have:.0f} GB of memory available, the profile needs {need} before a start")
        st, _ = self._health()
        if st is not None:
            raise RuntimeError(f"port {self.port} already answers: stop that server or set GATE_PORT")
        self.log = open(self.logpath, "w")
        self.t0 = time.time()
        self.proc = subprocess.Popen(self.cmd, env=self.env, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=True, cwd="/tmp")
        self._watch()
        deadline = time.time() + L.get("ready_timeout_s", 900)
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the server exited ({self.proc.returncode}) while loading; log tail:\n" + self.tail())
            st, h = self._health()
            if st == 200 and h.get("status") == "ok":
                self.health = h
                self.load_s = time.time() - self.t0
                return h
            time.sleep(2)
        self.stop()
        raise RuntimeError("the server did not answer /health in time; log tail:\n" + self.tail())

    def _watch(self):
        """the lowest MemAvailable (GiB) of this node, and of the peer when the profile names one (launch.mem_peer), while
        the server runs: a thread polls until stop()"""
        self.mem_low = {"here": None, "peer": None}
        self._stop_watch = threading.Event()
        peer = self.prof.sub(self.prof["launch"]["mem_peer"]) if self.prof["launch"].get("mem_peer") else None

        def low(k, v):
            if v is not None and (self.mem_low[k] is None or v < self.mem_low[k]):
                self.mem_low[k] = v

        def run():
            n = 0
            while not self._stop_watch.wait(2):
                low("here", mem_available_gb())
                if peer and n % 5 == 0:
                    try:
                        out = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", peer, "awk '/^MemAvailable:/ { print $2 }' /proc/meminfo"],
                                             capture_output=True, text=True, timeout=10).stdout.strip()
                        low("peer", int(out) / 1048576 if out else None)
                    except (subprocess.SubprocessError, ValueError):
                        pass
                n += 1
        threading.Thread(target=run, daemon=True).start()

    def _health(self):
        try:
            return self.client.get("/health")
        except (OSError, ValueError):
            return None, {}

    def stop(self):
        if getattr(self, "_stop_watch", None):
            self._stop_watch.set()
        if not self.proc:
            return
        L = self.prof["launch"]
        try:
            os.killpg(self.proc.pid, getattr(signal, "SIG" + L.get("stop_signal", "TERM")))
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(L.get("stop_timeout_s", 60))
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        self.proc = None
        self.log.close()
        time.sleep(L.get("settle_s", 3))

    def tail(self, n=25):
        try:
            return "".join(open(self.logpath, errors="replace").readlines()[-n:])
        except OSError:
            return ""

    def startup(self):
        pats = [re.compile(p) for p in self.prof["launch"].get("startup_log", [])]
        out = []
        for line in open(self.logpath, errors="replace"):
            for p in pats:
                m = p.search(line)
                if m:
                    out.append(m.group(0))
        return out

    def done(self):
        """id -> server's numbers for every finished request: prompt, cached, output, finish, first token (s), tok/s"""
        d = {}
        for line in open(self.logpath, errors="replace"):
            m = DONE.search(line)
            if m:
                d[m[1]] = {"prompt": int(m[2]), "cached": int(m[3]), "output": int(m[4]), "finish": m[5], "first": float(m[6]), "tps": float(m[7])}
        return d

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *a):
        self.stop()
