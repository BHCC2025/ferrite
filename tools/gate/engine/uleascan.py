#!/usr/bin/env python3
"""Flag SASS where a 32-bit ULEA result URd is used as a 64-bit operand (IADD.64 / 64-bit address) while URd+1 is
never written by a .HI.X / .X instruction in between (the ptxas 13.0 truncation seen in ink_sconv)."""
import os, re, shutil, subprocess, sys
CUOBJ = os.environ.get("CUOBJDUMP") or shutil.which("cuobjdump") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "cuobjdump")
ins_re = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(@!?U?P\w+\s+)?([A-Z0-9_.]+)\s+([^;]*);")
def funcs(cubin):
    out = subprocess.run([CUOBJ, "-sass", cubin], capture_output=True, text=True).stdout
    cur, body = None, []
    for line in out.splitlines():
        m = re.match(r"\s+Function : (\S+)", line)
        if m:
            if cur: yield cur, body
            cur, body = m.group(1), []
            continue
        m = ins_re.search(line)
        if m and cur:
            body.append((m.group(1), m.group(3), m.group(4)))
    if cur: yield cur, body
def ur(n): return f"UR{n}"
if len(sys.argv) < 2:
    print("uleascan: no cubins given (build the kernels first)")
    sys.exit(2)
print(f"scanning {len(sys.argv) - 1} cubins")
tot = 0
for cubin in sys.argv[1:]:
    hits = []
    for fn, body in funcs(cubin):
        for i, (pc, op, args) in enumerate(body):
            if op != "ULEA": continue
            d = args.split(",")[0].strip()
            if not d.startswith("UR") or d == "URZ": continue
            n = int(d[2:]); hi = ur(n + 1)
            # walk forward until URd is redefined; look for a 64-bit use without the high half written
            hi_written = False
            for pc2, op2, a2 in body[i + 1:]:
                dst = a2.split(",")[0].strip()
                if dst == hi and op2 != "ULEA" or (dst == hi and ".HI" in op2): hi_written = True
                rest = a2.split(",", 1)[1] if "," in a2 else a2
                glob = op2.split(".")[0] in ("LDG", "STG", "REDG", "ATOMG", "RED", "ATOM", "LD", "ST", "UBLKCP", "UTMALDG", "UTMASTG", "LDGSTS")
                uses64 = ((op2.startswith("IADD.64") or op2.startswith("UIADD3.64") or op2.startswith("UIADD.64") or op2.startswith("IMAD.WIDE")) and re.search(r"\b" + d + r"\b", rest)) or (glob and re.search(r"\b" + d + r"(\.64)?\b", a2))
                if uses64 and not hi_written:
                    hits.append((fn, pc, op, args.strip(), pc2, op2, a2.strip())); break
                if dst == d: break
    tot += len(hits)
    print(f"{cubin}: {len(hits)} suspicious")
    for h in hits[:12]:
        print("   ", h[0][:60], h[1], h[2], h[3], "->", h[4], h[5], h[6][:60])
print("total", tot)
