# W_hat references from exllamav3's own device decode (exl3_ref_hat: build it with build.sh against an exllamav3 v1.6.6+
# checkout) for crates/fe-exl3's exl3-refcheck, which then checks the CPU decoder bit for bit (W_hat only):
# <out>/<name>.w_hat_f16.bin (fp16 [k][n]) + manifest.json. Stdlib only; any width, half-integer ones included.
# usage: dump_hat.py <model dir: model.safetensors.index.json, else every *.safetensors in it> <out dir> <tensor base>...
import json, os, struct, subprocess, sys
fix, out, bases = sys.argv[1], sys.argv[2], sys.argv[3:]
HAT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exl3_ref_hat")
os.makedirs(out, exist_ok=True)
idx = os.path.join(fix, "model.safetensors.index.json")
if os.path.exists(idx):
    wm = json.load(open(idx))["weight_map"]
else:
    wm = {}
    for f in sorted(os.listdir(fix)):
        if f.endswith(".safetensors") and not f.startswith("."):
            with open(os.path.join(fix, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                wm.update({k: f for k in json.loads(fh.read(n)) if k != "__metadata__"})
hdrs = {}
def info(name):
    f = os.path.normpath(os.path.join(fix, wm[name]))
    if f not in hdrs:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdrs[f] = (json.loads(fh.read(n)), 8 + n)
    h, base = hdrs[f]
    return f, h[name], base
man = []
for b in bases:
    f, t, base = info(b + ".trellis")
    kt, nt, w = t["shape"]
    code = w // 16 if w % 16 == 0 else 10 * (w // 16) + 5
    name = b.replace("model.llm.", "")
    dst = os.path.join(out, name + ".w_hat_f16.bin")
    subprocess.run([HAT, f, str(base + t["data_offsets"][0]), str(kt), str(nt), str(code), dst], check=True)
    man.append(dict(tensor=b, name=name, bits=code, k=kt * 16, n=nt * 16, nslice=nt * 16, source="exllamav3 v1.6.6 dq_dispatch"))
    print(name, code, kt * 16, nt * 16, flush=True)
json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
