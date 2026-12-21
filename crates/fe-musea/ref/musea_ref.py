# Per-layer attention oracle dumps for fe-musea, from museref.py (the text reference): runs layers 0..L-1 of the text
# model on a prompt and, for the chosen layers, writes the raw projections q / k / v / gate (bf16, the Io inputs),
# q and k after norm + scale + RoPE, and the attention output o * sigmoid(gate) (bf16, the o_proj input).
#   musea_ref.py PROMPT_IDS_JSON OUTDIR [--layers 0,3] [--threads N]
import sys, os, json, argparse, time
sys.path.insert(0, os.environ.get("MUSE_REF_DIR", "."))  # MUSE_REF_DIR: the folder of museref.py (not in this repository)
import torch
import museref as R
ap = argparse.ArgumentParser(); ap.add_argument("ids"); ap.add_argument("out")
ap.add_argument("--layers", default="0,3"); ap.add_argument("--threads", type=int, default=32)
a = ap.parse_args(); torch.set_num_threads(a.threads)
want = [int(x) for x in a.layers.split(",")]
os.makedirs(a.out, exist_ok=True)
ids = json.load(open(a.ids)); ids = ids["ids"] if isinstance(ids, dict) else ids
def save(name, t):
    t.contiguous().view(torch.int16).numpy().tofile(os.path.join(a.out, name + ".bf16"))
orig = R.attn
def attn(model, l, li, h, cache, n0, n1, cos, sin):
    if li in want:
        T = h.shape[0]
        q = R.lin(h, l.wq); k = R.lin(h, l.wk); v = R.lin(h, l.wv); g = R.lin(h, l.wg)
        save(f"l{li}.q", q); save(f"l{li}.k", k); save(f"l{li}.v", v); save(f"l{li}.gate", g)
        qn = R.rms_plain(q.view(T, R.NQ, R.HD), 1e-5) * 3.87; kn = R.rms_plain(k.view(T, R.NKV, R.HD), 1e-5)
        if l.sliding:
            c = cos[:, None, :]; s = sin[:, None, :]
            qn = (qn * c) + (R.rotate_half(qn) * s); kn = (kn * c) + (R.rotate_half(kn) * s)
        save(f"l{li}.qr", qn); save(f"l{li}.kr", kn)
        # attention output before o_proj: copy of museref.attn with the o_proj taken off
        wo = l.wo
        l.wo = None
        R_lin = R.lin
        cap = {}
        def lin2(x, w):
            if w is None:
                cap["o"] = x
                return torch.zeros(x.shape[0], R.D, dtype=R.BF)
            return R_lin(x, w)
        R.lin = lin2
        try:
            orig(model, l, li, h, cache, n0, n1, cos, sin)
        finally:
            R.lin = R_lin; l.wo = wo
        save(f"l{li}.out", cap["o"])
        print(time.strftime("%H:%M:%S"), f"layer {li} dumped, T={T}, sliding={l.sliding}", flush=True)
        return R_lin(cap["o"], wo)
    return orig(model, l, li, h, cache, n0, n1, cos, sin)
R.attn = attn
nl = max(want) + 1
m = R.Model(R.MD, act_quant="native", n_layers=nl)
t0 = time.time()
R.forward(m, ids, R.Cache())
json.dump({"n": len(ids), "layers": want, "sliding": [m.layers[i].sliding for i in want]}, open(os.path.join(a.out, "meta.json"), "w"))
print("done", len(ids), f"{time.time()-t0:.0f}s", flush=True)
