# Numerical sensitivity of the drafter: rerun mused_sim rounds with NO bf16 input rounding in the W4A16 linears
# (f32 inputs) and report KL(oracle bf16 || f32 variant) per draft row. Same rounds as OUT/<name>/rounds.safetensors.
import sys, os, json, time
sys.path.insert(0, os.environ.get("MUSE_REF_DIR", "."))  # MUSE_REF_DIR: the folder of museref.py (not in this repository)
import numpy as np, torch
import mused_sim as S
from safetensors.torch import load_file
torch.set_num_threads(64)
S.nv = lambda x, w: x.float() @ w.t()
R, M = S.R, S.M
ck = R.Ckpt(R.MD); lm_head = R.deq(ck, "lm_head"); D = M.Drafter(M.DD)
emb = lambda ids: R.deq(ck, R.P + "embed_tokens", rows=torch.tensor(ids, dtype=torch.long)).to(S.BF)
V = 202048
def kl(o, g):
    lo = torch.log_softmax(o.double(), -1); lg = torch.log_softmax(g.double(), -1)
    return float((lo.exp() * (lo - lg)).sum())
for name in sys.argv[2].split(","):
    od = os.path.join(sys.argv[1], name)
    meta = json.load(open(os.path.join(od, "meta.json"))); r = load_file(os.path.join(od, "rounds.safetensors"))
    T = meta["feat_rows"]
    feats = torch.from_numpy(np.fromfile(os.path.join(od, "feats.bf16"), dtype=np.int16).reshape(T, 5 * S.H)).view(S.BF)
    L = np.fromfile(os.path.join(od, "logits.f32"), dtype=np.float32).reshape(-1, 15, V)
    with torch.no_grad():
        ckv = S.context_kv(D, feats, torch.arange(T))
        allk = []; same = 0; n = 0
        for i in range(len(r["P"])):
            P = int(r["P"][i]); d, ti, tv, lg = S.draft_block(D, emb, lm_head, ckv, int(r["anchor"][i]), P)
            ks = [kl(torch.from_numpy(L[i, e]), lg[e]) for e in range(15)]; allk += ks
            dd = r["draft"][i].tolist(); same += sum(a == b for a, b in zip(d, dd)); n += 15
            print(f"  {name} r{i:2} P {P}: " + " ".join(("" if d[e] == dd[e] else "*") + f"{ks[e]:.0e}" for e in range(15)), flush=True)
        print(f"{name}: f32-input variant vs bf16 oracle: ids same {same}/{n}, KL mean {np.mean(allk):.2e} max {np.max(allk):.2e}", flush=True)
