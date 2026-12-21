# Stage compare of fe-mused (mused-check MUSED_DUMP .dbg.f32: residual after embed, after each of the 5 layers, final
# normed hidden; f32 [16][H] each) against the mused_sim oracle for rounds 0..2; plus lm_head on the GPU hidden.
import sys, os, json, math
sys.path.insert(0, os.environ.get("MUSE_REF_DIR", "."))  # MUSE_REF_DIR: the folder of museref.py (not in this repository)
import numpy as np, torch
import mused_sim as S
from safetensors.torch import load_file
torch.set_num_threads(64)
R, M = S.R, S.M; H, BS = S.H, S.BS
ck = R.Ckpt(R.MD); lm_head = R.deq(ck, "lm_head"); D = M.Drafter(M.DD)
emb = lambda ids: R.deq(ck, R.P + "embed_tokens", rows=torch.tensor(ids, dtype=torch.long)).to(S.BF)
def stages(ckv, anchor, P):
    caps = []
    ids = [anchor] + [M.MASK] * (BS - 1); x = emb(ids).float(); caps.append(x.clone())
    pos = torch.arange(P, P + BS); c, s = S.cs_of(pos, D.inv_freq); lo = max(0, P - (S.WIN - 1))
    for li, l in enumerate(D.layers):
        h = S.rms(x, l.inln); pa = S.bfl(h, l.akp); xin = S.conv(h, pa, l.abase, 0)
        q = S.rope(S.rms(S.nv(xin, l.wq).view(BS, S.NQ, S.HD), l.qn), c, s)
        k = S.rope(S.rms(S.nv(xin, l.wk).view(BS, S.NKV, S.HD), l.kn), c, s).to(S.BF)
        v = S.nv(xin, l.wv).view(BS, S.NKV, S.HD).to(S.BF)
        K = torch.cat([ckv[li][0][lo:P], k]); V = torch.cat([ckv[li][1][lo:P], v]); kpos = torch.cat([torch.arange(lo, P), pos])
        Kf = K.float().repeat_interleave(4, dim=1).transpose(0, 1); Vf = V.float().repeat_interleave(4, dim=1).transpose(0, 1)
        sc = q.transpose(0, 1) @ Kf.transpose(1, 2) / math.sqrt(S.HD)
        ctx = kpos[None, :] < P; mask = (ctx & (pos[:, None] - kpos[None, :] < S.WIN)) | ~ctx
        o = (torch.softmax(sc.masked_fill(~mask[None], float("-inf")), -1) @ Vf).transpose(0, 1).reshape(BS, -1)
        x = x + S.conv(S.nv(o, l.wo), pa, l.abase, 1)
        h = S.rms(x, l.paln); pm = S.bfl(h, l.mkp); hin = S.conv(h, pm, l.mbase, 0)
        x = x + S.conv(S.nv(torch.nn.functional.silu(S.nv(hin, l.gate)) * S.nv(hin, l.up), l.down), pm, l.mbase, 1)
        caps.append(x.clone())
    caps.append(S.rms(x, D.norm)); return caps
names = ["embed"] + [f"layer{i}" for i in range(5)] + ["hnorm"]
for name in sys.argv[2].split(","):
    od = os.path.join(sys.argv[1], name); meta = json.load(open(os.path.join(od, "meta.json")))
    r = load_file(os.path.join(od, "rounds.safetensors")); T = meta["feat_rows"]
    feats = torch.from_numpy(np.fromfile(os.path.join(od, "feats.bf16"), dtype=np.int16).reshape(T, 5 * H)).view(S.BF)
    with torch.no_grad():
        ckv = S.context_kv(D, feats, torch.arange(T))
        for i in range(min(3, len(r["P"]))):
            f = os.path.join(sys.argv[1], "gpu", f"{name}.r{i}.dbg.f32")
            if not os.path.exists(f): continue
            g = torch.from_numpy(np.fromfile(f, dtype=np.float32).reshape(7, BS, H))
            o = stages(ckv, int(r["anchor"][i]), int(r["P"][i]))
            for j, nm in enumerate(names):
                d = g[j] - o[j]; rel = (d.norm(dim=-1) / o[j].norm(dim=-1))
                print(f"{name} r{i} {nm:7}: rel err row0 {rel[0]:.2e} rows1-15 mean {rel[1:].mean():.2e} max {rel.max():.2e}", flush=True)
            lgc = S.nv(g[6][1:], lm_head)
            L = np.fromfile(os.path.join(sys.argv[1], "gpu", f"{name}.gpu_logits.f32"), dtype=np.float32).reshape(-1, 15, 202048)[i]
            print(f"{name} r{i} lm_head on GPU hidden: max |cpu - gpu logits| {float((lgc - torch.from_numpy(L)).abs().max()):.3e}", flush=True)
