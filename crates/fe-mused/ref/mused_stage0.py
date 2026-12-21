# Layer-0 sub-stage compare of fe-mused (MUSED_DUMP dbg, debug captures in order) vs the mused_sim oracle.
import sys, os, json, math
sys.path.insert(0, os.environ.get("MUSE_REF_DIR", "."))  # MUSE_REF_DIR: the folder of museref.py (not in this repository)
import numpy as np, torch
import mused_sim as S
from safetensors.torch import load_file
torch.set_num_threads(64)
R, M = S.R, S.M; H, BS = S.H, S.BS
ck = R.Ckpt(R.MD); D = M.Drafter(M.DD)
emb = lambda ids: R.deq(ck, R.P + "embed_tokens", rows=torch.tensor(ids, dtype=torch.long)).to(S.BF)
FF = 19968
W = [("embed", H), ("h", H), ("proj", 1664), ("xin", H), ("qkv_raw", 6144), ("qkv_stored", 6144), ("ao", 4096), ("o", H),
     ("res_attn", H), ("hin", H), ("gu", 2 * FF), ("act", FF), ("down", H), ("res_l0", H)]
name, i = sys.argv[2], int(sys.argv[3])
od = os.path.join(sys.argv[1], name); meta = json.load(open(os.path.join(od, "meta.json")))
r = load_file(os.path.join(od, "rounds.safetensors")); T = meta["feat_rows"]
feats = torch.from_numpy(np.fromfile(os.path.join(od, "feats.bf16"), dtype=np.int16).reshape(T, 5 * H)).view(S.BF)
raw = np.fromfile(os.path.join(sys.argv[1], "gpu", f"{name}.r{i}.dbg.f32"), dtype=np.float32)
g = {}; off = 0
for nm, w in W:
    g[nm] = torch.from_numpy(raw[off:off + BS * w].reshape(BS, w)); off += BS * w
with torch.no_grad():
    ckv = S.context_kv(D, feats, torch.arange(T))
    anchor, P = int(r["anchor"][i]), int(r["P"][i])
    o = {}
    ids = [anchor] + [M.MASK] * (BS - 1); x = emb(ids).float(); o["embed"] = x
    pos = torch.arange(P, P + BS); c, s = S.cs_of(pos, D.inv_freq); lo = max(0, P - (S.WIN - 1))
    l = D.layers[0]
    h = S.rms(x, l.inln); o["h"] = h; pa = S.bfl(h, l.akp); o["proj"] = pa; xin = S.conv(h, pa, l.abase, 0); o["xin"] = xin
    qkv = S.nv(xin, torch.cat([l.wq, l.wk, l.wv])); o["qkv_raw"] = qkv
    q = S.rope(S.rms(S.nv(xin, l.wq).view(BS, S.NQ, S.HD), l.qn), c, s)
    k = S.rope(S.rms(S.nv(xin, l.wk).view(BS, S.NKV, S.HD), l.kn), c, s).to(S.BF)
    v = S.nv(xin, l.wv).view(BS, S.NKV, S.HD).to(S.BF)
    o["qkv_stored"] = torch.cat([q.reshape(BS, -1), k.float().reshape(BS, -1), v.float().reshape(BS, -1)], -1)
    K = torch.cat([ckv[0][0][lo:P], k]); V = torch.cat([ckv[0][1][lo:P], v]); kpos = torch.cat([torch.arange(lo, P), pos])
    Kf = K.float().repeat_interleave(4, dim=1).transpose(0, 1); Vf = V.float().repeat_interleave(4, dim=1).transpose(0, 1)
    sc = q.transpose(0, 1) @ Kf.transpose(1, 2) / math.sqrt(S.HD)
    ctx = kpos[None, :] < P; mask = (ctx & (pos[:, None] - kpos[None, :] < S.WIN)) | ~ctx
    ao = (torch.softmax(sc.masked_fill(~mask[None], float("-inf")), -1) @ Vf).transpose(0, 1).reshape(BS, -1); o["ao"] = ao
    oo = S.nv(ao, l.wo); o["o"] = oo
    x = x + S.conv(oo, pa, l.abase, 1); o["res_attn"] = x
    h = S.rms(x, l.paln); pm = S.bfl(h, l.mkp); hin = S.conv(h, pm, l.mbase, 0); o["hin"] = hin
    gg = S.nv(hin, l.gate); uu = S.nv(hin, l.up); o["gu"] = torch.cat([gg, uu], -1)
    act = torch.nn.functional.silu(gg) * uu; o["act"] = act
    dn = S.nv(act, l.down); o["down"] = dn
    o["res_l0"] = x + S.conv(dn, pm, l.mbase, 1)
    for nm, w in W:
        a, b = o[nm].float(), g[nm]
        rel = (b - a).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-30)
        print(f"{name} r{i} {nm:10}: rel err rows mean {rel.mean():.2e} max {rel.max():.2e} (row {int(rel.argmax())})", flush=True)
    # qkv_stored segments
    a, b = o["qkv_stored"], g["qkv_stored"]
    for nm, s0, s1 in [("q", 0, 4096), ("k", 4096, 5120), ("v", 5120, 6144)]:
        rel = (b[:, s0:s1] - a[:, s0:s1]).norm(dim=-1) / a[:, s0:s1].norm(dim=-1)
        print(f"   stored {nm}: rel err mean {rel.mean():.2e} max {rel.max():.2e}")
