# NVFP4 fake-quant oracle for the global layers' KV (flashinfer nvfp4_kv_quant with global scale 1, which SGLang uses on
# SM100 / SM120 for the NVFP4 KV cache): per 16 dims of a head row sf = e4m3(amax * rcp(6)) (RNE, saturating),
# q = e2m1_rne(x * rcp(sf)) (saturating), x' = q * sf; rcp = the GPU's rcp.approx.ftz (table from musea-check
# --rcp-table). K after the qk norm (global layers have no RoPE), V as projected. Then museref's attention on the
# quantized K / V, and the layer's end (residual after the MLP) for both the bf16-KV and the NVFP4-KV attention.
#   musea_fq.py PROMPT_IDS_JSON DUMP_DIR RCP_TABLE [--layer 3] [--gpu GPU_OUT_PREFIX ...]
import sys, os, json, math, argparse, time
sys.path.insert(0, os.environ.get("MUSE_REF_DIR", "."))  # MUSE_REF_DIR: the folder of museref.py (not in this repository)
import numpy as np, torch
import museref as R
ap = argparse.ArgumentParser(); ap.add_argument("ids"); ap.add_argument("dump"); ap.add_argument("rcp")
ap.add_argument("--layer", type=int, default=3); ap.add_argument("--gpu", nargs="*", default=[])
ap.add_argument("--threads", type=int, default=32)
a = ap.parse_args(); torch.set_num_threads(a.threads)
L = a.layer
assert L % 4 == 3, "global layers only"
rcp = torch.from_numpy(np.fromfile(a.rcp, dtype=np.uint32).astype(np.int64).astype(np.uint32).view(np.float32).copy())
R6 = rcp[256].item()
GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

def e2m1_rne(v):
    v = v.clamp(-6.0, 6.0)
    a_ = v.abs()
    d = (a_.unsqueeze(-1) - GRID).abs()
    best = d.argmin(dim=-1)
    dmin = d.gather(-1, best.unsqueeze(-1)).squeeze(-1)
    nxt = (best + 1).clamp(max=7)
    tie = (d.gather(-1, nxt.unsqueeze(-1)).squeeze(-1) == dmin) & (nxt != best)
    best = torch.where(tie & (best % 2 == 1), nxt, best)
    return GRID[best] * torch.sign(v)

def fq(x):  # x bf16 [..., 128] -> bf16 dequantized
    xf = x.float().unflatten(-1, (-1, 16))
    amax = xf.abs().amax(dim=-1, keepdim=True)
    sf8 = (amax * torch.tensor(R6, dtype=torch.float32)).clamp(max=448.0).to(torch.float8_e4m3fn)
    sf = sf8.float()
    code = sf8.view(torch.uint8).long()
    osc = torch.where(sf != 0, rcp[code], torch.zeros_like(sf))
    q = e2m1_rne(xf * osc)
    return (q * sf).flatten(-2).to(R.BF)

def rd(name, shape):
    a_ = np.fromfile(f"{a.dump}/l{L}.{name}.bf16", dtype=np.uint16).astype(np.uint32) << 16
    return torch.from_numpy(a_.view(np.float32).reshape(shape)).to(R.BF)

ids = json.load(open(a.ids)); ids = ids["ids"] if isinstance(ids, dict) else ids
T = len(ids)
qr = rd("qr", (T, R.NQ, R.HD)); kr = rd("kr", (T, R.NKV, R.HD)); v = rd("v", (T, R.NKV, R.HD)); g = rd("gate", (T, R.NQ * R.HD))
kq, vq = fq(kr), fq(v)
print("K fake-quant rel rms err %.4f, V %.4f" % (((kq.float() - kr.float()).pow(2).mean() / kr.float().pow(2).mean()).sqrt(),
      ((vq.float() - v.float()).pow(2).mean() / v.float().pow(2).mean()).sqrt()), flush=True)
kq.contiguous().view(torch.int16).numpy().tofile(f"{a.dump}/l{L}.kr_fq.bf16")
vq.contiguous().view(torch.int16).numpy().tofile(f"{a.dump}/l{L}.v_fq.bf16")

def attn_core(q, K, V):  # museref attn, global layer: full causal, f32 scores / softmax / PV, bf16 out
    out = torch.empty(T, R.NQ, R.HD, dtype=R.BF)
    Kf = K.float().repeat_interleave(R.NQ // R.NKV, dim=1).transpose(0, 1)
    Vf = V.float().repeat_interleave(R.NQ // R.NKV, dim=1).transpose(0, 1)
    kpos = torch.arange(0, T)
    for r0 in range(0, T, 1024):
        r1 = min(T, r0 + 1024)
        qf = q[r0:r1].float().transpose(0, 1)
        sc = qf @ Kf.transpose(1, 2) / math.sqrt(R.HD)
        mask = kpos[None, :] <= torch.arange(r0, r1)[:, None]
        sc = sc.masked_fill(~mask[None], float("-inf"))
        out[r0:r1] = (torch.softmax(sc, dim=-1) @ Vf).transpose(0, 1).to(R.BF)
    return out.reshape(T, R.NQ * R.HD) * torch.sigmoid(g)

with torch.no_grad():
    o_fq = attn_core(qr, kq, vq)
    o_fq.contiguous().view(torch.int16).numpy().tofile(f"{a.dump}/l{L}.out_fq.bf16")
    o_bf = rd("out", (T, R.NQ * R.HD))
    o_chk = attn_core(qr, kr, v)
    print("own bf16-KV attention vs museref dump: bit-identical %.5f" % (o_chk.view(torch.int16) == o_bf.view(torch.int16)).float().mean().item())
    # the layer's end needs its input residual: run layers 0..L-1 again
    m = R.Model(R.MD, act_quant="native", n_layers=L + 1)
    cap = {}
    orig = R.attn
    def hook(model, l, li, h, cache, n0, n1, cos, sin):
        if li == L:
            cap["x_seen"] = True
        return orig(model, l, li, h, cache, n0, n1, cos, sin)
    # forward to layer L's input: replicate R.forward's loop
    x = m.embed(ids)
    pos = torch.arange(0, T, dtype=torch.float)
    fr = pos[:, None] * m.inv_freq[None, :]
    emb = torch.cat((fr, fr), dim=-1); cos, sin = emb.cos().to(R.BF), emb.sin().to(R.BF)
    cache = R.Cache()
    for li in range(L):
        l = m.layers[li]
        h = R.rms_c(x, l.input_layernorm, 1e-5)
        x = x + R.rms_c(R.attn(m, l, li, h, cache, 0, T, cos, sin), l.post_attention_layernorm, 1e-8)
        h = R.rms_c(x, l.pre_feedforward_layernorm, 1e-5)
        x = x + R.rms_c(R.mlp(m, l, h), l.post_feedforward_layernorm, 1e-8)
    l = m.layers[L]
    def end(A):
        y = x + R.rms_c(R.lin(A, l.wo), l.post_attention_layernorm, 1e-8)
        h = R.rms_c(y, l.pre_feedforward_layernorm, 1e-5)
        return y + R.rms_c(R.mlp(m, l, h), l.post_feedforward_layernorm, 1e-8)
    e_bf, e_fq = end(o_bf).float(), end(o_fq).float()
    def cos_rows(a_, b_):
        c = (a_ * b_).sum(-1) / (a_.norm(dim=-1) * b_.norm(dim=-1) + 1e-30)
        return c
    def rep(name, a_, b_):
        c = cos_rows(a_.float(), b_.float())
        rel = ((a_.float() - b_.float()).pow(2).mean() / b_.float().pow(2).mean()).sqrt()
        print(f"{name:44s} cos min {c.min():.6f} mean {c.mean():.7f} p01 {c.quantile(0.01):.6f} | rms rel {rel:.5f}", flush=True)
    rep("attn out: NVFP4-KV oracle vs bf16-KV oracle", o_fq, o_bf)
    rep("layer end: NVFP4-KV oracle vs bf16-KV oracle", e_fq, e_bf)
    for gp in a.gpu:
        A = torch.from_numpy((np.fromfile(f"{gp}.l{L}.out.bf16", dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(T, -1)).to(R.BF)
        e_g = end(A).float()
        tag = os.path.basename(gp)
        rep(f"attn out: GPU {tag} vs NVFP4-KV oracle", A, o_fq)
        rep(f"attn out: GPU {tag} vs bf16-KV oracle", A, o_bf)
        rep(f"layer end: GPU {tag} vs NVFP4-KV oracle", e_g, e_fq)
        rep(f"layer end: GPU {tag} vs bf16-KV oracle", e_g, e_bf)
print("done", flush=True)
