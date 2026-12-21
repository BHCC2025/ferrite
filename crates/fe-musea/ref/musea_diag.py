# worst elements of the GPU attention output vs the oracle, with an f64 recomputation from the oracle's qr / kr / v
import sys, numpy as np, torch
d, gpu, L = sys.argv[1], sys.argv[2], int(sys.argv[3])
def rd(n, shape):
    a = np.fromfile(n, dtype=np.uint16).astype(np.uint32) << 16
    return torch.from_numpy(a.view(np.float32).reshape(shape))
n = np.fromfile(f"{d}/l{L}.out.bf16", dtype=np.uint16).size // 4096
ref = rd(f"{d}/l{L}.out.bf16", (n, 32, 128)); got = rd(f"{gpu}.l{L}.out.bf16", (n, 32, 128))
qr = rd(f"{d}/l{L}.qr.bf16", (n, 32, 128)).double(); kr = rd(f"{d}/l{L}.kr.bf16", (n, 2, 128)).double()
v = rd(f"{d}/l{L}.v.bf16", (n, 2, 128)).double(); g = rd(f"{d}/l{L}.gate.bf16", (n, 32, 128)).double()
diff = (got - ref).abs()
rms = ref.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
rel = diff / rms
idx = torch.topk(rel.flatten(), 8).indices
sl = (L % 4) != 3
for i in idx.tolist():
    p, h, dd = i // 4096, (i // 128) % 32, i % 128
    lo = max(0, p - 2047) if sl else 0
    sc = (kr[lo:p + 1, h // 16] @ qr[p, h]) / 128 ** 0.5
    pr = torch.softmax(sc, 0)
    o = (pr @ v[lo:p + 1, h // 16])[dd]
    gg = torch.sigmoid(g[p, h, dd])
    print(f"pos {p} head {h} d {dd}: ref {ref[p,h,dd]:.6g} gpu {got[p,h,dd]:.6g} f64 {o*gg:.6g} (o {o:.6g} sig {gg:.4g}) rel {rel.flatten()[i]:.3f} pmax {pr.max():.4f} smax {sc.max():.2f}")
