# The DFlash-2 drafter oracle with fe-mused's numerics (the reference for mused-check), replayed along the target's
# greedy sequence that mused_ref.py dumped (REF_DIR/<prompt>/feats.bf16 = target taps at the inputs of layers
# 1, 13, 25, 37, 49; rounds.safetensors seq). Model semantics as mused_ref.py (SGLang DFlash2DraftModel); numerics:
# f32 residual stream and activations; NVFP4 W4A16 linears take their input rounded once to bf16 (exact dequantized
# weights, f32 sums); the bf16-weight linears (conv kernel projections, selector hidden projection) take f32 inputs;
# RMSNorm x * rsqrt(mean x^2 + eps) * w in f32; RoPE cos / sin from f64 angles; draft K / V stored as bf16; f32
# softmax; raw f32 logits of the target's lm_head; top 16; the selector walk in f32.
#   mused_sim.py REF_DIR OUT_DIR [--prompts code,prose] [--threads 32]
import sys, os, json, math, time, argparse
sys.path.insert(0, os.environ.get("MUSE_REF_DIR", "."))  # MUSE_REF_DIR: the folder of museref.py (not in this repository)
import numpy as np, torch
import museref as R
import mused_ref as M
from safetensors.torch import load_file, save_file

BF = torch.bfloat16
H, NQ, NKV, HD, WIN, BS, TOPK, GROUP, GROUPS = M.H, M.NQ, M.NKV, M.HD, M.WIN, M.BS, M.TOPK, M.GROUP, M.GROUPS
log = R.log


def rms(x, w, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def nv(x, w):  # W4A16: input rounded to bf16
    return x.to(BF).float() @ w.t()


def bfl(x, w):  # bf16 weight, f32 input
    return x @ w.t()


def cs_of(pos, inv):
    a = pos.double()[:, None] * inv.double()[None, :]
    return a.cos().float(), a.sin().float()


def rope(x, c, s):  # x f32 [T, heads, 128]
    c, s = c[:, None, :], s[:, None, :]
    x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def conv(x, proj, base, side):
    T = x.shape[0]
    d = proj.view(T, 2, 2, GROUPS)[:, side]
    c = base[side][None] + d.repeat_interleave(GROUP, dim=-1)
    prev = torch.cat([torch.zeros(1, H), x[:-1]])
    return c[:, 0] * x + c[:, 1] * prev


def context_kv(D, feats, pos):
    hc = rms(nv(feats.float(), D.fc), D.hidden_norm)
    c, s = cs_of(pos, D.inv_freq)
    out = []
    for l in D.layers:
        k = rope(rms(nv(hc, l.wk).view(-1, NKV, HD), l.kn), c, s).to(BF)
        v = nv(hc, l.wv).view(-1, NKV, HD).to(BF)
        out.append((k, v))
    return out


def draft_block(D, emb, lm_head, ckv, anchor, P):
    ids = [anchor] + [M.MASK] * (BS - 1)
    x = emb(ids).float()
    pos = torch.arange(P, P + BS)
    c, s = cs_of(pos, D.inv_freq)
    lo = max(0, P - (WIN - 1))
    for li, l in enumerate(D.layers):
        h = rms(x, l.inln)
        pa = bfl(h, l.akp)
        xin = conv(h, pa, l.abase, 0)
        q = rope(rms(nv(xin, l.wq).view(BS, NQ, HD), l.qn), c, s)
        k = rope(rms(nv(xin, l.wk).view(BS, NKV, HD), l.kn), c, s).to(BF)
        v = nv(xin, l.wv).view(BS, NKV, HD).to(BF)
        K = torch.cat([ckv[li][0][lo:P], k]); V = torch.cat([ckv[li][1][lo:P], v])
        kpos = torch.cat([torch.arange(lo, P), pos])
        Kf = K.float().repeat_interleave(NQ // NKV, dim=1).transpose(0, 1)
        Vf = V.float().repeat_interleave(NQ // NKV, dim=1).transpose(0, 1)
        sc = q.transpose(0, 1) @ Kf.transpose(1, 2) / math.sqrt(HD)
        ctx = kpos[None, :] < P
        mask = (ctx & (pos[:, None] - kpos[None, :] < WIN)) | ~ctx
        sc = sc.masked_fill(~mask[None], float("-inf"))
        o = (torch.softmax(sc, dim=-1) @ Vf).transpose(0, 1).reshape(BS, NQ * HD)
        x = x + conv(nv(o, l.wo), pa, l.abase, 1)
        h = rms(x, l.paln)
        pm = bfl(h, l.mkp)
        hin = conv(h, pm, l.mbase, 0)
        g = nv(hin, l.gate); u = nv(hin, l.up)
        x = x + conv(nv(torch.nn.functional.silu(g) * u, l.down), pm, l.mbase, 1)
    hn = rms(x, D.norm)[1:]
    lg = nv(hn, lm_head)
    tv, ti = lg.topk(TOPK, dim=-1)
    hp = bfl(hn, D.hproj)
    pred = anchor
    out = []
    for e in range(BS - 1):
        A = D.cb_pred[pred].float()
        Bm = D.cb_succ[ti[e]].float()
        sc = tv[e] + ((A * hp[e])[None, :] * Bm).sum(-1)
        pred = int(ti[e, int(torch.argmax(sc))])
        out.append(pred)
    return out, ti, tv, lg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ref"); ap.add_argument("out"); ap.add_argument("--prompts", default="code,prose")
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    ck = R.Ckpt(R.MD)
    lm_head = R.deq(ck, "lm_head")
    D = M.Drafter(M.DD)

    def emb(ids):
        return R.deq(ck, R.P + "embed_tokens", rows=torch.tensor(ids, dtype=torch.long)).to(BF)

    summary = {}
    for name in a.prompts.split(","):
        rd = os.path.join(a.ref, name)
        meta = json.load(open(os.path.join(rd, "meta.json")))
        seq = load_file(os.path.join(rd, "rounds.safetensors"))["seq"].tolist()
        T = meta["feat_rows"]
        fb = np.fromfile(os.path.join(rd, "feats.bf16"), dtype=np.int16).reshape(T, 5 * H)
        feats = torch.from_numpy(fb).view(BF)
        t0 = time.time()
        with torch.no_grad():
            ckv = context_kv(D, feats, torch.arange(T))
            P = meta["prompt"]
            rounds = []
            while P + BS <= len(seq):
                d, ti, tv, lg = draft_block(D, emb, lm_head, ckv, seq[P], P)
                k = 0
                while k < BS - 1 and d[k] == seq[P + 1 + k]:
                    k += 1
                rounds.append({"P": P, "anchor": seq[P], "draft": d, "accepted": k, "top_ids": ti, "top_vals": tv, "logits": lg})
                P += k + 1
        acc = [r["accepted"] for r in rounds]
        log(f"{name}: {len(rounds)} rounds, accepted {np.mean(acc):.2f} of 15 -> {np.mean(acc) + 1:.2f} tokens per target pass "
            f"({time.time() - t0:.0f} s) {acc}")
        od = os.path.join(a.out, name)
        os.makedirs(od, exist_ok=True)
        fl = os.path.join(od, "feats.bf16")
        if not os.path.exists(fl):
            os.symlink(os.path.abspath(os.path.join(rd, "feats.bf16")), fl)
        save_file({"seq": torch.tensor(seq, dtype=torch.int32),
                   "P": torch.tensor([r["P"] for r in rounds], dtype=torch.int32),
                   "anchor": torch.tensor([r["anchor"] for r in rounds], dtype=torch.int32),
                   "accepted": torch.tensor([r["accepted"] for r in rounds], dtype=torch.int32),
                   "draft": torch.tensor([r["draft"] for r in rounds], dtype=torch.int32),
                   "top_ids": torch.stack([r["top_ids"] for r in rounds]).int(),
                   "top_vals": torch.stack([r["top_vals"] for r in rounds])}, os.path.join(od, "rounds.safetensors"))
        np.concatenate([r["logits"].numpy()[None] for r in rounds]).astype(np.float32).tofile(os.path.join(od, "logits.f32"))
        json.dump(meta | {"rounds": len(rounds), "acc": acc, "numerics": "fe-mused"}, open(os.path.join(od, "meta.json"), "w"))
        summary[name] = {"rounds": len(rounds), "mean_accepted": float(np.mean(acc)), "tokens_per_round": float(np.mean(acc)) + 1}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("summary " + json.dumps(summary))
    open(os.path.join(a.out, "sim.done"), "w").write("ok\n")


if __name__ == "__main__":
    main()
