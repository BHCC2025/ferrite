# CPU oracle of the Muse Glimmer 1.5 DFlash-2 drafter (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), after
# SGLang's DFlash2DraftModel (models/dflash.py) and z-lab's reference (model_mlx.py):
#   context row j (a target position with known features): hc = hidden_norm(fc(concat taps)); per layer
#     K = rope_j(k_norm(k_proj(hc))), V = v_proj(hc)    (no conv, no input norm)
#   block [anchor, mask x 15] at positions P..P+15, 5 layers of
#     x' = x + conv1(attn(conv0(norm(x)))), x'' = x' + conv1'(mlp(conv0'(norm'(x'))))
#   with the grouped two-tap dynamic convolutions inside the block, attention over the context keys in the window
#   (P + i - key < 2048) plus all 16 block keys (non-causal); final norm; unary = raw target lm_head logits (no
#   multiplier, no soft cap) of rows 1..15 -> top 16 -> selector walk from the anchor (greedy) -> 15 draft ids.
# Taps: SGLang's Muse model captures the INPUT of target layers 1, 13, 25, 37, 49 (= museref outputs of layers
# 0, 12, 24, 36, 48), concatenated in that order. Numerics: bf16 at module boundaries, f32 inside, exact
# dequantized NVFP4 weights (W4A16), f32 logits.
#   mused_ref.py OUT_DIR [--prompts code,prose] [--gen 256] [--threads 32]
import sys, os, json, math, time, argparse
sys.path.insert(0, os.environ.get("MUSE_REF_DIR", "."))  # MUSE_REF_DIR: the folder of museref.py (not in this repository)
import numpy as np, torch
import museref as R
from safetensors import safe_open
from safetensors.torch import save_file

DD = os.environ.get("MUSE_DFLASH_DIR", "Muse-Glimmer-1.5-30B-NVFP4-assistant")
BF = torch.bfloat16
H, NQ, NKV, HD, WIN, BS, TOPK = 6656, 32, 8, 128, 2048, 16, 16
GROUP = 16
GROUPS = H // GROUP
MASK = 201818
TAPS_IN = [0, 12, 24, 36, 48]
TAPS_OUT = [1, 13, 25, 37, 49]
log = R.log


class DCk:
    def __init__(self, path):
        self.f = safe_open(os.path.join(path, "model.safetensors"), framework="pt", device="cpu")

    def get(self, n):
        return self.f.get_tensor(n)


def deq(ck, pre):
    w = ck.get(pre + ".weight"); sf = ck.get(pre + ".weight_scale")
    s2 = ck.get(pre + ".weight_scale_2").float().reshape(())
    lo = (w & 0xF).long(); hi = (w >> 4).long()
    v = torch.stack([R.E2M1[lo], R.E2M1[hi]], dim=-1).flatten(-2)
    return v * sf.float().repeat_interleave(16, dim=-1) * s2


class Drafter:
    def __init__(self, path):
        ck = DCk(path)
        t0 = time.time()
        self.fc = deq(ck, "fc")
        self.hidden_norm = ck.get("hidden_norm.weight").float()
        self.norm = ck.get("norm.weight").float()
        self.layers = []
        for i in range(5):
            p = f"layers.{i}."
            l = R.L()
            a = p + "self_attn."
            l.wq, l.wk, l.wv, l.wo = (deq(ck, a + n) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
            l.gate, l.up, l.down = (deq(ck, p + "mlp." + n) for n in ("gate_proj", "up_proj", "down_proj"))
            l.qn, l.kn = ck.get(a + "q_norm.weight").float(), ck.get(a + "k_norm.weight").float()
            l.inln = ck.get(p + "input_layernorm.weight").float()
            l.paln = ck.get(p + "post_attention_layernorm.weight").float()
            l.akp = ck.get(p + "attention_conv.kernel_projection.weight").float()  # bf16 [1664][6656]
            l.abase = ck.get(p + "attention_conv.base_kernel").float()  # [side][tap][H]
            l.mkp = ck.get(p + "mlp_conv.kernel_projection.weight").float()
            l.mbase = ck.get(p + "mlp_conv.base_kernel").float()
            self.layers.append(l)
        self.hproj = ck.get("candidate_selector.hidden_projection.weight").float()  # [256][H]
        self.cb_pred = ck.get("candidate_selector.predecessor_codebook")  # bf16 [V][256]
        self.cb_succ = ck.get("candidate_selector.successor_codebook")
        inv = 1.0 / (500000.0 ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
        self.inv_freq = inv.float()
        log(f"drafter loaded in {time.time() - t0:.0f} s")


def rms_w(x, w, eps=1e-5):  # Qwen3 / SGLang RMSNorm: one rounding of x * rsqrt(mean x^2 + eps) * w
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w).to(BF)


def lin(x, w):  # bf16 x, f32 weight (exact dequant or bf16 values), f32 sums -> bf16
    return (x.float() @ w.t()).to(BF)


def rope(x, pos, inv_freq):  # x bf16 [T, heads, 128], NEOX halves, f32 math, one rounding
    fr = pos.double()[:, None] * inv_freq.double()[None, :]
    fr = fr.float()
    c, s = fr.cos()[:, None, :], fr.sin()[:, None, :]
    xf = x.float()
    x1, x2 = xf[..., :HD // 2], xf[..., HD // 2:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(BF)


def conv(x, proj, base, side):
    """Grouped two-tap dynamic convolution inside one 16-row block: x bf16 [16, H], proj bf16 [16, 1664] as
    [side][tap][group], base f32 [side][tap][H]. out[t] = c0[t] x[t] + c1[t] x[t-1] (x[-1] = 0), c = base + delta
    per group; f32, one rounding."""
    T = x.shape[0]
    d = proj.float().view(T, 2, 2, GROUPS)[:, side]  # [T, tap, groups]
    c = base[side][None] + d.repeat_interleave(GROUP, dim=-1)  # [T, tap, H]
    xf = x.float()
    prev = torch.cat([torch.zeros(1, H), xf[:-1]])
    return (c[:, 0] * xf + c[:, 1] * prev).to(BF)


def context_kv(D, feats, pos):
    """feats bf16 [T, 5 H] -> per layer K [T, 8, 128] (rope at pos), V [T, 8, 128]."""
    hc = rms_w(lin(feats, D.fc), D.hidden_norm)
    out = []
    for l in D.layers:
        k = rms_w(lin(hc, l.wk).view(-1, NKV, HD), l.kn)
        k = rope(k, pos, D.inv_freq)
        v = lin(hc, l.wv).view(-1, NKV, HD)
        out.append((k, v))
    return hc, out


def draft_block(D, emb, lm_head, ckv, anchor, P, want_logits=True):
    """ckv: per layer (K, V) of positions 0.. (at least up to P-1). Returns ids [15], top ids/vals [15][16],
    logits f32 [15][V] (or None)."""
    ids = [anchor] + [MASK] * (BS - 1)
    x = emb(ids)
    pos = torch.arange(P, P + BS)
    lo = max(0, P - (WIN - 1))
    for li, l in enumerate(D.layers):
        res = x
        h = rms_w(x, l.inln)
        pa = lin(h, l.akp)
        xin = conv(h, pa, l.abase, 0)
        q = rms_w(lin(xin, l.wq).view(BS, NQ, HD), l.qn)
        k = rms_w(lin(xin, l.wk).view(BS, NKV, HD), l.kn)
        v = lin(xin, l.wv).view(BS, NKV, HD)
        q, k = rope(q, pos, D.inv_freq), rope(k, pos, D.inv_freq)
        K = torch.cat([ckv[li][0][lo:P], k]); V = torch.cat([ckv[li][1][lo:P], v])
        kpos = torch.cat([torch.arange(lo, P), pos])
        Kf = K.float().repeat_interleave(NQ // NKV, dim=1).transpose(0, 1)
        Vf = V.float().repeat_interleave(NQ // NKV, dim=1).transpose(0, 1)
        sc = q.float().transpose(0, 1) @ Kf.transpose(1, 2) / math.sqrt(HD)  # [NQ, 16, keys]
        qp = pos[:, None]
        ctx = kpos[None, :] < P
        mask = (ctx & (qp - kpos[None, :] < WIN)) | ~ctx
        sc = sc.masked_fill(~mask[None], float("-inf"))
        o = (torch.softmax(sc, dim=-1) @ Vf).transpose(0, 1).to(BF).reshape(BS, NQ * HD)
        a = lin(o, l.wo)
        x = (res.float() + conv(a, pa, l.abase, 1).float()).to(BF)
        h = rms_w(x, l.paln)
        pm = lin(h, l.mkp)
        hin = conv(h, pm, l.mbase, 0)
        g = lin(hin, l.gate); u = lin(hin, l.up)
        m = lin((torch.nn.functional.silu(g.float()) * u.float()).to(BF), l.down)
        x = (x.float() + conv(m, pm, l.mbase, 1).float()).to(BF)
    hn = rms_w(x, D.norm)[1:]
    lg = hn.float() @ lm_head.t()  # [15, V] f32
    tv, ti = lg.topk(TOPK, dim=-1)
    hp = lin(hn, D.hproj).float()  # [15, 256]
    pred = anchor
    out = []
    for e in range(BS - 1):
        A = D.cb_pred[pred].float()
        Bm = D.cb_succ[ti[e]].float()  # [16, 256]
        sc = tv[e] + ((A * hp[e])[None, :] * Bm).sum(-1)
        sel = int(torch.argmax(sc))
        pred = int(ti[e, sel])
        out.append(pred)
    return out, ti, tv, (lg if want_logits else None)


def gen_target(model, ids, gen, tap_layers):
    cache = R.Cache(); taps = {li: [] for li in tap_layers}
    t = {}
    hn = R.forward(model, ids, cache, taps=t, tap_layers=tap_layers)
    for li in tap_layers:
        taps[li].append(t[li])
    nxt = int(R.logits_of(model, hn[-1:]).argmax(-1))
    out = []
    for step in range(gen):
        out.append(nxt)
        if step == gen - 1:
            break
        t = {}
        hn = R.forward(model, [nxt], cache, taps=t, tap_layers=tap_layers)
        for li in tap_layers:
            taps[li].append(t[li])
        nxt = int(R.logits_of(model, hn).argmax(-1))
    return out, {li: torch.cat(v) for li, v in taps.items()}


def simulate(D, emb, lm_head, seq, feats, P0, dump=None):
    """Greedy speculative rounds along the target's greedy sequence seq (prompt + generated), first anchor at P0.
    Returns accepted lengths (drafts kept per round)."""
    T = len(seq)
    _, ckv = context_kv(D, feats, torch.arange(feats.shape[0]))
    P = P0
    acc = []
    rounds = []
    while P + BS <= T:
        d, ti, tv, lg = draft_block(D, emb, lm_head, ckv, seq[P], P, want_logits=dump is not None)
        k = 0
        while k < BS - 1 and d[k] == seq[P + 1 + k]:
            k += 1
        acc.append(k)
        if dump is not None:
            rounds.append({"P": P, "anchor": seq[P], "draft": d, "accepted": k, "top_ids": ti, "top_vals": tv, "logits": lg})
        P += k + 1
    return acc, rounds


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--prompts", default="code,prose")
    ap.add_argument("--gen", type=int, default=256); ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    model = R.Model(R.MD)
    D = Drafter(DD)

    def emb(ids):  # the target's NVFP4 embedding, dequantized, WITHOUT the target's weightless embed norm
        return R.deq(model.ck, R.P + "embed_tokens", rows=torch.tensor(ids, dtype=torch.long)).to(BF)

    summary = {}
    for name in a.prompts.split(","):
        d = json.load(open(os.path.join(os.environ.get("MUSE_REF_DIR", "."), f"prompts/{name}.ids.json")))
        ids = d["ids"] if isinstance(d, dict) else d
        t0 = time.time()
        gen, taps = gen_target(model, ids, a.gen, TAPS_IN + TAPS_OUT)
        seq = ids + gen
        T = len(seq) - 1  # features exist for every position that went through the target
        log(f"{name}: prompt {len(ids)}, target greedy {len(gen)} in {time.time() - t0:.0f} s")
        f_in = torch.cat([taps[li][:T] for li in TAPS_IN], dim=-1)
        f_out = torch.cat([taps[li][:T] for li in TAPS_OUT], dim=-1)
        res = {}
        for tag, f in (("in", f_in), ("out", f_out)):
            t1 = time.time()
            acc, rounds = simulate(D, emb, model.lm_head, seq, f, len(ids), dump=(tag == "in"))
            res[tag] = {"rounds": len(acc), "mean_accepted": float(np.mean(acc)), "tokens_per_round": float(np.mean(acc)) + 1}
            log(f"{name} taps={tag}: {len(acc)} rounds, accepted {np.mean(acc):.2f} of 15 -> {np.mean(acc) + 1:.2f} tokens per target pass ({time.time() - t1:.0f} s) {acc}")
            if tag == "in":
                od = os.path.join(a.out, name)
                os.makedirs(od, exist_ok=True)
                f.contiguous().view(torch.int16).numpy().tofile(os.path.join(od, "feats.bf16"))
                tens = {"seq": torch.tensor(seq, dtype=torch.int32),
                        "P": torch.tensor([r["P"] for r in rounds], dtype=torch.int32),
                        "anchor": torch.tensor([r["anchor"] for r in rounds], dtype=torch.int32),
                        "accepted": torch.tensor([r["accepted"] for r in rounds], dtype=torch.int32),
                        "draft": torch.tensor([r["draft"] for r in rounds], dtype=torch.int32),
                        "top_ids": torch.stack([r["top_ids"] for r in rounds]).int(),
                        "top_vals": torch.stack([r["top_vals"] for r in rounds])}
                save_file(tens, os.path.join(od, "rounds.safetensors"))
                np.concatenate([r["logits"].numpy()[None] for r in rounds]).astype(np.float32).tofile(os.path.join(od, "logits.f32"))
                json.dump({"name": name, "prompt": len(ids), "gen": len(gen), "feat_rows": T, "rounds": len(rounds),
                           "taps": [li + 1 for li in TAPS_IN], "acc": acc}, open(os.path.join(od, "meta.json"), "w"))
        summary[name] = res
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("summary " + json.dumps(summary))
    open(os.path.join(a.out, "ref.done"), "w").write("ok\n")


if __name__ == "__main__":
    main()
