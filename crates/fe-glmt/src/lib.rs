//! GLM "t" format routed experts on the card: blob layout, host reference (unpack + a bit-exact model of the kernels)
//! and the launch of the grouped-expert decode kernels (kernels/k-glmt).
//!
//! Format `glm53-t-v1`: `w = D * sc * (q - 2^(B-1))`, D f16 per 256 weights, sc a 4-bit code per group of 8 / 16 / 32
//! through [`TAB`], q a B-bit code (2 / 3 / 4) in bit planes. An expert blob = gate [nff][hid], up [nff][hid],
//! down [hid][nff], each as q planes then meta, parts on 64-byte boundaries, the blob on a 4096-byte one.
use fe_cuda::{DevPtr, DeviceBuffer, Function, Module, Result as CuResult, Stream};

pub static K_GLMT_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/k_glmt.cubin"));
/// The architecture the kernels were built for.
pub const KARCH: &str = env!("FE_KARCH_BUILT");

/// Scale table: code 0 = -12 ... code 15 = +12.
pub const TAB: [i8; 16] = [-12, -11, -10, -9, -8, -7, -6, -5, 5, 6, 7, 8, 9, 10, 11, 12];
/// Readable bytes the kernels need after a blob (see k-glmt).
pub const BLOB_SLACK: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Fmt {
    pub bits: u32,
    pub group: u32,
}
impl Fmt {
    pub const ALL: [Fmt; 9] = [Fmt { bits: 2, group: 32 }, Fmt { bits: 2, group: 16 }, Fmt { bits: 2, group: 8 },
        Fmt { bits: 3, group: 32 }, Fmt { bits: 3, group: 16 }, Fmt { bits: 3, group: 8 }, Fmt { bits: 4, group: 32 },
        Fmt { bits: 4, group: 16 }, Fmt { bits: 4, group: 8 }];
    /// "t3g16"
    pub fn parse(s: &str) -> Option<Fmt> {
        let r = s.strip_prefix('t')?;
        let (b, g) = r.split_once('g')?;
        let f = Fmt { bits: b.parse().ok()?, group: g.parse().ok()? };
        (matches!(f.bits, 2..=4) && matches!(f.group, 8 | 16 | 32)).then_some(f)
    }
    pub fn name(&self) -> String {
        format!("t{}g{}", self.bits, self.group)
    }
    pub fn bpw(&self) -> f64 {
        self.bits as f64 + (16.0 + 1024.0 / self.group as f64) / 256.0
    }
    /// bytes of q planes per superblock
    pub fn qsb(&self) -> usize {
        self.bits as usize * 32
    }
    /// bytes of meta per superblock
    pub fn msb(&self) -> usize {
        2 + 128 / self.group as usize
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Part {
    pub rows: usize,
    pub cols: usize,
    pub q_off: usize,
    pub q_bytes: usize,
    pub meta_off: usize,
    pub meta_bytes: usize,
}
fn align(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}
/// Byte layout of one expert blob (gate, up, down) and its size.
pub fn layout(f: Fmt, nff: usize, hid: usize) -> ([Part; 3], usize) {
    let mut parts = [Part::default(); 3];
    let mut off = 0;
    for (i, (rows, cols)) in [(nff, hid), (nff, hid), (hid, nff)].into_iter().enumerate() {
        let (qb, mb) = (rows * (cols / 256) * f.qsb(), rows * (cols / 256) * f.msb());
        let m_off = align(off + qb, 64);
        parts[i] = Part { rows, cols, q_off: off, q_bytes: qb, meta_off: m_off, meta_bytes: mb };
        off = align(m_off + mb, 64);
    }
    (parts, align(off, 4096))
}
/// Bytes of codes and meta of one expert (what a launch reads), without the padding.
pub fn payload_bytes(f: Fmt, nff: usize, hid: usize) -> usize {
    layout(f, nff, hid).0.iter().map(|p| p.q_bytes + p.meta_bytes).sum()
}

pub fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    if e == 0 {
        let v = m as f32 * (1.0 / 16_777_216.0);
        return if s == 1 { -v } else { v };
    }
    let bits = if e == 31 { (s << 31) | 0x7f80_0000 | (m << 13) } else { (s << 31) | ((e + 112) << 23) | (m << 13) };
    f32::from_bits(bits)
}

/// One matrix of a blob -> (p int8 [rows][cols] = sc * (q - 2^(B-1)), D f32 [rows][cols / 256]); weight = D * p.
/// Written from the layout description (FORMAT.md), independent of the kernel's decode.
pub fn unpack(q: &[u8], meta: &[u8], rows: usize, cols: usize, f: Fmt) -> (Vec<i8>, Vec<f32>) {
    let (nsb, qsb, msb, b, g) = (cols / 256, f.qsb(), f.msb(), f.bits as usize, f.group as usize);
    assert!(q.len() >= rows * nsb * qsb && meta.len() >= rows * nsb * msb);
    let mut p = vec![0i8; rows * cols];
    let mut d = vec![0f32; rows * nsb];
    for i in 0..rows {
        for s in 0..nsb {
            let o = &q[(i * nsb + s) * qsb..][..qsb];
            let ms = &meta[(i * nsb + s) * msb..][..msb];
            d[i * nsb + s] = f16_to_f32(u16::from_le_bytes([ms[0], ms[1]]));
            for w in 0..256 {
                let (c, j) = (w / 32, w % 32);
                let code = match b {
                    4 => (o[(c >> 1) * 32 + j] >> (4 * (c & 1))) & 15,
                    2 => (o[(c >> 2) * 32 + j] >> (2 * (c & 3))) & 3,
                    _ => ((o[(c >> 2) * 32 + j] >> (2 * (c & 3))) & 3) | (((o[64 + j] >> c) & 1) << 2),
                } as i32;
                let gi = w / g;
                let (by, sh) = if g == 8 {
                    let (cc, k) = (gi / 4, gi % 4);
                    ((k / 2) * 8 + (cc & 3) * 2 + (k & 1), 4 * (cc / 4))
                } else {
                    (gi / 2, 4 * (gi & 1))
                };
                let sc = TAB[((ms[2 + by] >> sh) & 15) as usize] as i32;
                p[i * cols + s * 256 + w] = (sc * (code - (1 << (b - 1)))) as i8;
            }
        }
    }
    (p, d)
}

// ---- host model of the canonical arithmetic (what the kernels compute, bit for bit) ----------------------------------

/// `glm_actq`: int8 codes and one scale per 256 values. am = max |v|, d = am / 127, id = 1 / d (0 when d is 0),
/// code = round-to-even(v * id).
pub fn act_q8(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    assert!(x.len() % 256 == 0);
    let mut q = vec![0i8; x.len()];
    let mut d = vec![0f32; x.len() / 256];
    for (c, blk) in x.chunks_exact(256).enumerate() {
        let am = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
        let dd = am / 127.0;
        let id = if dd != 0.0 { 1.0 / dd } else { 0.0 };
        d[c] = dd;
        for (j, v) in blk.iter().enumerate() {
            q[c * 256 + j] = (v * id).round_ties_even() as i32 as i8;
        }
    }
    (q, d)
}
/// exp(-g) of ARITH.md section 4.
pub fn exp_neg(g: f32) -> f32 {
    const LOG2E: f32 = f32::from_bits(0x3FB8_AA3B);
    const LN2_HI: f32 = f32::from_bits(0x3F31_8000);
    const LN2_LO: f32 = f32::from_bits(0xB95E_8083);
    const P: [f32; 6] = [f32::from_bits(0x3950_6967), f32::from_bits(0x3AB7_43CE), f32::from_bits(0x3C08_8908),
        f32::from_bits(0x3D2A_A9C1), f32::from_bits(0x3E2A_AAAA), f32::from_bits(0x3F00_0000)];
    let t = -g;
    let t = if t > 88.0 { 88.0 } else { t };
    let t = if t < -87.0 { -87.0 } else { t };
    let k = (t * LOG2E).round_ties_even();
    let r = (-k).mul_add(LN2_HI, t);
    let r = (-k).mul_add(LN2_LO, r);
    let mut p = P[0];
    for c in &P[1..] {
        p = p.mul_add(r, *c);
    }
    let e = p.mul_add(r * r, r) + 1.0;
    e * f32::from_bits(((k as i32 + 127) as u32) << 23)
}
pub fn swiglu(g: f32, u: f32) -> f32 {
    (g / (1.0 + exp_neg(g))) * u
}
/// One (weight row, activation row) dot product: `p` int8 [cols], `d` f32 [cols / 256], `xq` int8 [cols], `xd` f32
/// [cols / 256]. acc = fma(f32(P_s), D_s * dx_s, acc) from +0, s ascending.
pub fn row_dot(p: &[i8], d: &[f32], xq: &[i8], xd: &[f32]) -> f32 {
    let mut acc = 0f32;
    for s in 0..p.len() / 256 {
        let o = s * 256;
        let ps: i32 = p[o..o + 256].iter().zip(&xq[o..o + 256]).map(|(a, b)| *a as i32 * *b as i32).sum();
        acc = (ps as f32).mul_add(d[s] * xd[s], acc);
    }
    acc
}

// ---- device side -------------------------------------------------------------------------------------------------

/// `Desc` of k-glmt: an expert on the card (`base` 0 = not here).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Desc {
    pub base: u64,
    pub bits: u32,
    pub group: u32,
}

/// Bytes of one int8 activation row record on the card: `k` codes, then `k / 256` f32 scales.
pub fn act_ld(k: usize) -> usize {
    k + k / 64
}
/// Split downloaded activation records into codes [rows][k] and scales [rows][k / 256].
pub fn act_split(rec: &[u8], rows: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let ld = act_ld(k);
    let (mut q, mut d) = (Vec::with_capacity(rows * k), Vec::with_capacity(rows * k / 256));
    for r in rec.chunks_exact(ld).take(rows) {
        q.extend(r[..k].iter().map(|b| *b as i8));
        d.extend(r[k..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    (q, d)
}

/// Work buffers of one launch stream: activations, h and the per-pair results.
pub struct Ws {
    /// activation records of the tokens [max_tok][act_ld(hid)]
    pub xa: DeviceBuffer<u8>,
    /// records of h per pair [max_pairs][act_ld(nff)]
    pub ha: DeviceBuffer<u8>,
    /// f32 h per pair [max_pairs][nff]
    pub hf: DeviceBuffer<f32>,
    pub y: DeviceBuffer<f32>,
    pub max_tok: usize,
    pub max_pairs: usize,
}

pub struct Glmt {
    _m: Module,
    actq: Function,
    /// entries for at most 1 / 2 / 4 / 8 tokens an expert
    gu: [Function; 4],
    down: [Function; 4],
    combine: Function,
    ggu: Function,
    gdown: Function,
    /// expert inner width (rows of gate / up)
    pub nff: u32,
    /// model width
    pub hid: u32,
    /// lanes per weight row by tokens sharing the expert (1, 2, 3-4, 5-8), gate / up (at most 16) and down
    pub lpr_gu: [u32; 4],
    pub lpr_down: [u32; 4],
    /// warps per block
    pub warps_gu: u32,
    pub warps_down: u32,
}

impl Glmt {
    /// Load the kernels into the current context.
    pub fn new(nff: u32, hid: u32) -> CuResult<Glmt> {
        assert!(nff % 256 == 0 && hid % 256 == 0 && (hid / 256) % 8 == 0 && (nff / 256) % 8 == 0);
        let m = Module::load(K_GLMT_CUBIN)?;
        let f = |n: &str| -> CuResult<[Function; 4]> {
            Ok([m.function(&format!("{n}_b1"))?, m.function(&format!("{n}_b2"))?, m.function(&format!("{n}_b4"))?,
                m.function(&format!("{n}_b8"))?])
        };
        Ok(Glmt { actq: m.function("glm_actq")?, gu: f("glmt_gu")?, down: f("glmt_down")?,
            combine: m.function("glmt_combine")?, ggu: m.function("glmt_ggu")?,
            gdown: m.function("glmt_gdown")?, _m: m, nff, hid, lpr_gu: [2, 2, 2, 1], lpr_down: [2, 2, 2, 1], warps_gu: 4, warps_down: 4 })
    }
    /// Registers a thread of the gate / up and down entries (b1, b2, b4, b8).
    pub fn regs(&self) -> CuResult<([i32; 4], [i32; 4])> {
        let mut r = ([0; 4], [0; 4]);
        for i in 0..4 {
            r.0[i] = self.gu[i].num_regs()?;
            r.1[i] = self.down[i].num_regs()?;
        }
        Ok(r)
    }
    pub fn ws(&self, max_tok: usize, max_pairs: usize) -> CuResult<Ws> {
        let (nff, hid) = (self.nff as usize, self.hid as usize);
        Ok(Ws { xa: DeviceBuffer::zeroed(max_tok * act_ld(hid))?, ha: DeviceBuffer::zeroed(max_pairs * act_ld(nff))?,
            hf: DeviceBuffer::zeroed(max_pairs * nff)?,
            y: DeviceBuffer::zeroed(max_pairs * hid)?, max_tok, max_pairs })
    }
    /// Activations of `ntok` rows of `x` (f32, row stride `ldx`) to int8 in `ws`.
    ///
    /// # Safety
    /// `x` must hold `ntok` rows of at least `hid` values.
    pub unsafe fn quantize(&self, s: &Stream, ws: &Ws, x: DevPtr, ldx: u32, ntok: u32) -> CuResult<()> {
        assert!(ntok as usize <= ws.max_tok);
        unsafe { s.launch(&self.actq, (self.hid / 256, ntok), 256, 0, (ws.xa.ptr(), x, ldx, self.hid)) }
    }
    /// The experts of the pairs on the activations in `ws`: `ws.y[p]` = expert(ids[p]) applied to token p / topk
    /// (unweighted) for
    /// every pair whose expert is on the card (`ids[p]` = index into `desc`, negative = skip; at most 8 tokens).
    /// `max_share` = the most tokens that pick one expert when the caller knows it, else the token count: it selects
    /// the entry (1 / 2 / 4 / 8), and the small entries are faster. The results do not depend on it.
    ///
    /// # Safety
    /// `desc` / `ids` must be valid for the launch: `ids` i32 [np], every non-negative id inside `desc`, blobs readable;
    /// no expert picked by more than `max_share` tokens.
    pub unsafe fn experts(&self, s: &Stream, ws: &Ws, desc: DevPtr, ids: DevPtr, np: u32, topk: u32, max_share: u32)
        -> CuResult<()> {
        assert!(np as usize <= ws.max_pairs && np % topk == 0 && np / topk <= 8 && max_share >= 1);
        let pack = |l: &[u32; 4], nsb: u32, cap: u32| -> (u32, u32) {
            assert!(l.iter().all(|v| v.is_power_of_two() && *v <= cap && nsb % *v == 0));
            (l[0] | l[1] << 8 | l[2] << 16 | l[3] << 24, *l.iter().max().unwrap())
        };
        let (lg, lg_max) = pack(&self.lpr_gu, self.hid / 256, 16);
        let (ld, ld_max) = pack(&self.lpr_down, self.nff / 256, 32);
        let c = match max_share.min(np / topk) {
            1 => 0,
            2 => 1,
            3 | 4 => 2,
            _ => 3,
        };
        unsafe {
            let rpb = self.warps_gu * 32 / lg_max;
            s.launch(&self.gu[c], ((2 * self.nff).div_ceil(rpb), np), 32 * self.warps_gu, 0, (ws.hf.ptr(), desc, ids, np,
                topk, ws.xa.ptr(), self.hid, self.nff, lg))?;
            // h of every pair to int8 (rows of pairs that did not run hold leftovers and are not read)
            s.launch(&self.actq, (self.nff / 256, np), 256, 0, (ws.ha.ptr(), ws.hf.ptr(), self.nff, self.nff))?;
            let rpb = self.warps_down * 32 / ld_max;
            s.launch(&self.down[c], (self.hid.div_ceil(rpb), np), 32 * self.warps_down, 0, (ws.y.ptr(), desc, ids, np,
                topk, ws.ha.ptr(), self.nff, self.hid, ld))
        }
    }
    /// out[t][..hid] (= or +=) the weighted sum of the token's pairs that ran on this card, in pair order.
    ///
    /// # Safety
    /// As [`Glmt::experts`]; `w` f32 [np]; `out` rows of stride `ldo`.
    pub unsafe fn combine(&self, s: &Stream, ws: &Ws, desc: DevPtr, ids: DevPtr, w: DevPtr, np: u32, topk: u32,
        out: DevPtr, ldo: u32, add: bool) -> CuResult<()> {
        unsafe {
            s.launch(&self.combine, (self.hid.div_ceil(256), np / topk), 256, 0, (out, ldo, ws.y.ptr(), w, desc, ids, topk,
                self.hid, add as u32))
        }
    }
    /// quantize + experts + combine: one MoE step of the card for `np / topk` tokens.
    ///
    /// # Safety
    /// As the three calls.
    pub unsafe fn run(&self, s: &Stream, ws: &Ws, desc: DevPtr, ids: DevPtr, w: DevPtr, np: u32, topk: u32,
        max_share: u32, x: DevPtr, ldx: u32, out: DevPtr, ldo: u32, add: bool) -> CuResult<()> {
        unsafe {
            self.quantize(s, ws, x, ldx, np / topk)?;
            self.experts(s, ws, desc, ids, np, topk, max_share)?;
            self.combine(s, ws, desc, ids, w, np, topk, out, ldo, add)
        }
    }
}

// ---- grouped experts for prompt rows -----------------------------------------------------------------------------

/// `GTab` of k-glmt: where the six parts (gate q, gate meta, up q, up meta, down q, down meta) of an expert's 32 row
/// slices start on the card (`bits` 0 = not on this card). A slice holds nff / 32 gate / up rows or hid / 32 down rows.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GTab {
    pub p: [[u64; 32]; 6],
    pub bits: u32,
    pub group: u32,
    pub pad: u64,
}
impl Default for GTab {
    fn default() -> Self {
        GTab { p: [[0; 32]; 6], bits: 0, group: 0, pad: 0 }
    }
}
impl GTab {
    /// The table entry of an expert stored as one file blob at `base`.
    pub fn blob(base: u64, f: Fmt, nff: usize, hid: usize) -> GTab {
        let (parts, _) = layout(f, nff, hid);
        let mut t = GTab { bits: f.bits, group: f.group, ..Default::default() };
        for (m, pt) in parts.iter().enumerate() {
            let rps = pt.rows / 32;
            let nsb = pt.cols / 256;
            for s in 0..32 {
                t.p[2 * m][s] = base + (pt.q_off + s * rps * nsb * f.qsb()) as u64;
                t.p[2 * m + 1][s] = base + (pt.meta_off + s * rps * nsb * f.msb()) as u64;
            }
        }
        t
    }
}
/// `GJob` of k-glmt: expert `e` (index into the table) for the pairs p0 .. p0 + cnt, cnt <= 64.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GJob {
    pub e: u32,
    pub p0: u32,
    pub cnt: u32,
    pub pad: u32,
}
/// Most pairs of one job, and the dynamic shared memory of the grouped kernels (k-glmt `GG_SMEM`).
pub const GJOB_ROWS: usize = 64;
const GG_SMEM: u32 = 32 * 272 + 64 * 272 + 128 + 64 * 24 * 4 + 64 * 16 * 4;

impl Glmt {
    /// Grouped experts for prompt rows: for every job, y[p] = expert(e) applied to activation record arow[p] of `xa`,
    /// p = p0 .. p0 + cnt (unweighted, f32 [pairs][hid]); the same bits as [`Glmt::experts`] gives the pair.
    /// `hf` f32 [pairs][nff] and `ha` [pairs][act_ld(nff)] are work space.
    ///
    /// # Safety
    /// `tab` [experts] GTab with every job's expert present, `jobs` [njobs], `arow` u32 [pairs], buffers of `pairs` rows.
    pub unsafe fn grouped(&self, s: &Stream, tab: DevPtr, jobs: DevPtr, njobs: u32, arow: DevPtr, pairs: u32, xa: DevPtr,
        hf: DevPtr, ha: DevPtr, y: DevPtr) -> CuResult<()> {
        if njobs == 0 {
            return Ok(());
        }
        unsafe {
            s.launch(&self.ggu, (self.nff / 16, njobs), 128, GG_SMEM, (hf, tab, jobs, arow, xa, self.hid, self.nff, self.nff / 32))?;
            s.launch(&self.actq, (self.nff / 256, pairs), 256, 0, (ha, hf, self.nff, self.nff))?;
            s.launch(&self.gdown, (self.hid / 32, njobs), 128, GG_SMEM, (y, tab, jobs, ha, self.nff, self.hid, self.hid / 32))
        }
    }
    /// [`grouped`](Self::grouped) for the jobs of one part of a sub-window whose pairs are `p0 .. p1` (the jobs' `p0` absolute):
    /// the same three kernels, the activation quantisation only over the part's pairs. Two calls over disjoint parts give every
    /// pair the bits of one call over all of them.
    ///
    /// # Safety
    /// As `grouped`; the jobs' pairs lie inside `p0 .. p1`.
    pub unsafe fn grouped_range(&self, s: &Stream, tab: DevPtr, jobs: DevPtr, njobs: u32, arow: DevPtr, p0: u32, p1: u32, xa: DevPtr,
        hf: DevPtr, ha: DevPtr, y: DevPtr) -> CuResult<()> {
        if njobs == 0 || p1 <= p0 {
            return Ok(());
        }
        let ld = act_ld(self.nff as usize) as u64;
        unsafe {
            s.launch(&self.ggu, (self.nff / 16, njobs), 128, GG_SMEM, (hf, tab, jobs, arow, xa, self.hid, self.nff, self.nff / 32))?;
            s.launch(&self.actq, (self.nff / 256, p1 - p0), 256, 0, (DevPtr(ha.0 + p0 as u64 * ld), DevPtr(hf.0 + p0 as u64 * self.nff as u64 * 4), self.nff, self.nff))?;
            s.launch(&self.gdown, (self.hid / 32, njobs), 128, GG_SMEM, (y, tab, jobs, ha, self.nff, self.hid, self.hid / 32))
        }
    }
    /// `glm_actq` on `rows` rows of f32 [ldx] into records at `xa`.
    ///
    /// # Safety
    /// Buffers of `rows` rows.
    pub unsafe fn quantize_to(&self, s: &Stream, xa: DevPtr, x: DevPtr, ldx: u32, rows: u32) -> CuResult<()> {
        unsafe { s.launch(&self.actq, (self.hid / 256, rows), 256, 0, (xa, x, ldx, self.hid)) }
    }
}
