//! The prompt GEMM's tile (shared by k-exl3's `exl3_pgemm*` and k-moe's expert GEMMs through `#[path]`): one block
//! computes Y[0..m][col0..col0+128] = H(Xh[0..m] @ W_hat[:, col0..]) * svh / sqrt(128) for up to 128 rows, the rotated
//! fp16 inputs Xh contiguous from row 0 (k a row), the trellis strip of the 128-column block in the strips layout.
//!
//! 8 warps; warp w owns the 16 columns of tile w for all 128 rows: each k16 step it decodes its tile's 8 values a lane
//! straight into the two B fragments (the trellis is stored in fragment order, as the decode GEMV's v1 form uses it)
//! and runs 8 m16 x 2 n8 mma with A fragments from shared memory (ldmatrix). So every weight value is decoded once a
//! block, for 128 rows. Xh tiles (128 rows x 32 k) stream through a 3-stage cp.async ring; the weight words of the
//! next k32 step are loaded into registers a step ahead. The epilogue parks the f32 tile in shared memory, 64 rows at
//! a time, and finishes each row's block (H over its 128 columns, * svh / sqrt(128), store / add) as the GEMV does.
//!
//! The trellis decode is exllamav3's EXL3 format (MIT, Copyright (c) 2025 Turboderp), through util.rs and body.rs;
//! see NOTICE.

use crate::body::*;
use crate::util::*;
use kcommon::mma::*;
use kcommon::smem::{dyn_base, Shared};
use kcommon::{lane, sync_threads, tid_x, warp_id};

pub const BM: u32 = 128;
const BK: u32 = 32;
const STAGES: u32 = 3;
const A_TILE: u32 = BM * BK * 2; // 8 KB
/// f32 row stride of the epilogue tile (128 + 8: v2 stores of lanes 4 rows apart land 32 banks apart)
const EPI_LD: u32 = 136;
/// k32 steps a partial sum runs before it is added into the block's total: tensor-core fp32 accumulation inside an
/// mma aligns to the running sum, so one chain over all of K (320 mma at k 5120) loses ~10x the bits of the decode
/// GEMV's short split chains; 16 steps (k 512) bring it back to the GEMV's level for 64 more registers.
pub const FLUSH: u32 = 16;
/// One thread's bulk prefetch of `bytes` (a multiple of 16, 16-byte aligned) at `p` into L2.
#[inline(always)]
pub unsafe fn prefetch_bulk_l2(p: *const u8, bytes: u32) {
    core::arch::asm!("cp.async.bulk.prefetch.L2.global [{0}], {1};", in(reg64) p, in(reg32) bytes, options(nostack, readonly));
}

/// The weight ring (PF bits 16..: stages, 0 = none): each k32 step's contiguous strip block (2 x 8 tiles x tw_of(BITS) words)
/// lands in shared memory by one TMA bulk copy (cp.async.bulk + an mbarrier a stage, expect_tx), issued by thread 0
/// `stages` steps ahead instead of each lane loading its words one step ahead from global: a block keeps
/// `stages` x 1.5-3 KB of weights in flight (the diagnostic sweep: the bare weight stream ~1 us a step, one DRAM round
/// trip, 120-160 GB/s). A stage is refilled after the block barrier that ends its consumers' step.
const RING_STAGE: u32 = 2 * 8 * 8 * 6 * 4; // bytes a strip's k32 step at up to 6 bits (8: not with the ring)
/// Dynamic shared memory of the ring forms: the A ring (128-row tile 24 KB, the small-row tile 12 KB), 4 ring stages
/// (one strip at 128 rows, two at 64), the mbarriers; the epilogue (34.8 KB) reuses it after the loop.
pub const PGEMM_SMEM_R: u32 = STAGES * BM * BK * 2 + 4 * RING_STAGE + 64;

#[inline(always)]
fn mbar_init(addr: u32, count: u32) {
    unsafe { core::arch::asm!("mbarrier.init.shared::cta.b64 [{a}], {n};", a = in(reg32) addr, n = in(reg32) count, options(nostack)) }
}

#[inline(always)]
fn mbar_init_fence() {
    unsafe { core::arch::asm!("fence.mbarrier_init.release.cluster;", options(nostack)) }
}

/// This thread's arrival on `bar` expecting `expect` more transaction bytes, then a bulk copy of `bytes` (the first of
/// the copies that complete them: expect = the sum of the stage's copies; w11b2: expecting 2 x a step while copying 2 x
/// a step and then one more step overshot the transaction count, and the two-strip tile trapped).
#[inline(always)]
unsafe fn bulk_g2s(dst: u32, src: *const u8, bytes: u32, expect: u32, bar: u32) {
    core::arch::asm!(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [{b}], {n};",
        b = in(reg32) bar, n = in(reg32) expect, options(nostack)
    );
    core::arch::asm!(
        "{{\n\t.reg .u64 g;\n\tcvta.to.global.u64 g, {s};\n\tcp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{d}], [g], {n}, [{b}];\n\t}}",
        d = in(reg32) dst, s = in(reg64) src, n = in(reg32) bytes, b = in(reg32) bar, options(nostack)
    );
}

/// The second half of a bulk pair: the copy alone (its bytes counted by the first's expect_tx).
#[inline(always)]
unsafe fn bulk_g2s_more(dst: u32, src: *const u8, bytes: u32, bar: u32) {
    core::arch::asm!(
        "{{\n\t.reg .u64 g;\n\tcvta.to.global.u64 g, {s};\n\tcp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{d}], [g], {n}, [{b}];\n\t}}",
        d = in(reg32) dst, s = in(reg64) src, n = in(reg32) bytes, b = in(reg32) bar, options(nostack)
    );
}

#[inline(always)]
fn clock64() -> u64 {
    let c: u64;
    unsafe { core::arch::asm!("mov.u64 {0}, %clock64;", out(reg64) c, options(nostack, nomem)) };
    c
}

/// Block until the phase with parity `parity` of the mbarrier at `addr` has completed; a wait past ~2^32 clocks (a
/// couple of seconds) traps (a launch failure instead of a hung GPU).
#[inline(always)]
fn mbar_wait(addr: u32, parity: u32) {
    let t0 = clock64();
    loop {
        let done: u32;
        unsafe {
            core::arch::asm!("{{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [{a}], {ph};\n\tselp.u32 {d}, 1, 0, p;\n\t}}",
                a = in(reg32) addr, ph = in(reg32) parity, d = out(reg32) done, options(nostack));
        }
        if done != 0 {
            break;
        }
        if clock64().wrapping_sub(t0) > 1 << 32 {
            unsafe { core::arch::asm!("trap;", options(noreturn)) };
        }
    }
}

/// This lane's stream words of tile `tile` at k16 step `ktl` (0 / 1) of a ring stage (the strip block's layout).
#[inline(always)]
unsafe fn ring_words<const BITS: u32, const LW: usize>(stage: Shared<u8>, ktl: u32, tile: u32, word: u32) -> [u32; 3] {
    let tw = tw_of(BITS);
    let p: Shared<u32> = stage.cast::<u32>().add((ktl * 8 + tile) * tw);
    let mut w = [0u32; 3];
    unroll!(3, q, {
        if q < LW {
            w[q] = p.add((word + q as u32) % tw).ld();
        }
    });
    w
}

/// The cp.async weight ring (PF bit 24): the same strip blocks as the TMA ring, loaded with the activation tiles by
/// cp.async (16 bytes a thread) in the same commit groups, a 4-stage ring for both (3 steps ahead instead of 2 for
/// the activations, and of 1 for the weight words in registers): no mbarriers, the activation ring's mechanics.
/// Dynamic shared memory: 4 activation stages + 4 weight stages (one strip at 128 rows, two at 64).
pub const PGEMM_SMEM_C: u32 = 4 * BM * BK * 2 + 4 * RING_STAGE;

/// The block's weight block(s) of k32 step `j` (`bytes` each, contiguous in the strips) into a ring stage by cp.async:
/// strip 0 at `dst`, strip 1 (when not null) at dst + RING_STAGE.
#[inline(always)]
unsafe fn wload(dst: Shared<u8>, t0: *const u32, t1: *const u32, j: u32, bytes: u32) {
    let chunks = bytes / 16;
    let total = if t1.is_null() { chunks } else { 2 * chunks };
    let mut i = tid_x();
    while i < total {
        let (t, c, d) = if i < chunks { (t0, i, dst) } else { (t1, i - chunks, dst.byte_add(RING_STAGE)) };
        cp_async_16(d.byte_add(c * 16).addr(), (t as *const u8).add((j * bytes + c * 16) as usize));
        i += 256;
    }
}

/// Dynamic shared memory: the 64-row epilogue half-tile (the A ring, 24 KB, lives in the same bytes).
pub const PGEMM_SMEM: u32 = 64 * EPI_LD * 4; // 34,816 bytes

/// Byte offset of 16-byte chunk `c` (0..4) of row `r` inside a [rows][32] fp16 tile, swizzled (as k-core's GEMM).
#[inline(always)]
pub fn swz(r: u32, c: u32) -> u32 {
    r * 64 + ((c ^ ((r >> 1) & 3)) << 4)
}

/// Rows m0.. of Xh, k columns k0..k0+32, into a stage (rows past m zero-filled). 512 chunks over 256 threads.
#[inline(always)]
pub unsafe fn load_a(dst: Shared<u8>, xh: *const u16, k: u32, m: u32, m0: u32, k0: u32) {
    let t = tid_x();
    let mut i = t;
    while i < 512 {
        let (r, c) = (i >> 2, i & 3);
        let gr = m0 + r;
        let d = dst.byte_add(swz(r, c)).addr();
        if gr < m {
            cp_async_16(d, xh.add(gr as usize * k as usize + (k0 + c * 8) as usize) as *const u8);
        } else {
            cp_async_16_zfill(d, xh as *const u8, 0);
        }
        i += 256;
    }
}

/// This lane's stream words of the warp's tile at k16 step `kt` (strips layout: 8 tiles a step).
#[inline(always)]
pub unsafe fn tile_words<const BITS: u32, const LW: usize>(tiles: *const u32, kt: u32, warp: u32, word: u32) -> [u32; 3] {
    let tw = tw_of(BITS);
    let p = tiles.add(((kt * 8 + warp) * tw) as usize);
    let mut w = [0u32; 3];
    unroll!(3, q, {
        if q < LW {
            w[q] = ldg_u32(p.add(((word + q as u32) % tw) as usize));
        }
    });
    w
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn pgemm_tile<const BITS: u32, const LW: usize, const FL: u32, const PF: u32>(
    xh: *const u16,
    m: u32,
    k: u32,
    tiles: *const u32,
    svh: *const u16,
    col0: u32,
    y: *mut u8,
    n: u32,
    y_mode: u32,
) {
    pgemm_tile_o::<BITS, LW, FL, PF, Store>(xh, m, k, tiles, col0, &Store { svh, y, n, y_mode });
}

/// A tile's output, a row's 4 values a lane at a time: `v` the accumulated (un-rotated) sums of block row `row`,
/// columns col..col + 4 (absolute) of a 128-column block whose 32 lanes hold all 128.
pub trait TileOut {
    unsafe fn out(&self, v: [f32; 4], ln: u32, row: u32, col: u32);
}

/// The prompt tiles' default output: `finish` (H over the 128 columns, * svh / sqrt(128)) stored by y_mode into
/// y [rows][n].
pub struct Store {
    pub svh: *const u16,
    pub y: *mut u8,
    pub n: u32,
    pub y_mode: u32,
}

impl TileOut for Store {
    #[inline(always)]
    unsafe fn out(&self, v: [f32; 4], ln: u32, row: u32, col: u32) {
        finish(v, ln, self.svh, col, self.y, self.y_mode, (row * self.n + col) as usize);
    }
}

/// `pgemm_tile` with its output through `o`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn pgemm_tile_o<const BITS: u32, const LW: usize, const FL: u32, const PF: u32, O: TileOut>(
    xh: *const u16,
    m: u32,
    k: u32,
    tiles: *const u32,
    col0: u32,
    o: &O,
) {
    let smem: Shared<u8> = dyn_base();
    let warp = warp_id();
    let ln = lane();
    let m0 = 0u32;
    let tw = tw_of(BITS);
    let first = lane_first(BITS, ln);
    let word = (first >> 5) % tw;
    let off = first & 31;
    let steps = k / BK;

    // PF > 0: the block's weight strip streams into L2 PF k32 steps ahead of the decode (one bulk prefetch a thread 0
    // every 8 steps; the strip is contiguous over k): the register prefetch below covers one step only, too little
    // in flight for a block that decodes each value for few rows (an expert's ~64)
    // PF bits 8..15: diagnostic forms (timing only, wrong results): 1 no mma, 2 no decode, 4 no activation loads, 8 no
    // epilogue stores; bits 16..: the weight ring's stages
    let (pfd, dg, ws, cr) = (PF & 0xff, (PF >> 8) & 0xff, (PF >> 16) & 0xff, PF >> 24 != 0);
    let step_bytes = 2 * 8 * tw * 4;
    if pfd > 0 && tid_x() == 0 {
        prefetch_bulk_l2(tiles as *const u8, min_u(steps, pfd) * step_bytes);
    }
    // cp.async weight ring: 4 activation stages, then 4 weight stages
    let ast = if cr { 4 } else { STAGES };
    let cring = smem.byte_add(4 * A_TILE);
    let ring = smem.byte_add(STAGES * A_TILE);
    let bars = ring.byte_add(4 * RING_STAGE).addr();
    let issue = |j: u32| {
        let s = j % ws;
        bulk_g2s(ring.byte_add(s * RING_STAGE).addr(), (tiles as *const u8).add((j * step_bytes) as usize), step_bytes, step_bytes, bars + 8 * s);
    };
    if ws > 0 {
        if tid_x() == 0 {
            let mut s = 0;
            while s < ws {
                mbar_init(bars + 8 * s, 1);
                s += 1;
            }
            mbar_init_fence();
        }
        sync_threads();
        if tid_x() == 0 && dg & 0x80 == 0 {
            let mut j = 0;
            while j < ws && j < steps {
                issue(j);
                j += 1;
            }
        }
    }
    // the weights do not depend on the previous kernel: the first step's words before the wait
    let mut wcur = if ws > 0 || cr { [[0; 3]; 2] } else { [tile_words::<BITS, LW>(tiles, 0, warp, word), tile_words::<BITS, LW>(tiles, 1, warp, word)] };
    pdl_wait();
    // diag bit 0x80: the ring's first copies only after the wait (a PDL suspect for the ring's hang)
    if ws > 0 && dg & 0x80 != 0 && tid_x() == 0 {
        let mut j = 0;
        while j < ws && j < steps {
            issue(j);
            j += 1;
        }
    }
    let mut s = 0;
    while s < ast - 1 {
        if s < steps && dg & 4 == 0 {
            load_a(smem.byte_add(s * A_TILE), xh, k, m, m0, s * BK);
        }
        if s < steps && cr {
            wload(cring.byte_add(s * RING_STAGE), tiles, core::ptr::null(), s, step_bytes);
        }
        cp_async_commit();
        s += 1;
    }
    let mut acc = [[[0f32; 4]; 2]; 8];
    let mut tot = [[[0f32; 4]; 2]; 8];
    let mut st = 0;
    while st < steps {
        if pfd > 0 && tid_x() == 0 && st % 8 == 0 && st + pfd < steps {
            prefetch_bulk_l2((tiles as *const u8).add(((st + pfd) * step_bytes) as usize), min_u(8, steps - st - pfd) * step_bytes);
        }
        if cr {
            cp_async_wait::<2>();
        } else {
            cp_async_wait::<{ STAGES - 2 }>();
        }
        sync_threads();
        let pf = st + ast - 1;
        if pf < steps && dg & 4 == 0 {
            load_a(smem.byte_add((pf % ast) * A_TILE), xh, k, m, m0, pf * BK);
        }
        if pf < steps && cr {
            wload(cring.byte_add((pf % 4) * RING_STAGE), tiles, core::ptr::null(), pf, step_bytes);
        }
        cp_async_commit();
        let wnext = if cr {
            let stage = cring.byte_add((st % 4) * RING_STAGE);
            wcur = [ring_words::<BITS, LW>(stage, 0, warp, word), ring_words::<BITS, LW>(stage, 1, warp, word)];
            wcur
        } else if ws > 0 {
            // every warp is past step st - 1: its ring stage takes step st - 1 + ws; this step's words from the ring
            if tid_x() == 0 && st >= 1 && st - 1 + ws < steps {
                issue(st - 1 + ws);
            }
            mbar_wait(bars + 8 * (st % ws), (st / ws) & 1);
            let stage = ring.byte_add((st % ws) * RING_STAGE);
            wcur = [ring_words::<BITS, LW>(stage, 0, warp, word), ring_words::<BITS, LW>(stage, 1, warp, word)];
            wcur
        } else if st + 1 < steps {
            [tile_words::<BITS, LW>(tiles, 2 * st + 2, warp, word), tile_words::<BITS, LW>(tiles, 2 * st + 3, warp, word)]
        } else {
            wcur
        };
        let a_st = smem.byte_add((st % ast) * A_TILE);
        unroll!(2, h, {
            let (b0, b1) = if dg & 2 != 0 { ([wcur[h][0], wcur[h][1]], [wcur[h][1], wcur[h][2]]) } else { decode_lane::<BITS, LW>(&wcur[h], off) };
            unroll!(8, i, {
                // only the m16 tiles holding rows of this tile: a partly filled tile (an expert with 40 of its rows here,
                // a prompt's last rows) issues no tensor work for its empty rows (uniform across the block)
                if (16 * i as u32) < m {
                    // A fragment of rows 16 i.., k 16 h..: lane l -> row l % 16, chunk 2 h + l / 16
                    let r = 16 * i as u32 + (ln & 15);
                    let a = ldmatrix_x4(a_st.byte_add(swz(r, 2 * h as u32 + (ln >> 4))).addr());
                    if dg & 1 != 0 {
                        acc[i][0][0] += f32::from_bits(a[0] ^ a[3] ^ b0[0] ^ b1[1]);
                    } else {
                        mma_f16_16816(&mut acc[i][0], a, b0);
                        mma_f16_16816(&mut acc[i][1], a, b1);
                    }
                }
            });
        });
        wcur = wnext;
        st += 1;
        if FL > 0 && (st % FL == 0 || st == steps) {
            unroll!(8, i, {
                unroll!(2, h, {
                    unroll!(4, q, {
                        tot[i][h][q] += acc[i][h][q];
                        acc[i][h][q] = 0.0;
                    });
                });
            });
        }
    }
    let acc = if FL > 0 { tot } else { acc };
    pdl_trigger();
    cp_async_wait_all();
    sync_threads();
    // epilogue in two 64-row halves (34.8 KB of shared memory: two blocks fit a SM): the half's accumulators parked
    // in shared memory (f32 [64][EPI_LD]), then each warp finishes rows warp, warp + 8, .. of it
    let epi: Shared<f32> = smem.cast::<f32>();
    let (g, t) = (ln >> 2, ln & 3);
    unroll!(2, half, {
        if half == 1 {
            sync_threads();
        }
        unroll!(4, ii, {
            let i = 4 * half + ii;
            unroll!(2, hh, {
                let c = 16 * warp + 8 * hh as u32 + 2 * t;
                let r = 16 * ii as u32 + g;
                epi.add(r * EPI_LD + c).cast::<[u32; 2]>().st([acc[i][hh][0].to_bits(), acc[i][hh][1].to_bits()]);
                epi.add((r + 8) * EPI_LD + c).cast::<[u32; 2]>().st([acc[i][hh][2].to_bits(), acc[i][hh][3].to_bits()]);
            });
        });
        sync_threads();
        let r0 = 64 * half as u32;
        let mut r = warp;
        while r < 64 && m0 + r0 + r < m {
            let v = epi.add(r * EPI_LD + 4 * ln).cast::<[f32; 4]>().ld();
            if dg & 8 == 0 || v[0] == 1.2345e-30 {
                o.out(v, ln, m0 + r0 + r, col0 + 4 * ln);
            }
            r += 8;
        }
    });
}


const A_TILE64: u32 = 64 * BK * 2; // 4 KB

/// Rows 0..64 of Xh (rows past m zero-filled), k columns k0..k0+32, into a 64-row stage: 256 chunks, one a thread.
#[inline(always)]
pub unsafe fn load_a64(dst: Shared<u8>, xh: *const u16, k: u32, m: u32, k0: u32) {
    let i = tid_x();
    let (r, c) = (i >> 2, i & 3);
    let d = dst.byte_add(swz(r, c)).addr();
    if r < m {
        cp_async_16(d, xh.add(r as usize * k as usize + (k0 + c * 8) as usize) as *const u8);
    } else {
        cp_async_16_zfill(d, xh as *const u8, 0);
    }
}

/// The small-row tile: up to 64 rows x 256 columns, two 128-column strips (`tiles1` null: the first only), for
/// blocks whose rows (an expert's ~64 at a 4096-row prompt) leave pgemm_tile's 128-row tile half empty. Warp w owns
/// the 32 columns of tiles 2 (w % 4) and 2 (w % 4) + 1 of strip w / 4: each k16 step it decodes both (16 values a
/// lane) into four B fragments and runs 4 m16 x 4 n8 mma, so the decode, the weight words and the block's fixed costs
/// a step serve twice the columns of pgemm_tile at the same 64 accumulators a lane. Every output's mma chain (one
/// chain over K, FL = 0), its A and B values and the epilogue are pgemm_tile's: the same bits. PF as pgemm_tile.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn pgemm_tile_w64<const BITS: u32, const LW: usize, const PF: u32>(
    xh: *const u16,
    m: u32,
    k: u32,
    tiles0: *const u32,
    tiles1: *const u32,
    svh: *const u16,
    col0: u32,
    y: *mut u8,
    n: u32,
    y_mode: u32,
) {
    pgemm_tile_w64_o::<BITS, LW, PF, Store>(xh, m, k, tiles0, tiles1, col0, &Store { svh, y, n, y_mode });
}

/// `pgemm_tile_w64` with its output through `o`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn pgemm_tile_w64_o<const BITS: u32, const LW: usize, const PF: u32, O: TileOut>(
    xh: *const u16,
    m: u32,
    k: u32,
    tiles0: *const u32,
    tiles1: *const u32,
    col0: u32,
    o: &O,
) {
    let smem: Shared<u8> = dyn_base();
    let warp = warp_id();
    let ln = lane();
    let tw = tw_of(BITS);
    let first = lane_first(BITS, ln);
    let word = (first >> 5) % tw;
    let off = first & 31;
    let steps = k / BK;
    let strip = warp / 4;
    let wt = 2 * (warp % 4);
    let tiles = if strip == 0 { tiles0 } else { tiles1 };
    let live = !tiles.is_null(); // warp-uniform: the warps of a missing second strip only keep the block's barriers
    let (pfd, dg, ws, cr) = (PF & 0xff, (PF >> 8) & 0xff, (PF >> 16) & 0xff, PF >> 24 != 0);
    let step_bytes = 2 * 8 * tw * 4;
    let ast = if cr { 4 } else { STAGES };
    let cring = smem.byte_add(4 * A_TILE64);
    if pfd > 0 && live && warp % 4 == 0 && ln == 0 {
        prefetch_bulk_l2(tiles as *const u8, min_u(steps, pfd) * step_bytes);
    }
    let words = |kt: u32| -> [[u32; 3]; 2] {
        if live {
            [tile_words::<BITS, LW>(tiles, kt, wt, word), tile_words::<BITS, LW>(tiles, kt, wt + 1, word)]
        } else {
            [[0; 3]; 2]
        }
    };
    // the ring: a stage holds both strips' blocks (strip 1 at + RING_STAGE), one barrier for the pair
    let ring = smem.byte_add(STAGES * A_TILE64);
    let bars = ring.byte_add(8 * RING_STAGE).addr(); // the 128-row tile's barrier offset too (PGEMM_SMEM_R)
    let issue = |j: u32| {
        let s = j % ws;
        let dst = ring.byte_add(2 * s * RING_STAGE).addr();
        let off = (j * step_bytes) as usize;
        if tiles1.is_null() {
            bulk_g2s(dst, (tiles0 as *const u8).add(off), step_bytes, step_bytes, bars + 8 * s);
        } else {
            bulk_g2s(dst, (tiles0 as *const u8).add(off), step_bytes, 2 * step_bytes, bars + 8 * s);
            bulk_g2s_more(dst + RING_STAGE, (tiles1 as *const u8).add(off), step_bytes, bars + 8 * s);
        }
    };
    if ws > 0 {
        if tid_x() == 0 {
            let mut s = 0;
            while s < ws {
                mbar_init(bars + 8 * s, 1);
                s += 1;
            }
            mbar_init_fence();
        }
        sync_threads();
        if tid_x() == 0 {
            let mut j = 0;
            while j < ws && j < steps {
                issue(j);
                j += 1;
            }
        }
    }
    let mut wcur = if ws > 0 || cr { [[[0; 3]; 2]; 2] } else { [words(0), words(1)] };
    pdl_wait();
    let mut s = 0;
    while s < ast - 1 {
        if s < steps && dg & 4 == 0 {
            load_a64(smem.byte_add(s * A_TILE64), xh, k, m, s * BK);
        }
        if s < steps && cr {
            wload(cring.byte_add(2 * s * RING_STAGE), tiles0, tiles1, s, step_bytes);
        }
        cp_async_commit();
        s += 1;
    }
    let mut acc = [[[0f32; 4]; 4]; 4];
    let mut st = 0;
    while st < steps {
        if pfd > 0 && live && warp % 4 == 0 && ln == 0 && st % 8 == 0 && st + pfd < steps {
            prefetch_bulk_l2((tiles as *const u8).add(((st + pfd) * step_bytes) as usize), min_u(8, steps - st - pfd) * step_bytes);
        }
        if cr {
            cp_async_wait::<2>();
        } else {
            cp_async_wait::<{ STAGES - 2 }>();
        }
        sync_threads();
        let pf = st + ast - 1;
        if pf < steps && dg & 4 == 0 {
            load_a64(smem.byte_add((pf % ast) * A_TILE64), xh, k, m, pf * BK);
        }
        if pf < steps && cr {
            wload(cring.byte_add(2 * (pf % 4) * RING_STAGE), tiles0, tiles1, pf, step_bytes);
        }
        cp_async_commit();
        let wnext = if cr {
            if live {
                let stage = cring.byte_add((2 * (st % 4) + strip) * RING_STAGE);
                wcur = [
                    [ring_words::<BITS, LW>(stage, 0, wt, word), ring_words::<BITS, LW>(stage, 0, wt + 1, word)],
                    [ring_words::<BITS, LW>(stage, 1, wt, word), ring_words::<BITS, LW>(stage, 1, wt + 1, word)],
                ];
            }
            wcur
        } else if ws > 0 {
            if tid_x() == 0 && st >= 1 && st - 1 + ws < steps {
                issue(st - 1 + ws);
            }
            mbar_wait(bars + 8 * (st % ws), (st / ws) & 1);
            if live {
                let stage = ring.byte_add((2 * (st % ws) + strip) * RING_STAGE);
                wcur = [
                    [ring_words::<BITS, LW>(stage, 0, wt, word), ring_words::<BITS, LW>(stage, 0, wt + 1, word)],
                    [ring_words::<BITS, LW>(stage, 1, wt, word), ring_words::<BITS, LW>(stage, 1, wt + 1, word)],
                ];
            }
            wcur
        } else if st + 1 < steps {
            [words(2 * st + 2), words(2 * st + 3)]
        } else {
            wcur
        };
        let a_st = smem.byte_add((st % ast) * A_TILE64);
        if live {
            unroll!(2, h, {
                let (b0, b1) = if dg & 2 != 0 { ([wcur[h][0][0], wcur[h][0][1]], [wcur[h][0][1], wcur[h][0][2]]) } else { decode_lane::<BITS, LW>(&wcur[h][0], off) };
                let (b2, b3) = if dg & 2 != 0 { ([wcur[h][1][0], wcur[h][1][1]], [wcur[h][1][1], wcur[h][1][2]]) } else { decode_lane::<BITS, LW>(&wcur[h][1], off) };
                unroll!(4, i, {
                    if (16 * i as u32) < m {
                        let r = 16 * i as u32 + (ln & 15);
                        let a = ldmatrix_x4(a_st.byte_add(swz(r, 2 * h as u32 + (ln >> 4))).addr());
                        if dg & 1 != 0 {
                            acc[i][0][0] += f32::from_bits(a[0] ^ a[3] ^ b0[0] ^ b3[1]);
                        } else {
                            mma_f16_16816(&mut acc[i][0], a, b0);
                            mma_f16_16816(&mut acc[i][1], a, b1);
                            mma_f16_16816(&mut acc[i][2], a, b2);
                            mma_f16_16816(&mut acc[i][3], a, b3);
                        }
                    }
                });
            });
        }
        wcur = wnext;
        st += 1;
    }
    pdl_trigger();
    cp_async_wait_all();
    sync_threads();
    // epilogue a strip at a time: its four warps park the 64 x 128 tile (pgemm_tile's layout), all eight finish rows
    let epi: Shared<f32> = smem.cast::<f32>();
    let (g, t) = (ln >> 2, ln & 3);
    unroll!(2, sp, {
        let present = sp == 0 || !tiles1.is_null();
        if present {
            if sp == 1 {
                sync_threads();
            }
            if strip == sp as u32 {
                unroll!(4, i, {
                    unroll!(4, jn, {
                        let c = 16 * (wt + (jn as u32 >> 1)) + 8 * (jn as u32 & 1) + 2 * t;
                        let r = 16 * i as u32 + g;
                        epi.add(r * EPI_LD + c).cast::<[u32; 2]>().st([acc[i][jn][0].to_bits(), acc[i][jn][1].to_bits()]);
                        epi.add((r + 8) * EPI_LD + c).cast::<[u32; 2]>().st([acc[i][jn][2].to_bits(), acc[i][jn][3].to_bits()]);
                    });
                });
            }
            sync_threads();
            let cs = col0 + 128 * sp as u32;
            let mut r = warp;
            while r < m {
                let v = epi.add(r * EPI_LD + 4 * ln).cast::<[f32; 4]>().ld();
                if dg & 8 == 0 || v[0] == 1.2345e-30 {
                    o.out(v, ln, r, cs + 4 * ln);
                }
                r += 8;
            }
        }
    });
}

/// A 128-k block of 64 rows: four A_TILE64 sub-tiles (the k32 steps' layout), 16 KB.
const XBLK: u32 = 4 * A_TILE64;

/// Dynamic shared memory of the rotating 64-row tile for weights of up to `bits` bits: two 128-k activation blocks, a
/// 3-stage weight ring (both strips' blocks of a step each), at least the epilogue's 34.8 KB.
pub const fn pgemm_smem_x(bits: u32) -> u32 {
    let s = 2 * XBLK + 3 * 2 * 64 * tw_of(bits);
    if s > PGEMM_SMEM { s } else { PGEMM_SMEM }
}

/// `wload` with the second strip's block `stride1` bytes after the first.
#[inline(always)]
unsafe fn wload2(dst: Shared<u8>, t0: *const u32, t1: *const u32, j: u32, bytes: u32, stride1: u32) {
    let chunks = bytes / 16;
    let total = if t1.is_null() { chunks } else { 2 * chunks };
    let mut i = tid_x();
    while i < total {
        let (t, c, d) = if i < chunks { (t0, i, dst) } else { (t1, i - chunks, dst.byte_add(stride1)) };
        cp_async_16(d.byte_add(c * 16).addr(), (t as *const u8).add((j * bytes + c * 16) as usize));
        i += 256;
    }
}

/// The 64-row x 256-column tile with the input rotation inside (no rotated copy of the activations in memory): the
/// tile's rows are token rows `row_of[0..m]` of the bf16 activations `x` (`x_stride` elements apart); each 128-k
/// block of them is cp.async'd into shared memory in the k32 steps' A layout and rotated there in place, a warp a row,
/// with the arithmetic of `exl3_rot_in` / moe_rot (x * suh, the 128-point Hadamard across the warp, * 1 / sqrt(128),
/// fp16), so the mma inputs are the values the rotation kernel would have written: the same bits as
/// pgemm_tile_w64_o over its output. Weights through a 3-stage cp.async ring; one commit group a k32 step holds the
/// weights of step st + 2 and, at a block's first step, the activations of the next block (4 steps ahead).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn pgemm_tile_w64x_o<const BITS: u32, const LW: usize, O: TileOut>(
    x: *const u16,
    x_stride: u32,
    row_of: *const u32,
    suh: *const u16,
    m: u32,
    k: u32,
    tiles0: *const u32,
    tiles1: *const u32,
    col0: u32,
    o: &O,
) {
    let smem: Shared<u8> = dyn_base();
    let warp = warp_id();
    let ln = lane();
    let tid = tid_x();
    let tw = tw_of(BITS);
    let first = lane_first(BITS, ln);
    let word = (first >> 5) % tw;
    let off = first & 31;
    let steps = k / BK;
    let strip = warp / 4;
    let wt = 2 * (warp % 4);
    let tiles = if strip == 0 { tiles0 } else { tiles1 };
    let live = !tiles.is_null();
    let step_bytes = 2 * 8 * tw * 4;
    let wring = smem.byte_add(2 * XBLK);
    let wstage = 2 * step_bytes;
    // this thread's four 16-byte activation chunks of a block: chunk i = tid + 256 q, row i / 16, 16-byte chunk i % 16
    let mut xr = [u32::MAX; 4];
    let ld_w = |j: u32| wload2(wring.byte_add((j % 3) * wstage), tiles0, tiles1, j, step_bytes, step_bytes);
    // the weights do not depend on the previous kernel: steps 0 and 1 before the wait (one group), then block 0 of the
    // activations (a second group); step 0 waits for both, a later step st for the group of step st - 2
    ld_w(0);
    if steps > 1 {
        ld_w(1);
    }
    cp_async_commit();
    pdl_wait();
    unroll!(4, q, {
        let r = (tid + 256 * q as u32) >> 4;
        if r < m {
            xr[q] = *row_of.add(r as usize) * x_stride;
        }
    });
    let ld_x = |j: u32, buf: u32| {
        let base = smem.byte_add(buf * XBLK);
        unroll!(4, q, {
            let i = tid + 256 * q as u32;
            let (r, c16) = (i >> 4, i & 15);
            let d = base.byte_add((c16 >> 2) * A_TILE64 + swz(r, c16 & 3)).addr();
            if xr[q] != u32::MAX {
                cp_async_16(d, x.add((xr[q] + j * 128 + c16 * 8) as usize) as *const u8);
            } else {
                cp_async_16_zfill(d, x as *const u8, 0);
            }
        });
    };
    // the rotation of block j in buffer `buf`, in place: lane ln holds values 4 ln .. 4 ln + 3 of a row's 128
    let rot = |buf: u32, j: u32| {
        let base = smem.byte_add(buf * XBLK);
        let (s0, s1) = ldg_v2u(suh.add((j * 128 + 4 * ln) as usize) as *const u32);
        let (sa, sb) = h2_to_f32(s0);
        let (sc, sd) = h2_to_f32(s1);
        let at = (ln >> 3) * A_TILE64 + 8 * (ln & 1);
        let mut r = warp;
        while r < m {
            let p = base.byte_add(at + swz(r, (ln & 7) >> 1)).cast::<[u32; 2]>();
            let w = p.ld();
            let mut v = [
                f32::from_bits(w[0] << 16),
                f32::from_bits(w[0] & 0xffff_0000),
                f32::from_bits(w[1] << 16),
                f32::from_bits(w[1] & 0xffff_0000),
            ];
            v[0] *= sa;
            v[1] *= sb;
            v[2] *= sc;
            v[3] *= sd;
            fwht128(&mut v, ln);
            p.st([f32x2_to_h2(v[0] * HAD_SCALE, v[1] * HAD_SCALE), f32x2_to_h2(v[2] * HAD_SCALE, v[3] * HAD_SCALE)]);
            r += 8;
        }
    };
    ld_x(0, 0);
    cp_async_commit();
    let mut acc = [[[0f32; 4]; 4]; 4];
    let mut st = 0;
    while st < steps {
        if st == 0 {
            cp_async_wait::<0>();
        } else {
            cp_async_wait::<1>();
        }
        sync_threads();
        let j = st / 4;
        if st % 4 == 0 {
            // block j has landed: rotate it, then every warp sees it (and is past block j - 1, whose buffer is next)
            rot(j % 2, j);
            sync_threads();
        }
        if st + 2 < steps {
            ld_w(st + 2);
        }
        if st % 4 == 0 && (j + 1) * 128 < k {
            ld_x(j + 1, (j + 1) % 2);
        }
        cp_async_commit();
        let a_st = smem.byte_add((j % 2) * XBLK + (st % 4) * A_TILE64);
        if live {
            let stage = wring.byte_add((st % 3) * wstage + strip * step_bytes);
            let wcur = [
                [ring_words::<BITS, LW>(stage, 0, wt, word), ring_words::<BITS, LW>(stage, 0, wt + 1, word)],
                [ring_words::<BITS, LW>(stage, 1, wt, word), ring_words::<BITS, LW>(stage, 1, wt + 1, word)],
            ];
            unroll!(2, h, {
                let (b0, b1) = decode_lane::<BITS, LW>(&wcur[h][0], off);
                let (b2, b3) = decode_lane::<BITS, LW>(&wcur[h][1], off);
                unroll!(4, i, {
                    if (16 * i as u32) < m {
                        let r = 16 * i as u32 + (ln & 15);
                        let a = ldmatrix_x4(a_st.byte_add(swz(r, 2 * h as u32 + (ln >> 4))).addr());
                        mma_f16_16816(&mut acc[i][0], a, b0);
                        mma_f16_16816(&mut acc[i][1], a, b1);
                        mma_f16_16816(&mut acc[i][2], a, b2);
                        mma_f16_16816(&mut acc[i][3], a, b3);
                    }
                });
            });
        }
        st += 1;
    }
    pdl_trigger();
    cp_async_wait_all();
    sync_threads();
    // epilogue as pgemm_tile_w64_o
    let epi: Shared<f32> = smem.cast::<f32>();
    let (g, t) = (ln >> 2, ln & 3);
    unroll!(2, sp, {
        let present = sp == 0 || !tiles1.is_null();
        if present {
            if sp == 1 {
                sync_threads();
            }
            if strip == sp as u32 {
                unroll!(4, i, {
                    unroll!(4, jn, {
                        let c = 16 * (wt + (jn as u32 >> 1)) + 8 * (jn as u32 & 1) + 2 * t;
                        let r = 16 * i as u32 + g;
                        epi.add(r * EPI_LD + c).cast::<[u32; 2]>().st([acc[i][jn][0].to_bits(), acc[i][jn][1].to_bits()]);
                        epi.add((r + 8) * EPI_LD + c).cast::<[u32; 2]>().st([acc[i][jn][2].to_bits(), acc[i][jn][3].to_bits()]);
                    });
                });
            }
            sync_threads();
            let cs = col0 + 128 * sp as u32;
            let mut r = warp;
            while r < m {
                let v = epi.add(r * EPI_LD + 4 * ln).cast::<[f32; 4]>().ld();
                o.out(v, ln, r, cs + 4 * ln);
                r += 8;
            }
        }
    });
}
