//! k-fabric: the GPU side of the two-rank RoCE one-shot exchange (after b12x's "RoCEnante", Apache-2.0, as
//! TensorFold's roce_gather.cu): (1) every block stages its share of this rank's f32 partial into the pinned
//! send slot, (2) the last block to stage rings the proxy's doorbell (ctrl.seq) after a system fence, the host
//! proxy RDMA-writes the slot to the peer and then a sequence flag on the same queue pair, (3) every block waits
//! for the peer's flag, (4) out = bf16([resid +] (rank 0's partial + rank 1's)) — identical bits on both ranks,
//! (5) the last block to finish advances the device epoch, so a CUDA graph replays with fresh sequences.
//! A wait past the spin limit poisons the exchange (later launches return at once; the host reports it).
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(internal_features, clippy::missing_safety_doc)]

extern crate kcommon;

use core::arch::asm;
use kcommon::{bdim_x, bid_x, gdim_x, static_shared, sync_threads, tid_x};

// ctrl words (pinned memory the proxy polls), u32
const C_SEQ: usize = 0;
const C_NBYTES: usize = 1; // + slot
const C_ERROR: usize = 3;
// device counters, u32: epoch, poison, then stage and tail arrivals for each grid-size class
const K_EPOCH: usize = 0;
const K_POISON: usize = 1;
const K_CLASSES: usize = 4;
const K_STAGE: usize = 2;
const K_TAIL: usize = 2 + K_CLASSES;

#[inline(always)]
unsafe fn ld_relaxed_gpu(p: *const u32) -> u32 {
    let v: u32;
    asm!("ld.relaxed.gpu.global.u32 {0}, [{1}];", out(reg32) v, in(reg64) p, options(nostack));
    v
}
#[inline(always)]
unsafe fn ld_acquire_sys(p: *const u32) -> u32 {
    let v: u32;
    asm!("ld.acquire.sys.global.u32 {0}, [{1}];", out(reg32) v, in(reg64) p, options(nostack));
    v
}
#[inline(always)]
unsafe fn ld_relaxed_sys_v4(p: *const u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ld.relaxed.sys.global.v4.u32 {{{0}, {1}, {2}, {3}}}, [{4}];", out(reg32) a, out(reg32) b, out(reg32) c,
         out(reg32) d, in(reg64) p, options(nostack));
    [a, b, c, d]
}
#[inline(always)]
unsafe fn st_relaxed_sys(p: *mut u32, v: u32) {
    asm!("st.relaxed.sys.global.u32 [{0}], {1};", in(reg64) p, in(reg32) v, options(nostack));
}
#[inline(always)]
unsafe fn st_release_gpu(p: *mut u32, v: u32) {
    asm!("st.release.gpu.global.u32 [{0}], {1};", in(reg64) p, in(reg32) v, options(nostack));
}
#[inline(always)]
unsafe fn arrive(p: *mut u32) -> u32 {
    let old: u32;
    asm!("atom.relaxed.gpu.global.add.u32 {0}, [{1}], 1;", out(reg32) old, in(reg64) p, options(nostack));
    old
}
#[inline(always)]
fn fence_sys() {
    unsafe { asm!("fence.sc.sys;", options(nostack)) };
}
#[inline(always)]
fn fence_gpu() {
    unsafe { asm!("fence.sc.gpu;", options(nostack)) };
}
#[inline(always)]
fn bf2(lo: f32, hi: f32) -> u32 {
    let r: u32;
    unsafe { asm!("cvt.rn.bf16x2.f32 {0}, {1}, {2};", out(reg32) r, in(reg32) hi, in(reg32) lo, options(pure, nomem, nostack)) };
    r
}

/// One exchange + sum (`klass`: the launch's grid-size class, 0..4; `split_min`: the proxy's split threshold in bytes,
/// fe_fabric::roce::SPLIT_MIN with two queue pairs, else u32::MAX). `inp`: this rank's f32 partial, `packs`
/// 16-byte packs (4 floats each); `out`: bf16
/// [packs * 4]; `resid`: bf16 added after the rank sum (null: none; may equal `out`). `region`: the pinned
/// region (recv slots at 0, flags at 2 * slot_bytes, send slots at 2 * slot_bytes + 256, ctrl after them).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_gather_sum_bf16(
    inp: *const u32,
    out: *mut u32,
    resid: *const u32,
    packs: u32,
    rank: u32,
    region: *mut u8,
    slot_bytes: u32,
    counters: *mut u32,
    spin_limit: u32,
    klass: u32,
    split_min: u32,
) {
    let flag_sh = static_shared!(fab_ok, u32, 4);
    gather_sum::<false, false>(inp, out, resid, packs, rank, region, slot_bytes, counters, spin_limit, klass, split_min, flag_sh);
}

/// fab_gather_sum_bf16 for bf16 partials: `packs` 16-byte packs of 8 bf16, out / resid bf16 [packs * 8]; each
/// output = bf16((rank 0's + rank 1's) [+ resid]) in f32. Half the bytes of the f32 exchange.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_gather_sum_bf16in(
    inp: *const u32,
    out: *mut u32,
    resid: *const u32,
    packs: u32,
    rank: u32,
    region: *mut u8,
    slot_bytes: u32,
    counters: *mut u32,
    spin_limit: u32,
    klass: u32,
    split_min: u32,
) {
    let flag_sh = static_shared!(fab_ok16, u32, 4);
    gather_sum::<true, false>(inp, out, resid, packs, rank, region, slot_bytes, counters, spin_limit, klass, split_min, flag_sh);
}

/// The f32-output exchange (DeepSeek-V4.1's TP2 partials, consumed in f32 by the next kernel): out f32 [packs * 4] =
/// (rank 0's partial + rank 1's) [+ resid f32] for f32 partials; identical bits on both ranks.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_gather_sum_f32(
    inp: *const u32,
    out: *mut u32,
    resid: *const u32,
    packs: u32,
    rank: u32,
    region: *mut u8,
    slot_bytes: u32,
    counters: *mut u32,
    spin_limit: u32,
    klass: u32,
    split_min: u32,
) {
    let flag_sh = static_shared!(fab_ok32, u32, 4);
    gather_sum::<false, true>(inp, out, resid, packs, rank, region, slot_bytes, counters, spin_limit, klass, split_min, flag_sh);
}

/// fab_gather_sum_f32 for bf16 partials (half the bytes): `packs` packs of 8 bf16, out f32 [packs * 8] = f32(rank 0's)
/// + f32(rank 1's) [+ resid f32].
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_gather_sum_bf16in_f32(
    inp: *const u32,
    out: *mut u32,
    resid: *const u32,
    packs: u32,
    rank: u32,
    region: *mut u8,
    slot_bytes: u32,
    counters: *mut u32,
    spin_limit: u32,
    klass: u32,
    split_min: u32,
) {
    let flag_sh = static_shared!(fab_ok16f, u32, 4);
    gather_sum::<true, true>(inp, out, resid, packs, rank, region, slot_bytes, counters, spin_limit, klass, split_min, flag_sh);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_sum<const BF16: bool, const F32OUT: bool>(
    inp: *const u32,
    out: *mut u32,
    resid: *const u32,
    packs: u32,
    rank: u32,
    region: *mut u8,
    slot_bytes: u32,
    counters: *mut u32,
    spin_limit: u32,
    klass: u32,
    split_min: u32,
    flag_sh: kcommon::smem::Shared<u32>,
) {
    let klass = klass as usize; // one per grid size: arrivals count modulo the grid
    if ld_relaxed_gpu(counters.add(K_POISON)) != 0 {
        return;
    }
    let seq = ld_relaxed_gpu(counters.add(K_EPOCH)) + 1;
    let slot = seq & 1;
    let recv = region.add((slot * slot_bytes) as usize) as *const u32;
    let flags = region.add((2 * slot_bytes + slot * 128) as usize) as *const u32;
    let send = region.add((2 * slot_bytes + 256 + slot * slot_bytes) as usize) as *mut u32;
    let ctrl = region.add((4 * slot_bytes + 256) as usize) as *mut u32;
    let at = bid_x() * bdim_x() + tid_x();
    let stride = gdim_x() * bdim_x();
    // 1. stage
    let mut i = at;
    while i < packs {
        let v = kcommon::ldg_nc_v4(inp.add(4 * i as usize));
        kcommon::stg_v4(send.add(4 * i as usize), v);
        i += stride;
    }
    sync_threads();
    // 2. the doorbell, by the last block to stage
    if tid_x() == 0 {
        fence_sys();
        if (arrive(counters.add(K_STAGE + klass)) + 1) % gdim_x() == 0 {
            st_relaxed_sys(ctrl.add(C_NBYTES + slot as usize), packs * 16);
            fence_sys();
            st_relaxed_sys(ctrl.add(C_SEQ), seq);
        }
        // 3. the peer's flag(s): above split_min bytes its proxy sent halves over two queue pairs, each flagged
        // (at + 64 bytes for the second)
        let mut polls = 0u32;
        let mut ok = 1u32;
        let nflags = if packs * 16 > split_min { 2 } else { 1 };
        let mut f = 0;
        while f < nflags {
            while ld_acquire_sys(flags.add(16 * f)) != seq {
                polls += 1;
                if polls >= spin_limit {
                    st_relaxed_sys(ctrl.add(C_ERROR), seq);
                    st_release_gpu(counters.add(K_POISON), seq);
                    ok = 0;
                    break;
                }
            }
            f += 1;
        }
        flag_sh.st(ok);
    }
    sync_threads();
    if flag_sh.ld() != 0 {
        // 4. rank 0's partial + rank 1's, then the residual
        let mut i = at;
        while i < packs {
            let own = kcommon::ldg_nc_v4(inp.add(4 * i as usize));
            let peer = ld_relaxed_sys_v4(recv.add(4 * i as usize));
            let (a, b) = if rank == 0 { (own, peer) } else { (peer, own) };
            if BF16 {
                let mut s = [0f32; 8];
                for q in 0..4 {
                    s[2 * q] = f32::from_bits(a[q] << 16) + f32::from_bits(b[q] << 16);
                    s[2 * q + 1] = f32::from_bits(a[q] & 0xffff_0000) + f32::from_bits(b[q] & 0xffff_0000);
                }
                if F32OUT {
                    if !resid.is_null() {
                        let r = resid.add(8 * i as usize) as *const [u32; 4];
                        let (r0, r1) = (*r, *r.add(1));
                        for q in 0..4 {
                            s[q] += f32::from_bits(r0[q]);
                            s[4 + q] += f32::from_bits(r1[q]);
                        }
                    }
                    let o = out.add(8 * i as usize) as *mut [u32; 4];
                    *o = [s[0].to_bits(), s[1].to_bits(), s[2].to_bits(), s[3].to_bits()];
                    *o.add(1) = [s[4].to_bits(), s[5].to_bits(), s[6].to_bits(), s[7].to_bits()];
                } else {
                    if !resid.is_null() {
                        let r = *(resid.add(4 * i as usize) as *const [u32; 4]);
                        for q in 0..4 {
                            s[2 * q] += f32::from_bits(r[q] << 16);
                            s[2 * q + 1] += f32::from_bits(r[q] & 0xffff_0000);
                        }
                    }
                    *(out.add(4 * i as usize) as *mut [u32; 4]) =
                        [bf2(s[0], s[1]), bf2(s[2], s[3]), bf2(s[4], s[5]), bf2(s[6], s[7])];
                }
            } else {
                let mut s = [0f32; 4];
                for q in 0..4 {
                    s[q] = f32::from_bits(a[q]) + f32::from_bits(b[q]);
                }
                if F32OUT {
                    if !resid.is_null() {
                        let r = *(resid.add(4 * i as usize) as *const [u32; 4]);
                        for q in 0..4 {
                            s[q] += f32::from_bits(r[q]);
                        }
                    }
                    *(out.add(4 * i as usize) as *mut [u32; 4]) = [s[0].to_bits(), s[1].to_bits(), s[2].to_bits(), s[3].to_bits()];
                } else {
                    if !resid.is_null() {
                        let r = *(resid.add(2 * i as usize) as *const [u32; 2]);
                        s[0] += f32::from_bits(r[0] << 16);
                        s[1] += f32::from_bits(r[0] & 0xffff_0000);
                        s[2] += f32::from_bits(r[1] << 16);
                        s[3] += f32::from_bits(r[1] & 0xffff_0000);
                    }
                    *(out.add(2 * i as usize) as *mut [u32; 2]) = [bf2(s[0], s[1]), bf2(s[2], s[3])];
                }
            }
            i += stride;
        }
    }
    // 5. the epoch, by the last block to finish
    fence_gpu();
    sync_threads();
    if tid_x() == 0 && (arrive(counters.add(K_TAIL + klass)) + 1) % gdim_x() == 0 {
        fence_gpu();
        if ld_relaxed_gpu(counters.add(K_POISON)) == 0 {
            st_release_gpu(counters.add(K_EPOCH), seq);
        }
    }
}

/// NCCL fallback of the f32-output exchange: out f32 [n] = gathered[0] + gathered[1] [+ resid f32] for an all-gather of
/// both ranks' partials (`bf16in`: bf16 partials), the RoCE kernel's arithmetic. grid-stride over n.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_sum_halves_f32(gathered: *const u32, out: *mut f32, resid: *const f32, n: u32, bf16in: u32) {
    let mut i = bid_x() * bdim_x() + tid_x();
    while i < n {
        let (a, b) = if bf16in != 0 {
            let g = gathered as *const u16;
            (f32::from_bits((*g.add(i as usize) as u32) << 16), f32::from_bits((*g.add((n + i) as usize) as u32) << 16))
        } else {
            (f32::from_bits(*gathered.add(i as usize)), f32::from_bits(*gathered.add((n + i) as usize)))
        };
        let mut v = a + b;
        if !resid.is_null() {
            v += *resid.add(i as usize);
        }
        *out.add(i as usize) = v;
        i += gdim_x() * bdim_x();
    }
}

/// NCCL fallback's epilogue: out = bf16([resid +] x) for an f32 all-reduced x.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_to_bf16(x: *const u32, out: *mut u32, resid: *const u32, packs: u32) {
    let mut i = bid_x() * bdim_x() + tid_x();
    while i < packs {
        let v = kcommon::ldg_nc_v4(x.add(4 * i as usize));
        let mut s = [f32::from_bits(v[0]), f32::from_bits(v[1]), f32::from_bits(v[2]), f32::from_bits(v[3])];
        if !resid.is_null() {
            let r = *(resid.add(2 * i as usize) as *const [u32; 2]);
            s[0] += f32::from_bits(r[0] << 16);
            s[1] += f32::from_bits(r[0] & 0xffff_0000);
            s[2] += f32::from_bits(r[1] << 16);
            s[3] += f32::from_bits(r[1] & 0xffff_0000);
        }
        *(out.add(2 * i as usize) as *mut [u32; 2]) = [bf2(s[0], s[1]), bf2(s[2], s[3])];
        i += gdim_x() * bdim_x();
    }
}

/// Logits gather epilogue: out[r][rank * half + c] = gathered[rank][r][c] for the NCCL all-gather of each
/// rank's vocabulary half ([2][rows][half] -> [rows][2 * half]). grid = (ceil(half / 2048), rows, 2), block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_interleave_halves(out: *mut u16, gathered: *const u16, rows: u32, half: u32) {
    let r = kcommon::bid_y();
    let rank = kcommon::bid_z();
    let src = gathered.add(((rank * rows + r) * half) as usize);
    let dst = out.add((r * 2 * half + rank * half) as usize);
    let mut c = bid_x() * 2048 + tid_x() * 8;
    let end = if (bid_x() + 1) * 2048 < half { (bid_x() + 1) * 2048 } else { half };
    while c + 8 <= end {
        let v = kcommon::ldg_nc_v4(src.add(c as usize) as *const u32);
        kcommon::stg_v4(dst.add(c as usize) as *mut u32, v);
        c += 2048;
    }
}

/// NCCL fallback for bf16 partials (prompt rows): x = bf16(x + y) with y the all-reduced bf16 sum.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_add_bf16(x: *mut u32, y: *const u32, pairs: u32) {
    let mut i = bid_x() * bdim_x() + tid_x();
    while i < pairs {
        let (a, b) = (*x.add(i as usize), *y.add(i as usize));
        *x.add(i as usize) = bf2(
            f32::from_bits(a << 16) + f32::from_bits(b << 16),
            f32::from_bits(a & 0xffff_0000) + f32::from_bits(b & 0xffff_0000),
        );
        i += gdim_x() * bdim_x();
    }
}

// Chunked (pipelined) exchanges, prompt sizes: ctrl word C_CHUNKB + slot = the exchange's chunk bytes (the proxy reads
// it as the mode; one-shot exchanges leave it 0), staged words (one a chunk) after the ctrl / src words, a stage
// arrival counter a chunk in the device counters from K_CHUNK.
const C_CHUNKB: usize = 4;
const STAGED_OFF: u32 = 128; // bytes after ctrl
const K_CHUNK: usize = 16;
/// Chunks an exchange at most (fe_fabric::roce::MAX_CHUNKS).
pub const MAX_CHUNKS: u32 = 64;

/// The f32-output exchange pipelined over chunks (prompt-size partials): every block stages chunk 0, 1, .. of this
/// rank's f32 partial; the last block to stage a chunk marks it staged (the first one also rings the exchange) and the
/// proxy RDMA-writes each chunk as it is marked, round robin over the queue pairs, each followed by that pair's flag
/// (seq << 8 | chunks so far on the pair); every block then sums chunk c (rank 0's + rank 1's [+ resid f32]) as soon as
/// its pair's flag counts it. The arithmetic of fab_gather_sum_f32: the same bits. `chunk_packs` 16-byte packs a chunk
/// (packs / chunk_packs <= MAX_CHUNKS), `nqp` queue pairs.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_gather_sum_f32_chunked(
    inp: *const u32,
    out: *mut u32,
    resid: *const u32,
    packs: u32,
    rank: u32,
    region: *mut u8,
    slot_bytes: u32,
    counters: *mut u32,
    spin_limit: u32,
    klass: u32,
    chunk_packs: u32,
    nqp: u32,
) {
    let flag_sh = static_shared!(fab_okc32, u32, 4);
    gather_sum_chunked::<false, false>(inp, out, resid, packs, rank, region, slot_bytes, counters, spin_limit, klass, chunk_packs, nqp, flag_sh);
}

/// fab_gather_sum_f32_chunked with the sum written as bf16 (out bf16 [packs * 4] = bf16(the f32 sum), cvt.rn:
/// the bits a consumer rounding the f32 sum to bf16 gets). out must not overlap inp.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_gather_sum_f32_chunked_o16(
    inp: *const u32,
    out: *mut u32,
    resid: *const u32,
    packs: u32,
    rank: u32,
    region: *mut u8,
    slot_bytes: u32,
    counters: *mut u32,
    spin_limit: u32,
    klass: u32,
    chunk_packs: u32,
    nqp: u32,
) {
    let flag_sh = static_shared!(fab_okc32o, u32, 4);
    gather_sum_chunked::<false, true>(inp, out, resid, packs, rank, region, slot_bytes, counters, spin_limit, klass, chunk_packs, nqp, flag_sh);
}

/// fab_gather_sum_bf16in_f32_chunked with the sum written as bf16 (out bf16 [packs * 8], cvt.rn). out may
/// equal inp (every element is read, then written, by the same thread).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_gather_sum_bf16in_chunked_o16(
    inp: *const u32,
    out: *mut u32,
    resid: *const u32,
    packs: u32,
    rank: u32,
    region: *mut u8,
    slot_bytes: u32,
    counters: *mut u32,
    spin_limit: u32,
    klass: u32,
    chunk_packs: u32,
    nqp: u32,
) {
    let flag_sh = static_shared!(fab_okc16o, u32, 4);
    gather_sum_chunked::<true, true>(inp, out, resid, packs, rank, region, slot_bytes, counters, spin_limit, klass, chunk_packs, nqp, flag_sh);
}

/// fab_gather_sum_f32_chunked for bf16 partials (packs of 8 bf16; out f32 [packs * 8] = f32(rank 0's) + f32(rank 1's)
/// [+ resid f32], fab_gather_sum_bf16in_f32's arithmetic).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_gather_sum_bf16in_f32_chunked(
    inp: *const u32,
    out: *mut u32,
    resid: *const u32,
    packs: u32,
    rank: u32,
    region: *mut u8,
    slot_bytes: u32,
    counters: *mut u32,
    spin_limit: u32,
    klass: u32,
    chunk_packs: u32,
    nqp: u32,
) {
    let flag_sh = static_shared!(fab_okc16, u32, 4);
    gather_sum_chunked::<true, false>(inp, out, resid, packs, rank, region, slot_bytes, counters, spin_limit, klass, chunk_packs, nqp, flag_sh);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gather_sum_chunked<const BF16: bool, const O16: bool>(
    inp: *const u32,
    out: *mut u32,
    resid: *const u32,
    packs: u32,
    rank: u32,
    region: *mut u8,
    slot_bytes: u32,
    counters: *mut u32,
    spin_limit: u32,
    klass: u32,
    chunk_packs: u32,
    nqp: u32,
    flag_sh: kcommon::smem::Shared<u32>,
) {
    let klass = klass as usize;
    if ld_relaxed_gpu(counters.add(K_POISON)) != 0 {
        return;
    }
    let seq = ld_relaxed_gpu(counters.add(K_EPOCH)) + 1;
    let slot = seq & 1;
    let recv = region.add((slot * slot_bytes) as usize) as *const u32;
    let flags = region.add((2 * slot_bytes + slot * 128) as usize) as *const u32;
    let send = region.add((2 * slot_bytes + 256 + slot * slot_bytes) as usize) as *mut u32;
    let ctrl = region.add((4 * slot_bytes + 256) as usize) as *mut u32;
    let staged = region.add((4 * slot_bytes + 256 + STAGED_OFF) as usize) as *mut u32;
    let at = bid_x() * bdim_x() + tid_x();
    let stride = gdim_x() * bdim_x();
    let chunks = packs.div_ceil(chunk_packs);
    // 1. stage, chunk by chunk; the last block to stage a chunk marks it (chunk 0 also rings the exchange)
    let mut c = 0;
    while c < chunks {
        let hi = if (c + 1) * chunk_packs < packs { (c + 1) * chunk_packs } else { packs };
        let mut i = c * chunk_packs + at;
        while i < hi {
            let v = kcommon::ldg_nc_v4(inp.add(4 * i as usize));
            kcommon::stg_v4(send.add(4 * i as usize), v);
            i += stride;
        }
        sync_threads();
        if tid_x() == 0 {
            fence_sys();
            let cnt = counters.add(K_CHUNK + c as usize);
            if arrive(cnt) + 1 == gdim_x() {
                st_release_gpu(cnt, 0);
                if c == 0 {
                    st_relaxed_sys(ctrl.add(C_NBYTES + slot as usize), packs * 16);
                    st_relaxed_sys(ctrl.add(C_CHUNKB + slot as usize), chunk_packs * 16);
                }
                fence_sys();
                st_relaxed_sys(staged.add(c as usize), seq);
                if c == 0 {
                    fence_sys();
                    st_relaxed_sys(ctrl.add(C_SEQ), seq);
                }
            }
        }
        c += 1;
    }
    // 2. sum each chunk once it has landed: chunk c came on queue pair c % nqp as that pair's (c / nqp + 1)-th
    let tag = seq & 0x00ff_ffff;
    let mut c = 0;
    while c < chunks {
        if tid_x() == 0 {
            let f = flags.add(16 * (c % nqp) as usize);
            let want = c / nqp + 1;
            let mut polls = 0u32;
            let mut ok = 1u32;
            loop {
                let v = ld_acquire_sys(f);
                if (v >> 8) == tag && (v & 255) >= want {
                    break;
                }
                polls += 1;
                if polls >= spin_limit {
                    st_relaxed_sys(ctrl.add(C_ERROR), seq);
                    st_release_gpu(counters.add(K_POISON), seq);
                    ok = 0;
                    break;
                }
            }
            flag_sh.st(ok);
        }
        sync_threads();
        if flag_sh.ld() == 0 {
            break;
        }
        let hi = if (c + 1) * chunk_packs < packs { (c + 1) * chunk_packs } else { packs };
        let mut i = c * chunk_packs + at;
        while i < hi {
            let own = kcommon::ldg_nc_v4(inp.add(4 * i as usize));
            let peer = ld_relaxed_sys_v4(recv.add(4 * i as usize));
            let (a, b) = if rank == 0 { (own, peer) } else { (peer, own) };
            if BF16 {
                let mut s = [0f32; 8];
                for q in 0..4 {
                    s[2 * q] = f32::from_bits(a[q] << 16) + f32::from_bits(b[q] << 16);
                    s[2 * q + 1] = f32::from_bits(a[q] & 0xffff_0000) + f32::from_bits(b[q] & 0xffff_0000);
                }
                if !resid.is_null() {
                    let r = resid.add(8 * i as usize) as *const [u32; 4];
                    let (r0, r1) = (*r, *r.add(1));
                    for q in 0..4 {
                        s[q] += f32::from_bits(r0[q]);
                        s[4 + q] += f32::from_bits(r1[q]);
                    }
                }
                if O16 {
                    let o = out.add(4 * i as usize) as *mut [u32; 4];
                    *o = [kcommon::bf16::pack2(s[0], s[1]), kcommon::bf16::pack2(s[2], s[3]), kcommon::bf16::pack2(s[4], s[5]),
                        kcommon::bf16::pack2(s[6], s[7])];
                } else {
                    let o = out.add(8 * i as usize) as *mut [u32; 4];
                    *o = [s[0].to_bits(), s[1].to_bits(), s[2].to_bits(), s[3].to_bits()];
                    *o.add(1) = [s[4].to_bits(), s[5].to_bits(), s[6].to_bits(), s[7].to_bits()];
                }
            } else {
                let mut s = [0f32; 4];
                for q in 0..4 {
                    s[q] = f32::from_bits(a[q]) + f32::from_bits(b[q]);
                }
                if !resid.is_null() {
                    let r = *(resid.add(4 * i as usize) as *const [u32; 4]);
                    for q in 0..4 {
                        s[q] += f32::from_bits(r[q]);
                    }
                }
                if O16 {
                    *(out.add(2 * i as usize) as *mut [u32; 2]) = [kcommon::bf16::pack2(s[0], s[1]), kcommon::bf16::pack2(s[2], s[3])];
                } else {
                    *(out.add(4 * i as usize) as *mut [u32; 4]) = [s[0].to_bits(), s[1].to_bits(), s[2].to_bits(), s[3].to_bits()];
                }
            }
            i += stride;
        }
        c += 1;
    }
    // 3. the epoch, by the last block to finish
    fence_gpu();
    sync_threads();
    if tid_x() == 0 && (arrive(counters.add(K_TAIL + klass)) + 1) % gdim_x() == 0 {
        fence_gpu();
        if ld_relaxed_gpu(counters.add(K_POISON)) == 0 {
            st_release_gpu(counters.add(K_EPOCH), seq);
        }
    }
}

/// The f32-output exchange for a partial its producer already wrote into the send slot (fe-fabric `presend`: the
/// producer picked the slot from the device epoch): block 0 rings the doorbell (the producer grid has completed: this
/// kernel is launched after it in stream order), every block waits for the peer's flag(s), then out f32 = rank 0's
/// partial + rank 1's [+ resid f32] (own from the send slot), the arithmetic of fab_gather_sum_f32: the same bits. The
/// last block to finish advances the epoch.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fab_presend_sum_f32(
    out: *mut u32,
    resid: *const u32,
    packs: u32,
    rank: u32,
    region: *mut u8,
    slot_bytes: u32,
    counters: *mut u32,
    spin_limit: u32,
    klass: u32,
    split_min: u32,
) {
    let flag_sh = static_shared!(fab_okps, u32, 4);
    let klass = klass as usize;
    if ld_relaxed_gpu(counters.add(K_POISON)) != 0 {
        return;
    }
    let seq = ld_relaxed_gpu(counters.add(K_EPOCH)) + 1;
    let slot = seq & 1;
    let recv = region.add((slot * slot_bytes) as usize) as *const u32;
    let flags = region.add((2 * slot_bytes + slot * 128) as usize) as *const u32;
    let send = region.add((2 * slot_bytes + 256 + slot * slot_bytes) as usize) as *const u32;
    let ctrl = region.add((4 * slot_bytes + 256) as usize) as *mut u32;
    let at = bid_x() * bdim_x() + tid_x();
    let stride = gdim_x() * bdim_x();
    if tid_x() == 0 {
        if bid_x() == 0 {
            // the producer's writes to the send slot are complete (an earlier grid): make them visible to the proxy and
            // the NIC, then ring
            fence_sys();
            st_relaxed_sys(ctrl.add(C_NBYTES + slot as usize), packs * 16);
            fence_sys();
            st_relaxed_sys(ctrl.add(C_SEQ), seq);
        }
        let mut polls = 0u32;
        let mut ok = 1u32;
        let nflags = if packs * 16 > split_min { 2 } else { 1 };
        let mut f = 0;
        while f < nflags {
            while ld_acquire_sys(flags.add(16 * f)) != seq {
                polls += 1;
                if polls >= spin_limit {
                    st_relaxed_sys(ctrl.add(C_ERROR), seq);
                    st_release_gpu(counters.add(K_POISON), seq);
                    ok = 0;
                    break;
                }
            }
            f += 1;
        }
        flag_sh.st(ok);
    }
    sync_threads();
    if flag_sh.ld() != 0 {
        let mut i = at;
        while i < packs {
            let own = ld_relaxed_sys_v4(send.add(4 * i as usize));
            let peer = ld_relaxed_sys_v4(recv.add(4 * i as usize));
            let (a, b) = if rank == 0 { (own, peer) } else { (peer, own) };
            let mut s = [0f32; 4];
            for q in 0..4 {
                s[q] = f32::from_bits(a[q]) + f32::from_bits(b[q]);
            }
            if !resid.is_null() {
                let r = *(resid.add(4 * i as usize) as *const [u32; 4]);
                for q in 0..4 {
                    s[q] += f32::from_bits(r[q]);
                }
            }
            *(out.add(4 * i as usize) as *mut [u32; 4]) = [s[0].to_bits(), s[1].to_bits(), s[2].to_bits(), s[3].to_bits()];
            i += stride;
        }
    }
    fence_gpu();
    sync_threads();
    if tid_x() == 0 && (arrive(counters.add(K_TAIL + klass)) + 1) % gdim_x() == 0 {
        fence_gpu();
        if ld_relaxed_gpu(counters.add(K_POISON)) == 0 {
            st_release_gpu(counters.add(K_EPOCH), seq);
        }
    }
}
