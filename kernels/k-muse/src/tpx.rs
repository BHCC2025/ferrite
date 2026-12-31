//! musev TP3 (crates/fe-musetp local.rs, LocalComm): the device collectives of tensor-parallel ranks in one process.
//! Every rank copies its partial into its own send buffer; after the cross-card event waits each rank runs these on
//! its own stream, reading the other ranks' send buffers in place over P2P (peer access on). `srcs` = a device array
//! of the ranks' send buffer pointers, rank order. Sums run in rank order over the ranks set in `mask` (the first
//! one is taken as it is, the others added in f32), so every rank gets the same bits.
use super::*;

#[inline(always)]
unsafe fn src(srcs: *const u64, mine: *const u8, rank: u32, p: u32) -> *const u32 {
    if !mine.is_null() && p == rank { mine as *const u32 } else { *srcs.add(p as usize) as *const u32 }
}

/// out[i] = sum over the ranks p in `mask`, in rank order, of src_p[i] (f32). n % 4 == 0.
/// grid ceil(n / 1024), block 256 (4 values a thread).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_tp_sum_f32(out: *mut f32, srcs: *const u64, mine: *const u8, rank: u32,
    world: u32, mask: u32, n: u32) {
    let i = (bid_x() * 256 + tid_x()) * 4;
    if i >= n {
        return;
    }
    let mut acc = [0.0f32; 4];
    let mut first = true;
    let mut p = 0;
    while p < world {
        if mask & (1 << p) != 0 {
            let v = ldg_nc_v4(src(srcs, mine, rank, p).add(i as usize));
            kcommon::unroll!(j in 4 => {
                let x = f32::from_bits(v[j]);
                acc[j] = if first { x } else { acc[j] + x };
            });
            first = false;
        }
        p += 1;
    }
    kcommon::unroll!(j in 4 => {
        *out.add(i as usize + j) = acc[j];
    });
}

/// out[i] (f32) = sum over the ranks p in `mask`, in rank order, of src_p[i] (bf16, widened to f32). n % 8 == 0.
/// grid ceil(n / 2048), block 256 (8 values a thread).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_tp_sum_bf16(out: *mut f32, srcs: *const u64, mine: *const u8, rank: u32,
    world: u32, mask: u32, n: u32) {
    let i = (bid_x() * 256 + tid_x()) * 8;
    if i >= n {
        return;
    }
    let mut acc = [0.0f32; 8];
    let mut first = true;
    let mut p = 0;
    while p < world {
        if mask & (1 << p) != 0 {
            let v = ldg_nc_v4(src(srcs, mine, rank, p).add(i as usize / 2));
            kcommon::unroll!(j in 4 => {
                let (lo, hi) = (bf16::lo(v[j]), bf16::hi(v[j]));
                acc[2 * j] = if first { lo } else { acc[2 * j] + lo };
                acc[2 * j + 1] = if first { hi } else { acc[2 * j + 1] + hi };
            });
            first = false;
        }
        p += 1;
    }
    kcommon::unroll!(j in 8 => {
        *out.add(i as usize + j) = acc[j];
    });
}

/// Column gather of 32-bit words: rank p's block src_p [rows][w_p] lands at out [rows][w0 + w1 + w2] columns
/// off_p .. off_p + w_p (rank order). world <= 3 (w2 = 0 for two ranks). grid (ceil(total / 256), rows), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_tp_gather(out: *mut u32, srcs: *const u64, mine: *const u8, rank: u32,
    w0: u32, w1: u32, w2: u32) {
    let total = w0 + w1 + w2;
    let j = bid_x() * 256 + tid_x();
    if j >= total {
        return;
    }
    let r = bid_y();
    let (p, c, w) = if j < w0 { (0, j, w0) } else if j < w0 + w1 { (1, j - w0, w1) } else { (2, j - w0 - w1, w2) };
    *out.add((r * total + j) as usize) = *src(srcs, mine, rank, p).add((r * w + c) as usize);
}

// ---- graph-capturable synchronisation (MUSE_TP_SYNC=flags, the default) -------------------------------------------
// Each rank has a block of u32 flags in its own memory: ready[par][q] and done[par][q] (written by rank q over P2P,
// the count of q's uses of buffer parity par so far) and uses[par] (this rank's own count). Every rank runs the same
// collectives in the same order, so the counts agree: a wait for "peer q's count >= mine" needs no host state, and a
// replayed graph waits for the right use. Counts compare by wrapping difference.

/// u32 offsets in a rank's flag block
pub const FL_READY: usize = 0;
pub const FL_DONE: usize = 8;
pub const FL_USES: usize = 16;
pub const FL_DBG: usize = 20;
pub const FL_WORDS: usize = 32;

#[inline(always)]
unsafe fn ld_acq_sys(p: *const u32) -> u32 {
    let v: u32;
    core::arch::asm!("ld.acquire.sys.global.u32 {v}, [{p}];", v = out(reg32) v, p = in(reg64) p, options(nostack));
    v
}

#[inline(always)]
unsafe fn st_rel_sys(p: *mut u32, v: u32) {
    core::arch::asm!("st.release.sys.global.u32 [{p}], {v};", p = in(reg64) p, v = in(reg32) v, options(nostack));
}

#[inline(always)]
unsafe fn fence_sc_sys() {
    core::arch::asm!("fence.sc.sys;", options(nostack));
}

#[inline(always)]
fn gtimer() -> u64 {
    let t: u64;
    unsafe { core::arch::asm!("mov.u64 {t}, %globaltimer;", t = out(reg64) t, options(nostack, nomem)) };
    t
}

/// Spin until *f - want >= 0 (wrapping); trap after `to_ns` (a lost rank: the context fails, the host sees the error).
/// to_ns with the top bit set (MUSE_TP_FLDBG): no trap, the first timeout is noted in fl[FL_DBG..] (flag offset + 1,
/// wanted, seen) and the wait gives up.
#[inline(always)]
unsafe fn spin_ge(fl: *mut u32, off: usize, want: u32, to_ns: u64) {
    let f = fl.add(off);
    let lim = to_ns & !(1u64 << 63);
    let t0 = gtimer();
    let mut k = 0u32;
    while (ld_acq_sys(f).wrapping_sub(want) as i32) < 0 {
        k += 1;
        if k % 1024 == 0 && gtimer() - t0 > lim {
            if to_ns >> 63 != 0 {
                if core::ptr::read_volatile(fl.add(FL_DBG)) == 0 {
                    core::ptr::write_volatile(fl.add(FL_DBG + 1), want);
                    core::ptr::write_volatile(fl.add(FL_DBG + 2), ld_acq_sys(f));
                    core::ptr::write_volatile(fl.add(FL_DBG), off as u32 + 1);
                }
                return;
            }
            core::arch::asm!("trap;", options(nostack));
        }
    }
}

/// Before this rank writes the parity-`par` buffers: every peer is done with their previous use. grid 1, block 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_tp_fl_free(fl: *mut u32, par: u32, world: u32, rank: u32, to_ns: u64) {
    if tid_x() != 0 {
        return;
    }
    let u = core::ptr::read_volatile(fl.add(FL_USES + par as usize));
    let mut q = 0;
    while q < world {
        if q != rank {
            spin_ge(fl, FL_DONE + (par * 4 + q) as usize, u, to_ns);
        }
        q += 1;
    }
}

/// This rank's data of the use is written (earlier on the stream): count the use, tell every rank, then wait until
/// every peer's data is there. `peers`: the ranks' flag blocks (rank order). grid 1, block 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_tp_fl_ready(fl: *mut u32, peers: *const u64, par: u32, world: u32, rank: u32,
    to_ns: u64) {
    if tid_x() != 0 {
        return;
    }
    let up = fl.add(FL_USES + par as usize);
    let u = core::ptr::read_volatile(up).wrapping_add(1);
    core::ptr::write_volatile(up, u);
    fence_sc_sys();
    let mut q = 0;
    while q < world {
        st_rel_sys((*peers.add(q as usize) as *mut u32).add(FL_READY + (par * 4 + rank) as usize), u);
        q += 1;
    }
    let mut q = 0;
    while q < world {
        if q != rank {
            spin_ge(fl, FL_READY + (par * 4 + q) as usize, u, to_ns);
        }
        q += 1;
    }
}

/// This rank has read every rank's parity-`par` buffers of the use (the collective's kernel ran before it on the
/// stream): tell every rank. grid 1, block 32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_tp_fl_done(fl: *mut u32, peers: *const u64, par: u32, world: u32, rank: u32) {
    if tid_x() != 0 {
        return;
    }
    let u = core::ptr::read_volatile(fl.add(FL_USES + par as usize));
    fence_sc_sys();
    let mut q = 0;
    while q < world {
        st_rel_sys((*peers.add(q as usize) as *mut u32).add(FL_DONE + (par * 4 + rank) as usize), u);
        q += 1;
    }
}
