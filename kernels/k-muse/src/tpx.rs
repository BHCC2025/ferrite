//! musev TP3 (crates/fe-musetp local.rs, LocalComm): the device collectives of tensor-parallel ranks in one process.
//! Every rank copies its partial into its own send buffer; after the cross-card event waits each rank runs these on
//! its own stream, reading the other ranks' send buffers in place over P2P (peer access on). `srcs` = a device array
//! of the ranks' send buffer pointers, rank order. Sums run in rank order over the ranks set in `mask` (the first
//! one is taken as it is, the others added in f32), so every rank gets the same bits.
use super::*;

#[inline(always)]
unsafe fn src(srcs: *const u64, p: u32) -> *const u32 {
    *srcs.add(p as usize) as *const u32
}

/// out[i] = sum over the ranks p in `mask`, in rank order, of src_p[i] (f32). n % 4 == 0.
/// grid ceil(n / 1024), block 256 (4 values a thread).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_tp_sum_f32(out: *mut f32, srcs: *const u64, world: u32, mask: u32, n: u32) {
    let i = (bid_x() * 256 + tid_x()) * 4;
    if i >= n {
        return;
    }
    let mut acc = [0.0f32; 4];
    let mut first = true;
    let mut p = 0;
    while p < world {
        if mask & (1 << p) != 0 {
            let v = ldg_nc_v4(src(srcs, p).add(i as usize));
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
pub unsafe extern "ptx-kernel" fn muse_tp_sum_bf16(out: *mut f32, srcs: *const u64, world: u32, mask: u32, n: u32) {
    let i = (bid_x() * 256 + tid_x()) * 8;
    if i >= n {
        return;
    }
    let mut acc = [0.0f32; 8];
    let mut first = true;
    let mut p = 0;
    while p < world {
        if mask & (1 << p) != 0 {
            let v = ldg_nc_v4(src(srcs, p).add(i as usize / 2));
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
pub unsafe extern "ptx-kernel" fn muse_tp_gather(out: *mut u32, srcs: *const u64, w0: u32, w1: u32, w2: u32) {
    let total = w0 + w1 + w2;
    let j = bid_x() * 256 + tid_x();
    if j >= total {
        return;
    }
    let r = bid_y();
    let (p, c, w) = if j < w0 { (0, j, w0) } else if j < w0 + w1 { (1, j - w0, w1) } else { (2, j - w0 - w1, w2) };
    *out.add((r * total + j) as usize) = *src(srcs, p).add((r * w + c) as usize);
}
