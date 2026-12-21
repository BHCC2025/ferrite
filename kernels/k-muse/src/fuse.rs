//! musev: muse_post_add then muse_rms of the same row in one kernel (fe-muse forward, MUSE_FUSE=0: off): the post
//! norm + residual of a layer's attention or MLP output and the RMSNorm that reads the new residual row, with both
//! kernels' code unchanged (same element per thread, same fixed-order block sums, same roundings), the new x row
//! kept in registers instead of read back. Bit-identical to the two launches.
use super::*;

/// x[r] = bf16(x[r] + bf16(norm(y) * wpa)) as muse_post_add (yf f32 or, yf null, yb bf16; epa), then muse_rms of
/// the new x[r] with wr / er (mode 1 weights as the layer's) to outf (f32) and / or outb (bf16), either may be
/// null. grid = rows, block = 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_post_add_rms(x: *mut u16, yf: *const f32, yb: *const u16, wpa: *const f32,
    epa: f32, outf: *mut f32, outb: *mut u16, wr: *const f32, er: f32) {
    let red: Shared<f32> = static_shared!(mpr_red, f32, 32);
    let r = bid_x() as usize;
    let t = tid_x();
    // the DPT loops unrolled, so v stays in registers (as loops they kept it on the stack: 41 local stores);
    // the same elements, order and roundings
    const _: () = assert!(DPT == 26);
    let mut v = [0.0f32; DPT];
    let mut ss = 0.0f32;
    let yfn = yf.is_null();
    kcommon::unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] => {
        let j = r * D as usize + (t + 256 * i as u32) as usize;
        let a = if yfn { bf16::to_f32(*yb.add(j)) } else { r16(*yf.add(j)) };
        v[i] = a;
        ss += a * a;
    });
    let tot = block_sum256(ss, red);
    let inv = 1.0 / math::sqrt(tot / D as f32 + epa);
    let mut ss2 = 0.0f32;
    kcommon::unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] => {
        let jj = (t + 256 * i as u32) as usize;
        let j = r * D as usize + jj;
        let h = r16((v[i] * inv) * *wpa.add(jj));
        let nx = bf16::from_f32(bf16::to_f32(*x.add(j)) + h);
        *x.add(j) = nx;
        let a = bf16::to_f32(nx);
        v[i] = a;
        ss2 += a * a;
    });
    let tot2 = block_sum256(ss2, red);
    let inv2 = inv_sqrt(tot2 / D as f32 + er);
    let (of, ob) = (!outf.is_null(), !outb.is_null());
    kcommon::unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] => {
        let j = (t + 256 * i as u32) as usize;
        let y = r16((v[i] * inv2) * *wr.add(j));
        if of {
            *outf.add(r * D as usize + j) = y;
        }
        if ob {
            *outb.add(r * D as usize + j) = bf16::from_f32(y);
        }
    });
}
