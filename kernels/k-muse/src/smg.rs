//! musev: muse_gemv416 for up to 64 rows of x in one pass (fe-muse `MUSE_SMG`, decode / verify W4A16 linears).
//!
//! The weight side is muse_gemv416's, unchanged: a warp = 16 weight rows, codes and block scales staged by cp.async in
//! rounds of 4 k64 steps (double buffered, same swizzle), the A operand and the scale of every k16 block computed the
//! same way, the split's steps from the same rounds. The rows of x come from xb, x already packed to bf16 pairs by
//! muse_x_bf16 (bf16::pack2, as muse_gemv416 packs them), as up to 8 B tiles: each B fragment is two 32-bit loads.
//! Every tile is its own m16n8k16 with a fresh accumulator, then d += scale * tt in k order: the same bits a row as
//! muse_gemv416 at the same ksplit (muse_gemv416_red adds the partials).
use super::*;

/// x f32 [m][ldx] -> xb bf16 [m][k] (pairs packed as muse_gemv416 packs them). grid ceil(m * k / 2 / 256), block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_x_bf16(xb: *mut u32, x: *const f32, ldx: u32, m: u32, k: u32) {
    let i = bid_x() * 256 + tid_x();
    let half = k / 2;
    if i >= m * half {
        return;
    }
    let tok = i / half;
    let c = (i - tok * half) * 2;
    let p = x.add((tok * ldx + c) as usize);
    *xb.add(i as usize) = bf16::pack2(*p, *p.add(1));
}

/// muse_gemv416 over m <= 64 rows of xb (bf16 [m][k]). Same arguments and grid as muse_gemv416 otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv4m(y: *mut f32, ldy: u32, part: *mut f32, xb: *const u32, m: u32,
    k: u32, w: *const u8, sw: *const u8, ws: *const f32, n: u32, scale: f32, ksplit: u32) {
    let t = bid_x() * 8 + warp_id();
    if t * 16 >= n {
        return;
    }
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    let kst = k >> 6;
    let nrt = kst.div_ceil(4);
    let s0 = 4 * (z * nrt / ksplit);
    let s1 = (4 * ((z + 1) * nrt / ksplit)).min(kst);
    let kb2 = (k >> 1) as usize;
    let kb16 = (k >> 4) as usize;
    let nt = m.div_ceil(8);
    let half = (k >> 1) as usize;
    let sm = static_shared!(mg4m_sm, u8, 8 * 2 * 2304).addr() + warp_id() * 2 * 2304;
    let wrow = w.add((t * 16) as usize * kb2);
    let srow = sw.add((t * 16) as usize * kb16);
    let issue = |st: u32, ns: u32, buf: u32| {
        let base = sm + buf * 2304;
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            if (cc >> 1) < ns {
                unsafe {
                    cp_async_16(base + row * 128 + ((cc ^ (row & 7)) << 4), wrow.add(row as usize * kb2 + (st * 32 + cc * 16) as usize));
                }
            }
        });
        if l < 16 {
            unsafe {
                kcommon::mma::cp_async_16_zfill(base + 2048 + l * 16, srow.add(l as usize * kb16 + (st * 4) as usize), 4 * ns);
            }
        }
        cp_async_commit();
    };
    let selb = t4 | ((t4 + 4) << 4);
    // x row of B tile c for this lane: 8 c + g (pairs of xb: index (row * k + kk + 2 t4) / 2)
    let mut xr = [0usize; 8];
    let mut xv = [false; 8];
    unroll!(c in 8 => {
        let row = 8 * c as u32 + g;
        xv[c] = row < m;
        xr[c] = if row < m { row as usize } else { 0 } * half + t4 as usize;
    });
    let mut d = [[0.0f32; 4]; 8];
    let nround = (s1 - s0).div_ceil(4);
    if nround > 0 {
        issue(s0, (s1 - s0).min(4), 0);
    }
    let mut r = 0;
    while r < nround {
        let st = s0 + 4 * r;
        let ns = (s1 - st).min(4);
        let buf = r & 1;
        if r + 1 < nround {
            issue(st + 4, (s1 - st - 4).min(4), buf ^ 1);
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        sync_warp();
        let base = sm + buf * 2304;
        let mut j = 0;
        while j < 4 * ns {
            let og = base + g * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let og8 = base + (g + 8) * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let (ga, gb): (u32, u32);
            let (ha, hb): (u32, u32);
            unsafe {
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ga, b = out(reg32) gb, p = in(reg32) og,
                    options(readonly, nostack));
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ha, b = out(reg32) hb, p = in(reg32) og8,
                    options(readonly, nostack));
            }
            let (a0, a2) = e2m1x4_bf16(prmt(ga, gb, selb));
            let (a1, a3) = e2m1x4_bf16(prmt(ha, hb, selb));
            let a = [a0, a1, a2, a3];
            let sg = e4m3(lds_u8(base + 2048 + g * 16 + j));
            let sg8 = e4m3(lds_u8(base + 2048 + (g + 8) * 16 + j));
            let kp = (((st * 64) + 16 * j) / 2) as usize;
            unroll!(c in 8 => {
                if (c as u32) < nt {
                    let b = if xv[c] {
                        let p = xb.add(xr[c] + kp);
                        [*p, *p.add(4)]
                    } else {
                        [0, 0]
                    };
                    let mut tt = [0.0f32; 4];
                    mma_bf16_16816(&mut tt, a, b);
                    d[c][0] += sg * tt[0];
                    d[c][1] += sg * tt[1];
                    d[c][2] += sg8 * tt[2];
                    d[c][3] += sg8 * tt[3];
                }
            });
            j += 1;
        }
        sync_warp();
        r += 1;
    }
    let ra = t * 16 + g;
    let put = |tok: u32, row: u32, v: f32| {
        if tok < m && row < n {
            unsafe {
                if ksplit == 1 {
                    *y.add((tok * ldy + row) as usize) = v * *ws.add(row as usize) * scale;
                } else {
                    *part.add(((z * m + tok) * n + row) as usize) = v;
                }
            }
        }
    };
    unroll!(c in 8 => {
        if (c as u32) < nt {
            let tb = 8 * c as u32 + 2 * t4;
            put(tb, ra, d[c][0]);
            put(tb + 1, ra, d[c][1]);
            put(tb, ra + 8, d[c][2]);
            put(tb + 1, ra + 8, d[c][3]);
        }
    });
}

/// muse_gemv4m with the x tile of each round staged once a CTA in shared memory (cp.async by all 256 threads,
/// [64 rows][256 k] bf16, rows padded to 528 bytes: conflict-free B loads), shared by the 8 warps. Dynamic smem
/// SMG_XS bytes. Same arguments, grid and bits as muse_gemv4m.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv4ms1(y: *mut f32, ldy: u32, part: *mut f32, xb: *const u32, m: u32,
    k: u32, w: *const u8, sw: *const u8, ws: *const f32, n: u32, scale: f32, ksplit: u32) {
    let t = bid_x() * 8 + warp_id();
    let live = t * 16 < n;
    let t = if live { t } else { 0 };
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    let kst = k >> 6;
    let nrt = kst.div_ceil(4);
    let s0 = 4 * (z * nrt / ksplit);
    let s1 = (4 * ((z + 1) * nrt / ksplit)).min(kst);
    let kb2 = (k >> 1) as usize;
    let kb16 = (k >> 4) as usize;
    let nt = m.div_ceil(8);
    let half = (k >> 1) as usize;
    let sm = static_shared!(mg4ms1_sm, u8, 8 * 2 * 2304).addr() + warp_id() * 2 * 2304;
    let wrow = w.add((t * 16) as usize * kb2);
    let srow = sw.add((t * 16) as usize * kb16);
    let issue = |st: u32, ns: u32, buf: u32| {
        let base = sm + buf * 2304;
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            if (cc >> 1) < ns {
                unsafe {
                    cp_async_16(base + row * 128 + ((cc ^ (row & 7)) << 4), wrow.add(row as usize * kb2 + (st * 32 + cc * 16) as usize));
                }
            }
        });
        if l < 16 {
            let v = unsafe { *(srow.add(l as usize * kb16 + (st * 4) as usize) as *const u32) };
            unsafe { core::arch::asm!("st.shared.u32 [{a}], {v};", a = in(reg32) base + 2048 + l * 16, v = in(reg32) v, options(nostack)) };
        }
        cp_async_commit();
    };
    let selb = t4 | ((t4 + 4) << 4);
    // x row of B tile c for this lane: 8 c + g (pairs of xb: index (row * k + kk + 2 t4) / 2)
    let mut xv = [false; 8];
    unroll!(c in 8 => {
        xv[c] = 8 * c as u32 + g < m;
    });
    let xs = smem::dyn_base::<u8>().addr();
    // the x tile of a round: rows < m, one k64 step from st (8 16-byte chunks a row), row stride 144 B
    let issue_x = |st: u32, ns: u32| {
        let per = ns * 8;
        let mut i = tid_x();
        while i < m * per {
            let row = i / per;
            let ch = i - row * per;
            unsafe { cp_async_16(xs + row * 144 + ch * 16, (xb.add(row as usize * half + (st * 32) as usize + ch as usize * 4)) as *const u8) };
            i += 256;
        }
        cp_async_commit();
    };
    let mut d = [[0.0f32; 4]; 8];
    let nround = s1 - s0;
    if nround > 0 {
        issue(s0, 1, 0);
    }
    let mut r = 0;
    while r < nround {
        let st = s0 + r;
        let ns = 1;
        let buf = r & 1;
        sync_threads();
        issue_x(st, ns);
        if r + 1 < nround {
            issue(st + 1, 1, buf ^ 1);
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        sync_threads();
        let base = sm + buf * 2304;
        let mut j = 0;
        while j < 4 {
            let og = base + g * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let og8 = base + (g + 8) * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let (ga, gb): (u32, u32);
            let (ha, hb): (u32, u32);
            unsafe {
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ga, b = out(reg32) gb, p = in(reg32) og,
                    options(readonly, nostack));
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ha, b = out(reg32) hb, p = in(reg32) og8,
                    options(readonly, nostack));
            }
            let (a0, a2) = e2m1x4_bf16(prmt(ga, gb, selb));
            let (a1, a3) = e2m1x4_bf16(prmt(ha, hb, selb));
            let a = [a0, a1, a2, a3];
            let sg = e4m3(lds_u8(base + 2048 + g * 16 + j));
            let sg8 = e4m3(lds_u8(base + 2048 + (g + 8) * 16 + j));
            let kw = 8 * j + t4;
            unroll!(c in 8 => {
                if (c as u32) < nt {
                    let b = if xv[c] {
                        let a = xs + ((8 * c as u32 + g) * 36 + kw) * 4;
                        [lds_u32(a), lds_u32(a + 16)]
                    } else {
                        [0, 0]
                    };
                    let mut tt = [0.0f32; 4];
                    mma_bf16_16816(&mut tt, a, b);
                    d[c][0] += sg * tt[0];
                    d[c][1] += sg * tt[1];
                    d[c][2] += sg8 * tt[2];
                    d[c][3] += sg8 * tt[3];
                }
            });
            j += 1;
        }
        r += 1;
    }
    if !live {
        return;
    }
    let ra = t * 16 + g;
    let put = |tok: u32, row: u32, v: f32| {
        if tok < m && row < n {
            unsafe {
                if ksplit == 1 {
                    *y.add((tok * ldy + row) as usize) = v * *ws.add(row as usize) * scale;
                } else {
                    *part.add(((z * m + tok) * n + row) as usize) = v;
                }
            }
        }
    };
    unroll!(c in 8 => {
        if (c as u32) < nt {
            let tb = 8 * c as u32 + 2 * t4;
            put(tb, ra, d[c][0]);
            put(tb + 1, ra, d[c][1]);
            put(tb, ra + 8, d[c][2]);
            put(tb + 1, ra + 8, d[c][3]);
        }
    });
}

/// muse_gemv4ms1 with 7 compute warps and one x-staging warp a CTA (block 256): the compute warps stage their
/// weights in rounds of 4 k64 steps double buffered (as muse_gemv4ms1), the loader warp stages the x tile of one k64
/// step at a time into double-buffered shared memory with row stride 128 bytes and the 16-byte chunks xor row & 7
/// (conflict-free B loads). Separate warps keep the weight and x cp.async groups in separate per-thread queues, so
/// the weight prefetch of the next round and the x prefetch of the next step both overlap the current step. Dynamic
/// smem 2 * ceil(m / 8) * 8 * 128 bytes. Same arguments, ksplit and bits as muse_gemv4ms1; grid ceil(n / 112).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv4ms7(y: *mut f32, ldy: u32, part: *mut f32, xb: *const u32, m: u32,
    k: u32, w: *const u8, sw: *const u8, ws: *const f32, n: u32, scale: f32, ksplit: u32) {
    let wid = warp_id();
    let loader = wid == 7;
    let t = bid_x() * 7 + wid;
    let live = t * 16 < n;
    let t = if live { t } else { 0 };
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    let kst = k >> 6;
    let nrt = kst.div_ceil(4);
    let s0 = 4 * (z * nrt / ksplit);
    let s1 = (4 * ((z + 1) * nrt / ksplit)).min(kst);
    let kb2 = (k >> 1) as usize;
    let kb16 = (k >> 4) as usize;
    let nt = m.div_ceil(8);
    let half = (k >> 1) as usize;
    let smbase = static_shared!(mg7_sm, u8, 7 * 2 * 2304).addr();
    let sm = smbase + if loader { 0 } else { wid * 2 * 2304 };
    let wrow = w.add((t * 16) as usize * kb2);
    let srow = sw.add((t * 16) as usize * kb16);
    let issue = |st: u32, ns: u32, buf: u32| {
        let base = sm + buf * 2304;
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            if (cc >> 1) < ns {
                unsafe {
                    cp_async_16(base + row * 128 + ((cc ^ (row & 7)) << 4), wrow.add(row as usize * kb2 + (st * 32 + cc * 16) as usize));
                }
            }
        });
        if l < 16 {
            unsafe {
                kcommon::mma::cp_async_16_zfill(base + 2048 + l * 16, srow.add(l as usize * kb16 + (st * 4) as usize), 4 * ns);
            }
        }
        cp_async_commit();
    };
    let selb = t4 | ((t4 + 4) << 4);
    let mut xv = [false; 8];
    unroll!(c in 8 => {
        xv[c] = 8 * c as u32 + g < m;
    });
    let xs = smem::dyn_base::<u8>().addr();
    let xst = (m.div_ceil(8) * 8 * 128) as usize;
    let issue_x = |st: u32, buf: u32| {
        let mut i = l;
        while i < m * 8 {
            let row = i >> 3;
            let ch = i & 7;
            unsafe { cp_async_16(xs + buf * xst as u32 + row * 128 + ((ch ^ (row & 7)) << 4), (xb.add(row as usize * half + (st * 32) as usize + ch as usize * 4)) as *const u8) };
            i += 32;
        }
        cp_async_commit();
    };
    let mut d = [[0.0f32; 4]; 8];
    let nround = (s1 - s0).div_ceil(4);
    if nround > 0 {
        if loader {
            issue_x(s0, 0);
        } else {
            issue(s0, (s1 - s0).min(4), 0);
        }
        cp_async_wait::<0>();
        if !loader {
            sync_warp();
        }
        sync_threads();
    }
    let mut r = 0;
    while r < nround {
        let st = s0 + 4 * r;
        let ns = (s1 - st).min(4);
        let buf = r & 1;
        if !loader {
            if r > 0 {
                cp_async_wait::<0>();
                sync_warp();
            }
            if r + 1 < nround {
                issue(st + 4, (s1 - st - 4).min(4), buf ^ 1);
            }
        }
        let mut u = 0;
        while u < ns {
            let s = st + u;
            if loader {
                if s + 1 < s1 {
                    issue_x(s + 1, ((s + 1 - s0) & 1) as u32);
                    cp_async_wait::<0>();
                }
            } else {
                let base = sm + buf * 2304;
                let xb_base = xs + (((s - s0) & 1) as u32) * xst as u32;
                let mut j = 0;
                while j < 4 {
                    let jr = 4 * u + j;
                    let og = base + g * 128 + ((((jr >> 1) ^ g) << 4) | ((jr & 1) << 3));
                    let og8 = base + (g + 8) * 128 + ((((jr >> 1) ^ g) << 4) | ((jr & 1) << 3));
                    let (ga, gb): (u32, u32);
                    let (ha, hb): (u32, u32);
                    unsafe {
                        core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ga, b = out(reg32) gb, p = in(reg32) og,
                            options(readonly, nostack));
                        core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ha, b = out(reg32) hb, p = in(reg32) og8,
                            options(readonly, nostack));
                    }
                    let (a0, a2) = e2m1x4_bf16(prmt(ga, gb, selb));
                    let (a1, a3) = e2m1x4_bf16(prmt(ha, hb, selb));
                    let a = [a0, a1, a2, a3];
                    let sg = e4m3(lds_u8(base + 2048 + g * 16 + jr));
                    let sg8 = e4m3(lds_u8(base + 2048 + (g + 8) * 16 + jr));
                    let o0 = (((2 * j) ^ g) as u32) << 4;
                    let o1 = (((2 * j + 1) ^ g) as u32) << 4;
                    let tb = t4 << 2;
                    unroll!(c in 8 => {
                        if (c as u32) < nt {
                            let b = if xv[c] {
                                let p = xb_base + (8 * c as u32 + g) * 128 + tb;
                                [lds_u32(p + o0), lds_u32(p + o1)]
                            } else {
                                [0, 0]
                            };
                            let mut tt = [0.0f32; 4];
                            mma_bf16_16816(&mut tt, a, b);
                            d[c][0] += sg * tt[0];
                            d[c][1] += sg * tt[1];
                            d[c][2] += sg8 * tt[2];
                            d[c][3] += sg8 * tt[3];
                        }
                    });
                    j += 1;
                }
            }
            sync_threads();
            u += 1;
        }
        r += 1;
    }
    if loader || !live {
        return;
    }
    let ra = t * 16 + g;
    let put = |tok: u32, row: u32, v: f32| {
        if tok < m && row < n {
            unsafe {
                if ksplit == 1 {
                    *y.add((tok * ldy + row) as usize) = v * *ws.add(row as usize) * scale;
                } else {
                    *part.add(((z * m + tok) * n + row) as usize) = v;
                }
            }
        }
    };
    unroll!(c in 8 => {
        if (c as u32) < nt {
            let tb = 8 * c as u32 + 2 * t4;
            put(tb, ra, d[c][0]);
            put(tb + 1, ra, d[c][1]);
            put(tb, ra + 8, d[c][2]);
            put(tb + 1, ra + 8, d[c][3]);
        }
    });
}

/// muse_gemv4m with the x tile of each round staged once a CTA in shared memory (cp.async by all 256 threads,
/// [64 rows][256 k] bf16, rows padded to 528 bytes: conflict-free B loads), shared by the 8 warps. Dynamic smem
/// SMG_XS bytes. Same arguments, grid and bits as muse_gemv4m.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv4ms(y: *mut f32, ldy: u32, part: *mut f32, xb: *const u32, m: u32,
    k: u32, w: *const u8, sw: *const u8, ws: *const f32, n: u32, scale: f32, ksplit: u32) {
    let t = bid_x() * 8 + warp_id();
    let live = t * 16 < n;
    let t = if live { t } else { 0 };
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    let kst = k >> 6;
    let nrt = kst.div_ceil(4);
    let s0 = 4 * (z * nrt / ksplit);
    let s1 = (4 * ((z + 1) * nrt / ksplit)).min(kst);
    let kb2 = (k >> 1) as usize;
    let kb16 = (k >> 4) as usize;
    let nt = m.div_ceil(8);
    let half = (k >> 1) as usize;
    let sm = static_shared!(mg4ms_sm, u8, 8 * 2 * 2304).addr() + warp_id() * 2 * 2304;
    let wrow = w.add((t * 16) as usize * kb2);
    let srow = sw.add((t * 16) as usize * kb16);
    let issue = |st: u32, ns: u32, buf: u32| {
        let base = sm + buf * 2304;
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            if (cc >> 1) < ns {
                unsafe {
                    cp_async_16(base + row * 128 + ((cc ^ (row & 7)) << 4), wrow.add(row as usize * kb2 + (st * 32 + cc * 16) as usize));
                }
            }
        });
        if l < 16 {
            unsafe {
                kcommon::mma::cp_async_16_zfill(base + 2048 + l * 16, srow.add(l as usize * kb16 + (st * 4) as usize), 4 * ns);
            }
        }
        cp_async_commit();
    };
    let selb = t4 | ((t4 + 4) << 4);
    // x row of B tile c for this lane: 8 c + g (pairs of xb: index (row * k + kk + 2 t4) / 2)
    let mut xv = [false; 8];
    unroll!(c in 8 => {
        xv[c] = 8 * c as u32 + g < m;
    });
    let xs = smem::dyn_base::<u8>().addr();
    // the x tile of a round: rows < m, ns k64 steps from st (8 16-byte chunks a row and step)
    let issue_x = |st: u32, ns: u32| {
        let per = ns * 8;
        let mut i = tid_x();
        while i < m * per {
            let row = i / per;
            let ch = i - row * per;
            unsafe { cp_async_16(xs + row * 528 + ch * 16, (xb.add(row as usize * half + (st * 32) as usize + ch as usize * 4)) as *const u8) };
            i += 256;
        }
        cp_async_commit();
    };
    let mut d = [[0.0f32; 4]; 8];
    let nround = (s1 - s0).div_ceil(4);
    if nround > 0 {
        issue(s0, (s1 - s0).min(4), 0);
    }
    let mut r = 0;
    while r < nround {
        let st = s0 + 4 * r;
        let ns = (s1 - st).min(4);
        let buf = r & 1;
        sync_threads();
        issue_x(st, ns);
        if r + 1 < nround {
            issue(st + 4, (s1 - st - 4).min(4), buf ^ 1);
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        sync_threads();
        let base = sm + buf * 2304;
        let mut j = 0;
        while j < 4 * ns {
            let og = base + g * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let og8 = base + (g + 8) * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let (ga, gb): (u32, u32);
            let (ha, hb): (u32, u32);
            unsafe {
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ga, b = out(reg32) gb, p = in(reg32) og,
                    options(readonly, nostack));
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ha, b = out(reg32) hb, p = in(reg32) og8,
                    options(readonly, nostack));
            }
            let (a0, a2) = e2m1x4_bf16(prmt(ga, gb, selb));
            let (a1, a3) = e2m1x4_bf16(prmt(ha, hb, selb));
            let a = [a0, a1, a2, a3];
            let sg = e4m3(lds_u8(base + 2048 + g * 16 + j));
            let sg8 = e4m3(lds_u8(base + 2048 + (g + 8) * 16 + j));
            let kw = 8 * j + t4;
            unroll!(c in 8 => {
                if (c as u32) < nt {
                    let b = if xv[c] {
                        let a = xs + ((8 * c as u32 + g) * 132 + kw) * 4;
                        [lds_u32(a), lds_u32(a + 16)]
                    } else {
                        [0, 0]
                    };
                    let mut tt = [0.0f32; 4];
                    mma_bf16_16816(&mut tt, a, b);
                    d[c][0] += sg * tt[0];
                    d[c][1] += sg * tt[1];
                    d[c][2] += sg8 * tt[2];
                    d[c][3] += sg8 * tt[3];
                }
            });
            j += 1;
        }
        r += 1;
    }
    if !live {
        return;
    }
    let ra = t * 16 + g;
    let put = |tok: u32, row: u32, v: f32| {
        if tok < m && row < n {
            unsafe {
                if ksplit == 1 {
                    *y.add((tok * ldy + row) as usize) = v * *ws.add(row as usize) * scale;
                } else {
                    *part.add(((z * m + tok) * n + row) as usize) = v;
                }
            }
        }
    };
    unroll!(c in 8 => {
        if (c as u32) < nt {
            let tb = 8 * c as u32 + 2 * t4;
            put(tb, ra, d[c][0]);
            put(tb + 1, ra, d[c][1]);
            put(tb, ra + 8, d[c][2]);
            put(tb + 1, ra + 8, d[c][3]);
        }
    });
}

#[inline(always)]
fn lds_u32(a: u32) -> u32 {
    let v: u32;
    unsafe { core::arch::asm!("ld.shared.u32 {v}, [{a}];", v = out(reg32) v, a = in(reg32) a, options(readonly, nostack)) };
    v
}

/// dynamic smem of muse_gemv4ms: ceil(m / 8) * 8 * 528 bytes

/// muse_gemv44 (the W4A4 MLP GEMV of decode / verify rows) for m <= 64 quantized rows in one pass: up to 8 B tiles,
/// each element's m16n8k64 block-scaled MMAs over the split's k steps in the same order as muse_gemv44 (the weight
/// round staging, A fragments and scales unchanged), so the same bits a row. Same arguments and grid as muse_gemv44.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv44m(part: *mut f32, ac: *const u8, asf: *const u8, m: u32, k: u32,
    w: *const u8, sw: *const u8, n: u32, ksplit: u32) {
    let t = bid_x() * 8 + warp_id();
    if t * 16 >= n {
        return;
    }
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    let kst = k >> 6;
    let s0 = z * kst / ksplit;
    let s1 = (z + 1) * kst / ksplit;
    let kb2 = (k >> 1) as usize;
    let kb = k >> 4;
    let r0 = t * 16 + g;
    let wa = w.add(r0 as usize * kb2 + 4 * t4 as usize);
    let wb = w.add((r0 + 8) as usize * kb2 + 4 * t4 as usize);
    let rs = t * 16 + g + 8 * (l & 1);
    let swr = sw.add(((rs >> 7) * (kb >> 3) * 1024 + (rs & 127) * 8) as usize);
    let nt = m.div_ceil(8);
    let mut bo = [0usize; 8];
    let mut so = [0usize; 8];
    let mut bv = [false; 8];
    unroll!(c in 8 => {
        let tok = 8 * c as u32 + g;
        bv[c] = tok < m;
        let tk = if tok < m { tok } else { 0 };
        bo[c] = tk as usize * kb2 + 4 * t4 as usize;
        so[c] = (tk * kb) as usize;
    });
    let mut d = [[0.0f32; 4]; 8];
    let sm = static_shared!(mg44m_sm, u8, 8 * 4096).addr() + warp_id() * 4096;
    let wrow = w.add((t * 16) as usize * kb2);
    let issue = |st: u32, buf: u32| {
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            unsafe {
                cp_async_16(sm + buf * 2048 + row * 128 + ((cc ^ (row & 7)) << 4),
                    wrow.add(row as usize * kb2 + (st * 32 + cc * 16) as usize));
            }
        });
        cp_async_commit();
    };
    let lrow = (l & 7) + 8 * ((l >> 3) & 1);
    let lhalf = l >> 4;
    let nround = (s1 - s0) / 4;
    if nround > 0 {
        issue(s0, 0);
    }
    let mut r = 0;
    while r < nround {
        let st = s0 + 4 * r;
        let buf = r & 1;
        let mut sfa = [0u32; 4];
        unroll!(u in 4 => {
            let b4 = (st + u as u32) * 4;
            sfa[u] = ldnc(swr.add(((b4 >> 3) * 1024 + (b4 & 7)) as usize));
        });
        if r + 1 < nround {
            issue(st + 4, buf ^ 1);
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        sync_warp();
        unroll!(u in 4 => {
            let su = st + u as u32;
            let o = (su * 32) as usize;
            let b4 = (su * 4) as usize;
            let a = ldmatrix_x4(sm + buf * 2048 + lrow * 128 + (((2 * u as u32 + lhalf) ^ (lrow & 7)) << 4));
            unroll!(c in 8 => {
                if (c as u32) < nt {
                    let (bf, sb) = if bv[c] {
                        ([ldnc(ac.add(bo[c] + o)), ldnc(ac.add(bo[c] + o + 16))], ldnc(asf.add(so[c] + b4)))
                    } else {
                        ([0, 0], 0)
                    };
                    mma_nvfp4(&mut d[c], a, bf, sfa[u], sb);
                }
            });
        });
        sync_warp();
        r += 1;
    }
    let mut s = s0 + 4 * nround;
    while s < s1 {
        let o = (s * 32) as usize;
        let a = [ldnc(wa.add(o)), ldnc(wb.add(o)), ldnc(wa.add(o + 16)), ldnc(wb.add(o + 16))];
        let b4 = s * 4;
        let sfa = ldnc(swr.add(((b4 >> 3) * 1024 + (b4 & 7)) as usize));
        unroll!(c in 8 => {
            if (c as u32) < nt {
                let (bf, sb) = if bv[c] {
                    ([ldnc(ac.add(bo[c] + o)), ldnc(ac.add(bo[c] + o + 16))], ldnc(asf.add(so[c] + b4 as usize)))
                } else {
                    ([0, 0], 0)
                };
                mma_nvfp4(&mut d[c], a, bf, sfa, sb);
            }
        });
        s += 1;
    }
    let ra = t * 16 + g;
    let pz = part.add((z * m) as usize * n as usize);
    let put = |tok: u32, row: u32, v: f32| {
        if tok < m {
            *pz.add(tok as usize * n as usize + row as usize) = v;
        }
    };
    unroll!(c in 8 => {
        if (c as u32) < nt {
            let tb = 8 * c as u32 + 2 * t4;
            put(tb, ra, d[c][0]);
            put(tb + 1, ra, d[c][1]);
            put(tb, ra + 8, d[c][2]);
            put(tb + 1, ra + 8, d[c][3]);
        }
    });
}

/// muse_gemv44m with the activation codes of each round staged once a CTA in shared memory (double buffered with the
/// weights, [64 rows][144 bytes], conflict-free B loads; scales stay direct loads). Dynamic smem SMG44_XS bytes.
/// Same arguments, grid and bits as muse_gemv44m.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv44ms(part: *mut f32, ac: *const u8, asf: *const u8, m: u32, k: u32,
    w: *const u8, sw: *const u8, n: u32, ksplit: u32) {
    let t = bid_x() * 6 + warp_id();
    let live = t * 16 < n;
    let t = if live { t } else { 0 };
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    let kst = k >> 6;
    let s0 = z * kst / ksplit;
    let s1 = (z + 1) * kst / ksplit;
    let kb2 = (k >> 1) as usize;
    let kb = k >> 4;
    let r0 = t * 16 + g;
    let wa = w.add(r0 as usize * kb2 + 4 * t4 as usize);
    let wb = w.add((r0 + 8) as usize * kb2 + 4 * t4 as usize);
    let rs = t * 16 + g + 8 * (l & 1);
    let swr = sw.add(((rs >> 7) * (kb >> 3) * 1024 + (rs & 127) * 8) as usize);
    let nt = m.div_ceil(8);
    let mut bo = [0usize; 8];
    let mut so = [0usize; 8];
    let mut bv = [false; 8];
    unroll!(c in 8 => {
        let tok = 8 * c as u32 + g;
        bv[c] = tok < m;
        let tk = if tok < m { tok } else { 0 };
        bo[c] = tk as usize * kb2 + 4 * t4 as usize;
        so[c] = (tk * kb) as usize;
    });
    let mut d = [[0.0f32; 4]; 8];
    let xs = smem::dyn_base::<u8>().addr();
    // one buffer: the rows rounded up to a tile, 160 bytes each (codes 0..127, round scales 128..159)
    let xst = m.div_ceil(8) * 8 * 160;
    let sm = static_shared!(mg44ms_sm, u8, 6 * 4096).addr() + warp_id() * 4096;
    let wrow = w.add((t * 16) as usize * kb2);
    let issue = |st: u32, buf: u32| {
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            unsafe {
                cp_async_16(sm + buf * 2048 + row * 128 + ((cc ^ (row & 7)) << 4),
                    wrow.add(row as usize * kb2 + (st * 32 + cc * 16) as usize));
            }
        });
        // the round's activation codes of every row (8 16-byte chunks a row), all threads of the CTA
        let mut i = tid_x();
        while i < m * 8 {
            let row = i >> 3;
            let ch = i & 7;
            unsafe { cp_async_16(xs + buf * (xst) + row * 160 + ch * 16, ac.add(row as usize * kb2 + (st * 32 + ch * 16) as usize)) };
            i += 192;
        }
        // the round's four scale words of every row into the 32-byte pad at 128, 16-byte copies from the
        // 16-byte aligned word before them when the round starts unaligned (st % 4 != 0)
        let mut si = tid_x();
        let a4 = (st & !3) as usize;
        let unal = (st & 3) != 0;
        while si < m {
            let row = si;
            let src = asf.add(row as usize * (kb as usize) + a4 * 4);
            let dst = xs + buf * (xst) + row * 160 + 128;
            unsafe {
                cp_async_16(dst, src);
                if unal {
                    cp_async_16(dst + 16, src.add(16));
                }
            }
            si += 192;
        }
        cp_async_commit();
    };
    let lrow = (l & 7) + 8 * ((l >> 3) & 1);
    let lhalf = l >> 4;
    let nround = (s1 - s0) / 4;
    if nround > 0 {
        issue(s0, 0);
    }
    let mut r = 0;
    while r < nround {
        let st = s0 + 4 * r;
        let buf = r & 1;
        sync_threads();
        let mut sfa = [0u32; 4];
        unroll!(u in 4 => {
            let b4 = (st + u as u32) * 4;
            sfa[u] = ldnc(swr.add(((b4 >> 3) * 1024 + (b4 & 7)) as usize));
        });
        if r + 1 < nround {
            issue(st + 4, buf ^ 1);
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        sync_threads();
        let so = (st & 3) * 4;
        unroll!(u in 4 => {
            let su = st + u as u32;
            let b4 = (su * 4) as usize;
            let a = ldmatrix_x4(sm + buf * 2048 + lrow * 128 + (((2 * u as u32 + lhalf) ^ (lrow & 7)) << 4));
            unroll!(c in 8 => {
                if (c as u32) < nt {
                    let (bf, sb) = if bv[c] {
                        let xr = xs + buf * (xst) + (8 * c as u32 + g) * 160;
                        let xa = xr + 32 * u as u32 + 4 * t4;
                        ([lds_u32(xa), lds_u32(xa + 16)], lds_u32(xr + 128 + so + 4 * u as u32))
                    } else {
                        ([0, 0], 0)
                    };
                    mma_nvfp4(&mut d[c], a, bf, sfa[u], sb);
                }
            });
        });
        r += 1;
    }
    if !live {
        return;
    }
    let mut s = s0 + 4 * nround;
    while s < s1 {
        let o = (s * 32) as usize;
        let a = [ldnc(wa.add(o)), ldnc(wb.add(o)), ldnc(wa.add(o + 16)), ldnc(wb.add(o + 16))];
        let b4 = s * 4;
        let sfa = ldnc(swr.add(((b4 >> 3) * 1024 + (b4 & 7)) as usize));
        unroll!(c in 8 => {
            if (c as u32) < nt {
                let (bf, sb) = if bv[c] {
                    ([ldnc(ac.add(bo[c] + o)), ldnc(ac.add(bo[c] + o + 16))], ldnc(asf.add(so[c] + b4 as usize)))
                } else {
                    ([0, 0], 0)
                };
                mma_nvfp4(&mut d[c], a, bf, sfa, sb);
            }
        });
        s += 1;
    }
    let ra = t * 16 + g;
    let pz = part.add((z * m) as usize * n as usize);
    let put = |tok: u32, row: u32, v: f32| {
        if tok < m {
            *pz.add(tok as usize * n as usize + row as usize) = v;
        }
    };
    unroll!(c in 8 => {
        if (c as u32) < nt {
            let tb = 8 * c as u32 + 2 * t4;
            put(tb, ra, d[c][0]);
            put(tb + 1, ra, d[c][1]);
            put(tb, ra + 8, d[c][2]);
            put(tb + 1, ra + 8, d[c][3]);
        }
    });
}

/// muse_gemv44ms with 10 warps a CTA and the activation tile swizzled into 128-byte rows (16-byte chunks xor
/// row & 7): static shared 10 * 4096, dynamic ceil(m / 8) * 2048 bytes, block 320. Same bits as muse_gemv44ms.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv44msx(part: *mut f32, ac: *const u8, asf: *const u8, m: u32, k: u32,
    w: *const u8, sw: *const u8, n: u32, ksplit: u32) {
    let t = bid_x() * 10 + warp_id();
    let live = t * 16 < n;
    let t = if live { t } else { 0 };
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    let kst = k >> 6;
    let s0 = z * kst / ksplit;
    let s1 = (z + 1) * kst / ksplit;
    let kb2 = (k >> 1) as usize;
    let kb = k >> 4;
    let r0 = t * 16 + g;
    let wa = w.add(r0 as usize * kb2 + 4 * t4 as usize);
    let wb = w.add((r0 + 8) as usize * kb2 + 4 * t4 as usize);
    let rs = t * 16 + g + 8 * (l & 1);
    let swr = sw.add(((rs >> 7) * (kb >> 3) * 1024 + (rs & 127) * 8) as usize);
    let nt = m.div_ceil(8);
    let mut bo = [0usize; 8];
    let mut so = [0usize; 8];
    let mut bv = [false; 8];
    unroll!(c in 8 => {
        let tok = 8 * c as u32 + g;
        bv[c] = tok < m;
        let tk = if tok < m { tok } else { 0 };
        bo[c] = tk as usize * kb2 + 4 * t4 as usize;
        so[c] = (tk * kb) as usize;
    });
    let mut d = [[0.0f32; 4]; 8];
    let xs = smem::dyn_base::<u8>().addr();
    // two buffers: ceil(m / 8) tiles of 8 rows, 128 bytes each
    let xst = nt * 1024;
    let sm = static_shared!(mg44msx_sm, u8, 10 * 4096).addr() + warp_id() * 4096;
    let wrow = w.add((t * 16) as usize * kb2);
    let issue = |st: u32, buf: u32| {
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            unsafe {
                cp_async_16(sm + buf * 2048 + row * 128 + ((cc ^ (row & 7)) << 4),
                    wrow.add(row as usize * kb2 + (st * 32 + cc * 16) as usize));
            }
        });
        // this round's activation codes: logical chunk ch -> chunk ch ^ (row & 7)
        let mut i = tid_x();
        while i < m * 8 {
            let row = i >> 3;
            let ch = i & 7;
            unsafe { cp_async_16(xs + buf * xst + row * 128 + ((ch ^ (row & 7)) << 4), ac.add(row as usize * kb2 + (st * 32 + ch * 16) as usize)) };
            i += 320;
        }
        cp_async_commit();
    };
    let lrow = (l & 7) + 8 * ((l >> 3) & 1);
    let lhalf = l >> 4;
    let nround = (s1 - s0) / 4;
    if nround > 0 {
        issue(s0, 0);
    }
    let mut r = 0;
    while r < nround {
        let st = s0 + 4 * r;
        let buf = r & 1;
        sync_threads();
        let mut sfa = [0u32; 4];
        unroll!(u in 4 => {
            let b4 = (st + u as u32) * 4;
            sfa[u] = ldnc(swr.add(((b4 >> 3) * 1024 + (b4 & 7)) as usize));
        });
        if r + 1 < nround {
            issue(st + 4, buf ^ 1);
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        sync_threads();
        unroll!(u in 4 => {
            let su = st + u as u32;
            let b4 = (su * 4) as usize;
            let a = ldmatrix_x4(sm + buf * 2048 + lrow * 128 + (((2 * u as u32 + lhalf) ^ (lrow & 7)) << 4));
            unroll!(c in 8 => {
                if (c as u32) < nt {
                    let (bf, sb) = if bv[c] {
                        let row = 8 * c as u32 + g;
                        let base = xs + buf * xst + row * 128;
                        let lo = 4 * t4 as u32;
                        let xa0 = base + (((2 * u as u32) ^ g) << 4) + lo;
                        let xa1 = base + (((2 * u as u32 + 1) ^ g) << 4) + lo;
                        ([lds_u32(xa0), lds_u32(xa1)], ldnc(asf.add(so[c] + b4)))
                    } else {
                        ([0, 0], 0)
                    };
                    mma_nvfp4(&mut d[c], a, bf, sfa[u], sb);
                }
            });
        });
        r += 1;
    }
    if !live {
        return;
    }
    let mut s = s0 + 4 * nround;
    while s < s1 {
        let o = (s * 32) as usize;
        let a = [ldnc(wa.add(o)), ldnc(wb.add(o)), ldnc(wa.add(o + 16)), ldnc(wb.add(o + 16))];
        let b4 = s * 4;
        let sfa = ldnc(swr.add(((b4 >> 3) * 1024 + (b4 & 7)) as usize));
        unroll!(c in 8 => {
            if (c as u32) < nt {
                let (bf, sb) = if bv[c] {
                    ([ldnc(ac.add(bo[c] + o)), ldnc(ac.add(bo[c] + o + 16))], ldnc(asf.add(so[c] + b4 as usize)))
                } else {
                    ([0, 0], 0)
                };
                mma_nvfp4(&mut d[c], a, bf, sfa, sb);
            }
        });
        s += 1;
    }
    let ra = t * 16 + g;
    let pz = part.add((z * m) as usize * n as usize);
    let put = |tok: u32, row: u32, v: f32| {
        if tok < m {
            *pz.add(tok as usize * n as usize + row as usize) = v;
        }
    };
    unroll!(c in 8 => {
        if (c as u32) < nt {
            let tb = 8 * c as u32 + 2 * t4;
            put(tb, ra, d[c][0]);
            put(tb + 1, ra, d[c][1]);
            put(tb, ra + 8, d[c][2]);
            put(tb + 1, ra + 8, d[c][3]);
        }
    });
}

/// dynamic smem of muse_gemv44ms: 2 * ceil(m / 8) * 8 * 144 bytes

/// muse_gemv416 for m <= 8 rows (decode steps) with x of the split's whole K range loaded once a CTA into shared
/// memory as bf16 pairs ([m][s1 - s0 steps x 32 pairs], dynamic smem m * (k / 64 / ksplit + 4) * 128 bytes at most;
/// one block sync), instead of f32 global loads every k16 block: the weight side, the A operand, the scales and the
/// accumulation are muse_gemv416's, so the same bits a row at the same ksplit. Same arguments and grid.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn muse_gemv41x(y: *mut f32, ldy: u32, part: *mut f32, x: *const f32, ldx: u32, m: u32,
    k: u32, w: *const u8, sw: *const u8, ws: *const f32, n: u32, scale: f32, ksplit: u32) {
    let t = bid_x() * 8 + warp_id();
    let live = t * 16 < n;
    let l = lane();
    let g = l >> 2;
    let t4 = l & 3;
    let z = bid_y();
    // the split's steps start on a 4-step round (the 16-byte scale chunks stay aligned)
    let kst = k >> 6;
    let nrt = kst.div_ceil(4);
    let s0 = 4 * (z * nrt / ksplit);
    let s1 = (4 * ((z + 1) * nrt / ksplit)).min(kst);
    let kb2 = (k >> 1) as usize;
    let kb16 = (k >> 4) as usize;
    let two = m > 8;
    let v0 = g < m;
    let v1 = 8 + g < m;
    // x rows of the split, as bf16 pairs: xs[row][(s1 - s0) * 32]
    let xs = smem::dyn_base::<u8>().addr();
    let span = (s1 - s0) * 32;
    let mut i = tid_x();
    while i < m * span {
        let row = i / span;
        let c = i - row * span;
        let p = x.add((row * ldx + s0 * 64 + 2 * c) as usize);
        let v = bf16::pack2(*p, *p.add(1));
        unsafe { core::arch::asm!("st.shared.u32 [{a}], {v};", a = in(reg32) xs + i * 4, v = in(reg32) v, options(nostack)) };
        i += 256;
    }
    sync_threads();
    if !live {
        return;
    }
    let xw0 = (if v0 { g } else { 0 } * span + t4) * 4;
    let sm = static_shared!(mg41x_sm, u8, 8 * 2 * 2304).addr() + warp_id() * 2 * 2304;
    let wrow = w.add((t * 16) as usize * kb2);
    let srow = sw.add((t * 16) as usize * kb16);
    // a round of ns k64 steps from step st into buffer buf: codes 16 rows x 32 ns bytes (16-byte chunks, chunk index
    // xor row & 7), scales 16 rows x 4 ns bytes (one 16-byte chunk a row, zero-filled past ns)
    let issue = |st: u32, ns: u32, buf: u32| {
        let base = sm + buf * 2304;
        unroll!(i in 4 => {
            let c = l + 32 * i as u32;
            let row = c >> 3;
            let cc = c & 7;
            if (cc >> 1) < ns {
                unsafe {
                    cp_async_16(base + row * 128 + ((cc ^ (row & 7)) << 4), wrow.add(row as usize * kb2 + (st * 32 + cc * 16) as usize));
                }
            }
        });
        if l < 16 {
            unsafe {
                kcommon::mma::cp_async_16_zfill(base + 2048 + l * 16, srow.add(l as usize * kb16 + (st * 4) as usize), 4 * ns);
            }
        }
        cp_async_commit();
    };
    let selb = t4 | ((t4 + 4) << 4);
    let mut d0 = [0.0f32; 4];
    let mut d1 = [0.0f32; 4];
    let nround = (s1 - s0).div_ceil(4);
    if nround > 0 {
        issue(s0, (s1 - s0).min(4), 0);
    }
    let mut r = 0;
    while r < nround {
        let st = s0 + 4 * r;
        let ns = (s1 - st).min(4);
        let buf = r & 1;
        if r + 1 < nround {
            issue(st + 4, (s1 - st - 4).min(4), buf ^ 1);
            cp_async_wait::<1>();
        } else {
            cp_async_wait::<0>();
        }
        sync_warp();
        let base = sm + buf * 2304;
        let mut j = 0;
        while j < 4 * ns {
            // code bytes of rows g and g + 8 for k16 block j: 8 bytes each, at chunk j / 2 (swizzled), half j % 2
            let og = base + g * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let og8 = base + (g + 8) * 128 + ((((j >> 1) ^ g) << 4) | ((j & 1) << 3));
            let (ga, gb): (u32, u32);
            let (ha, hb): (u32, u32);
            unsafe {
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ga, b = out(reg32) gb, p = in(reg32) og,
                    options(readonly, nostack));
                core::arch::asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{p}];", a = out(reg32) ha, b = out(reg32) hb, p = in(reg32) og8,
                    options(readonly, nostack));
            }
            let (a0, a2) = e2m1x4_bf16(prmt(ga, gb, selb));
            let (a1, a3) = e2m1x4_bf16(prmt(ha, hb, selb));
            let a = [a0, a1, a2, a3];
            let sg = e4m3(lds_u8(base + 2048 + g * 16 + j));
            let sg8 = e4m3(lds_u8(base + 2048 + (g + 8) * 16 + j));
            let a0x = xs + xw0 + ((st - s0) * 32 + 8 * j) * 4;
            let b0 = if v0 { [lds_u32(a0x), lds_u32(a0x + 16)] } else { [0, 0] };
            let mut tt = [0.0f32; 4];
            mma_bf16_16816(&mut tt, a, b0);
            d0[0] += sg * tt[0];
            d0[1] += sg * tt[1];
            d0[2] += sg8 * tt[2];
            d0[3] += sg8 * tt[3];
            if two {
                let b1 = [0u32, 0u32];
                let _ = v1;
                let mut tu = [0.0f32; 4];
                mma_bf16_16816(&mut tu, a, b1);
                d1[0] += sg * tu[0];
                d1[1] += sg * tu[1];
                d1[2] += sg8 * tu[2];
                d1[3] += sg8 * tu[3];
            }
            j += 1;
        }
        sync_warp();
        r += 1;
    }
    let ra = t * 16 + g;
    let put = |tok: u32, row: u32, v: f32| {
        if tok < m && row < n {
            unsafe {
                if ksplit == 1 {
                    *y.add((tok * ldy + row) as usize) = v * *ws.add(row as usize) * scale;
                } else {
                    *part.add(((z * m + tok) * n + row) as usize) = v;
                }
            }
        }
    };
    put(2 * t4, ra, d0[0]);
    put(2 * t4 + 1, ra, d0[1]);
    put(2 * t4, ra + 8, d0[2]);
    put(2 * t4 + 1, ra + 8, d0[3]);
    if two {
        put(8 + 2 * t4, ra, d1[0]);
        put(8 + 2 * t4 + 1, ra, d1[1]);
        put(8 + 2 * t4, ra + 8, d1[2]);
        put(8 + 2 * t4 + 1, ra + 8, d1[3]);
    }
}
