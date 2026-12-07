//! Programmatic dependent launch test kernels (q4f-check pdl only; never launched by the engine).
//!   q4f_pdl_delay  lets the next grid start at once (launch_dependents first), sleeps `ns`, then copies n words
//!                  src -> dst (the next kernel's input) and m words ss -> sd (a snapshot of the next kernel's output):
//!                  a kernel that waits in pdl_wait sees the copied input and has written nothing at the snapshot.
//!   q4f_pdl_bad    copies x -> y without waiting: the harness must see it read the stale x (else PDL never overlapped
//!                  and the other cases prove nothing).
use kcommon::*;

#[inline(always)]
fn globaltimer() -> u64 {
    let t: u64;
    unsafe { core::arch::asm!("mov.u64 {t}, %globaltimer;", t = out(reg64) t) };
    t
}

/// grid 1, block 256.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_pdl_delay(dst: *mut u32, src: *const u32, n: u32, sd: *mut u32, ss: *const u32, m: u32,
    ns: u32) {
    pdl_trigger();
    if tid_x() == 0 {
        let t0 = globaltimer();
        while globaltimer() - t0 < ns as u64 {
            unsafe { core::arch::asm!("nanosleep.u32 1000;") };
        }
    }
    sync_threads();
    let mut i = tid_x();
    while i < n {
        *dst.add(i as usize) = *src.add(i as usize);
        i += 256;
    }
    let mut i = tid_x();
    while i < m {
        *sd.add(i as usize) = *ss.add(i as usize);
        i += 256;
    }
}

/// grid ceil(n / 256), block 256: y = x with no pdl_wait (a deliberate violation).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q4f_pdl_bad(y: *mut u32, x: *const u32, n: u32) {
    pdl_trigger();
    let i = bid_x() * 256 + tid_x();
    if i < n {
        *y.add(i as usize) = *x.add(i as usize);
    }
}
