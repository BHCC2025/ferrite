//! Memory for expert data: anonymous mappings aligned to 2 MB and asked for as transparent huge pages. A mapping is
//! not touched here, so the thread that first writes a page decides its NUMA node (first touch).
use std::ptr;

const HUGE: usize = 2 << 20;

/// One anonymous mapping. Zero until written.
pub struct Arena {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    /// Maps at least `len` bytes (rounded up to 2 MB), aligned to 2 MB. `huge` asks for huge pages (madvise).
    pub fn new(len: usize, huge: bool) -> Arena {
        let n = len.max(1).div_ceil(HUGE) * HUGE;
        unsafe {
            let p = libc::mmap(ptr::null_mut(), n + HUGE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            assert!(p != libc::MAP_FAILED, "fe-tq: mmap of {} bytes failed", n + HUGE);
            let p = p as usize;
            let a = p.div_ceil(HUGE) * HUGE;
            if a > p {
                libc::munmap(p as *mut _, a - p);
            }
            if a + n < p + n + HUGE {
                libc::munmap((a + n) as *mut _, p + n + HUGE - (a + n));
            }
            libc::madvise(a as *mut _, n, if huge { libc::MADV_HUGEPAGE } else { libc::MADV_NOHUGEPAGE });
            Arena { ptr: a as *mut u8, len: n }
        }
    }

    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// NUMA node of the page at `off` (the page must have been touched), or a negative errno.
    pub fn node_of(&self, off: usize) -> i32 {
        let page = (self.ptr as usize + off) & !4095;
        let pages = [page as *mut libc::c_void];
        let mut status = [-1i32];
        let rc = unsafe { libc::syscall(libc::SYS_move_pages, 0, 1usize, pages.as_ptr(), ptr::null::<i32>(), status.as_mut_ptr(), 0) };
        if rc != 0 { -1 } else { status[0] }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut _, self.len);
        }
    }
}

/// A zeroed buffer aligned to 64 bytes that hands out a raw pointer from a shared reference: the executor's
/// threads write disjoint parts of the same buffer.
pub struct ABuf<T: Copy> {
    p: *mut T,
    n: usize,
}

unsafe impl<T: Copy + Send> Send for ABuf<T> {}
unsafe impl<T: Copy + Send> Sync for ABuf<T> {}

impl<T: Copy> ABuf<T> {
    pub fn new(n: usize) -> ABuf<T> {
        let lay = std::alloc::Layout::from_size_align((n.max(1) * size_of::<T>()).div_ceil(64) * 64, 64).unwrap();
        let p = unsafe { std::alloc::alloc_zeroed(lay) } as *mut T;
        assert!(!p.is_null());
        ABuf { p, n }
    }

    pub fn ptr(&self) -> *mut T {
        self.p
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.p, self.n) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.p, self.n) }
    }
}

impl<T: Copy> Drop for ABuf<T> {
    fn drop(&mut self) {
        let lay = std::alloc::Layout::from_size_align((self.n.max(1) * size_of::<T>()).div_ceil(64) * 64, 64).unwrap();
        unsafe { std::alloc::dealloc(self.p as *mut u8, lay) }
    }
}

/// `AnonHugePages` of this process in bytes (from /proc/self/smaps_rollup).
pub fn anon_huge_bytes() -> u64 {
    let s = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    for l in s.lines() {
        if let Some(r) = l.strip_prefix("AnonHugePages:") {
            return r.trim().trim_end_matches("kB").trim().parse::<u64>().unwrap_or(0) * 1024;
        }
    }
    0
}
