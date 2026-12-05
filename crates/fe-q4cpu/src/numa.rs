//! NUMA helpers without libnuma: node cpu lists, thread pinning, node-bound anonymous arenas (mbind before the
//! first touch, transparent huge pages).
use anyhow::{bail, Result};

fn parse_list(s: &str) -> Vec<usize> {
    let mut v = vec![];
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            v.extend(a.parse::<usize>().unwrap()..=b.parse::<usize>().unwrap());
        } else {
            v.push(part.parse().unwrap());
        }
    }
    v
}

pub fn nodes() -> usize {
    (0..64).take_while(|n| std::path::Path::new(&format!("/sys/devices/system/node/node{n}")).exists()).count()
}

/// The node's cpus, first SMT thread of each core first (siblings after).
pub fn node_cpus(node: usize) -> Vec<usize> {
    let s = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/cpulist")).unwrap_or_default();
    let all = parse_list(&s);
    let mut first = vec![];
    let mut sib = vec![];
    for c in all {
        let t = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")).unwrap_or_default();
        let l = parse_list(&t);
        if l.first().copied() == Some(c) || l.is_empty() { first.push(c) } else { sib.push(c) }
    }
    first.extend(sib);
    first
}

/// Physical cores (first SMT thread) of the node.
pub fn node_cores(node: usize) -> Vec<usize> {
    let s = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/cpulist")).unwrap_or_default();
    parse_list(&s).into_iter().filter(|&c| {
        let t = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")).unwrap_or_default();
        parse_list(&t).first().copied().unwrap_or(c) == c
    }).collect()
}

pub fn pin(cpus: &[usize]) -> Result<()> {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            libc::CPU_SET(c, &mut set);
        }
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            bail!("sched_setaffinity failed");
        }
    }
    Ok(())
}

/// Anonymous memory bound to one node (2 MiB aligned, THP advised). Never freed before the process ends unless dropped.
pub struct Arena {
    pub ptr: *mut u8,
    pub len: usize,
    used: usize,
}
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    pub fn new(node: usize, len: usize) -> Result<Arena> {
        Arena::with_policy(len, 2, 1u64 << node)
    }
    /// Like [`Arena::new`], interleaved page by page over all nodes (MPOL_INTERLEAVE).
    pub fn interleave(len: usize) -> Result<Arena> {
        Arena::with_policy(len, 3, (1u64 << nodes()) - 1)
    }
    fn with_policy(len: usize, mode: i64, mask: u64) -> Result<Arena> {
        let len = len.next_multiple_of(2 << 20);
        unsafe {
            let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0);
            if p == libc::MAP_FAILED {
                bail!("mmap {len} failed");
            }
            libc::madvise(p, len, libc::MADV_HUGEPAGE);
            // mbind(addr, len, MPOL_BIND = 2 / MPOL_INTERLEAVE = 3, nodemask, maxnode, flags 0)
            let r = libc::syscall(libc::SYS_mbind, p, len, mode, &mask as *const u64, 64u64, 0u64);
            if r != 0 {
                bail!("mbind mode {mode} mask {mask:#x} failed");
            }
            Ok(Arena { ptr: p as *mut u8, len, used: 0 })
        }
    }
    /// Carve `n` bytes (64-byte aligned).
    pub fn take(&mut self, n: usize) -> Result<&'static mut [u8]> {
        let o = self.used.next_multiple_of(64);
        if o + n > self.len {
            bail!("arena full");
        }
        self.used = o + n;
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr.add(o), n) })
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

/// Node of the page holding `p` (move_pages query), for checks.
pub fn node_of(p: *const u8) -> i32 {
    unsafe {
        let mut pages = [p as *mut libc::c_void];
        let mut status = [-1i32];
        libc::syscall(libc::SYS_move_pages, 0, 1u64, pages.as_mut_ptr(), std::ptr::null::<i32>(), status.as_mut_ptr(), 0);
        status[0]
    }
}
