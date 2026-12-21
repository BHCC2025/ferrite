//! Thin, owned bindings to the CUDA driver API (libcuda only; no runtime, no cudarc).
//!
//! Context (primary context of one device), [`Stream`], [`Event`], [`DeviceBuffer`], [`HostBuffer`]
//! (pinned), [`Module`]/[`Function`] (cubin load + typed launch), and [`Graph`] (stream capture).
pub mod ffi;

use ffi::*;
use std::ffi::{c_void, CStr, CString};
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

// ---- errors -----------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CuError {
    pub code: CUresult,
    pub call: &'static str,
}
impl fmt::Display for CuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (mut n, mut s) = (std::ptr::null(), std::ptr::null());
        unsafe {
            cuGetErrorName(self.code, &mut n);
            cuGetErrorString(self.code, &mut s);
        }
        let cs = |p: *const std::ffi::c_char| if p.is_null() { "?".into() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy() };
        write!(f, "{} failed: {} ({}): {}", self.call, cs(n), self.code, cs(s))?;
        if self.code == 209 {
            // CUDA_ERROR_NO_BINARY_FOR_GPU: the cubins were assembled for another architecture
            write!(f, " (this binary's GPU kernels were built for another card: rebuild with FE_KARCH set for this \
                one, e.g. FE_KARCH=sm_120a for an RTX 50-series card, FE_KARCH=sm_121a for the DGX Spark)")?;
        }
        Ok(())
    }
}
impl std::error::Error for CuError {}
pub type Result<T> = std::result::Result<T, CuError>;

#[inline]
fn check(r: CUresult, call: &'static str) -> Result<()> {
    if r == CUDA_SUCCESS { Ok(()) } else { Err(CuError { code: r, call }) }
}
macro_rules! cu {
    ($f:ident ( $($a:expr),* $(,)? )) => {
        check(unsafe { $f($($a),*) }, stringify!($f))
    };
}

// ---- kernel architecture ----------------------------------------------------------------------

/// The `FE_KARCH` name whose cubins run on a device of compute capability `cap` (`sm_120a` for 12.0).
pub fn karch_for(cap: (i32, i32)) -> String {
    format!("sm_{}{}a", cap.0, cap.1)
}

/// The PCI bus id of a visible device ("0000:01:00.0", lower case), for its NUMA node in sysfs.
pub fn pci_bus_id(ordinal: i32) -> Result<String> {
    cu!(cuInit(0))?;
    let mut dev = 0;
    cu!(cuDeviceGet(&mut dev, ordinal))?;
    let mut buf = [0 as std::ffi::c_char; 64];
    cu!(cuDeviceGetPCIBusId(buf.as_mut_ptr(), 64, dev))?;
    Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().to_lowercase())
}

/// Every visible device: (ordinal, name, compute capability). Initialises the driver; creates no context.
pub fn devices() -> Result<Vec<(i32, String, (i32, i32))>> {
    cu!(cuInit(0))?;
    let mut n = 0;
    cu!(cuDeviceGetCount(&mut n))?;
    let mut out = vec![];
    for i in 0..n {
        let mut dev = 0;
        cu!(cuDeviceGet(&mut dev, i))?;
        let at = |a| -> Result<i32> {
            let mut v = 0;
            cu!(cuDeviceGetAttribute(&mut v, a, dev))?;
            Ok(v)
        };
        let cap = (at(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?, at(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?);
        let mut buf = [0 as std::ffi::c_char; 256];
        unsafe { cuDeviceGetName(buf.as_mut_ptr(), 256, dev) };
        let name = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
        out.push((i, name, cap));
    }
    Ok(out)
}

/// Check that kernels built for `built` (a crate's `FE_KARCH_BUILT`) run on the first `use_n` visible devices (all
/// when None): `sm_XYa` cubins load only on compute capability X.Y. The error names the rebuild command; `build_cmd`
/// is the cargo command line without the FE_KARCH prefix.
pub fn check_arch(built: &str, use_n: Option<usize>, build_cmd: &str) -> std::result::Result<(), String> {
    let devs = devices().map_err(|e| format!("no usable CUDA device: {e}"))?;
    if devs.is_empty() {
        return Err("no CUDA device is visible (check CUDA_VISIBLE_DEVICES and nvidia-smi)".into());
    }
    let n = use_n.unwrap_or(devs.len()).min(devs.len()).max(1);
    for (i, name, cap) in &devs[..n] {
        let want = karch_for(*cap);
        if want != built {
            return Err(format!("this binary's GPU kernels were built for {built}, but device {i} ({name}) is compute \
                capability {}.{} and needs {want}: rebuild with `FE_KARCH={want} {build_cmd}`", cap.0, cap.1));
        }
    }
    Ok(())
}

// ---- context ----------------------------------------------------------------------------------

pub struct Context {
    ctx: CUcontext,
    dev: CUdevice,
    /// a context of its own (new_private), destroyed on drop; else the device's primary context, released
    own: bool,
}
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    /// Initialise the driver, retain the device's primary context and make it current on this thread.
    /// Also raises this process's OOM score: GPU memory is host memory on the GB10, and a process launched over
    /// ssh inherits sshd's -1000 (unkillable), so a GPU OOM would take the whole box down instead of this process.
    pub fn new(ordinal: i32) -> Result<Arc<Context>> {
        let _ = std::fs::write("/proc/self/oom_score_adj", "500");
        cu!(cuInit(0))?;
        let mut dev = 0;
        cu!(cuDeviceGet(&mut dev, ordinal))?;
        let mut ctx = std::ptr::null_mut();
        cu!(cuDevicePrimaryCtxRetain(&mut ctx, dev))?;
        let c = Arc::new(Context { ctx, dev, own: false });
        c.bind()?;
        Ok(c)
    }
    /// A new context of its own on the device (not the primary one), current on this thread: several users of one
    /// card whose context-wide synchronisations must not wait for each other (fe-q4 Q4_TP ranks sharing a card in a
    /// development run).
    pub fn new_private(ordinal: i32) -> Result<Arc<Context>> {
        cu!(cuInit(0))?;
        let mut dev = 0;
        cu!(cuDeviceGet(&mut dev, ordinal))?;
        let mut ctx = std::ptr::null_mut();
        cu!(cuCtxCreate_v2(&mut ctx, 0, dev))?;
        let c = Arc::new(Context { ctx, dev, own: true });
        c.bind()?;
        Ok(c)
    }
    /// The raw context handle (for a helper thread that makes it current itself).
    pub fn raw(&self) -> CUcontext {
        self.ctx
    }
    /// Device ordinal of this context.
    pub fn device_id(&self) -> i32 {
        self.dev as i32
    }
    /// Make this context current on the calling thread (needed once per thread).
    pub fn bind(&self) -> Result<()> {
        cu!(cuCtxSetCurrent(self.ctx))
    }
    pub fn attribute(&self, attr: i32) -> Result<i32> {
        let mut v = 0;
        cu!(cuDeviceGetAttribute(&mut v, attr, self.dev))?;
        Ok(v)
    }
    pub fn name(&self) -> String {
        let mut buf = [0 as std::ffi::c_char; 256];
        unsafe { cuDeviceGetName(buf.as_mut_ptr(), 256, self.dev) };
        unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
    }
    pub fn sm_count(&self) -> Result<i32> {
        self.attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    }
    pub fn compute_capability(&self) -> Result<(i32, i32)> {
        Ok((self.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            self.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?))
    }
    pub fn max_smem_optin(&self) -> Result<i32> {
        self.attribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
    }
    /// (free, total) bytes as the driver sees them (unified memory on GB10).
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let (mut f, mut t) = (0, 0);
        cu!(cuMemGetInfo_v2(&mut f, &mut t))?;
        Ok((f, t))
    }
    pub fn synchronize(&self) -> Result<()> {
        cu!(cuCtxSynchronize())
    }
    /// The device ordinal (under CUDA_VISIBLE_DEVICES) this context belongs to.
    pub fn ordinal(&self) -> i32 {
        self.dev
    }
    /// Copy `bytes` from `src` (memory of context `src_ctx`) to `dst` (memory of this context), ordered on `s`
    /// (a stream of either context). Without peer access the driver stages through host memory.
    /// Let this context read / write `peer`'s memory directly (P2P). `self` must be bindable on this thread; already-enabled is fine.
    pub fn enable_peer(&self, peer: &Context) -> Result<()> {
        self.bind()?;
        let r = unsafe { ffi::cuCtxEnablePeerAccess(peer.ctx, 0) };
        // CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704
        if r == 0 || r == 704 { Ok(()) } else { check(r, "cuCtxEnablePeerAccess") }
    }
    pub fn copy_peer(&self, dst: DevPtr, src_ctx: &Context, src: DevPtr, bytes: usize, s: &Stream) -> Result<()> {
        cu!(cuMemcpyPeerAsync(dst.0, self.ctx, src.0, src_ctx.ctx, bytes, s.raw()))
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            if self.own {
                cuCtxDestroy_v2(self.ctx);
            } else {
                cuDevicePrimaryCtxRelease_v2(self.dev);
            }
        }
    }
}

// ---- device memory ----------------------------------------------------------------------------

/// A raw device address; what kernels receive for pointer parameters.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct DevPtr(pub u64);
impl DevPtr {
    pub const NULL: DevPtr = DevPtr(0);
    #[inline]
    pub fn byte_add(self, bytes: usize) -> DevPtr {
        DevPtr(self.0 + bytes as u64)
    }
    /// Offset by `n` elements of `T`.
    #[inline]
    pub fn add<T>(self, n: usize) -> DevPtr {
        DevPtr(self.0 + (n * std::mem::size_of::<T>()) as u64)
    }
    pub fn is_null(self) -> bool {
        self.0 == 0
    }
}

/// SMs of the current context's device (0 without a context).
pub fn current_sm_count() -> i32 {
    let mut d: CUdevice = 0;
    let mut v = 0;
    unsafe {
        if cuCtxGetDevice(&mut d) != 0 || cuDeviceGetAttribute(&mut v, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, d) != 0 {
            return 0;
        }
    }
    v
}

/// The calling thread's current context (raw handle; null when none), for code that switches contexts and restores them.
pub fn current_ctx_raw() -> CUcontext {
    let mut c: CUcontext = std::ptr::null_mut();
    unsafe { cuCtxGetCurrent(&mut c) };
    c
}
/// Makes a raw context (from [`current_ctx_raw`]) current again; a null handle leaves the thread without one.
pub fn set_current_ctx_raw(c: CUcontext) {
    unsafe { cuCtxSetCurrent(c) };
}

/// Device allocation log (Q4_MEM_T=3 or FE_MEM_LOG=1): every cuMemAlloc / cuMemCreate of at least FE_MEM_LOG_MIN
/// bytes (default 1 MiB) and its free, with the caller, the live total this process allocated and the card's free.
/// Q4_MEM_LOG=1: the same, but only a thread's allocations after its [`mark`] (the engine marks each card thread at
/// its "after the load" line: what the drafter, the first steps, graphs and grown buffers take on top of the load).
pub mod memlog {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static LIVE: AtomicUsize = AtomicUsize::new(0);
    std::thread_local! {
        static MARK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    /// (every allocation, allocations after the thread's mark, the smallest logged)
    fn cfg() -> (bool, bool, usize) {
        static C: std::sync::OnceLock<(bool, bool, usize)> = std::sync::OnceLock::new();
        *C.get_or_init(|| {
            let on = std::env::var("FE_MEM_LOG").is_ok_and(|v| v == "1")
                || std::env::var("Q4_MEM_T").ok().and_then(|v| v.parse::<u32>().ok()).is_some_and(|v| v >= 3);
            (on, std::env::var("Q4_MEM_LOG").is_ok_and(|v| v == "1"),
                std::env::var("FE_MEM_LOG_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 20))
        })
    }
    /// Q4_MEM_LOG=1 is set
    pub fn after_load() -> bool {
        cfg().1
    }
    /// From now on this thread's allocations are logged under Q4_MEM_LOG=1.
    pub fn mark() {
        MARK.with(|m| m.set(true));
    }
    fn logged(bytes: usize) -> bool {
        let (on, after, min) = cfg();
        bytes >= min && (on || (after && MARK.with(|m| m.get())))
    }
    pub fn alloc(bytes: usize, what: &str, at: &std::panic::Location) {
        let live = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
        if logged(bytes) {
            let f = crate::mem_info().map_or(0, |x| x.0);
            let t = std::thread::current();
            eprintln!("fe-cuda mem: {what} {:.1} MiB at {}:{} (thread {}, live {:.1} MiB, card free {} MiB)",
                bytes as f64 / 1048576.0, at.file(), at.line(), t.name().unwrap_or("?"), live as f64 / 1048576.0, f >> 20);
        }
    }
    pub fn free(bytes: usize, what: &str) {
        let live = LIVE.fetch_sub(bytes, Ordering::Relaxed) - bytes;
        if logged(bytes) {
            eprintln!("fe-cuda mem: {what} freed {:.1} MiB (live {:.1} MiB)", bytes as f64 / 1048576.0, live as f64 / 1048576.0);
        }
    }
}

/// Owned device allocation of `len` elements of `T`.
pub struct DeviceBuffer<T> {
    ptr: DevPtr,
    len: usize,
    /// false: a view of memory another buffer owns ([`DeviceBuffer::view`]); never freed here
    owned: bool,
    _t: PhantomData<T>,
}
unsafe impl<T> Send for DeviceBuffer<T> {}
unsafe impl<T> Sync for DeviceBuffer<T> {}

impl<T: Copy> DeviceBuffer<T> {
    #[track_caller]
    pub fn alloc(len: usize) -> Result<Self> {
        let at = std::panic::Location::caller();
        let bytes = len * std::mem::size_of::<T>();
        let mut p = 0;
        if bytes > 0 {
            if canary::on() {
                cu!(cuMemAlloc_v2(&mut p, bytes + canary::PAD))?;
                canary::arm(p, bytes)?;
            } else {
                cu!(cuMemAlloc_v2(&mut p, bytes))?;
            }
            if canary::zero() {
                cu!(cuMemsetD8Async(p, 0, bytes, std::ptr::null_mut()))?;
                cu!(cuCtxSynchronize())?;
            }
            memlog::alloc(bytes, "cuMemAlloc", at);
        }
        Ok(DeviceBuffer { ptr: DevPtr(p), len, owned: true, _t: PhantomData })
    }
    /// A buffer over `len` elements at `ptr` inside another allocation; dropping it frees nothing.
    ///
    /// # Safety
    /// The memory must stay allocated (and hold what the view's users expect) for as long as the view is used.
    pub unsafe fn view(ptr: DevPtr, len: usize) -> Self {
        DeviceBuffer { ptr, len, owned: false, _t: PhantomData }
    }
    /// Allocate and zero (synchronous).
    #[track_caller]
    pub fn zeroed(len: usize) -> Result<Self> {
        let b = Self::alloc(len)?;
        if b.bytes() > 0 {
            cu!(cuMemsetD8Async(b.ptr.0, 0, b.bytes(), std::ptr::null_mut()))?;
            cu!(cuCtxSynchronize())?;
        }
        Ok(b)
    }
    #[track_caller]
    pub fn from_slice(src: &[T]) -> Result<Self> {
        let mut b = Self::alloc(src.len())?;
        b.copy_from(src)?;
        Ok(b)
    }
    #[inline]
    pub fn ptr(&self) -> DevPtr {
        self.ptr
    }
    /// Device address of element `i`.
    #[inline]
    pub fn at(&self, i: usize) -> DevPtr {
        self.ptr.add::<T>(i)
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline]
    pub fn bytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
    /// Synchronous host -> device copy into the start of the buffer, complete and ordered against every stream
    /// ([`memcpy_htod`]).
    pub fn copy_from(&mut self, src: &[T]) -> Result<()> {
        assert!(src.len() <= self.len);
        memcpy_htod(self.ptr, src)
    }
    /// Synchronous device -> host copy from the start of the buffer, after all queued work ([`memcpy_dtoh`]).
    pub fn copy_to(&self, dst: &mut [T]) -> Result<()> {
        assert!(dst.len() <= self.len);
        memcpy_dtoh(dst, self.ptr)
    }
    pub fn to_vec(&self) -> Result<Vec<T>> {
        let mut v = Vec::with_capacity(self.len);
        unsafe { v.set_len(self.len) };
        self.copy_to(&mut v)?;
        Ok(v)
    }
}
impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.ptr.0 != 0 && self.owned {
            canary::disarm(self.ptr.0);
            unsafe { cuMemFree_v2(self.ptr.0) };
            memlog::free(self.len * std::mem::size_of::<T>(), "cuMemFree");
        }
    }
}

/// Debug aid (FE_CANARY=1): every DeviceBuffer gets a 64 KB tail filled with 0xA5; [`canary::tails`] reports
/// any tail that was written, i.e. a kernel that overflowed its buffer (memcheck cannot see an overflow that
/// lands in a neighbouring allocation).
pub mod canary {
    use super::*;
    use std::sync::Mutex;
    pub const PAD: usize = 64 << 10;
    static LIVE: Mutex<Vec<(u64, usize)>> = Mutex::new(Vec::new());
    /// Zero every allocation (default; FE_ZERO_ALLOC=0 turns it off). Some kernel reads device memory it never
    /// wrote: with recycled (non-zero) pages the hybrid run was nondeterministic, zeroed it is not. Still hunted.
    pub fn zero() -> bool {
        static Z: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *Z.get_or_init(|| std::env::var("FE_ZERO_ALLOC").map(|v| v != "0").unwrap_or(true))
    }
    pub fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("FE_CANARY").map(|v| v == "1").unwrap_or(false))
    }
    pub(crate) fn arm(base: u64, bytes: usize) -> Result<()> {
        cu!(cuMemsetD8Async(base + bytes as u64, 0xA5, PAD, std::ptr::null_mut()))?;
        cu!(cuCtxSynchronize())?;
        LIVE.lock().unwrap().push((base, bytes));
        Ok(())
    }
    pub(crate) fn disarm(base: u64) {
        if on() {
            LIVE.lock().unwrap().retain(|e| e.0 != base);
        }
    }
    /// (buffer base, buffer bytes, first corrupted tail offset, corrupted byte count) for every damaged tail.
    pub fn tails() -> Result<Vec<(u64, usize, usize, usize)>> {
        let live = LIVE.lock().unwrap().clone();
        let mut bad = Vec::new();
        let mut buf = vec![0u8; PAD];
        for (base, bytes) in live {
            cu!(cuMemcpyDtoH_v2(buf.as_mut_ptr() as *mut c_void, base + bytes as u64, PAD))?;
            let n = buf.iter().filter(|&&b| b != 0xA5).count();
            if n > 0 {
                let first = buf.iter().position(|&b| b != 0xA5).unwrap();
                bad.push((base, bytes, first, n));
            }
        }
        Ok(bad)
    }
}

/// Synchronous copies on raw pointers (for views into a larger arena), safe next to non-blocking streams.
/// cuMemcpyHtoD from pageable memory only orders against the legacy stream and returns once the bytes are staged,
/// before the DMA lands: a kernel on a non-blocking stream could still be reading the destination, or read it
/// before the copy arrives (the hybrid run's random bad steps, and the 9-16-row GEMV report that was really its
/// test tool's upload). Both copies therefore wait for every stream first, and the upload also for its own DMA.
/// Per-step uploads should stay on the engine stream from pinned memory (Stream::memcpy_htod).
pub fn memcpy_htod<T: Copy>(dst: DevPtr, src: &[T]) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    cu!(cuCtxSynchronize())?;
    cu!(cuMemcpyHtoD_v2(dst.0, src.as_ptr() as *const c_void, std::mem::size_of_val(src)))?;
    cu!(cuCtxSynchronize())
}
pub fn memcpy_dtoh<T: Copy>(dst: &mut [T], src: DevPtr) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    cu!(cuCtxSynchronize())?;
    cu!(cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, src.0, std::mem::size_of_val(dst)))
}

/// Synchronous device -> device copy.
pub fn memcpy_dtod(dst: DevPtr, src: DevPtr, bytes: usize) -> Result<()> {
    cu!(cuMemcpyDtoDAsync_v2(dst.0, src.0, bytes, std::ptr::null_mut()))?;
    cu!(cuCtxSynchronize())
}

/// The current context's per-thread stack size (CU_LIMIT_STACK_SIZE): grows when a kernel needing more local memory
/// launches, and the driver reserves it for every resident thread of the card.
pub fn stack_limit() -> Result<usize> {
    let mut v = 0usize;
    cu!(cuCtxGetLimit(&mut v, 0))?;
    Ok(v)
}

/// (free, total) device memory of the current context's device.
pub fn mem_info() -> Result<(usize, usize)> {
    let (mut f, mut t) = (0usize, 0usize);
    cu!(cuMemGetInfo_v2(&mut f, &mut t))?;
    Ok((f, t))
}

/// A device buffer with a fixed virtual range whose physical memory is mapped on demand ([`VmBuffer::grow`]): the
/// address never changes (CUDA graphs keep working) while memory is only committed for what is used.
pub struct VmBuffer {
    base: CUdeviceptr,
    reserved: usize,
    mapped: usize,
    gran: usize,
    dev: i32,
    handles: Vec<(u64, usize)>,
}
unsafe impl Send for VmBuffer {}
unsafe impl Sync for VmBuffer {}
impl VmBuffer {
    fn prop(dev: i32) -> CUmemAllocationProp {
        CUmemAllocationProp {
            type_: CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: 0,
            location: CUmemLocation { type_: CU_MEM_LOCATION_TYPE_DEVICE, id: dev },
            win32_handle_meta_data: std::ptr::null_mut(),
            compression_type: 0,
            gpu_direct_rdma_capable: 0,
            usage: 0,
            reserved: [0; 4],
        }
    }
    /// Reserve `bytes` of address space (nothing committed).
    pub fn reserve(bytes: usize, dev: i32) -> Result<VmBuffer> {
        let prop = Self::prop(dev);
        let mut gran = 0usize;
        cu!(cuMemGetAllocationGranularity(&mut gran, &prop, 0))?;
        let size = bytes.max(1).next_multiple_of(gran);
        let mut base = 0;
        cu!(cuMemAddressReserve(&mut base, size, 0, 0, 0))?;
        Ok(VmBuffer { base, reserved: size, mapped: 0, gran, dev, handles: vec![] })
    }
    pub fn ptr(&self) -> DevPtr {
        DevPtr(self.base)
    }
    pub fn mapped(&self) -> usize {
        self.mapped
    }
    pub fn reserved(&self) -> usize {
        self.reserved
    }
    /// Commit (zeroed) memory so that at least `bytes` from the base are backed. Returns the bytes newly mapped.
    #[track_caller]
    pub fn grow(&mut self, bytes: usize) -> Result<usize> {
        let want = bytes.min(self.reserved).next_multiple_of(self.gran);
        if want <= self.mapped {
            return Ok(0);
        }
        let n = want - self.mapped;
        let prop = Self::prop(self.dev);
        let mut h = 0u64;
        cu!(cuMemCreate(&mut h, n, &prop, 0))?;
        memlog::alloc(n, "cuMemCreate", std::panic::Location::caller());
        let at = self.base + self.mapped as u64;
        if let Err(e) = cu!(cuMemMap(at, n, 0, h, 0)) {
            unsafe { cuMemRelease(h) };
            return Err(e);
        }
        let desc = CUmemAccessDesc {
            location: CUmemLocation { type_: CU_MEM_LOCATION_TYPE_DEVICE, id: self.dev },
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        cu!(cuMemSetAccess(at, n, &desc, 1))?;
        cu!(cuMemsetD8Async(at, 0, n, std::ptr::null_mut()))?;
        cu!(cuCtxSynchronize())?;
        self.handles.push((h, n));
        self.mapped = want;
        Ok(n)
    }
}
/// Physical memory chunks taken out of a [`VmBuffer`] (`VmBuffer::detach`): kept allocated, mapped nowhere, until `VmBuffer::attach`
/// maps them back or they are dropped (released).
pub struct VmHandles {
    chunks: Vec<(u64, usize)>,
}
unsafe impl Send for VmHandles {}
impl VmHandles {
    /// Bytes of physical memory held.
    pub fn bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.1).sum()
    }
}
impl Drop for VmHandles {
    fn drop(&mut self) {
        for &(h, _) in &self.chunks {
            unsafe { cuMemRelease(h) };
        }
    }
}
impl VmBuffer {
    /// Unmap every committed chunk but keep its physical memory: the chunks move to the caller and the range is left empty (the device is
    /// synced first). `attach` maps them back at the same addresses with their contents.
    pub fn detach(&mut self) -> Result<VmHandles> {
        cu!(cuCtxSynchronize())?;
        let mut off = 0u64;
        for &(_, n) in &self.handles {
            cu!(cuMemUnmap(self.base + off, n))?;
            off += n as u64;
        }
        self.mapped = 0;
        Ok(VmHandles { chunks: std::mem::take(&mut self.handles) })
    }

    /// Map chunks taken by `detach` (of this buffer or of one with the same reservation size) from the base; the range must be empty.
    pub fn attach(&mut self, h: VmHandles) -> Result<()> {
        if self.mapped != 0 {
            return Err(CuError { code: 1, call: "VmBuffer::attach (range not empty)" });
        }
        let mut h = h;
        let chunks = std::mem::take(&mut h.chunks);
        let total: usize = chunks.iter().map(|c| c.1).sum();
        if total > self.reserved {
            return Err(CuError { code: 1, call: "VmBuffer::attach (chunks larger than the reservation)" });
        }
        let desc = CUmemAccessDesc {
            location: CUmemLocation { type_: CU_MEM_LOCATION_TYPE_DEVICE, id: self.dev },
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        let mut off = 0usize;
        for (h, n) in chunks {
            let at = self.base + off as u64;
            cu!(cuMemMap(at, n, 0, h, 0))?;
            cu!(cuMemSetAccess(at, n, &desc, 1))?;
            self.handles.push((h, n));
            off += n;
        }
        self.mapped = off;
        Ok(())
    }
}
impl VmBuffer {
    /// Unmap and release the committed chunks past `bytes` (whole chunks from the end; the device is synced first).
    /// Returns the bytes released.
    pub fn shrink(&mut self, bytes: usize) -> Result<usize> {
        cu!(cuCtxSynchronize())?;
        let mut freed = 0;
        while let Some(&(h, n)) = self.handles.last() {
            if self.mapped - n < bytes {
                break;
            }
            let at = self.base + (self.mapped - n) as u64;
            cu!(cuMemUnmap(at, n))?;
            cu!(cuMemRelease(h))?;
            self.handles.pop();
            self.mapped -= n;
            freed += n;
        }
        Ok(freed)
    }
}
impl Drop for VmBuffer {
    fn drop(&mut self) {
        unsafe {
            let mut off = 0u64;
            for &(h, n) in &self.handles {
                cuMemUnmap(self.base + off, n);
                cuMemRelease(h);
                off += n as u64;
            }
            cuMemAddressFree(self.base, self.reserved);
        }
    }
}

/// Page-locked host memory (cuMemAllocHost), for staging uploads and async readback.
pub struct HostBuffer<T> {
    ptr: *mut T,
    len: usize,
}
unsafe impl<T> Send for HostBuffer<T> {}
impl<T: Copy> HostBuffer<T> {
    pub fn alloc(len: usize) -> Result<Self> {
        let mut p = std::ptr::null_mut();
        // portable + mapped: one pinned buffer serves every context of the process (FNEXT_GPUS=2 shares the CPU
        // hand-off buffers between two cards; under unified addressing the device pointer is the host pointer)
        cu!(cuMemHostAlloc(&mut p, len.max(1) * std::mem::size_of::<T>(), 0x01 | 0x02))?;
        Ok(HostBuffer { ptr: p as *mut T, len })
    }
    /// Portable + mapped + write-combined pinned memory (fast for the device to write and read across PCIe, slow
    /// for the CPU to read).
    pub fn alloc_wc(len: usize) -> Result<Self> {
        let mut p = std::ptr::null_mut();
        cu!(cuMemHostAlloc(&mut p, len.max(1) * std::mem::size_of::<T>(), 0x01 | 0x02 | 0x04))?;
        Ok(HostBuffer { ptr: p as *mut T, len })
    }
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }
    /// The same memory as a device address (pinned memory is mapped under unified addressing).
    pub fn dev(&self) -> DevPtr {
        DevPtr(self.ptr as u64)
    }
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}
impl<T> Drop for HostBuffer<T> {
    fn drop(&mut self) {
        unsafe { cuMemFreeHost(self.ptr as *mut c_void) };
    }
}

// ---- modules, functions, launch ---------------------------------------------------------------

struct ModInner(CUmodule);
unsafe impl Send for ModInner {}
unsafe impl Sync for ModInner {}
impl Drop for ModInner {
    fn drop(&mut self) {
        unsafe { cuModuleUnload(self.0) };
    }
}

/// A loaded cubin (one per kernels/k-* crate).
#[derive(Clone)]
pub struct Module(Arc<ModInner>);
impl Module {
    /// Load a cubin image (or NUL-terminated PTX).
    pub fn load(image: &[u8]) -> Result<Module> {
        // cuModuleLoadData reads the ELF header for size; copy into an aligned buffer to be safe.
        let mut v: Vec<u64> = vec![0; image.len().div_ceil(8) + 1];
        unsafe { std::ptr::copy_nonoverlapping(image.as_ptr(), v.as_mut_ptr() as *mut u8, image.len()) };
        let mut m = std::ptr::null_mut();
        cu!(cuModuleLoadData(&mut m, v.as_ptr() as *const c_void))?;
        Ok(Module(Arc::new(ModInner(m))))
    }
    pub fn function(&self, name: &str) -> Result<Function> {
        let c = CString::new(name).unwrap();
        let mut f = std::ptr::null_mut();
        check(unsafe { cuModuleGetFunction(&mut f, self.0.0, c.as_ptr()) }, "cuModuleGetFunction")
            .map_err(|e| {
                eprintln!("fe-cuda: kernel `{name}` not found in module");
                e
            })?;
        Ok(Function { f, _m: self.0.clone(), name: name.to_string() })
    }
}

static ZERO_GRID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ZERO_GRID_FIRST: std::sync::OnceLock<String> = std::sync::OnceLock::new();
fn note_zero_grid(name: &str) {
    ZERO_GRID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _ = ZERO_GRID_FIRST.set(name.to_string());
}
/// Launches skipped because a grid dimension was 0 (Stream::launch / launch_pdl return Ok for them), process-wide,
/// and the kernel of the first one. Expected 0 outside known empty cases; printed by Q4_PROF.
pub fn zero_grid_launches() -> (u64, Option<&'static str>) {
    (ZERO_GRID.load(std::sync::atomic::Ordering::Relaxed), ZERO_GRID_FIRST.get().map(|s| s.as_str()))
}

#[derive(Clone)]
pub struct Function {
    f: CUfunction,
    _m: Arc<ModInner>,
    pub name: String,
}
unsafe impl Send for Function {}
unsafe impl Sync for Function {}
impl Function {
    pub fn raw(&self) -> CUfunction {
        self.f
    }
    /// Allow more than 48 KB of dynamic shared memory.
    /// Preferred shared-memory share of the SM's L1 / shared array, in percent (CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9).
    pub fn set_smem_carveout(&self, percent: i32) -> Result<()> {
        cu!(cuFuncSetAttribute(self.f, 9, percent))
    }
    pub fn set_max_dynamic_smem(&self, bytes: u32) -> Result<()> {
        cu!(cuFuncSetAttribute(self.f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes as i32))
    }
    pub fn attribute(&self, attr: i32) -> Result<i32> {
        let mut v = 0;
        cu!(cuFuncGetAttribute(&mut v, attr, self.f))?;
        Ok(v)
    }
    pub fn num_regs(&self) -> Result<i32> {
        self.attribute(CU_FUNC_ATTRIBUTE_NUM_REGS)
    }
    pub fn static_smem(&self) -> Result<i32> {
        self.attribute(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}
impl From<u32> for Dim3 {
    fn from(x: u32) -> Self {
        Dim3 { x, y: 1, z: 1 }
    }
}
impl From<(u32, u32)> for Dim3 {
    fn from((x, y): (u32, u32)) -> Self {
        Dim3 { x, y, z: 1 }
    }
}
impl From<(u32, u32, u32)> for Dim3 {
    fn from((x, y, z): (u32, u32, u32)) -> Self {
        Dim3 { x, y, z }
    }
}

/// Plain-old-data kernel parameter. Must match the kernel's parameter type exactly (size and alignment).
pub unsafe trait KernelArg: Copy {}
unsafe impl KernelArg for u32 {}
unsafe impl KernelArg for i32 {}
unsafe impl KernelArg for u64 {}
unsafe impl KernelArg for i64 {}
unsafe impl KernelArg for f32 {}
unsafe impl KernelArg for f64 {}
unsafe impl KernelArg for DevPtr {}

/// A tuple of kernel arguments; `launch` passes pointers to each element.
pub trait KernelArgs {
    fn with_ptrs<Ret>(&self, f: impl FnOnce(*mut *mut c_void) -> Ret) -> Ret;
}
impl KernelArgs for () {
    fn with_ptrs<Ret>(&self, f: impl FnOnce(*mut *mut c_void) -> Ret) -> Ret {
        f(std::ptr::null_mut())
    }
}
macro_rules! impl_args {
    ($($T:ident $i:tt),+) => {
        impl<$($T: KernelArg),+> KernelArgs for ($($T,)+) {
            fn with_ptrs<Ret>(&self, f: impl FnOnce(*mut *mut c_void) -> Ret) -> Ret {
                let mut p = [$(&self.$i as *const $T as *mut c_void),+];
                f(p.as_mut_ptr())
            }
        }
    };
}
impl_args!(A 0);
impl_args!(A 0, B 1);
impl_args!(A 0, B 1, C 2);
impl_args!(A 0, B 1, C 2, D 3);
impl_args!(A 0, B 1, C 2, D 3, E 4);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18, T 19);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18, T 19, U 20);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18, T 19, U 20, V 21);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18, T 19, U 20, V 21, W 22);
impl_args!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11, M 12, N 13, O 14, P 15, Q 16, R 17, S 18, T 19, U 20, V 21, W 22, X 23);
impl_args!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7, T8 8, T9 9, T10 10, T11 11, T12 12, T13 13, T14 14, T15 15, T16 16, T17 17, T18 18, T19 19, T20 20, T21 21, T22 22, T23 23, T24 24);
impl_args!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7, T8 8, T9 9, T10 10, T11 11, T12 12, T13 13, T14 14, T15 15, T16 16, T17 17, T18 18, T19 19, T20 20, T21 21, T22 22, T23 23, T24 24, T25 25);
impl_args!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7, T8 8, T9 9, T10 10, T11 11, T12 12, T13 13, T14 14, T15 15, T16 16, T17 17, T18 18, T19 19, T20 20, T21 21, T22 22, T23 23, T24 24, T25 25, T26 26);
impl_args!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7, T8 8, T9 9, T10 10, T11 11, T12 12, T13 13, T14 14, T15 15, T16 16, T17 17, T18 18, T19 19, T20 20, T21 21, T22 22, T23 23, T24 24, T25 25, T26 26, T27 27);
impl_args!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7, T8 8, T9 9, T10 10, T11 11, T12 12, T13 13, T14 14, T15 15, T16 16, T17 17, T18 18, T19 19, T20 20, T21 21, T22 22, T23 23, T24 24, T25 25, T26 26, T27 27, T28 28);
impl_args!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7, T8 8, T9 9, T10 10, T11 11, T12 12, T13 13, T14 14, T15 15, T16 16, T17 17, T18 18, T19 19, T20 20, T21 21, T22 22, T23 23, T24 24, T25 25, T26 26, T27 27, T28 28, T29 29);
impl_args!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7, T8 8, T9 9, T10 10, T11 11, T12 12, T13 13, T14 14, T15 15, T16 16, T17 17, T18 18, T19 19, T20 20, T21 21, T22 22, T23 23, T24 24, T25 25, T26 26, T27 27, T28 28, T29 29, T30 30);
impl_args!(T0 0, T1 1, T2 2, T3 3, T4 4, T5 5, T6 6, T7 7, T8 8, T9 9, T10 10, T11 11, T12 12, T13 13, T14 14, T15 15, T16 16, T17 17, T18 18, T19 19, T20 20, T21 21, T22 22, T23 23, T24 24, T25 25, T26 26, T27 27, T28 28, T29 29, T30 30, T31 31);

// ---- streams, events, graphs ------------------------------------------------------------------

pub struct Stream {
    s: CUstream,
    /// the last operation enqueued on this stream was a kernel launch: only then does launch_pdl use programmatic
    /// dependent launch (after an event wait, a copy, a memset, a stream-memory op, a graph launch or a capture
    /// start the previous work is not a same-stream kernel, so the launch is an ordinary one)
    after_kernel: std::sync::atomic::AtomicBool,
    /// launch_pdl calls that ran as ordinary launches for that reason
    pdl_plain: std::sync::atomic::AtomicU64,
}
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    /// A non-blocking stream.
    pub fn new() -> Result<Stream> {
        let mut s = std::ptr::null_mut();
        cu!(cuStreamCreate(&mut s, CU_STREAM_NON_BLOCKING))?;
        Ok(Stream { s, after_kernel: false.into(), pdl_plain: 0.into() })
    }
    /// A non-blocking stream with the context's highest priority (its blocks are scheduled ahead of other streams' waiting blocks).
    pub fn new_high() -> Result<Stream> {
        let (mut least, mut greatest) = (0i32, 0i32);
        cu!(cuCtxGetStreamPriorityRange(&mut least, &mut greatest))?;
        let mut s = std::ptr::null_mut();
        cu!(cuStreamCreateWithPriority(&mut s, CU_STREAM_NON_BLOCKING, greatest))?;
        Ok(Stream { s, after_kernel: false.into(), pdl_plain: 0.into() })
    }
    /// The CUstream for code outside fe-cuda (cublasLt, NCCL, ...). Whatever it enqueues is unknown here, so the
    /// next launch_pdl runs as an ordinary launch.
    pub fn raw(&self) -> CUstream {
        self.kernel_mark(false);
        self.s
    }
    pub fn sync(&self) -> Result<()> {
        cu!(cuStreamSynchronize(self.s))
    }
    /// Waits for the stream at most `secs` seconds: Ok(true) when its work is done, Ok(false) on the time limit (the work is
    /// still queued: a stream that waits on a host flag nobody writes would otherwise block for ever). Spins on cuStreamQuery.
    pub fn sync_within(&self, secs: f64) -> Result<bool> {
        let t0 = std::time::Instant::now();
        let mut n = 0u64;
        loop {
            let r = unsafe { cuStreamQuery(self.s) };
            if r == CUDA_SUCCESS {
                return Ok(true);
            }
            // 600: CUDA_ERROR_NOT_READY (work still queued)
            if r != 600 {
                return check(r, "cuStreamQuery").map(|_| true);
            }
            n += 1;
            if n % 1024 == 0 {
                if t0.elapsed().as_secs_f64() > secs {
                    return Ok(false);
                }
                // past a second (a stuck or very long wait) the thread yields between polls
                if t0.elapsed().as_secs() >= 1 {
                    std::thread::yield_now();
                }
            }
            std::hint::spin_loop();
        }
    }
    /// Enqueue `f<<<grid, block, smem, self>>>(args...)`.
    ///
    /// # Safety
    /// `args` must match the kernel's parameter list exactly; pointers must be valid for the access.
    pub unsafe fn launch<A: KernelArgs>(&self, f: &Function, grid: impl Into<Dim3>, block: impl Into<Dim3>, smem: u32,
        args: A) -> Result<()> {
        let (g, b) = (grid.into(), block.into());
        if g.x == 0 || g.y == 0 || g.z == 0 {
            // no blocks: nothing to run; the driver would refuse the launch. Counted, so a surprise shows (Q4_PROF)
            note_zero_grid(&f.name);
            return Ok(());
        }
        let r = args.with_ptrs(|p| unsafe {
            cuLaunchKernel(f.f, g.x, g.y, g.z, b.x, b.y, b.z, smem, self.s, p, std::ptr::null_mut())
        });
        self.kernel_mark(true);
        check(r, "cuLaunchKernel").map_err(|e| {
            eprintln!("fe-cuda: launch of `{}` grid {g:?} block {b:?} smem {smem} failed", f.name);
            e
        })
    }
    fn kernel_mark(&self, k: bool) {
        self.after_kernel.store(k, std::sync::atomic::Ordering::Relaxed);
    }
    /// launch_pdl calls that ran as ordinary launches (the previous operation on the stream was not a kernel)
    pub fn pdl_plain(&self) -> u64 {
        self.pdl_plain.load(std::sync::atomic::Ordering::Relaxed)
    }
    /// As [`Stream::launch`], with programmatic dependent launch: the grid may start while the previous kernel in
    /// the stream drains (once that kernel's blocks have all run `griddepcontrol.launch_dependents` or exited).
    /// The kernel MUST run `griddepcontrol.wait` (kcommon::pdl_wait) before it reads anything the previous kernels
    /// wrote or writes anything they read.
    /// # Safety
    /// As [`Stream::launch`], plus the rule above.
    pub unsafe fn launch_pdl<A: KernelArgs>(&self, f: &Function, grid: impl Into<Dim3>, block: impl Into<Dim3>, smem: u32,
        args: A) -> Result<()> {
        if !self.after_kernel.load(std::sync::atomic::Ordering::Relaxed) {
            self.pdl_plain.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return unsafe { self.launch(f, grid, block, smem, args) };
        }
        let (g, b) = (grid.into(), block.into());
        let mut at = CUlaunchAttribute { id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, pad: [0; 4], value: [0; 8] };
        at.value[0] = 1;
        let cfg = CUlaunchConfig { gx: g.x, gy: g.y, gz: g.z, bx: b.x, by: b.y, bz: b.z, smem, stream: self.s,
            attrs: &mut at, n: 1 };
        let r = args.with_ptrs(|p| unsafe { cuLaunchKernelEx(&cfg, f.f, p, std::ptr::null_mut()) });
        self.kernel_mark(true);
        check(r, "cuLaunchKernelEx").map_err(|e| {
            eprintln!("fe-cuda: PDL launch of `{}` grid {g:?} block {b:?} smem {smem} failed", f.name);
            e
        })
    }
    /// # Safety
    /// `src` must stay alive and unmodified until the copy completes (use pinned memory for true async).
    pub unsafe fn memcpy_htod<T: Copy>(&self, dst: DevPtr, src: &[T]) -> Result<()> {
        self.kernel_mark(false);
        cu!(cuMemcpyHtoDAsync_v2(dst.0, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.s))
    }
    /// # Safety
    /// `dst` must stay alive until the copy completes.
    pub unsafe fn memcpy_dtoh<T: Copy>(&self, dst: &mut [T], src: DevPtr) -> Result<()> {
        self.kernel_mark(false);
        cu!(cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src.0, std::mem::size_of_val(dst), self.s))
    }
    pub fn memcpy_dtod(&self, dst: DevPtr, src: DevPtr, bytes: usize) -> Result<()> {
        self.kernel_mark(false);
        cu!(cuMemcpyDtoDAsync_v2(dst.0, src.0, bytes, self.s))
    }
    /// Copy between any two unified addresses (device memory of any card, mapped pinned host memory), ordered on
    /// this stream; the driver picks the direction.
    pub fn memcpy_any(&self, dst: DevPtr, src: DevPtr, bytes: usize) -> Result<()> {
        self.kernel_mark(false);
        cu!(cuMemcpyAsync(dst.0, src.0, bytes, self.s))
    }
    pub fn memset_d8(&self, dst: DevPtr, v: u8, n: usize) -> Result<()> {
        self.kernel_mark(false);
        cu!(cuMemsetD8Async(dst.0, v, n, self.s))
    }
    pub fn memset_d32(&self, dst: DevPtr, v: u32, n: usize) -> Result<()> {
        self.kernel_mark(false);
        cu!(cuMemsetD32Async(dst.0, v, n, self.s))
    }
    /// Block the stream until the 32-bit word at `addr` (device-visible: device memory or mapped pinned host
    /// memory) equals `value` (`eq`) or is >= it. Graph-capturable.
    pub fn wait_value32(&self, addr: DevPtr, value: u32, eq: bool) -> Result<()> {
        self.kernel_mark(false);
        cu!(cuStreamWaitValue32_v2(self.s, addr.0, value, if eq { CU_STREAM_WAIT_VALUE_EQ } else { CU_STREAM_WAIT_VALUE_GEQ }))
    }
    /// Write `value` to the 32-bit word at `addr` once the preceding work of the stream is done. Graph-capturable.
    pub fn write_value32(&self, addr: DevPtr, value: u32) -> Result<()> {
        self.kernel_mark(false);
        cu!(cuStreamWriteValue32_v2(self.s, addr.0, value, 0))
    }
    pub fn record(&self, e: &Event) -> Result<()> {
        cu!(cuEventRecord(e.e, self.s))
    }
    pub fn wait(&self, e: &Event) -> Result<()> {
        self.kernel_mark(false);
        cu!(cuStreamWaitEvent(self.s, e.e, 0))
    }
    /// Start capturing launches into a graph (thread-local mode).
    pub fn begin_capture(&self) -> Result<()> {
        self.kernel_mark(false);
        cu!(cuStreamBeginCapture_v2(self.s, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL))
    }
    /// Finish capture and instantiate.
    pub fn end_capture(&self) -> Result<Graph> {
        self.kernel_mark(false);
        let mut g = std::ptr::null_mut();
        cu!(cuStreamEndCapture(self.s, &mut g))?;
        let mut e = std::ptr::null_mut();
        cu!(cuGraphInstantiateWithFlags(&mut e, g, 0))?;
        Ok(Graph { g, e })
    }
    /// Time a closure that enqueues work on this stream; returns milliseconds (synchronises).
    pub fn time<F: FnOnce(&Stream) -> Result<()>>(&self, f: F) -> Result<f32> {
        let (a, b) = (Event::new()?, Event::new()?);
        self.record(&a)?;
        f(self)?;
        self.record(&b)?;
        b.sync()?;
        b.elapsed_since(&a)
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { cuStreamDestroy_v2(self.s) };
    }
}

pub struct Event {
    e: CUevent,
}
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
impl Event {
    pub fn new() -> Result<Event> {
        let mut e = std::ptr::null_mut();
        cu!(cuEventCreate(&mut e, CU_EVENT_DEFAULT))?;
        Ok(Event { e })
    }
    /// An event whose sync blocks the thread (no driver-side spin), without timing.
    pub fn new_blocking() -> Result<Event> {
        let mut e = std::ptr::null_mut();
        cu!(cuEventCreate(&mut e, CU_EVENT_DISABLE_TIMING | CU_EVENT_BLOCKING_SYNC))?;
        Ok(Event { e })
    }
    pub fn new_no_timing() -> Result<Event> {
        let mut e = std::ptr::null_mut();
        cu!(cuEventCreate(&mut e, CU_EVENT_DISABLE_TIMING))?;
        Ok(Event { e })
    }
    pub fn sync(&self) -> Result<()> {
        cu!(cuEventSynchronize(self.e))
    }
    pub fn is_done(&self) -> Result<bool> {
        let r = unsafe { cuEventQuery(self.e) };
        if r == CUDA_ERROR_NOT_READY { Ok(false) } else { check(r, "cuEventQuery").map(|_| true) }
    }
    /// Milliseconds between `start` and this event (both recorded and complete).
    pub fn elapsed_since(&self, start: &Event) -> Result<f32> {
        let mut ms = 0.0;
        cu!(cuEventElapsedTime_v2(&mut ms, start.e, self.e))?;
        Ok(ms)
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { cuEventDestroy_v2(self.e) };
    }
}

/// An instantiated CUDA graph from stream capture.
pub struct Graph {
    g: CUgraph,
    e: CUgraphExec,
}
unsafe impl Send for Graph {}
unsafe impl Sync for Graph {}
impl Graph {
    pub fn launch(&self, s: &Stream) -> Result<()> {
        s.kernel_mark(false);
        cu!(cuGraphLaunch(self.e, s.s))
    }
    /// The executable graph handle (launches from another thread: `ffi::cuGraphLaunch` with the owning context current).
    pub fn raw_exec(&self) -> usize {
        self.e as usize
    }
    /// Node count of the captured graph (0 if it cannot be read).
    pub fn nodes(&self) -> usize {
        let mut n = 0usize;
        let r: Result<()> = cu!(cuGraphGetNodes(self.g, std::ptr::null_mut(), &mut n));
        if r.is_ok() { n } else { 0 }
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            cuGraphExecDestroy(self.e);
            cuGraphDestroy(self.g);
        }
    }
}
