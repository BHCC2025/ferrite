//! Raw libcuda (driver API) declarations: only what ferrite uses. Names and ABI follow cuda.h (CUDA 13).
#![allow(non_camel_case_types, non_snake_case, dead_code)]
use std::ffi::{c_char, c_int, c_uint, c_void};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
/// cuda.h CUlaunchAttribute: id, 4 bytes of padding, a 64-byte value union.
#[repr(C)]
pub struct CUlaunchAttribute {
    pub id: c_uint,
    pub pad: [u8; 4],
    pub value: [u64; 8],
}
/// cuda.h CUlaunchConfig.
#[repr(C)]
pub struct CUlaunchConfig {
    pub gx: c_uint,
    pub gy: c_uint,
    pub gz: c_uint,
    pub bx: c_uint,
    pub by: c_uint,
    pub bz: c_uint,
    pub smem: c_uint,
    pub stream: CUstream,
    pub attrs: *mut CUlaunchAttribute,
    pub n: c_uint,
}
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: c_uint = 6;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_NOT_READY: CUresult = 600;

pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;

pub const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
pub const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
pub const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

pub const CU_STREAM_DEFAULT: c_uint = 0;
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DEFAULT: c_uint = 0;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub const CU_EVENT_BLOCKING_SYNC: c_uint = 1;
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;
pub const CU_STREAM_WAIT_VALUE_GEQ: c_uint = 0;
pub const CU_STREAM_WAIT_VALUE_EQ: c_uint = 1;
pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 1;
pub const CU_MEMHOSTREGISTER_READ_ONLY: c_uint = 8;

/// CUmemLocation
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUmemLocation {
    pub type_: c_int,
    pub id: c_int,
}
/// CUmemAllocationProp (allocFlags flattened: compressionType, gpuDirectRDMACapable, usage, reserved[4])
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUmemAllocationProp {
    pub type_: c_int,
    pub requested_handle_types: c_int,
    pub location: CUmemLocation,
    pub win32_handle_meta_data: *mut c_void,
    pub compression_type: u8,
    pub gpu_direct_rdma_capable: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CUmemAccessDesc {
    pub location: CUmemLocation,
    pub flags: c_int,
}
pub const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
pub const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;

#[link(name = "cuda")]
unsafe extern "C" {
    pub fn cuInit(flags: c_uint) -> CUresult;
    pub fn cuGetErrorName(e: CUresult, s: *mut *const c_char) -> CUresult;
    pub fn cuGetErrorString(e: CUresult, s: *mut *const c_char) -> CUresult;
    pub fn cuDriverGetVersion(v: *mut c_int) -> CUresult;

    pub fn cuDeviceGet(d: *mut CUdevice, ordinal: c_int) -> CUresult;
    pub fn cuDeviceGetCount(n: *mut c_int) -> CUresult;
    pub fn cuDeviceGetName(name: *mut c_char, len: c_int, d: CUdevice) -> CUresult;
    pub fn cuDeviceGetPCIBusId(id: *mut c_char, len: c_int, d: CUdevice) -> CUresult;
    pub fn cuDeviceGetAttribute(v: *mut c_int, attr: c_int, d: CUdevice) -> CUresult;
    pub fn cuDevicePrimaryCtxRetain(ctx: *mut CUcontext, d: CUdevice) -> CUresult;
    pub fn cuDevicePrimaryCtxRelease_v2(d: CUdevice) -> CUresult;
    pub fn cuCtxCreate_v2(ctx: *mut CUcontext, flags: c_uint, d: CUdevice) -> CUresult;
    pub fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult;
    pub fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    pub fn cuCtxGetCurrent(ctx: *mut CUcontext) -> CUresult;
    pub fn cuCtxGetDevice(dev: *mut CUdevice) -> CUresult;
    pub fn cuCtxSynchronize() -> CUresult;

    pub fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
    pub fn cuCtxGetLimit(v: *mut usize, limit: c_uint) -> CUresult;
    pub fn cuMemAlloc_v2(p: *mut CUdeviceptr, bytes: usize) -> CUresult;
    pub fn cuMemFree_v2(p: CUdeviceptr) -> CUresult;
    pub fn cuMemAllocHost_v2(p: *mut *mut c_void, bytes: usize) -> CUresult;
    pub fn cuMemHostAlloc(p: *mut *mut c_void, bytes: usize, flags: c_uint) -> CUresult;
    pub fn cuCtxEnablePeerAccess(peer: CUcontext, flags: c_uint) -> CUresult;
    pub fn cuMemcpyPeerAsync(dst: CUdeviceptr, dst_ctx: CUcontext, src: CUdeviceptr, src_ctx: CUcontext, bytes: usize,
        s: CUstream) -> CUresult;
    pub fn cuMemFreeHost(p: *mut c_void) -> CUresult;
    pub fn cuMemHostRegister_v2(p: *mut c_void, bytes: usize, flags: c_uint) -> CUresult;
    pub fn cuMemHostUnregister(p: *mut c_void) -> CUresult;
    pub fn cuMemcpyHtoD_v2(dst: CUdeviceptr, src: *const c_void, bytes: usize) -> CUresult;
    pub fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, bytes: usize) -> CUresult;
    pub fn cuMemcpyHtoDAsync_v2(dst: CUdeviceptr, src: *const c_void, bytes: usize, s: CUstream) -> CUresult;
    pub fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    pub fn cuMemcpyDtoDAsync_v2(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    pub fn cuMemcpyAsync(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize, s: CUstream) -> CUresult;
    pub fn cuMemsetD8Async(dst: CUdeviceptr, v: u8, n: usize, s: CUstream) -> CUresult;
    pub fn cuMemsetD32Async(dst: CUdeviceptr, v: c_uint, n: usize, s: CUstream) -> CUresult;

    pub fn cuModuleLoadData(m: *mut CUmodule, image: *const c_void) -> CUresult;
    pub fn cuModuleUnload(m: CUmodule) -> CUresult;
    pub fn cuModuleGetFunction(f: *mut CUfunction, m: CUmodule, name: *const c_char) -> CUresult;
    pub fn cuFuncGetAttribute(v: *mut c_int, attr: c_int, f: CUfunction) -> CUresult;
    pub fn cuFuncSetAttribute(f: CUfunction, attr: c_int, v: c_int) -> CUresult;
    pub fn cuLaunchKernel(f: CUfunction, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint,
        smem: c_uint, s: CUstream, params: *mut *mut c_void, extra: *mut *mut c_void) -> CUresult;
    pub fn cuLaunchKernelEx(cfg: *const CUlaunchConfig, f: CUfunction, params: *mut *mut c_void,
        extra: *mut *mut c_void) -> CUresult;

    pub fn cuStreamCreate(s: *mut CUstream, flags: c_uint) -> CUresult;
    pub fn cuStreamCreateWithPriority(s: *mut CUstream, flags: c_uint, priority: c_int) -> CUresult;
    pub fn cuCtxGetStreamPriorityRange(least: *mut c_int, greatest: *mut c_int) -> CUresult;
    pub fn cuStreamDestroy_v2(s: CUstream) -> CUresult;
    pub fn cuStreamSynchronize(s: CUstream) -> CUresult;
    pub fn cuStreamQuery(s: CUstream) -> CUresult;
    pub fn cuStreamWaitEvent(s: CUstream, e: CUevent, flags: c_uint) -> CUresult;
    pub fn cuStreamBeginCapture_v2(s: CUstream, mode: c_int) -> CUresult;
    pub fn cuStreamEndCapture(s: CUstream, g: *mut CUgraph) -> CUresult;

    pub fn cuEventCreate(e: *mut CUevent, flags: c_uint) -> CUresult;
    pub fn cuEventDestroy_v2(e: CUevent) -> CUresult;
    pub fn cuEventRecord(e: CUevent, s: CUstream) -> CUresult;
    pub fn cuEventSynchronize(e: CUevent) -> CUresult;
    pub fn cuEventQuery(e: CUevent) -> CUresult;
    pub fn cuEventElapsedTime_v2(ms: *mut f32, start: CUevent, end: CUevent) -> CUresult;

    pub fn cuMemAddressReserve(ptr: *mut CUdeviceptr, size: usize, alignment: usize, addr: CUdeviceptr, flags: u64) -> CUresult;
    pub fn cuMemAddressFree(ptr: CUdeviceptr, size: usize) -> CUresult;
    pub fn cuMemCreate(handle: *mut u64, size: usize, prop: *const CUmemAllocationProp, flags: u64) -> CUresult;
    pub fn cuMemRelease(handle: u64) -> CUresult;
    pub fn cuMemMap(ptr: CUdeviceptr, size: usize, offset: usize, handle: u64, flags: u64) -> CUresult;
    pub fn cuMemUnmap(ptr: CUdeviceptr, size: usize) -> CUresult;
    pub fn cuMemSetAccess(ptr: CUdeviceptr, size: usize, desc: *const CUmemAccessDesc, count: usize) -> CUresult;
    pub fn cuMemGetAllocationGranularity(g: *mut usize, prop: *const CUmemAllocationProp, option: c_int) -> CUresult;

    pub fn cuStreamWaitValue32_v2(s: CUstream, addr: CUdeviceptr, value: c_uint, flags: c_uint) -> CUresult;
    pub fn cuStreamWriteValue32_v2(s: CUstream, addr: CUdeviceptr, value: c_uint, flags: c_uint) -> CUresult;

    pub fn cuGraphInstantiateWithFlags(e: *mut CUgraphExec, g: CUgraph, flags: u64) -> CUresult;
    pub fn cuGraphLaunch(e: CUgraphExec, s: CUstream) -> CUresult;
    pub fn cuGraphGetNodes(g: CUgraph, nodes: *mut *mut std::ffi::c_void, n: *mut usize) -> CUresult;
    pub fn cuGraphExecDestroy(e: CUgraphExec) -> CUresult;
    pub fn cuGraphDestroy(g: CUgraph) -> CUresult;
}
