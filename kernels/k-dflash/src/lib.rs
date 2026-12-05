//! DFlash2 drafter kernels (z-lab Qwen3.8-27B-DFlash2): the two-tap grouped dynamic convolution, per-head
//! RMSNorm + RoPE with the draft KV-cache write, block attention over the draft cache (sliding window,
//! non-causal inside the block), per-row top-16 and the candidate-selector walk. Linears, norms, embedding
//! and SwiGLU reuse k-core.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

extern crate kcommon;

use kcommon::smem::Shared;
use kcommon::*;

const H: u32 = 5120;
const GROUP: u32 = 16;
const GROUPS: u32 = H / GROUP; // 320
const HD: u32 = 128;
const NQ: u32 = 32;
const NKV: u32 = 8;
const KVD: u32 = NKV * HD; // 1024 per position in the draft cache
const CAUSAL: bool = false; // the block attends to itself whole

include!("kernels.rs");
