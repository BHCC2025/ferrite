//! k-moe: DeepSeek-V4.1's MoE (384 routed EXL3 experts top-6 + a shared one) and Inkling-2-Small's (384 routed
//! experts top-8, one EXL3 width per expert, no shared expert) for decode / verify windows, in Rust for sm_121a. The
//! trellis decode and the GEMV bodies are k-exl3's own source (`#[path]` below), so an expert's output has the bits
//! of an fe-exl3 `Linear` with the same plan. Loaded by crates/fe-moe.
//!
//! The expert plans (gate / up 4 K splits x 4 warps, down 1 x 4) are TensorFold's grouped-expert settings
//! (Apache-2.0); the trellis decode and the GEMV bodies are k-exl3's (after TensorFold's EXL3 linear and exllamav3's
//! EXL3 format, MIT). See NOTICE.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(internal_features, clippy::missing_safety_doc)]

extern crate kcommon;

#[path = "../../k-exl3/src/body.rs"]
pub mod body;
pub mod grouped;
pub mod moe;
pub mod prompt;
#[path = "../../k-exl3/src/ptile.rs"]
pub mod ptile;
#[path = "../../k-exl3/src/util.rs"]
pub mod util;
pub mod width;
