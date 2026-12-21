//! k-q4: decode kernels written for Qwen4-35B-A3B (hidden 2048, 4 hyper-connection streams of 2048, 256 routed
//! NVFP4 experts top-8 + one bf16 shared expert, QSA attention, PLE). Loaded by crates/fe-q4f.
//!
//! Every kernel here is row-independent: a row's bits never depend on how many other rows share the launch (1..16
//! decode / verify rows), so a stream's tokens are the same alone, beside other lanes, and inside a draft window.
//! The arithmetic order of each kernel is spelled out in its doc comment, and crates/fe-q4f/src/refs.rs
//! reproduces it on the CPU bit for bit (q4f-check compares them).
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

extern crate kcommon;

pub mod fp4;
pub mod gdn;
pub mod gemv;
pub mod hc;
pub mod hcup;
pub mod lms;
pub mod moe;
pub mod moep;
pub mod pdl;
pub mod ple;
pub mod qsa;
pub mod tc;
pub mod tcx;
pub mod tp;
