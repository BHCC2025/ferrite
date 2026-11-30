//! GLM-5.3 routed experts in the "t" format on the CPU.
//!
//! The t format (model folder format `glm53-t-v1`) stores a matrix row as superblocks of 256 weights:
//! `w = D * sc * (q - 2^(B-1))`, `D` one float16 per superblock, `sc` a signed scale per group of G weights (a 4-bit
//! code into [`kern::TAB`]), `q` a B-bit code per weight in bit planes. B is 2, 3 or 4, G is 8, 16 or 32.
//!
//! - [`kern`]: the AVX2 kernels for the nine formats at 1 to 8 activation rows, the int8 activation quantiser and
//!   the serial expert (gate, up, silu * mul, int8 re-quant of h, down). Bit-exact against the C reference kernel
//!   the format was measured with (`cref/tq_ref.c`, checked by `tq-check`).
//! - [`pool`]: a persistent pool of pinned threads, one per core.
//! - [`mem`], [`exec`]: node-local huge-page storage of the experts in one of two placements (each expert whole
//!   on one NUMA node, or every expert's rows striped over all nodes) and the executor that runs a list of
//!   (expert, gate weight) for R rows and returns the weighted sum.
//! - [`model`]: the expert index of a model folder.
//!
//! x86-64 with AVX2, FMA and F16C only; Linux only (affinity, futex, madvise).
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

pub mod exec;
pub mod kbat;
pub mod kern;
pub mod mem;
pub mod model;
pub mod pexec;
pub mod pool;
pub mod spec;

/// Expert shape of GLM-5.3: hidden size and expert inner size.
pub const HID: usize = 6144;
pub const INTER: usize = 2048;
/// Most activation rows one call takes.
pub const RMAX: usize = 8;

/// One t format: B bits per weight code, groups of G weights.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Fmt {
    pub bits: u8,
    pub group: u8,
}

impl Fmt {
    pub const ALL: [Fmt; 9] = [
        Fmt { bits: 2, group: 32 }, Fmt { bits: 2, group: 16 }, Fmt { bits: 2, group: 8 },
        Fmt { bits: 3, group: 32 }, Fmt { bits: 3, group: 16 }, Fmt { bits: 3, group: 8 },
        Fmt { bits: 4, group: 32 }, Fmt { bits: 4, group: 16 }, Fmt { bits: 4, group: 8 },
    ];

    /// Parses a tag like `t3g16`.
    pub fn parse(tag: &str) -> Option<Fmt> {
        let rest = tag.strip_prefix('t')?;
        let (b, g) = rest.split_once('g')?;
        let f = Fmt { bits: b.parse().ok()?, group: g.parse().ok()? };
        Fmt::ALL.contains(&f).then_some(f)
    }

    pub fn tag(&self) -> String {
        format!("t{}g{}", self.bits, self.group)
    }

    /// Bytes of weight codes per superblock of 256 weights.
    pub fn q_sb(&self) -> usize {
        self.bits as usize * 32
    }

    /// Bytes of meta (float16 D + scale codes) per superblock.
    pub fn meta_sb(&self) -> usize {
        2 + 128 / self.group as usize
    }

    /// Weight + scale bytes of one expert (gate, up, down), without padding.
    pub fn expert_bytes(&self) -> usize {
        3 * (HID * INTER / 256) * (self.q_sb() + self.meta_sb())
    }

    pub fn bpw(&self) -> f64 {
        self.bits as f64 + (16.0 + 1024.0 / self.group as f64) / 256.0
    }
}
