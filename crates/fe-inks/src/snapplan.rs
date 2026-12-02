//! The layout of one prompt-cache snapshot on one rank, as a list of copies (no device work, so it is checked on the CPU):
//! the sliding layers' last `window` K / V rows (positions [mark - w, mark) sit in ring slots p % ring: at most two runs a
//! buffer), then every layer's convolution state rows (3 x channels each of k, v, attention and MLP; the buffers may carry
//! speculative staging rows after them, which are not copied), then, with the draft head loaded, the draft part: the draft
//! head's rings (`Draft::snap_bytes`) and the taps of the row before the mark.
use crate::config::TextCfg;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    RingK,
    RingV,
    ConvK,
    ConvV,
    ConvA,
    ConvM,
}

/// One copy between the snapshot (byte offset `snap`) and a state buffer of layer `layer` (byte offset `src`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Op {
    pub layer: usize,
    pub part: Part,
    pub snap: usize,
    pub src: usize,
    pub bytes: usize,
}

/// Bytes of a K / V row of this rank (bf16) and of the sliding-ring and convolution parts.
pub fn kv_row_bytes(t: &TextCfg, world: usize) -> usize {
    t.kv_heads / world * t.head_dim * 2
}

/// Bytes of the target part of a snapshot (one rank).
pub fn target_bytes(t: &TextCfg, world: usize) -> usize {
    let kw = t.kv_heads / world * t.head_dim;
    let nslide = t.layers - t.global_layers.len();
    nslide * 2 * t.window * kw * 2 + t.layers * (2 * 3 * kw + 2 * 3 * t.hidden) * 4
}

/// The copies of a snapshot at `mark` for a lane whose sliding layer `l` has a ring of `ring(l)` slots.
pub fn plan(t: &TextCfg, world: usize, ring: impl Fn(usize) -> usize, mark: usize) -> Vec<Op> {
    let kw = t.kv_heads / world * t.head_dim;
    let row = kv_row_bytes(t, world);
    let w = mark.min(t.window);
    let first = mark - w;
    let mut v = Vec::new();
    let mut off = 0;
    for l in 0..t.layers {
        if t.is_global(l) {
            continue;
        }
        let rg = ring(l);
        for part in [Part::RingK, Part::RingV] {
            let s0 = first % rg;
            let n0 = w.min(rg - s0);
            if n0 > 0 {
                v.push(Op { layer: l, part, snap: off, src: s0 * row, bytes: n0 * row });
            }
            if w > n0 {
                v.push(Op { layer: l, part, snap: off + n0 * row, src: 0, bytes: (w - n0) * row });
            }
            off += t.window * row;
        }
    }
    for l in 0..t.layers {
        for (part, c) in [(Part::ConvK, kw), (Part::ConvV, kw), (Part::ConvA, t.hidden), (Part::ConvM, t.hidden)] {
            v.push(Op { layer: l, part, snap: off, src: 0, bytes: 3 * c * 4 });
            off += 3 * c * 4;
        }
    }
    debug_assert_eq!(off, target_bytes(t, world));
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{InksConfig, SOURCE_CONFIG};

    #[test]
    fn layout_tiles_the_target_part() {
        let c = InksConfig::from_str(SOURCE_CONFIG).unwrap();
        let t = &c.text;
        for world in [1, 2] {
            let row = kv_row_bytes(t, world);
            let total = target_bytes(t, world);
            for (cap, ctx) in [(2048, 131072), (256, 131072), (2048, 1500)] {
                let ring = |l: usize| if t.is_global(l) { ctx } else { ctx.min(t.window + cap) };
                for mark in [0, 1, 2, 1023, 1024, 1025, 3071, 3072, 3073, 5000, 16039, 131071] {
                    if mark > ctx {
                        continue;
                    }
                    let ops = plan(t, world, ring, mark);
                    // inside the target part, in order, never overlapping
                    let mut end = 0;
                    for o in &ops {
                        assert!(o.snap >= end && o.snap + o.bytes <= total, "world {world} mark {mark}: {o:?}");
                        end = o.snap + o.bytes;
                        match o.part {
                            Part::RingK | Part::RingV => assert!(o.src + o.bytes <= ring(o.layer) * row, "{o:?}"),
                            _ => assert_eq!(o.src, 0),
                        }
                    }
                    // the last convolution state ends exactly at the end of the target part
                    assert_eq!(end, total, "world {world} cap {cap} ctx {ctx} mark {mark}");
                    // every sliding layer's K and V: exactly min(mark, window) rows
                    for l in (0..t.layers).filter(|&l| !t.is_global(l)) {
                        for p in [Part::RingK, Part::RingV] {
                            let rows: usize = ops.iter().filter(|o| o.layer == l && o.part == p).map(|o| o.bytes / row).sum();
                            assert_eq!(rows, mark.min(t.window), "layer {l} {p:?} mark {mark}");
                        }
                    }
                }
            }
        }
        // Small on two ranks: 40 sliding layers x K, V x 1024 rows x 4 kv heads x 128 x 2 B + 48 layers of conv states
        assert_eq!(target_bytes(t, 2), 40 * 2 * 1024 * 1024 + 48 * (6 * 512 + 6 * 4608) * 4);
    }
}
