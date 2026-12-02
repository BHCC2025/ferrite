//! Tuned decode-GEMV plans for GB10 (48 SMs), from `exl3-tune` on the Qwen3.8-27B EXL3 3.0 mix
//! (L2-cold weights, PDL launches, L1-allocating trellis loads, rows 1 + 0.25 x rows 16, median of 5 runs for the 8 best; 2026-11-03).
//! Keyed by (k, n, bits); other shapes use `linear::plan`.
//! Comments: measured us at rows 1 / 16. The v1 winners were moved to v9 (gemv8 + two-step prefetch, equal at
//! rows <= 16 within noise) so that rows 17..64 use the 32-row-pass kernel instead of 16-row passes.
use crate::linear::Plan;

pub const TUNED: &[((u32, u32, u32), Plan)] = &[
    ((5120, 1024, 3), Plan { sk: 10, wk: 8, ver: 8, occ: 2 }), // 13.0 / 15.6 us
    ((5120, 1024, 4), Plan { sk: 5, wk: 8, ver: 9, occ: 0 }), // 15.2 / 16.7 us
    ((5120, 6144, 2), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 39.2 / 42.6 us
    ((5120, 6144, 3), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 54.8 / 57.2 us
    ((5120, 10240, 2), Plan { sk: 1, wk: 8, ver: 8, occ: 2 }), // 63.9 / 69.2 us
    ((5120, 10240, 3), Plan { sk: 1, wk: 8, ver: 8, occ: 2 }), // 91.2 / 94.7 us
    ((5120, 12288, 3), Plan { sk: 1, wk: 8, ver: 8, occ: 2 }), // 104.6 / 109.5 us
    ((5120, 12288, 4), Plan { sk: 1, wk: 8, ver: 8, occ: 2 }), // 131.9 / 150.4 us
    ((5120, 17408, 2), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 101.9 / 117.1 us
    ((5120, 17408, 3), Plan { sk: 1, wk: 4, ver: 9, occ: 0 }), // 154.1 / 160.9 us
    ((5120, 17408, 4), Plan { sk: 1, wk: 4, ver: 9, occ: 0 }), // 194.0 / 202.5 us
    ((5120, 248320, 5), Plan { sk: 1, wk: 8, ver: 9, occ: 0 }), // 3397.9 / 3474.8 us
    ((6144, 5120, 3), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 55.2 / 57.5 us
    ((6144, 5120, 4), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 68.5 / 72.1 us
    ((10240, 5120, 4), Plan { sk: 10, wk: 4, ver: 9, occ: 0 }), // 112.1 / 126.7 us
    ((17408, 5120, 2), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 103.1 / 114.9 us
    ((17408, 5120, 3), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 151.1 / 162.7 us
    ((17408, 5120, 4), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 188.1 / 210.4 us
    // TP2 slices (exl3-tune with FE_TUNE_TP2=1): halves of n, or of k for o_proj / out_proj / down_proj
    ((3072, 5120, 3), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 29.1 / 31.4 us
    ((3072, 5120, 4), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 34.6 / 37.5 us
    ((5120, 512, 3), Plan { sk: 10, wk: 8, ver: 8, occ: 2 }), // 7.5 / 9.7 us
    ((5120, 512, 4), Plan { sk: 10, wk: 8, ver: 8, occ: 2 }), // 9.0 / 11.4 us
    ((5120, 3072, 2), Plan { sk: 4, wk: 8, ver: 8, occ: 2 }), // 21.9 / 25.5 us
    ((5120, 3072, 3), Plan { sk: 4, wk: 8, ver: 8, occ: 2 }), // 29.2 / 31.6 us
    ((5120, 5120, 2), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 34.7 / 37.7 us
    ((5120, 5120, 3), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 45.9 / 48.2 us
    ((5120, 5120, 4), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 58.5 / 62.2 us
    ((5120, 6144, 4), Plan { sk: 4, wk: 8, ver: 8, occ: 2 }), // 66.7 / 73.4 us
    ((5120, 8704, 2), Plan { sk: 5, wk: 4, ver: 8, occ: 4 }), // 54.5 / 67.8 us
    ((5120, 8704, 3), Plan { sk: 5, wk: 4, ver: 8, occ: 0 }), // 76.1 / 83.0 us
    ((5120, 8704, 4), Plan { sk: 5, wk: 4, ver: 8, occ: 0 }), // 95.4 / 109.4 us
    ((5120, 124160, 5), Plan { sk: 1, wk: 8, ver: 9, occ: 0 }), // 1701.5 / 1762.6 us
    ((8704, 5120, 2), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 54.8 / 59.0 us
    ((8704, 5120, 3), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 76.7 / 80.7 us
    ((8704, 5120, 4), Plan { sk: 4, wk: 8, ver: 8, occ: 2 }), // 93.4 / 103.8 us
];

/// Tuned plans for the RTX 5080 (84 SMs, sm_120), from `exl3-tune` on the same quant (rows 1 + 0.25 x rows 16, median
/// of 5 runs for the 8 best; 2026-11-10). Count-weighted sum over the model's linears: 13.7 ms at 1 row, 16.0 ms at
/// 16 rows (the default rule: 19.1 / 20.6). The v1 winners (5120 x 6144) are listed as v9 with the same splits, as
/// above.
pub const TUNED_RTX5080: &[((u32, u32, u32), Plan)] = &[
    ((5120, 1024, 3), Plan { sk: 10, wk: 8, ver: 8, occ: 2 }), // 5.5 / 7.6 us
    ((5120, 1024, 4), Plan { sk: 10, wk: 8, ver: 8, occ: 2 }), // 5.8 / 8.5 us
    ((5120, 6144, 2), Plan { sk: 5, wk: 4, ver: 9, occ: 0 }), // 17.2 / 20.1 us (v1)
    ((5120, 6144, 3), Plan { sk: 5, wk: 4, ver: 9, occ: 0 }), // 19.8 / 22.6 us (v1)
    ((5120, 10240, 2), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 20.9 / 27.4 us
    ((5120, 10240, 3), Plan { sk: 2, wk: 8, ver: 8, occ: 2 }), // 26.3 / 29.8 us
    ((5120, 12288, 3), Plan { sk: 20, wk: 4, ver: 8, occ: 4 }), // 33.2 / 47.4 us
    ((5120, 12288, 4), Plan { sk: 10, wk: 4, ver: 8, occ: 4 }), // 41.1 / 48.9 us
    ((5120, 17408, 2), Plan { sk: 4, wk: 4, ver: 8, occ: 4 }), // 36.8 / 48.0 us
    ((5120, 17408, 3), Plan { sk: 1, wk: 8, ver: 8, occ: 2 }), // 44.3 / 51.4 us
    ((5120, 17408, 4), Plan { sk: 1, wk: 8, ver: 8, occ: 2 }), // 54.4 / 59.5 us
    ((5120, 248320, 5), Plan { sk: 1, wk: 4, ver: 9, occ: 0 }), // 883.4 / 946.4 us
    ((6144, 5120, 3), Plan { sk: 4, wk: 8, ver: 8, occ: 2 }), // 17.2 / 20.7 us
    ((6144, 5120, 4), Plan { sk: 4, wk: 8, ver: 8, occ: 2 }), // 20.0 / 23.4 us
    ((10240, 5120, 4), Plan { sk: 4, wk: 8, ver: 8, occ: 2 }), // 32.4 / 35.7 us
    ((17408, 5120, 2), Plan { sk: 4, wk: 8, ver: 9, occ: 2 }), // 32.7 / 46.7 us
    ((17408, 5120, 3), Plan { sk: 4, wk: 8, ver: 9, occ: 2 }), // 43.1 / 49.5 us
    ((17408, 5120, 4), Plan { sk: 4, wk: 8, ver: 8, occ: 2 }), // 53.8 / 58.2 us
];

/// Tuned plans for the RTX 5060 Ti (36 SMs, sm_120), from `exl3-tune` on the same quant (rows 1 + 0.25 x rows 16, median
/// of 5 runs for the 8 best; 2026-11-11). Count-weighted sum over the model's linears: 27.4 ms at 1 row, 32.6 ms at
/// 16 rows (GB10's table on this card: 31.0 / 38.4). The v1 winner (17408 x 5120, 4 bits) is listed as v9 with the
/// same splits, as above.
pub const TUNED_RTX5060TI: &[((u32, u32, u32), Plan)] = &[
    ((5120, 1024, 3), Plan { sk: 8, wk: 8, ver: 8, occ: 2 }), // 9.0 / 12.1 us
    ((5120, 1024, 4), Plan { sk: 4, wk: 8, ver: 9, occ: 0 }), // 9.8 / 12.7 us
    ((5120, 6144, 2), Plan { sk: 5, wk: 4, ver: 8, occ: 4 }), // 28.5 / 37.8 us
    ((5120, 6144, 3), Plan { sk: 20, wk: 4, ver: 8, occ: 4 }), // 34.0 / 49.0 us
    ((5120, 10240, 2), Plan { sk: 10, wk: 4, ver: 8, occ: 4 }), // 43.5 / 59.1 us
    ((5120, 10240, 3), Plan { sk: 5, wk: 4, ver: 8, occ: 0 }), // 55.0 / 65.1 us
    ((5120, 12288, 3), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }), // 65.5 / 73.4 us
    ((5120, 12288, 4), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }), // 81.1 / 88.0 us
    ((5120, 17408, 2), Plan { sk: 1, wk: 4, ver: 8, occ: 4 }), // 70.0 / 94.0 us
    ((5120, 17408, 3), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }), // 85.9 / 96.8 us
    ((5120, 17408, 4), Plan { sk: 1, wk: 8, ver: 8, occ: 2 }), // 109.8 / 116.2 us
    ((5120, 248320, 5), Plan { sk: 1, wk: 8, ver: 8, occ: 2 }), // 1881.6 / 1973.7 us
    ((6144, 5120, 3), Plan { sk: 8, wk: 4, ver: 8, occ: 4 }), // 37.1 / 45.6 us
    ((6144, 5120, 4), Plan { sk: 8, wk: 4, ver: 8, occ: 4 }), // 43.5 / 51.0 us
    ((10240, 5120, 4), Plan { sk: 5, wk: 8, ver: 8, occ: 2 }), // 67.1 / 75.2 us
    ((17408, 5120, 2), Plan { sk: 16, wk: 4, ver: 8, occ: 4 }), // 71.8 / 97.5 us
    ((17408, 5120, 3), Plan { sk: 8, wk: 8, ver: 8, occ: 2 }), // 92.0 / 114.0 us
    ((17408, 5120, 4), Plan { sk: 8, wk: 4, ver: 9, occ: 0 }), // 114.0 / 128.9 us (v1)
];

/// Tuned plans for the RTX PRO 4000 Blackwell (24 GB, 70 SMs, sm_120, 145 W), from `exl3-tune` on the same quant (rows 1 +
/// 0.25 x rows 16, median of 5 runs for the 8 best; 2026-11-19, the card at its power cap). Count-weighted sum over the
/// model's linears: 22.6 ms at 1 row, 25.9 ms at 16 rows (the default rule: 28.1 / 30.6).
pub const TUNED_RTXPRO4000: &[((u32, u32, u32), Plan)] = &[
    ((5120, 1024, 3), Plan { sk: 8, wk: 8, ver: 8, occ: 2 }), // 7.9 / 10.0 us
    ((5120, 1024, 4), Plan { sk: 8, wk: 8, ver: 9, occ: 0 }), // 8.0 / 10.9 us
    ((5120, 6144, 2), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }), // 24.3 / 28.1 us
    ((5120, 6144, 3), Plan { sk: 4, wk: 4, ver: 9, occ: 0 }), // 28.6 / 32.9 us
    ((5120, 10240, 2), Plan { sk: 5, wk: 4, ver: 8, occ: 0 }), // 38.7 / 47.6 us
    ((5120, 10240, 3), Plan { sk: 2, wk: 4, ver: 9, occ: 0 }), // 48.0 / 55.8 us
    ((5120, 12288, 3), Plan { sk: 2, wk: 4, ver: 9, occ: 0 }), // 55.0 / 60.1 us
    ((5120, 12288, 4), Plan { sk: 2, wk: 4, ver: 8, occ: 0 }), // 60.5 / 64.6 us
    ((5120, 17408, 2), Plan { sk: 1, wk: 8, ver: 8, occ: 2 }), // 58.4 / 69.8 us
    ((5120, 17408, 3), Plan { sk: 1, wk: 8, ver: 8, occ: 2 }), // 68.8 / 77.0 us
    ((5120, 17408, 4), Plan { sk: 1, wk: 8, ver: 8, occ: 2 }), // 83.6 / 92.9 us
    ((5120, 248320, 5), Plan { sk: 1, wk: 4, ver: 9, occ: 0 }), // 1474.9 / 1517.9 us
    ((6144, 5120, 3), Plan { sk: 4, wk: 4, ver: 9, occ: 0 }), // 31.5 / 37.6 us
    ((6144, 5120, 4), Plan { sk: 8, wk: 4, ver: 8, occ: 0 }), // 37.6 / 46.1 us
    ((10240, 5120, 4), Plan { sk: 5, wk: 4, ver: 8, occ: 0 }), // 53.2 / 57.9 us
    ((17408, 5120, 2), Plan { sk: 16, wk: 4, ver: 8, occ: 4 }), // 66.1 / 85.3 us
    ((17408, 5120, 3), Plan { sk: 8, wk: 8, ver: 8, occ: 2 }), // 78.4 / 92.2 us
    ((17408, 5120, 4), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }), // 89.7 / 101.3 us
];

/// DeepSeek-V4.1-Flash (LibertAI EXL3 2.9 bpw) shapes, TP1 and the TP2 rank slices, all v8 / v9
/// forms (17..64-row verify windows take one 24- to 48-row pass). The TP2 and replicated shapes are tuned; the experts'
/// entries are the MoE kernels' own plans (fe-moe), so a Linear over one expert gives the MoE path's bits. None of these
/// keys is a Qwen3.8-27B shape.
pub const DS_TUNED: &[((u32, u32, u32), Plan)] = &[
    // TP2 rank shapes and the replicated ones: exl3-tune (FE_TUNE_TP2=1 FE_TUNE_V8=1, rows 1 and 16 weighted equally,
    // one DGX Spark, 2026-11-09); us at rows 1 / 16, then the previous placeholder's
    ((512, 128, 8), Plan { sk: 1, wk: 8, ver: 9, occ: 0 }),       // indexer wk 3.8 / 5.3 us
    ((1280, 4096, 5), Plan { sk: 1, wk: 8, ver: 9, occ: 0 }),     // indexer wq_b 17.6 / 18.7 (18.3 / 20.5)
    ((1280, 16384, 5), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),    // wq_b 58.1 / 59.1 (60.5 / 63.1)
    ((1280, 16384, 6), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),    // wq_b (DSpark) 67.6 / 68.4
    ((3072, 25600, 4), Plan { sk: 1, wk: 8, ver: 8, occ: 0 }),    // Engram wkv (layer 14) 169.1 / 179.2
    ((3072, 25600, 5), Plan { sk: 1, wk: 8, ver: 9, occ: 0 }),    // Engram wkv (layer 1) 209.0 / 218.7
    ((4096, 1024, 5), Plan { sk: 4, wk: 8, ver: 9, occ: 0 }),     // wo_a group 15.0 / 16.5 (15.3 / 20.8)
    ((4096, 1024, 6), Plan { sk: 4, wk: 8, ver: 9, occ: 0 }),     // wo_a group (DSpark) 16.4 / 17.7
    ((4096, 5120, 5), Plan { sk: 8, wk: 4, ver: 8, occ: 0 }),     // wo_b 57.7 / 62.4 (kept)
    ((4096, 5120, 6), Plan { sk: 4, wk: 8, ver: 8, occ: 0 }),     // wo_b (DSpark) 66.5 / 72.3
    ((5120, 512, 5), Plan { sk: 10, wk: 8, ver: 8, occ: 0 }),     // wkv, compressor wkv / wgate 10.3 / 12.3 (12.8 / 17.3)
    ((5120, 512, 6), Plan { sk: 10, wk: 8, ver: 8, occ: 0 }),     // wkv (layer 0, DSpark) 10.6 / 12.7
    ((5120, 1280, 5), Plan { sk: 4, wk: 8, ver: 9, occ: 0 }),     // wq_a 20.8 / 21.9 (21.7 / 27.1)
    ((5120, 1280, 6), Plan { sk: 4, wk: 8, ver: 8, occ: 0 }),     // wq_a (layer 0, DSpark) 23.8 / 24.3
    ((5120, 64640, 6), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),    // head 1056.8 / 1087.5
    ((15360, 5120, 6), Plan { sk: 4, wk: 4, ver: 8, occ: 4 }),    // DSpark main_proj 236.4 / 256.1
    // TP1 shapes (one-node layer slices): TensorFold's rule with the v8 forms, untuned
    ((1280, 32768, 5), Plan { sk: 1, wk: 8, ver: 8, occ: 0 }),    // wq_b
    ((1280, 32768, 6), Plan { sk: 1, wk: 8, ver: 8, occ: 0 }),    // wq_b (DSpark)
    ((8192, 5120, 5), Plan { sk: 8, wk: 4, ver: 8, occ: 0 }),     // wo_b
    ((8192, 5120, 6), Plan { sk: 8, wk: 4, ver: 8, occ: 0 }),     // wo_b (DSpark)
    ((5120, 129280, 6), Plan { sk: 1, wk: 8, ver: 8, occ: 0 }),   // head
    ((6144, 25600, 4), Plan { sk: 1, wk: 8, ver: 8, occ: 0 }),    // Engram wkv (layer 14)
    ((6144, 25600, 5), Plan { sk: 1, wk: 8, ver: 8, occ: 0 }),    // Engram wkv (layer 1)
    // the experts: fe-moe's plans (gate / up 4 x 4, down 1 x 4; the MoE plan sweep keeps them: 8-warp and other splits
    // were slower inside the grouped launches), so a Linear over one expert gives the MoE path's bits
    ((5120, 2304, 2), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),     // expert w1 / w3, TP1
    ((5120, 2304, 3), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((5120, 2304, 4), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((5120, 2304, 5), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((5120, 2304, 6), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((2304, 5120, 2), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),     // expert w2, TP1
    ((2304, 5120, 3), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((2304, 5120, 4), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((2304, 5120, 5), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((2304, 5120, 6), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((5120, 1152, 2), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),     // expert w1 / w3, TP2 rank
    ((5120, 1152, 3), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((5120, 1152, 4), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((5120, 1152, 5), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((5120, 1152, 6), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((1152, 5120, 2), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),     // expert w2, TP2 rank
    ((1152, 5120, 3), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((1152, 5120, 4), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((1152, 5120, 5), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((1152, 5120, 6), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
];

/// Inkling-2-Small (E255 pack) expert shapes, TP1 and the TP2 rank slices: fe-moe's plans (gate / up 4 x 4, down
/// 1 x 4, v8), so a Linear over one expert gives the mixed-width MoE path's bits (moe-check leg 1). The pack's widths
/// 1.5 to 4 bits (width codes 15, 2, 25, 3, 35, 4).
pub const INKS_TUNED: &[((u32, u32, u32), Plan)] = &[
    ((4608, 2304, 15), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }), // expert gate / up, TP1
    ((4608, 2304, 2), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((4608, 2304, 25), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((4608, 2304, 3), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((4608, 2304, 35), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((4608, 2304, 4), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((2304, 4608, 15), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }), // expert down, TP1
    ((2304, 4608, 2), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((2304, 4608, 25), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((2304, 4608, 3), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((2304, 4608, 35), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((2304, 4608, 4), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((4608, 1152, 15), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }), // expert gate / up, TP2 rank
    ((4608, 1152, 2), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((4608, 1152, 25), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((4608, 1152, 3), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((4608, 1152, 35), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((4608, 1152, 4), Plan { sk: 4, wk: 4, ver: 8, occ: 0 }),
    ((1152, 4608, 15), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }), // expert down, TP2 rank
    ((1152, 4608, 2), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((1152, 4608, 25), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((1152, 4608, 3), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((1152, 4608, 35), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
    ((1152, 4608, 4), Plan { sk: 1, wk: 4, ver: 8, occ: 0 }),
];

/// The tuned plan of a shape on a device with `sm_count` SMs: the RTX 5080's table on 84 SMs, the RTX PRO 4000
/// Blackwell's on 70, the RTX 5060 Ti's on 36, else GB10's; then the DeepSeek-V4.1 shapes (DS_TUNED, GB10-tuned, no
/// key shared with a Qwen table).
pub fn tuned(k: u32, n: u32, bits: u32, sm_count: u32) -> Option<Plan> {
    let t = match sm_count {
        84 => TUNED_RTX5080,
        70 => TUNED_RTXPRO4000,
        36 => TUNED_RTX5060TI,
        _ => TUNED,
    };
    t.iter().chain(DS_TUNED).chain(INKS_TUNED).find(|(key, _)| *key == (k, n, bits)).map(|(_, p)| *p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ds_keys_are_not_qwen_keys() {
        for (key, _) in DS_TUNED.iter().chain(INKS_TUNED) {
            for t in [TUNED, TUNED_RTX5080, TUNED_RTXPRO4000, TUNED_RTX5060TI] {
                assert!(!t.iter().any(|(q, _)| q == key), "{key:?} is a Qwen shape");
            }
            let n = DS_TUNED.iter().chain(INKS_TUNED).filter(|(d, _)| d == key).count();
            assert_eq!(n, 1, "{key:?} twice");
        }
        // every plan divides its shape (Linear::from_view's check)
        for ((k, n, _), p) in TUNED.iter().chain(TUNED_RTX5080).chain(TUNED_RTXPRO4000).chain(TUNED_RTX5060TI).chain(DS_TUNED).chain(INKS_TUNED) {
            assert!(k % 128 == 0 && n % 128 == 0 && (k / 16) % (p.sk * p.wk) == 0, "{k}x{n} {p:?}");
        }
    }
}
