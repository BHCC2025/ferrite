# fe-muse

Muse-Glimmer-1.5-30B (NVFP4) on Ferrite: the text model (src/engine.rs and src/engine/), the DFlash2 drafter
(src/dflash.rs). The vision encoder is fe-musev, the paged long-context attention fe-musea.

## Kernels added by musev: shared memory per block and GB10 notes

Shared memory a block = static + dynamic, the 1 KB the hardware reserves a block not counted (cuobjdump
--dump-resource-usage shows it inside SHARED). The ceiling is the opt-in limit a block: 101,376 B on both the
RTX PRO 4000 (sm_120) and GB10 / DGX Spark (sm_121, cuDeviceGetAttribute 97). Registers from the sm_120a build
(ptxas 13.3).

| Kernel | Source | Static B | Dynamic B (at most) | Block total B | Registers |
|---|---|---:|---:|---:|---:|
| muse_x_bf16 | k-muse smg.rs | 0 | 0 | 0 | 12 |
| muse_gemv4m | k-muse smg.rs | 36,864 | 0 | 36,864 | 96 |
| muse_gemv4ms | k-muse smg.rs | 36,864 | 33,792 (rows.div_ceil(8) * 8 * 528) | 70,656 | 80 |
| muse_gemv41x | k-muse smg.rs | 36,864 | 13,824 (G41X_XS) | 50,688 | 64 |
| muse_gemv44m | k-muse smg.rs | 32,768 | 0 | 32,768 | 115 |
| muse_gemv44ms | k-muse smg.rs | 32,768 | 18,432 (2 * rows.div_ceil(8) * 8 * 144) | 51,200 | 148 |
| muse_qkv_f4 | k-muse kvf4.rs | 0 | 0 | 0 | 30 |
| muse_attn_pf_f4 | k-muse kvf4.rs | 0 | 17,408 (2 * TILE_B) | 17,408 | 165 |
| muse_attn_dec_f4 | k-muse kvf4.rs | 0 | 69,632 (8 * TILE_B) | 69,632 | 165 |
| muse_pf416 | k-muse pfg.rs | 0 | 38,400 (PF416_SMEM) | 38,400 | 234 |
| muse_post_add_rms | k-muse fuse.rs | 32 | 0 | 32 | 40 |
| musea_attn | k-musea | 0 | 87,040 (ATTN_SMEM) | 87,040 | 179 |
| musea_attn_f4 | k-musea | 0 | 70,656 (ATTN_SMEM_F4) | 70,656 | 188 |
| musea_pre / musea_combine / musea_rcp_table | k-musea | 0 | 0 | 0 | 48 / 56 / 10 |
| musev_flash | k-musev | 0 | 66,560 (FLASH_SMEM) | 66,560 | 130 |
| musev_gemm_bf16 | k-musev | 0 | 49,152 (gemm_smem) | 49,152 | 120 |
| musev_gemm_fp8 | k-musev | 0 | 45,440 | 45,440 | 128 |
| musev_gemm_fp4 | k-musev | 0 | 39,680 | 39,680 | 128 |
| musev_rope / rms / post / pos_ln / patchify / ln | k-musev | 0 | 0 | 0 | 20-40 |

None is over 101,376 B (the largest, musea_attn, leaves 14,336 B), so GB10 needs no smaller variant. Per SM both
chips have 102,400 B and 64K registers: occupancy is the same. muse_gemv4ms, muse_attn_dec_f4, musea_attn_f4 and
musea_attn fit one block an SM, muse_pf416 one too (234 registers; capping it at 128 spills and is 0.7x as fast).

Architecture features: nothing needs sm_120 alone. Nothing uses TMA, wgmma, tcgen05, clusters or setmaxnreg. Two
features need the family-specific `a` target, which fe-kbuild already uses (sm_120a here, sm_121a on a Spark;
ptxas 13.0 assembles both):
- `mma.sync.aligned.kind::mxf4nvf4.block_scale` (m16n8k64 NVFP4): muse_gemv44 and smg.rs muse_gemv44m / 44ms.
- `cvt.rn.f16x2.e2m1x2` / `cvt.rn.satfinite.e2m1x2.f32` (NVFP4 codes): kvf4.rs, pfg.rs, musea_attn_f4,
  musev_gemm_fp4. `cvt.rn.f16x2.e4m3x2` (the e4m3 block scales, sm_89 and later): the same kernels and the FP8 GEMM.
- cp.async (4 and 16 B), ldmatrix and mma.sync m16n8k16 bf16 elsewhere (sm_80 and later).

Spark caveat: the Sparks assemble with ptxas 13.0, which has dropped the high half of some 64-bit addresses (a
uniform ULEA with no ULEA.HI.X; CUDA error 700 at the first launch). muse_pf416 forms its offsets in 32 bits and
widens them once (the form known to be safe); the other kernels have not been checked for the pattern. Run the
ULEA scanner on the sm_121a cubins, and a bitwise run against the RTX PRO 4000 output, before trusting them on a Spark.
