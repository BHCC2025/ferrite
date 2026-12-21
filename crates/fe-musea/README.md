# fe-musea: Muse Glimmer 1.5 text attention on Ferrite

One attention layer of the Muse Glimmer 1.5 text model, between the q / k / v / gate projections and o_proj, with
the bf16 KV cache. Kernels: `kernels/k-musea`. The API is below.

```rust
let at = fe_musea::Attn::new(n_slots, max_ctx, max_chunk, max_rows)?;   // KV for every layer; zeroed
at.plan(&stream, &[Seq { slot, pos0, t }, ...])?;                      // once per step, rows in this order
for layer in 0..52 {
    // q = h Wq, k = h Wk, v = h Wv, gate = h Wg  (bf16, any row strides; one fused buffer works)
    at.attend(&stream, layer, &Io { q, ldq, k, ldk, v, ldv, gate, ldg, out, ldo })?;
    // o_proj(out)
}
```

## What one call does (museref.py `attn()`, i.e. HF transformers)
1. Per row and head: weightless RMSNorm over the 128 dims, `x * (mean(x^2) + 1e-5)^-0.5` in f32, rounded to bf16,
   on q and k; q then `* 3.87` (bf16, as HF; the softmax scale stays 1/sqrt(128)).
2. Sliding layers (`layer % 4 != 3`): NEOX RoPE, theta 5e5, with HF's bf16 cos / sin and bf16 ops
   (`bf16(bf16(x cos) + bf16(rotate_half(x) sin))`); inv_freq is bit-identical to torch's. Global layers 3, 7, ..., 51:
   no RoPE.
3. k and v go to the layer's cache at their positions; then each query row attends causally: sliding layers see
   keys `pos - 2048 < j <= pos` (2048 keys, itself included), global layers `j <= pos`.
4. `softmax(q.k / sqrt(128)) V` in f32 (bf16 tensor cores with f32 accumulation; the probabilities enter P.V as an
   exact bf16 hi + lo pair), rounded to bf16, times `bf16(sigmoid(gate))`, rounded to bf16: the o_proj input.

## KV cache
- bf16, per layer `[slot][k | v][2 heads][cap][128]`. Global layers: cap = max_ctx (rounded up to 64), position p at
  p. Sliding layers: a ring of 2048 + max_chunk positions (rounded up to 64), position p at p % cap. Rows are written
  before they attend, so the ring keeps the full window of a chunk's first row, and a rejected verify block of up to
  max_chunk rows never overwrites a key a later query still needs.
- `Attn::kv_bytes(n_slots, max_ctx, max_chunk)`: 1 slot at 262144 positions with max_chunk 2048 is 3.65 GB
  (13 global layers x 1 KB a position, plus the 39 rings).
- NVFP4 global KV (`MUSEA_GLOBAL_KV=nvfp4`, or `Attn::with_kv(.., GlobalKv::Nvfp4)`): the 13 global layers store
  e2m1 with one e4m3 scale per 16 dims of a head row and unit global scale (the model card's QAT recipe; SWA rings
  stay bf16). Per global layer `[slot][k | v][2 heads][cap][64 bytes]` then the scales `[...][cap][8 bytes]`: 72
  bytes a row instead of 256. Quantized as flashinfer's `nvfp4_kv_quant` (the kernel SGLang's NVFP4 KV cache uses on
  SM100 / SM120) with global scale 1: amax of 16, sf = e4m3_rn_satfinite(amax * rcp.approx(6)), q =
  e2m1_rn_satfinite(x * rcp.approx(sf)) (0 if sf = 0). K after the qk norm (global layers have no RoPE), V as
  projected. The attention kernel stages the packed tiles with cp.async and dequantizes them with
  `cvt.rn.f16x2.e2m1x2` x scale, exactly, into f16 tiles; q, K, V and P are f16 on these layers (exact for the
  bf16 q, finer for P).
- KV bytes per slot (`kv_bytes_with`):

  | positions | max_chunk | bf16 global | NVFP4 global |
  |---|---|---|---|
  | 262144 | 2048 | 3653 MB | 1145 MB |
  | 262144 | 512 | 3592 MB | 1084 MB |
  | 131072 | 512 | 1847 MB | 593 MB |

  The rings (39 x (2048 + max_chunk) positions x 1 KB) are the rest: 205 MB at max_chunk 2048, 144 MB at 512.
- Prompt cache: a step may start at any pos0 as long as the slot's cache holds positions < pos0 (written by
  earlier steps of that slot). A slot is reused by starting at pos0 = 0; old keys past the new positions are never
  visible (causal mask), so nothing needs clearing.

## Steps
- `plan` takes the step's sequences (distinct slots; t <= max_chunk each, sum <= max_rows): prefill chunks, 1-row
  decode, 1..16-row verify blocks, mixed. Work is cut into 4-token blocks (4 tokens x the 16 query heads of a KV head
  = 64 rows a CTA). When there are too few blocks to fill the GPU (decode, verify), the keys are split into parts
  and merged by a second kernel.
- `plan` uploads a small table with a stream-ordered copy into a fixed device buffer: call it outside graph capture.
  `attend` only launches kernels (2, or 3 with split keys), reading the table.
- CUDA graphs: use `plan_fixed` instead of `plan`. Its launches (count, grids, table offsets) depend only on the
  step's shape: the number of sequences and each one's row count t, in order. Slots and positions may change
  freely. The number of key parts a block is fixed for the shape (about 2 x SMs CTAs in all, at most 256 a block);
  parts past a sequence's keys are empty and skipped by the merge. Capture one graph per shape (e.g. [1], [1,1,1,1],
  [16], [16,16,16,16]) after a `plan_fixed` of that shape; before each replay call `plan_fixed` on the same stream
  with the new sequences (same shape), then launch. `plan_fixed` returns the shape, usable as the graph key. Mixing
  `plan` and `plan_fixed` steps is fine; only a graph's replays need `plan_fixed`.

## Check (musea-check, against the CPU oracle)
`musea_ref.py` (`MUSE_REF_DIR`: the folder of the model's reference implementation `museref.py`, which is not part
of this repository) runs museref.py's layers 0..3 on `prompts/long_4k` (3776 tokens) and dumps
layer 0 (sliding) and layer 3 (global): the raw projections, q / k after norm + RoPE, and the attention output.
`musea-check DUMP_DIR` feeds the projections through fe-musea in four step patterns (512-row prefill chunks; 384-row
chunks then decode then 16-row verify blocks with a rejected draft written first each time; two slots in one step;
four 1-row streams) and compares every output row with the oracle.

| layer | rows bit-identical | rows' elements > 1 bf16 step off | worst row cosine |
|---|---|---|---|
| 0 sliding | 99.92% | 0.015% | 0.9999965 |
| 3 global | 99.83% | 0.029% | 0.9999915 |

| graph replays (shapes [1] [1x4] [16] [16x4], 32 replays at moved positions and slots), layer 0 | 99.94% | 0.011% | 0.9999998 |
| graph replays, layer 3 | 99.92% | 0.015% | 0.9999966 |

The rest differ by 1-2 bf16 steps from the oracle's f32 summation order (f64 recomputation lands between the two
on the worst elements). q after norm + RoPE: 99.999% bit-identical, at most 2 steps.

### NVFP4 global KV
`musea_fq.py` applies the same fake-quant to the oracle's K / V (with the GPU's own rcp.approx values for the 256
e4m3 codes, from `musea-check --rcp-table`), reruns the attention and runs the rest of the layer (o_proj, norms,
MLP, residual) for both. Layer 3, 3776 positions; "layer end" = the residual after the MLP:

| comparison | attention out, worst / mean row cos | layer end, worst / mean row cos |
|---|---|---|
| GPU NVFP4 vs NVFP4 oracle | 0.999995 / 1.0000000 | 0.999658 / 0.9999978 |
| GPU NVFP4 vs bf16 oracle | 0.985148 / 0.9990904 | 0.998027 / 0.9998143 |
| NVFP4 oracle vs bf16 oracle | 0.985148 / 0.9990904 | 0.998027 / 0.9998140 |
| GPU bf16 vs bf16 oracle | 0.999991 / 1.0000000 | 0.999913 / 0.9999980 |

GPU NVFP4 vs the NVFP4 oracle at the attention output: 99.83% of rows bit-identical in the musea-check patterns
(the same as bf16 mode), so the quantized codes and scales match. The fake-quant itself: K and V relative rms error
0.094 / 0.092. The layer-end worst row against its own oracle (0.99966) is the MLP's NVFP4 activation quant
amplifying 1-step attention differences; it is 0.99991 in bf16 mode by the same route.

## Speed (one RTX PRO 4000, musea-bench, microseconds per layer)
| step | sliding | global |
|---|---|---|
| prefill 2048 rows at pos 2048 | 1213 | 1655 |
| prefill 2048 rows at pos 32768 | 1435 | 17402 |
| decode 1 row at pos 2048 | 29 | 27 |
| decode 1 row at pos 32768 | 29 | 113 |
| decode 4 streams at pos 63488 | 32 | 518 |
| verify 16 rows at pos 32768 | 56 | 202 |
| verify 4 x 16 rows at pos 32768 | 70 | 631 |

Global layer, NVFP4 KV (and through a `plan_fixed` graph):

| step | bf16 KV | NVFP4 KV | NVFP4, graph replay |
|---|---|---|---|
| prefill 2048 rows at pos 2048 | 1655 | 1871 | 1874 |
| prefill 2048 rows at pos 63488 | 32985 | 35401 | 35640 |
| decode 1 row at pos 2048 | 28 | 30 | 63 |
| decode 1 row at pos 63488 | 198 | 168 | 170 |
| decode 4 streams at pos 2048 | 31 | 34 | 43 |
| decode 4 streams at pos 63488 | 518 | 361 | 396 |
| verify 16 rows at pos 63488 | 368 | 398 | 434 |
| verify 4 x 16 rows at pos 63488 | 1195 | 1287 | 1417 |

The graph rows include the merge of the fixed part count; at short contexts one decode row splits 2048 keys into
about 70 parts (the plan would use 8), so a 1-row graph costs some 30 us more there. bf16-mode graph replays cost
the same over `plan`.
