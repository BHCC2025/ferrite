# fe-moe

DeepSeek-V4.1's MoE on EXL3 experts (384 routed, top 6, plus one shared expert; DSpark: 128, top 3), and
Inkling-2-Small's (384 routed, top 8, no shared expert, one EXL3 width per expert; see "Mixed widths" below): one
`MoeLayer` per layer and rank, with the experts packed into one device buffer per projection. Kernels:
`kernels/k-moe`, which compiles k-exl3's `body.rs` / `util.rs` (`#[path]`), so each expert's GEMV is fe-exl3's.

Credits: the expert plans (gate / up 4 K splits x 4 warps, down 1 x 4) are TensorFold's grouped-expert settings, and the
trellis decode is exllamav3's EXL3 format through k-exl3 (see NOTICE and CREDITS.md).

```rust
let mut layer = MoeLayer::new(MoeShape { experts: 384, topk: 6, dims: 5120, width: 1152, bits: 3, act: Act::Clamp(10.0) })?;
layer.set_expert(e, &w1, &w3, &w2)?;           // this rank's slices (fe_exl3::tp::dsv41_split), any order
layer.set_shared(&w1, &w3, &w2)?;
let ws = MoeWorkspace::new(&layer, 64)?;       // decode / verify windows (one per stream; same-shape layers share it)
layer.forward(&kern, &s, x, Dtype::Bf16, 5120, ids, wts, out, rows, &ws)?;        // 1..=170 rows
let pws = MoePromptWorkspace::new(&layer, 4096)?;
layer.forward_prompt(&kern, &s, x, Dtype::Bf16, 5120, ids, wts, out, rows, &pws)?;  // prompt passes
```

`out[r]` (f32 [rows][5120]) is this rank's partial of `sum_s wts[r][s] * expert_ids[r][s](x[r]) + shared(x[r])`.
The sum runs over the routed slots in slot order; ids outside 0..experts are skipped. Every expert runs gate / up
(f32), then `silu(min(g, limit)) * clamp(u, -limit, limit)`, then down. Sum the ranks' partials with
`fe_fabric::Fabric::reduce_f32`. No host sync; graph-capturable.

## Paths

- **Grouped** (`forward`, default): 4 launches.
  - `moe_route`: one block lists the window's distinct experts ("places") and each (row, slot)'s position.
  - `moe_rot`: rotates the gate / up inputs.
  - `moe_gu`: gate / up as v8 g1 chains over a place's members, with the SwiGLU and down's rotation in the epilogue
    of the program that completes a 128-column block. That program also publishes the place's ready flag.
  - `moe_dn`: down, plus the combine done by the program that completes a (row, 128 columns).
  - Launch overlap (PDL): gate / up and down read the route and stream their first weight steps before they wait.
    Down waits only for its own place's ready flag (`FE_MOE_READY=0`: for the whole gate / up grid).
  - Each expert is read once a window. Each expert output has the bits of `fe_exl3::Linear::forward` with the same
    plan, and every row's bits are independent of the window.
- **Per item** (`FE_MOE_PATH=item`, D0): 7 launches, every (row, slot) its own 1-row GEMVs. It gives the same bits
  as the grouped path.
- **Prompt** (`forward_prompt`): route by counting, then tensor-core GEMMs with the trellis decoded straight into B
  fragments. The sums run in a different order (fp32 tolerance: max/rms ~1e-3 against the grouped path).
  - `split` (default): k-exl3's prompt tile (`ptile.rs`) on 128-row tiles, one matrix a block (`moe_pmm`), then the
    SwiGLU in its own launch (`moe_pact`).
  - `fused` (`FE_MOE_PROMPT=fused`): 64-row tiles with gate and up in one block and the SwiGLU in the epilogue
    (`moe_pgu` / `moe_pdn`, launch-bounded to two blocks a SM).
  - `FE_MOE_PROMPT_BF16=1`: slot outputs stored in bf16 (the oracle's rounding of an expert output). It saves ~8%,
    at bf16 noise in the sum (max/rms 4.7e-2, rms 1.6e-3).

Plans: gate / up 4 K splits x 4 warps, down 1 x 4, TensorFold's grouped-expert settings (FE_MOE_GU / FE_MOE_D override). fe-exl3's DS_TUNED entries for the
expert shapes are the same plans.

## Checks and speed (moe-check, one TP2 rank, real experts of the pack)

`moe-check <model> <layer> <experts> <rank>/<world> <rows> <iters> [prompt rows]`:
1. each expert output vs `Linear::forward` (bitwise);
2. grouped == per item (bitwise);
3. vs an f64 reference (max/rms 1.8e-3, rms 3.4e-4: fp16 rotated inputs);
4. row invariance 1..64 and determinism;
5. timing; the prompt path vs the grouped path.

Layer 3 (3-bit), all 384 experts, rank 0 of 2, random routing, GB/s of the distinct expert bytes read:

| rows | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| grouped ms | 0.242 | 0.429 | 0.755 | 1.399 | 2.595 | 4.646 | 7.562 |
| GB/s | 210 | 211 | 222 | 224 | 223 | 222 | 217 |

The stream roof measured on GB10 is ~239 GB/s. DSpark blocks (128 experts, top 3, 4-bit, shared 6-bit, TP2 rank): 1 row
0.185 ms (215 GB/s), 64 rows 4.22 ms (211). Prompt path at 4096 rows x 384 experts (f32 slot outputs): split 34.6 ms, fused 38.7 ms. Ready flags at 1 row: 0.250 ->
0.240 ms.

`forward_rows(.., ws, Some(&prompt_ws))` takes the grouped path for up to `fe_exl3::linear::Linear::prompt_rows()` rows
(FE_PROMPT_ROWS, default 64: verify windows keep their 1-row bits) and the prompt path above; `Linear::forward_rows` does
the same for the dense linears.

## Mixed widths (Inkling-2-Small, E255 pack)

```rust
let widths: Vec<ExpertWidth> = ..;   // per expert: gate / up b2 and down's (b2 = 2 K = trellis shape[2] / 8; fe_moe::b2_of)
let shape = MoeShape { experts: 384, topk: 8, dims: 4608, width: 1152, bits: 0, act: Act::INKLING };
let mut layer = MoeLayer::new_mixed(shape, &widths)?;   // no shared expert
layer.set_expert(e, &gate, &up, &down)?;                // this rank's slices (fe_exl3::tp::inkling_small_split)
layer.forward(&kern, &s, x, Dtype::Bf16, 4608, ids, wts, out, rows, &ws)?;   // wts carry route_scale 8
```

- Each projection of every expert is packed back to back at its own word offset; a table `[experts][4]` (gate / up
  offset, gate / up b2, down offset, down b2) goes to the kernels.
- `moe_gu_mix` / `moe_dn_mix`: the grouped launches above with each place running the body of its own width
  (k-moe `width.rs`: `by_width!` dispatches the place's width code to the `g1_rows` body monomorphized for it), so an
  expert's output has the bits of its `Linear::forward`, whatever the other experts' widths. `moe_route_ns`: the route
  without a shared place; a row without a valid slot is written as zeros.
- `moe_gemv_mix` / `moe_act_x`: the per-item path (FE_MOE_PATH=item), the same bits.
- `Act::INKLING` = HF `Inkling2SoftcappedSwiGLU`: `(4 tanh(g / 4) * sigmoid(g)) * 25 tanh(u / 25)` in f32 with k-ink's
  `tanh_det` / `exp_det`, no bf16 rounding before down's rotation. The route_scale (8) is in the routing weights, as HF
  applies it in the router. The DeepSeek forms keep `Act::Clamp` only.
- Width codes handled: `MIX_B2` = b2 3..8 (K 1.5 to 4.0, the E255 range); each maps to k-exl3's own width code (K, or
  10 K for the half widths: 15 / 25 / 35) in k-moe `width.rs`.
- moe-check runs on the E255 pack (`model.llm.unembed_q` present): top 8, routing weights summing to 8, experts picked
  among those whose widths are handled (FE_MOE_CHECK_B2, FE_MOE_CHECK_FIRST).
