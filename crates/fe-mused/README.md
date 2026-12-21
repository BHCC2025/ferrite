# fe-mused: DFlash-2 drafter for Muse Glimmer 1.5

A self-contained GPU implementation of the Muse-Glimmer-1.5-30B-NVFP4-assistant drafter, with kernels in `kernels/k-mused`.

## The drafter

- Size: 5 layers, hidden 6656, 32 q / 8 kv heads of 128, FFN 19968, all sliding window 2048, non-causal inside a block.
- Blocks: 16 tokens, mask token 201818. Each step drafts 15 greedy tokens.
- Unary logits: the target's `lm_head`, raw (no output multiplier, no softcap).
- Candidate selector: rank 256, top 16, a greedy walk over the predecessor and successor codebooks.
- Input embedding: the target's `embed_tokens`, raw (no embed norm).

## Target taps

The taps are the residual stream at the input of target layers 1, 13, 25, 37 and 49. In museref terms that is the output of layers 0, 12, 24, 36 and 48. Each is bf16 [rows][6656], concatenated in that order into [rows][33280].

## Semantics

These follow SGLang `models/dflash.py`, `models/muse_glimmer.py` and `speculative/dflash_utils.py`.

- Context: K/V per layer are `k = rope(k_norm(k_proj(hc)))` and `v = v_proj(hc)`, where `hc = hidden_norm(fc(taps))`. There is no conv and no input norm on this path.
- Layer: `h = norm(x)` and `proj = kernel_projection(h)`, then:
  - `x += conv1(attn(conv0(h)))`
  - then the same for the MLP with `mlp_conv`.
- Conv: grouped dynamic two-tap: `y[t] = (base[side][0] + d[0][g]) x[t] + (t % 16 >= 1) (base[side][1] + d[1][g]) x[t-1]`, with groups of 16 channels.
- Loop:
  - Draft the block `[last token, mask x15]` at position P.
  - The target verifies `[anchor, d1..d15]`.
  - With k accepted, absorb the taps of rows anchor..dk (k+1 rows).
  - The next anchor is the bonus token at P+k+1.

## API

- `OwnedHead::load(target_dir)` loads the target's embed and lm_head, or a target can hand over its own as a `TargetHead`.
- `Drafter::load(drafter_dir, head, slots)`, up to 4 slots.
- `absorb(s, slot, feats, ld, rows, pos0)` is the eager prompt prefill. Only the last 2047 positions matter.
- `plan(s, &[Req])` uploads the per-step tables. Each `Req` is slot, row0, n_acc, pos0 and anchor.
- `step(s, feats, ld)` absorbs each request's accepted rows, then drafts its block. It only launches kernels, so it can be captured into a CUDA graph (one graph per request count).
- `draft_ids()` returns the device [requests][15] u32 draft ids. `read_drafts(s, n)` copies them to the host.
- `debug` is for checks only. When set (eager), `step` copies the residual after the embedding and after each layer, the layer-0 sub-stages, and the final normed hidden.

## Check (`mused-check`, card 2)

The oracle is `ref/mused_sim.py`, run with fe-mused's numerics on target taps that `ref/dtap_conv.py` converted from the museref dumps. Results for code, prose and agent, 17 rounds:

| Setup | Draft ids = oracle | KL mean | KL max | Top-16 overlap |
|---|---|---|---|---|
| 1 slot | 246/255 | 5.9e-5 | 2.6e-3 | 0.996 |
| 4 slots, graphs | 276/285 | 5.2e-5 | 2.6e-3 | 0.996 |

- The 4-slot graph run's drafts are identical to the 1-slot run.
- Accepted per round equals the oracle in every round.
- The id differences are near-tie selector walks. The oracle itself flips the same rows when its bf16 input rounding is removed (`ref/mused_sens.py`: KL 4.5e-5 to 8.4e-5).

Step time (absorb 16 rows, then draft one block per request):

| Requests | Time |
|---|---|
| 1 | 12.2 ms |
| 2 | 17.0 ms |
| 3 | 28.4 ms |
| 4 | 33.1 ms |

The NVFP4 linears (q4f_gemv_f4) run at about 200-240 GB/s on the RTX PRO 4000, against 554 GB/s for a device copy; they take about 80% of the step. `mused_gemv4` is a port of k-muse's muse_gemv416 for up to 64 rows (`MUSED_OWN_GEMV=1`). It is slower today, because the x loads are latency-bound. `mused-check DRAFTER TARGET --probe` times both kernels.

## Run

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 mused-check DRAFTER_DIR TARGET_DIR ORACLE_DIR code,prose,agent [--bench]
```

Environment switches:
- `MUSED_VERBOSE=1` prints the KL of each round and row.
- `MUSED_DUMP=dir` writes the GPU logits and the stage captures of rounds 0..2. Compare them with `ref/mused_stage.py` (per layer) and `ref/mused_stage0.py` (layer-0 sub-stages).
