# fe-q4: Qwen4-35B-A3B (NVFP4) on one GB10

Engine crate for `RadixArk/Qwen4-35B-A3B-NVFP4`: 40 layers (3 Gated DeltaNet : 1 QSA sparse attention), 256 routed
NVFP4 experts top-8 + a shared expert, 4-stream hyper-connections, the PLE n-gram table at layer 1 and the BF16 MTP
layer (drafts). Kernels: `kernels/k-q4s` (this crate) and `kernels/k-q4f` (fast decode / prompt kernels, `fe-q4f`).

## Kinds

The kind picks the kernels, never the row count, so any chunking and any batch gives the same bits:

- prompt rows (`forward_pf`, `forward_ids` with prompt items): bf16 tensor-core GEMMs, grouped NVFP4 MoE, chunked
  GDN (chunks of 32 rows from a piece's first row, so prompt pieces start at multiples of 32 positions), tensor-core
  prompt attention (`attn_prompt`: dense rows on ptc, QSA-selected rows on attn_sel);
- generated rows (`forward`, `forward_v`, verify blocks): the fe-q4f GEMVs (tensor-core form for n >= 1024), device
  QSA top-k + attention, fused hc mix / combine.

## Numerics

Matches the reference (HF modeling_qwen4_moe op by op) at its bf16 rounding points:

- router logits rounded to bf16 before the softmax; ties at the top-8 cut go to the lower expert id; the 8 weights
  renormalised in f32 then rounded to bf16;
- hc path: Xn, down, silu, up, sigmoid, m * Xn and the stream mean in bf16; injection 2 bf16(sigmoid(bf16)); combine
  bf16(X + bf16(bf16(y) w)), so the 4 streams always hold bf16 values; PLE chain and its add; MoE output and the
  shared expert act;
- GDN gated norm: core output and z in bf16, bf16(x inv), bf16(w that), the gate product rounded;
- NVFP4 activation quant with the flashinfer formula (rcp.approx), expert gate / up rounded to bf16 before the act.

## Switches (env)

| switch | default | meaning |
|---|---|---|
| `Q4_HC_BF16` | 1 | prompt-kind hc / PLE / MoE-out at the reference bf16 points (0: f32) |
| `Q4F_HC_BF16` | 1 | the same for the decode kind (fe-q4f) |
| `Q4_GNORM_BF16` | 1 | GDN gated norm (out_proj input) at the reference bf16 points, both kinds |
| `Q4_GDN_BF16` | 0 | GDN in_proj outputs, conv out bf16(silu(bf16(y))) and beta at the reference bf16 points (`Q4_GDN_CONV_FORM` 1: bf16(silu(y))) |
| `Q4_RES_BF16` | 1 | the 4 hc streams stored as bf16 (same values, same bits; needs the fast kernels and `Q4F_HC_BF16`) |
| `Q4_ATTN_BF16` | 0 | QSA projections / norms / rope / output gating at the reference bf16 points (experimental, not better on KL) |
| `Q4_ROUTE_F32` | 0 | 1: route on f32 logits, f32 weights (A/B only) |
| `Q4_ROUTE_DEV` | 1 | prompt rows route on the device (`q4_route_pf`) |
| `Q4_QX_T` | 1 | token-major expert input quant for prompt rows (same bits) |
| `Q4_CONV_PAR` | 1 | prompt GDN conv with rows in parallel (same bits) |
| `Q4_HC_UPMIX` | 1 | fused hc down / up + mix kernels for prompt rows (same bits) |
| `Q4_DRAFT_VOCAB` | 32768 | MTP drafts score only the first N vocabulary rows (see below) |
| `Q4_DRAFT_TC_MIN_N` | unset | GEMV kind for MTP draft steps of 1-2 items |
| `Q4_PF_STREAMS` | 8 | side streams for the per-expert prompt GEMMs |
| `Q4_LAYERS` | all | load only the first n layers (partial tests; logits meaningless) |
| `Q4_RAW_RING` | 1 | raw indexer keys in a per-slot ring of (prompt piece + kpool) positions, not ctx (0: ctx positions); a snapshot keeps the open group's raw keys |
| `Q4_SCORE_ROWS` | 256 | indexer scores in pieces of this many rows (the score buffer holds rows x (ctx / kpool + 1) f32; same bits) |
| `Q4_DFLASH_RING` | 1 | DFlash2 draft K / V in a per-slot window ring of (sliding_window + block) rounded up to 256 positions, not ctx (0: ctx positions); snapshots carry the ring |
| `Q4_KV_PAGED` | 0 | 1: paged K / V (crate::kvpool): pages of 1024 cells, one table a slot shared by the layers, slots x ctx cells with each slot holding its pages from load (identity tables: the same cells as 0) |
| `Q4_KV_SHUFFLE` | unset | with Q4_KV_PAGED=1: the pages in a random order from this seed (the gate's kv-shuffle check; Q4_FAULT=kv-pt has the attention kernels ignore the table, must go RED) |
| `Q4_KV_PAGES` | unset | a shared pool of n pages handed out as positions grow, returned on reset / restore / unpark; a forward that needs more fails with "kv pool full" before it changes any state |
| `Q4_STAGE` | 0 | Recipe B: 1 = prompt pieces of `Q4_STAGE_MIN_ROWS`+ rows run their CPU experts on the card (stage.rs): each layer's CPU experts in fixed groups of 32, pinned host copies in the decode kernels' layout (built at load, ~14 GB), copied group by group on a copy stream that runs ahead across layers, computed with q4f_moe_gu_g / dn_g and the CPU pool's bf16 store, so a staged row has the CPU path's bits |
| `Q4_STAGE_MIN_ROWS` | 512 | the smallest piece that is staged (smaller pieces and decode keep the CPU pool) |
| `Q4_STAGE_RING` | 6 | group slots on the card (57 MB each); the copy stream runs this many groups ahead of the compute. 8K no split: 4 ~1,700, 6 ~1,790, 8 ~1,800 tok/s (8 is inside the spread of 6 and costs 108 MB more) |
| `Q4_STAGE_MIN_FREE_MB` | 512 | staging stays on only if the card keeps this much free with its buffers in place (checked after the load and after the drafter); otherwise one line `q4: staging off: ...` and prompt pieces use the CPU pool (same bits) |
| `Q4_STAGE_T` | 0 | 1 = per layer: card ms, ms waiting for copies, copy ms (syncs every layer; diagnostics only) |
| `Q4_STAGE_SPLIT` | 0 | 1: the CPU pool takes the coldest whole groups of each layer while items x `Q4_STAGE_CPU_US` (3.0) + touched experts x `Q4_STAGE_CPU_US_EXPERT` (5.0) <= staged groups left x 32 x `Q4_STAGE_COPY_US` (130), and runs them while the card runs the staged groups (both sides have the decode bits). Off by default: at 8K on the 5060 Ti every split setting measured slower than staging every CPU item (best static 16/0/125 ~1,750, online cut ~1,733, no split ~1,790 tok/s), because the pool's time adds to the layer instead of hiding under the dense part |
| `Q4_STAGE_ADAPT` | 0 | with the split: the cut from this run's measured pool us an item and the card's staged ms a group (EWMA), so the two balance; Q4_CPU_T prints the cut and the estimates |
| `Q4_STAGE_PCAP` | 0 | with the split: the copy run-ahead into a layer not planned yet stops at its previous cut (measured no effect) |
| `Q4_STAGE_NODES` | the card socket | e.g. `0-3`: the host copies interleaved over these NUMA nodes (mbind before the pages exist, then cuMemHostRegister); default the nodes of the card socket from sysfs (+12% staged prompt reading vs none); `none` = cuMemHostAlloc under the process policy. Keep them on the card's socket: a process-wide interleave over both sockets cost the staged path 13% |
| `Q4_ENGINE_CPUS` | the `Q4_CPU_SKIP` cpus + SMT siblings | pin the engine thread (it spins in the pool's host_run) to these cpus after the load; the default applies with a CPU pool loaded (unpinned, sharing a worker's core, it cost the pool up to 55%); `none` = not pinned |
| `Q4_LAYER_T` | 0 | diagnostics: per layer host prep / host_run / after and card resident / staged / y+comb / next spans, from events read at the next router sync (no extra syncs) |
| `Q4_STAGE_ORDER` | unset | json {"layers": [[expert ids, hottest first], ..]}: the group order of the CPU experts of each layer (tools/q4-place-experts.py --order-for); id order if unset |
| `Q4_CPU_JOB` | 1 | the pool takes a prompt piece as one job (each RAM expert read once a piece); 0 = 64-row mailbox batches (same bits) |
| `Q4_ASYNC_UP` / `Q4_ASYNC_X` | 2 / 1 | prompt-path uploads (tables, stage lists, the y of the pool) from pinned memory without context syncs: 2 = a copy kernel on the engine stream reads the mapped pinned buffer (no copy engine, so nothing waits behind the staging group copies; +11% no split / +19% split at 8K on the 5060 Ti vs 1), 1 = stream-ordered copies on the copy engine, 0 = the synchronous copies; the x of the pool downloads on its own stream after the router. Same bits in every mode |
| `Q4_CPU_T` / `Q4_HOST_T` | 0 | diagnostics: host_run ms (and x wait) per layer; host prep / sync / upload us per layer |
| `Q4_MTP` | 1 | load the MTP block (`Model::load_with(.., Some(false))` overrides: the server loads it only for Q4_DRAFT=mtp or both) |

## Draft vocabulary

MTP drafts take the argmax over the first `Q4_DRAFT_VOCAB` (32768) rows of lm_head only. Verification always scores
the full vocabulary, so outputs are unchanged; only the acceptance rate can move. On code and English prose the
acceptance was unchanged at 32768 (code 68.9-69.5 tok/s vs 50.3 with the full vocabulary). Text whose likely next
tokens sit above id 32768 (many non-Latin scripts, rare symbols) drafts worse; set `Q4_DRAFT_VOCAB=248320` (the full vocabulary) for
such workloads.

## Tests

`q4-run` (bin): `--dump` for the reference comparison, `--taps DIR` for layer taps
for op-by-op checks against the oracle sub-op dump, `--chunk-check N` (prompt chunking bit-equality),
`--verify-check`, `--spec K` (MTP output equals plain greedy), `--slots-check` (4 slots equal one alone).
