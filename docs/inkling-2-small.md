# Inkling-2-Small on two DGX Sparks (TP2)

**Inkling-2-Small** from [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Small) is a 48-layer
mixture-of-experts reasoning model (384 experts, 8 a token). Ferrite serves it across **two DGX Sparks** (tensor parallel,
two ranks) from a 2.55 bit-per-weight EXL3 pack, with a **128K-token context**, **four requests at once** and a **prompt
cache** for each conversation in progress.

> **Status: experimental.** Text and pictures in, text out, on two DGX Sparks over their direct RoCE link. Pictures are
> encoded on rank 0. Drafting with the model's own draft head runs for a greedy request that is alone on the server.
> Defaults: prompt attention `INKS_ATTN=tc`, decode attention `INKS_ATTN_DECODE=tcg`, K/V `INKS_KV=6bit`.

## What runs where

- **Rank 0** (node A, the machine you start it on): the OpenAI-compatible server, the scheduler, sampling, and half of the
  model.
- **Rank 1** (node B): `inks-follow`, the other half. It replays rank 0's calls; it never decides anything itself.
- Each rank holds half of every expert (the 2,304-wide expert MLP split 1,152 / 1,152), half of the attention heads
  (24 query / 4 key-value heads), half of the vocabulary rows, and its share of every lane's caches: about 93 GiB of
  weights a node. Only activations cross the link (two sums a layer, the logits of the rows that need them).

## Requirements

| | |
|---|---|
| Machines | Two DGX Sparks with their direct RoCE link. Node A must reach node B over ssh (`FERRITE_PEER`). |
| Memory | Each node needs at least **110 GB available** before the start (`FERRITE_MIN_FREE_GB`). While serving, MemAvailable went down to 10-15 GiB on node A and 15-19 GiB on node B (measured). |
| Files on both nodes | The pack (`INKS_DIR`, about 185 GiB), and this checkout's `target/release/{fe-server,inks-follow}` and `tools/` at the **same path**. |
| Files on node A | `INKS_SERVE_DIR`: `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json` and `generation_config.json` of the upstream repository (main). The pack ships an older chat template; it is not used. |
| Build | On one node: `cargo build --release -p fe-server --features fe-server/inks -p fe-inks --bins`, then copy `target/release/fe-server`, `target/release/inks-follow` and `tools/` to the same path on the other node. |

## Getting the model

On **both** nodes (the default folder is `$FERRITE_MODELS/Inkling-2-Small-E255`, the same path on each):

```bash
scripts/fetch-inkling-small.sh              # node A: the pack and the serve files
scripts/fetch-inkling-small.sh --pack-only  # node B: the pack
```

- **The pack**: Evanguo12/Inkling-2-Small-EXL3-2.55bpw-2Spark at the tested revision (about 199 GB, 132 files), every
  file checked against the pack's own SHA256SUMS. Downloads resume after an interruption; `--verify-only` only checks.
- **The serve files** (node A, `INKS_SERVE_DIR`, by default the folder `serve` next to the pack): `chat_template.jinja`,
  `tokenizer.json`, `tokenizer_config.json` and `generation_config.json` of thinkingmachines/Inkling-2-Small at the
  tested revision. The server renders and tokenizes with these; the pack ships an older chat template, which is not
  used.

## Start and stop

```bash
# node A, from the checkout
FERRITE_PEER=<node B> tools/serve-inks-tp2.sh        # http://<node A>:8000/v1, model id inkling-2-small
INKS_DIR=/path/to/pack FERRITE_PEER=<node B> tools/serve-inks-tp2.sh   # a pack anywhere else (the same path on both nodes)
tools/serve-inks-tp2.sh --help                       # every setting and the commands it would run
```

- The pack is read from `INKS_DIR`, by default `$FERRITE_MODELS/Inkling-2-Small-E255` (where `scripts/fetch-inkling-small.sh`
  puts it); a pack anywhere else needs `INKS_DIR` set, to the same path on both nodes.
- Loading takes about 4 minutes. The process holds the TP2 lock and both nodes' GPU locks; `kill <pid>` (or Ctrl-C)
  stops both ranks: rank 0 tells rank 1 to stop and waits for its own teardown before it exits.
- It refuses to start when another GPU process runs on either node, or when a node has less than `FERRITE_MIN_FREE_GB`
  available (`FERRITE_FORCE=1` skips both checks). Both ranks run with `oom_score_adj` 500, so a memory overrun ends the
  server instead of the machine.
- Fabric settings for a two-node site go in `tools/site.local.sh` (not tracked), for example:

```bash
FERRITE_PEER=<node B's ssh name>
FERRITE_TP_HOST=<node A's address on the RoCE link>
FERRITE_NET_IF=enp1s0f0np0
FERRITE_ROCE_HCA=rocep1s0f0,roceP2p1s0f0
FERRITE_NCCL_LIB=/path/to/libnccl.so.2      # when it is not on the loader path
```

## Settings

| Variable | Default | What it does |
|---|---|---|
| `INKS_DIR` | `$FERRITE_MODELS/Inkling-2-Small-E255` | The pack, on both nodes. |
| `INKS_SERVE_DIR` | `$(dirname INKS_DIR)/serve` | Template and tokenizer files the server renders with (node A). |
| `FERRITE_HOST` / `FERRITE_PORT` | `0.0.0.0` / `8000` | Listen address. There is no API key: use it on a trusted network or set `127.0.0.1`. |
| `FERRITE_MODEL_ID` | `inkling-2-small` | The id `/v1/models` reports. |
| `FERRITE_CTX` | `131072` | Context of each lane, prompt plus answer. |
| `INKS_LANES` | `4` | Requests decoded at once, each with its own caches and prompt cache. |
| `INKS_KV` | `6bit` | Full-attention K/V: `6bit` (6.5 KiB a position a node) or `bf16` (16 KiB). 6-bit is the served default. |
| `INKS_ATTN` | `tc` | Prompt attention: the tensor-core form (`tc`, key groups of 512; `tc:<keys>` another multiple of 64) or the reference kernels (`ref`). Both ranks get it. |
| `INKS_ATTN_DECODE` | `tcg` | Decode attention. `tcg`: tensor-core attention on the 8 full-attention layers, the reference kernels on the 40 sliding-window layers (about 6 ms a token faster at short context). `tc`: tensor-core attention on all 48 layers, the closest to the original model by KL, slightly slower. Empty: the reference kernels everywhere (slow at long context). |
| `INKS_DEC` | `1` | Passes made only of decode rows run through the decode path (captured graphs). `0` keeps the reference layer path; the output is the same bits either way. |
| `INKS_DRAFT` | `1` | The model draft head (about 1.7 GiB a node, taken from the K/V budget). A greedy request that is alone on the server drafts, on a fresh prompt and on a cached turn whose snapshot was taken while that conversation drafted (the snapshot then also holds the draft head state, 8 MiB more); it switches to plain decode when another request arrives. The output is the tokens plain decode gives. `0` does not load it. |
| `FERRITE_CACHE` | `1` | Prompt cache (`INKS_PCACHE`). `0` prefills every prompt in full. |
| `FERRITE_PARK_GB` | `4` | Park pool per node: K/V of conversations a lane gave up, kept without a copy (`INKS_PARK_GB`). `0` turns it off. |
| `INKS_PCACHE_GB` | `1` | Snapshot memory per node (about 86 MiB a snapshot, 94 MiB with the draft head). |
| `INKS_PCACHE_EVERY` | `8192` | Periodic snapshot marks inside long prompts. |
| `INKS_CHUNK` | `2048` | Prompt rows of one forward. |
| `INKS_LANE_PREFILL_ROWS` | `256` | Prompt rows a prefilling lane adds to a pass beside decoding lanes. |
| `INKS_KV_GB` | see below | K/V budget per node (active lanes plus the park pool). |
| `INKS_RESERVE_GB` | `4` | Memory kept free when the budget is computed. |
| `FERRITE_MIN_FREE_GB` | `110` | MemAvailable each node needs before the start. |

Planted faults for the gate suite's control runs (never set them otherwise): `INKS_PCACHE_PLANT=ring|conv` (a restore
leaves out the sliding rings or the convolution states), `INKS_PARK_PLANT=kv` (a parked conversation's K/V is not mapped
back).

## How requests are scheduled

- **Lanes.** A request takes the free lane whose prompt cache resumes the longest prefix, or a parked conversation that
  resumes further (it is mapped back into the least recently used free lane), else the least recently used free lane,
  whose conversation is parked (or dropped when it does not fit the pool).
- **One forward a step.** It carries one row of every decoding lane and a chunk of the oldest prefilling lane. Decode rows
  run on the decode kernels and prompt rows on the prompt kernels, whatever else is in the pass, so every stream gets the
  same bits as the same request alone.
- **Prompt chunks** end on multiples of 256 positions (counted from position 0) and at the snapshot marks, so a prompt is
  cut the same way alone, beside other lanes, fresh or resumed.
- **Prompt cache.** Snapshots at the prompt end minus one and every `INKS_PCACHE_EVERY` positions hold what a resume
  cannot reuse in place (the sliding layers' last 1,024 K/V rows and the convolution states); the full-attention K/V of
  the earlier positions stays in the lane. A follow-up turn prefills only the reply and the new message. Resumed turns
  give the same bits as a fresh prefill (checked by the gate suite with the cache off).
- **Memory.** Full-attention K/V is mapped as a lane grows, so a lane holds only what its positions use. A request may
  take its prompt plus `max_tokens` positions (capped by the context); it starts when that fits next to the other lanes
  and the parked K/V in the budget. Parked conversations go first, then idle lanes' conversations. With every other lane
  idle a request always starts.

## Faster replies: drafting (draft head and copies)

When a request is decoded greedily (temperature 0) and is the only active request on the server, Ferrite drafts tokens
and checks them all in one pass of the model:

- **Draft head:** the model's own draft head (`mtp.safetensors` in the pack, 3.4 GB in bf16, split across the two
  nodes: about 1.7 GiB a node) proposes up to 7 tokens a pass.
- **Copies:** where the reply repeats text it has seen (an edited file, a quoted passage), the tokens that followed the
  latest longest earlier match in the prompt or the reply so far are proposed instead, without running the draft head.
- **A controller** picks the draft head, a copy or plain decoding for each pass from the measured acceptance and step
  times, and decodes plainly when drafting would not be faster.

The reply is token for token the one plain decoding gives; only the speed changes. When a second request arrives, the
drafting request switches to plain decoding for the rest of its reply. Sampled requests (temperature above 0) are never
drafted.

After a prompt-cache resume, drafting needs a resume of the conversation that drafted last (or a prompt the server has
not seen before): the draft head keeps one draft context, and a cached snapshot carries it only for that conversation. A
conversation that resumes after another one drafted decodes that turn plainly, with the same output. With one active
conversation, the usual case for a single agent, drafting stays on.

| Switch | Effect |
|---|---|
| `INKS_DRAFT=0` | The draft head is not loaded and nothing is drafted. |
| `INKS_COPY=0` | Draft head only, no copies. |
| `INKS_DEC=0` | Diagnostics: the reference decode path, and no drafting. |
| `INKS_SPEC_LOG=1` | One log line a drafting pass on node A (tokens drafted and accepted, the time of each step), and the controller state every 32 passes. |

Measured, one stream, tokens a second, total rate with the first token (gate suite streams cells on the release build):

| Prompt | Drafting off | Draft head only | Draft head and copies (default) |
|---|---|---|---|
| Code, a long prompt | 27.9 | | 58.7 |
| Code, short prompts (two functions, a fresh conversation each) | 29.4-30.2 | | 38.7-55.1 (the first request 32.0-44.9) |
| A poem, then code | 31.5 | | 36.7 |
| Prose | 32.0 | 31.8 | 32.0 |
| Editing a whole file (one method renamed) | 28.7 | 68.7 | 78.7 |
| Repeating a passage | 29.2 | 64.4 | 76.3 |

Prose gains nothing and loses nothing: the draft head rarely predicts it, and the controller falls back to plain
decoding. Code gains 1.3-1.9 times, depending on the prompt; edits and repeated text gain most, from copies (2.6-2.7 times
plain decoding). The code rows are medians of four requests each; replies were equal with drafting on and off.

## Memory on a DGX Spark

Per node, measured or computed at the start (the smaller of the two nodes counts):

| | |
|---|---|
| Weights | about 93 GiB |
| Draft head (`INKS_DRAFT=1`) | about 1.7 GiB of weights plus its K/V for the context (about 0.25 GiB at 128K), loaded before the budget is taken |
| Sliding rings and convolution states | 0.24 GiB a lane, allocated at the start |
| MemAvailable after the load | 15.5-16.0 GiB measured without the draft head; about 13.8 GiB with it (keep at least about 12 GiB on the node with the desktop) |

The K/V budget (`INKS_KV_GB` when set) is what is left of that:

```
budget = MemAvailable after the load (draft head included)
       - snapshot pool        0.92 GiB  (INKS_PCACHE_GB, whole snapshots: 86 MiB, 94 MiB with the draft head)
       - INKS_RESERVE_GB      4 GiB
       - picture reserve      2.6 GiB   (node A: encoder 0.64 GiB + INKS_IMAGE_WORK_MB 2 GiB)
       = about 6.3 GiB with the draft head (8.5 GiB without it)
```

It holds the full-attention K/V of active lanes (what a request may take: prompt + `max_tokens` positions) and the park
pool (up to `FERRITE_PARK_GB`, 4 GiB). At 6-bit (6.5 KiB a position) 6.3 GiB is about 1M positions, so 4 lanes x 128K fit
beside a full park pool; at bf16 (16 KiB a position) it is about 400K positions, so long requests wait for each other.

## Measured

Two DGX Sparks, the defaults above (6-bit K/V, 4 lanes, drafting on), greedy requests, the release build, gate
suite profile `inkling-small-tp2`, release tier (all 34 cells pass; the three planted faults are caught):

| | |
|---|---|
| Load | 233-242 s |
| Decode, one stream | 30.6 tok/s on code, 32.0 on prose without drafting; 58.7 on long code and 76-79 on edits and repeated text with drafting (see above) |
| Decode, four streams at once | 58.3 tok/s in total on code (16.5 a stream), 61.2 on prose (18.6 a stream) |
| Prompt processing (cold prompt, from the first-token time) | about 1,030 tok/s at 16K, 880 at 88K, 760 at 120K |
| A 16K-token chat, first turn (cold prompt) | first token after 15.5 s |
| The same chat, later turns (cached) | first token after 0.53-0.68 s |
| An 88K-token chat, first turn / later turns | 100.5 s / 0.85-0.97 s |
| A 120K-token chat, first turn / later turns | 158.2 s / 1.02-1.10 s (with the cache off every turn takes 155-161 s) |
| Switching back to a parked conversation (5 conversations on 4 lanes, 4K tokens each) | first token after 0.51 s |
| Where a 120K cold prompt spends its time, per rank | attention 52.7 s, experts 52.2 s, everything else about 61 s (development build) |
| Decode attention on a full-attention layer at 128K | 0.74 ms a row |
| Lowest MemAvailable while serving | 11.1 GiB on node A and 15.1 GiB on node B with the defaults; 10.1 GiB on node A with the park pool off |
| A picture | a chart (300 image tokens) and a 160-token reply: 6.2 s for the whole request including the encode; the same request again resumes from the prompt cache without an encode: 3.5 s, the same reply |

Replies are the same with the prompt cache on and off, with drafting on and off, with copies on and off, and when a
conversation is parked and resumed (the gate compares them token for token).

## Accuracy

KL divergence of Ferrite's next-token distribution from two references, teacher-forced over every position: the original
model (thinkingmachines/Inkling-2-Small, its own NVFP4 / MXFP8 weights, dequantized as Hugging Face does) and the same
2.55-bit pack decoded exactly (the E255 reference). The second isolates Ferrite's arithmetic; the first adds what the
pack costs. Scored on each side's top 128 tokens with the rest of the probability spread over the others, which reads
about 15-20% higher than the exact full-vocabulary value.

Short prompts (8 sets of 1,152 tokens each), the served defaults (`tc` prefill, `tcg` decode, 6-bit K/V; top-128
estimate), measured on a build of the release code (the same kernels):

| Prompts | against the E255 reference | against the original | top-1 agreement with the original | the reference's own noise floor | what the pack costs (original against the E255 reference, exact) |
|---|---|---|---|---|---|
| code | 0.0031 | 0.0140 | 97.4% | 0.0053 | 0.0114 |
| prose | 0.0048 | 0.0418 | 93.9% | 0.0051 | 0.0320 |
| tool calls, after the tool declarations | 0.0105 | 0.0225 | | 0.040 (all positions) | 0.0223 |

On code and prose Ferrite stays below the noise floor between two correct implementations (one bf16 ulp
on the input); nearly all of the distance to the original model is the pack's. The first ~500 positions of the tool
sets are JSON tool declarations whose predictions are fragile in the model itself (all positions: 0.0700 against the
reference, 0.0819 against the original).


On 16 real agent-session windows (2,048 tokens each, not used to make the pack; same build and defaults), Ferrite is at
KL 0.0127 from the E255 reference (top-1 agreement 98.0%) and at 0.0393 from the original model, the same as the pack
alone costs (0.0394): Ferrite adds no visible error on what the model writes, tool calls and replies alike.

6-bit K/V (the default) costs nothing measurable on code and prose; on tool calls, past the first 512 declaration
positions, it adds about 0.002 KL against bf16 K/V. `INKS_KV=bf16` (or `16`) switches to bf16 K/V at 16 KiB instead of
6.5 KiB a position a node.

Long prompts, measured on a development build before the release head with the same defaults:

| Long prompts, prompt rows | against the original | against the E255 reference |
|---|---|---|
| 16K, 6-bit K/V | 0.00889 | 0.00353 |
| 16K, bf16 K/V | 0.00911 | 0.00300 |
| 32K, 6-bit K/V | 0.01030 | 0.00404 |
| 32K, bf16 K/V | 0.01010 | 0.00387 |

Decode rows against the original model: 0.00520 at 16K and 0.01243 at 32K with `tcg` (the default); `INKS_ATTN_DECODE=tc`
gives 0.00457 and 0.01146, and the reference kernels 0.01170 at 32K. 6-bit and bf16 K/V differ by less than the noise.

The gate suite profile is `tools/gate/profiles/inkling-small-tp2.json` (multi-turn chat with the cache on and off, decode
path on and off, lane switching with the park pool, and planted faults that must be caught).
