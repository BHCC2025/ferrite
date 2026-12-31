# Muse Glimmer 1.5 on Ferrite

**Muse-Glimmer-1.5-30B** is a 52-layer model with vision: 39 sliding-window attention layers (2,048 tokens) and 13
global layers, a perception encoder for pictures and short video, and a 262,144-token context. Ferrite serves the
NVFP4 checkpoint [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
**as shipped** (nothing is re-quantised), with its DFlash2 drafter
[`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
for lossless drafting.

**The model is not part of Ferrite.** Ferrite contains no Muse Glimmer weights, tokenizer or chat template. You
download the checkpoint and the drafter from their own Hugging Face repositories, and they come under their own terms:
the **Apache License 2.0** and the **Muse Glimmer Usage Policy** (`LICENSE` and `USAGE_POLICY.md` in each repository).
Read both before you use the model.

> **Status: experimental.** Text, pictures (JPEG, PNG, WebP, GIF) and short video (animated GIF or WebP) in, text
> out. Four setups, each measured on one machine: **one RTX PRO 4000 Blackwell** (24 GB), **two RTX PRO 4000
> Blackwell** cards in one process (tensor parallel over P2P), **one DGX Spark** and **two DGX Sparks** (tensor
> parallel over their direct link). Every setup serves 4 requests at once and a 262,144-token context, has a prompt
> cache, and drafts losslessly with DFlash2.

## Which setup

| Setup | Launcher | Weights and K / V | Code, 1 / 4 requests (tok/s) |
|---|---|---|---|
| One RTX PRO 4000 Blackwell 24 GB | `tools/serve-muse-rtxpro4000.sh` | everything on the card; global layers' K / V in NVFP4 | 90 / 209 |
| Two RTX PRO 4000 Blackwell 24 GB | `MUSE_TP_WORLD=2 tools/serve-muse-rtxpro4000-tp3.sh` (or `MUSE_CARDS=a,b`) | each card half of every layer | 140 / 318 |
| One DGX Spark | `tools/serve-muse-gb10.sh` | everything on the GPU; global K / V in bf16 | 41.1 / 100 |
| Two DGX Sparks | `tools/serve-muse-gb10-tp2.sh` | each node half of every layer; global K / V in bf16 | 54.0 / 147 |

The numbers are from [Measured](#measured) below: one request is a short code task with drafting; "4 requests" is the
total of four at once.
The multi-card launcher takes three cards when `MUSE_TP_WORLD` and `MUSE_CARDS` are not set. Three cards work, but on
the test machine (third card on PCIe x8) they were slower than two, so give two cards as above.

## Requirements

- **RTX PRO 4000 Blackwell** (sm_120): Linux (tested on Ubuntu 24.04), x86_64, NVIDIA driver 580 or later (tested
  595.99), CUDA 13 `ptxas`. The launchers want 90% of each card's memory free. The prompt cache's snapshots and park
  pool live in host memory.
- **DGX Spark** (GB10, sm_121): DGX OS, NVIDIA driver 580+, CUDA 13 `ptxas`; 40 GB of memory available before the
  start (`MUSE_MIN_AVAIL_GB`). Two Sparks need their direct RoCE link, the same checkout, checkpoint and drafter at the
  same paths on both, and `tools/site.local.sh` naming the other node (`FERRITE_PEER`, `FERRITE_TP_HOST`; see
  [TP2.md](../TP2.md)).
- About 19 GB of disk: 17 GB for the checkpoint, 1.8 GB for the drafter.

## Getting the model

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --local-dir "$FERRITE_MODELS/meta-models-Muse-Glimmer-1.5-30B-NVFP4"
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir "$FERRITE_MODELS/meta-models-Muse-Glimmer-1.5-30B-NVFP4-assistant"
```

`FERRITE_MODELS` is the models folder of Ferrite's launchers (default `/var/tmp/models`); `MUSE_DIR` points the
launchers at a checkpoint anywhere else (the RTX launchers' default folder name is `Muse-Glimmer-1.5-30B-NVFP4`, the
DGX Spark launchers' `meta-models-Muse-Glimmer-1.5-30B-NVFP4`: set `MUSE_DIR` to be sure). The drafter is read from
the folder beside the checkpoint with `-assistant` appended (`MUSE_DFLASH_DIR` names another); without it the server
runs without drafting, at about half the single-request speed.

## Build

```bash
# one RTX PRO 4000
FE_KARCH=sm_120a cargo build --release -p fe-server --features muse
# two RTX PRO 4000 (tensor parallel in one process)
FE_KARCH=sm_120a cargo build --release -p fe-server --features muse-tp
# one DGX Spark
FE_KARCH=sm_121a cargo build --release -p fe-server --features muse
# two DGX Sparks: the server and the second node's follower, built on both nodes from the same checkout
FE_KARCH=sm_121a cargo build --release -p fe-server --features muse-tp -p fe-musetp --bins
```

`--features muse-tp` includes `muse`, so one binary serves every setup of its GPU family.

## Start

```bash
MUSE_DIR=/var/tmp/models/meta-models-Muse-Glimmer-1.5-30B-NVFP4 tools/serve-muse-rtxpro4000.sh         # one card
MUSE_DIR=... MUSE_TP_WORLD=2 tools/serve-muse-rtxpro4000-tp3.sh                                       # two cards (the first two free)
MUSE_DIR=... MUSE_CARDS=1,2 tools/serve-muse-rtxpro4000-tp3.sh                                         # two cards by index (as tested)
tools/serve-muse-gb10.sh                                                                               # one DGX Spark
tools/serve-muse-gb10-tp2.sh                                                                           # two DGX Sparks
```

Each serves an OpenAI-compatible API on port 8000 (model id `muse-glimmer-1.5-30b`) and runs in the foreground;
`--help` prints its settings. Pictures and video go in as `image_url` / `video_url` message parts, either `data:` URLs
or `http(s)` URLs the server fetches:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "muse-glimmer-1.5-30b",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "https://example.com/photo.jpg"}},
    {"type": "text", "text": "What is in this picture?"}]}]}'
```

### Settings

| Variable | Default | What it does |
|---|---|---|
| `MUSE_DIR` | see [Getting the model](#getting-the-model) | the checkpoint folder |
| `MUSE_LANES` | 4 | requests served at once (each with the full context) |
| `FERRITE_CTX` | 262144 | context a request, in tokens |
| `MUSE_KV_POSITIONS` | the context | positions of the global layers' shared K / V page pool |
| `MUSE_GLOBAL_KV` | `nvfp4` on RTX cards, `bf16` on DGX Spark | the 13 global layers' K / V: NVFP4 (e2m1 with an e4m3 scale per 16 values, 3.5x smaller) or bf16. Tensor parallel on two DGX Sparks needs `bf16` |
| `MUSE_VISION` | 1 | 0 leaves the vision encoder out (text only, less memory) |
| `MUSE_DFLASH` | 1 | 0 turns the DFlash2 drafter off; `MUSE_DFLASH_DIR` names its folder |
| `MUSE_DRAFTS` | 7 | the most drafts one step checks for a request, 1 to 15 |
| `Q4_DRAFT_ADAPT` | 1 | a request drafts its recent average of accepted drafts plus 2, up to `MUSE_DRAFTS`; 0: always `MUSE_DRAFTS`. `MUSE_DRAFTS=15` with 1 is a little faster on code; 15 with 0 was the fastest on short code tasks, but slower on a 73K-token prompt (two RTX PRO 4000) |
| `Q4_VERIFY_ROWS` | 16 | tokens one step checks over all requests (each request's next token and its drafts). 64 with `MUSE_DRAFTS=15` is faster for 4 short code tasks at once, but slower for 4 long prompts at once: two DGX Sparks 57K tokens 69 -> 61 tok/s, two RTX PRO 4000 73K tokens 129 -> 112 |
| `MUSE_DF_GEMVB`, `MUSE_QKVG1`, `MUSE_DF_TP` | 1 | the faster generation paths of 0.14.3 (see [How each setup works](#how-each-setup-works)); 0 turns one off |
| `MUSE_DRAFT_LANES` | 0 | 0: every decoding request drafts. N > 0: above N decoding requests, only requests whose recent drafts were accepted at least `MUSE_DRAFT_EMA` (2.0) tokens a step draft |
| `MUSE_CARD` | the first RTX PRO 4000 Blackwell with nothing on it | one-card launcher: the card, nvidia-smi index or UUID |
| `MUSE_CARDS` | the first `MUSE_TP_WORLD` (3) free RTX PRO 4000 cards | multi-card launcher: two or three cards, rank order; the rank count is the number of cards |
| `MUSE_TP_CPUS`, `MUSE_TP_IDLE_FF`, `MUSE_TP_PUSH_MIN` | set by the launcher | the CPUs each rank's thread is pinned to (its card's NUMA node), the MLP blocks of a rank without attention in a layer, the size from which a collective pushes instead of pulls |
| `MUSE_MIN_AVAIL_GB` | 40 | DGX Spark: refuse to start below this much available memory |
| `Q4_CACHE`, `Q4_PIECE`, `Q4_PARK_GB`, ... | | the scheduler's prompt-cache and prompt-piece settings (`crates/fe-server/src/q4.rs`), shared with Qwen4 |
| `FE_TEMPLATE_DATE` | today | `YYYY-MM-DD`: the date the chat template writes into every prompt (tests pin it so references stay valid across days) |
| `MUSE_GRAPH` | 1 | one card: each decode step's layers run as a CUDA graph (captured once a shape); 0: eager launches |
| `MUSE_TP_HALVES`, `MUSE_PF_SPLIT` | 1 with tensor parallel | a prompt piece in two row halves, one half's sums between the ranks under the other half's compute: two RTX cards in one process, two DGX Sparks (set it the same on both nodes); 0: whole pieces |
| `MUSE_SUM16`, `FE_ROCE_CHUNK_GRID` | 1, 6 | two DGX Sparks: the prompt halves' sums arrive in bf16 (0: f32), and the link's exchanges use that many GPU blocks |
| `MUSE_O16`, `MUSE_PF_ATTN` | 1, 15 | one card: the prompt's attention output projection in bf16 (0: f32); prompt attention 15 rows a block (`base`: the 8-row kernels) |

## How each setup works

- **One card / one DGX Spark**: the whole model on one GPU. The 39 sliding layers keep a 3,072-cell ring a request;
  the 13 global layers share a paged pool of `MUSE_KV_POSITIONS` positions. Decode and drafted-verify steps use
  small-row GEMVs that read the NVFP4 weights once for up to 8 rows (bit-identical to one row at a time); prompts use a
  tiled tensor-core GEMM. On a DGX Spark the launcher turns proactive memory compaction off while the server runs (it
  would stall decode) and restores it after.
- **Two RTX PRO 4000 (TP2, one process)**: each card holds one of the two K / V heads of every layer with its query
  heads, half of the MLP features and half of the vocabulary; two reductions a layer over P2P. Rank 0 also runs the
  scheduler and the vision encoder. The DFlash2 drafter is split over the two cards too (`MUSE_DF_TP=0`: rank 0
  only). Tokens are not bit-identical to one card (the partial sums are added in another order); the tests compare TP2
  with references made by TP2.
- **Two DGX Sparks (TP2)**: the same split over the RoCE link; rank 0 runs the server, rank 1 (`muse-follow`) replays
  its model calls. The DFlash2 drafter is split as well, so both nodes need the drafter's folder at the same path
  (`MUSE_DF_TP=0`: rank 0 only, as before 0.14.3).
- **Vision**: the picture processor runs on the CPU, the encoder on the engine's GPU, and the encoded rows are spliced
  in at the picture's prompt rows; video is sampled at 2 frames a second and encoded two frames a group. Pictures
  carry ids in the prompt, so the prompt cache works for prompts with pictures.
- **Generation kernels** (0.14.3): the drafter's bf16 projections run on tensor cores (`MUSE_DF_GEMVB`), and with
  tensor parallel each rank computes a layer's query, key, value and gate rows in one launch (`MUSE_QKVG1`). Since
  0.14.4 the drafter scores only the drafts a step uses, for each request on its own.
- **Drafting**: DFlash2 proposes a block of 16 tokens a step from the target's hidden states; the target verifies them
  and keeps the longest correct prefix, so the output is the same as without drafting.

## Measured

**Prompt reading** (Ferrite 0.14.1, the gate suite's speed cells): one request with the DFlash2 drafter loaded as
served, prompt cache off; the prompt's tokens over the time to its first token, the median of 3 runs a side of an
A B B A against 0.14.0 (the prompts are code; "25K" is 24,974 tokens, "100K" 99,889).

| Setup | Prompt | Prompt reading (tok/s) | First token | 0.14.0 |
|---|---|---|---|---|
| One RTX PRO 4000 | 3.3K / 25K / 100K tokens | 2,973 / 2,717 / 2,198 | 1.11 / 9.19 / 45.5 s | 2,705 / 2,434 / 1,942 tok/s |
| Two RTX PRO 4000 (TP2) | 3.3K / 25K / 100K tokens | 4,562 / 4,352 / 3,669 | 0.72 / 5.74 / 27.2 s | 3,261 / 3,046 / 2,621 tok/s |
| One DGX Spark | 6.4K / 25K tokens | 2,189 / 2,068 | 2.92 / 12.1 s | 1,836 / 1,705 tok/s |
| Two DGX Sparks (TP2) | 6.4K / 25K tokens | 2,957 / 2,858 | 2.16 / 8.74 s | 2,041 / 1,964 tok/s |

**Generation** (Ferrite 0.14.4, the gate suite's streams cells): short code and prose tasks, greedy, DFlash2 drafting with
the default settings, 1 and 4 requests started together (total tok/s, the median of 3 runs). The last two columns are
the same cells in the 0.14.3 release tests. One request varies with how many drafts a task accepts: one RTX PRO 4000
code 77-107 tok/s over its runs, two cards 127-156, one DGX Spark 34.9-44.4, two DGX Sparks 50-62. Without drafting,
1 / 4 requests: two RTX PRO 4000 50.3 / 190 tok/s, two DGX Sparks 21.4 / 81 (0.14.3); one RTX PRO 4000 32 / 123, one
DGX Spark 13.0 / 50.1 (0.14.1).
RTX PRO 4000 Blackwell: an AMD EPYC host, PCIe 4.0; DGX Spark: DGX OS, driver 580.

| Setup | Code, 1 / 4 requests | Prose, 1 / 4 requests | Code, 0.14.3 | Prose, 0.14.3 |
|---|---|---|---|---|
| One RTX PRO 4000 | 90 / 209 | 48.6 / 144 | 91 / 193 | 48.6 / 132 |
| Two RTX PRO 4000 (TP2) | 140 / 318 | 80 / 216 | 141 / 296 | 80 / 203 |
| One DGX Spark | 41.1 / 100 | 21.1 / 69 | 42.1 / 95 | 21.6 / 66 |
| Two DGX Sparks (TP2) | 54.0 / 147 | 35.3 / 108 | 54.0 / 140 | 35.5 / 103 |

## Accuracy and tests

The gate suite (`tools/gate/`) has a profile per setup: `muse-rtxpro4000`, `muse-rtxpro4000-tp2`, `muse-gb10` and
`muse-gb10-tp2`. Their release tier checks that every stream of many requests at once equals the same request alone
(37 streams), that drafting and the prompt cache change nothing (with planted faults that must be caught), that real
tasks end by themselves without looping, and the vision answers (pictures, a chart, an invoice screenshot, a short
video), and measures 1 to 4 requests at once. The test pictures are made by `tools/gate/vision/make_images.py` and
`make_video.py`.

## Known limits

- Video is animated GIF or WebP only (or frames the caller sends as pictures).
- Two DGX Sparks need `MUSE_GLOBAL_KV=bf16` (the launcher sets it).
- Three RTX PRO 4000 cards start but are not covered by this release's tests.
