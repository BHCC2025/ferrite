# Qwen4-35B-A3B on Ferrite

**Qwen4-35B-A3B** is a 40-layer mixture-of-experts model: 256 routed experts (8 a token) and a shared expert,
Gated DeltaNet layers with sparse full-attention layers between them, four hyper-connection streams, a per-layer n-gram
embedding table (PLE) and a built-in MTP draft block. Ferrite serves the NVFP4 checkpoint
[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (Apache-2.0) **as shipped**:
the routed experts stay NVFP4 (W4A4), everything else BF16, the PLE table FP8. Nothing is re-quantised.

> **Status: experimental.** Text in, text out (the checkpoint's vision tower is not served). Three setups, each
> measured on one machine: **one DGX Spark**, **several Blackwell RTX cards** (tested: three RTX PRO 4000 Blackwell
> 24 GB) and **one 16 GB card plus the CPU** (tested: an RTX 5060 Ti 16 GB with the routed experts that miss the card
> computed on the CPU). Every setup serves a 128K-token context, has a prompt cache, and drafts losslessly.

## Install with one command

```bash
curl -fsSL https://raw.githubusercontent.com/BHCC2025/ferrite/main/scripts/install-qwen4.sh | bash
```

From a fresh machine to a running server: it picks the setup for the machine (one DGX Spark; two or more RTX PRO 4000
Blackwell cards; else one 16 GB RTX 50 card with an x86_64 CPU), checks the GPU, memory, disk and port, builds only the
Qwen4 engine from the latest release (into `~/ferrite`, `FERRITE_HOME`; rustup and the pinned toolchains first; several
minutes the first time; Ferrite ships no prebuilt binaries), downloads the checkpoint at its pinned revision into
`/var/tmp/models` (`FERRITE_MODELS`, about 47 GB), starts the server on port 8000 and sends it a test request. It needs
no `sudo` (a missing system package is named with its `apt` command) and can be run again: finished steps are skipped.

- **The DFlash2 drafter** (below) is downloaded only if you say yes when it asks, or with `--dflash2`, because its
  licence is unstated: read its model card first. Without it the DGX Spark and the cards draft with the model's MTP
  block, and one 16 GB card serves without drafting (about half the speed).
- `--setup spark|cards|16gb` picks another setup, `--mode 2x64k|4x32k` another layout on one 16 GB card,
  `--service` runs it as a systemd user service (`ferrite-qwen4`) instead of in the background, `--no-serve` stops
  after the download, `--version V` pins a release; `scripts/install-qwen4.sh --help` lists them all.
- Stop it with `~/ferrite/scripts/ferritectl.sh stop`; the log is `~/ferrite/logs/server-8000.log`. It listens on every
  interface with no API key (`FERRITE_HOST=127.0.0.1` keeps it on the machine).

The sections below are the same steps by hand.

## Which setup

| Setup | Launcher | Context and requests | Code / prose, 1 request (tok/s) | Measured on |
|---|---|---|---|---|
| One DGX Spark | `tools/serve-q4.sh` | 4 requests x 131,072 tokens | 138.7 / 58.0 | this release (0.13.1) |
| Several Blackwell RTX cards (sm_120), tested on three RTX PRO 4000 24 GB | `tools/serve-q4-3x-rtxpro4000.sh` | 4 requests x 131,072 tokens | 290.0 / 114.1 | this release (0.13.1, code), build `4eac66a` (prose) |
| One RTX 5060 Ti 16 GB + an x86_64 CPU with AVX2 and host memory | `tools/serve-q4-16gb-ram.sh` | one of 1 x 131,072 (default), 2 x 65,536, 4 x 32,768 | 152.9 / 64.8 | this release (0.13.1, code), build `7fb8082` (prose) |

Speeds are one request, a short prompt, 256 generated tokens, DFlash2 drafting, prompt cache off, served through the
API and timed A B B A (warm-up, then 3 runs a leg; median with min-max in the tables below). Each figure is labelled
with the build it was measured on.

## Requirements

| | One DGX Spark | Several RTX cards | One 16 GB card + CPU |
|---|---|---|---|
| GPU | GB10 (compute capability 12.1) | two or more sm_120 cards (RTX PRO 4000 Blackwell / RTX 50-series), each at least 90% free; three 24 GB cards hold 4 x 128K | one sm_120 card with 16 GB (RTX 5060 Ti) |
| CPU | the Spark's | any x86_64 | x86_64 with AVX2; tested on two AMD EPYC 7313 (8 NUMA nodes) |
| Memory | about 80 GB free before the start (after loading, 41-45 GiB stays available) | about 30 GB of host memory while serving (PLE table, embedding, prompt-cache snapshots; the park pool adds up to 16 GiB as it fills) | 34 GB of host memory with 1 copy of each RAM expert, about 135 GB with 8 copies (the launcher picks the largest of 8 / 4 / 2 / 1 that fits) |
| System | DGX OS (Ubuntu 24.04), driver 580+, CUDA 13 | Linux (tested on Ubuntu 24.04), driver 580+ (tested 595.99), CUDA 13 `ptxas` | as for several cards; `numactl` recommended (the launcher interleaves host memory over the NUMA nodes with it) |
| Disk | about 49 GB: the checkpoint (47 GB) and the drafter (0.75 GB) | the same | the same |

## Getting the model

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7 \
  --local-dir "$FERRITE_MODELS/Qwen4-35B-A3B-NVFP4"
```

`FERRITE_MODELS` is the models folder of Ferrite's launchers (default `/var/tmp/models`); `Q4_DIR` points the
launchers at a checkpoint anywhere else. The launchers check for `config.json`, `tiktoken.model`,
`tokenizer_config.json`, `tokenizer-compat/tokenizer.json` and `model.safetensors.index.json` before they load.

### The drafter: DFlash2 (optional, licence unstated) or the built-in MTP block

Ferrite drafts with one of two drafters. Both are lossless: every drafted token is checked against the model's own
choice, so the reply is the same text as without drafting.

- **DFlash2** ([`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7),
  tested at commit `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`, about 0.75 GB) is a separate block drafter from the
  same publisher. **Its licence is unstated.** Ferrite does not ship or mirror it; read its model card and decide
  whether you may use it before you download it yourself:

  ```bash
  hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 \
    --local-dir "$FERRITE_MODELS/Qwen4-35B-A3B-Dflash2"
  ```

  Placed beside the checkpoint with `-Dflash2` in place of `-NVFP4` (or named by `Q4_DFLASH_DIR`), the launchers use it.
- **MTP** is the draft block inside the checkpoint, under the model's own licence (Apache-2.0). Without the DFlash2
  folder the launchers draft with it; `Q4_DRAFT=mtp` picks it explicitly.

DFlash2 is much faster on code and a little faster on prose. One DGX Spark, one request; short prompts: build
`887429b` (served A B B A; order MTP, DFlash2, both, both, DFlash2, MTP; 3 runs a leg); 8K prompts: 0.12.2 (MTP and
DFlash2 only, A B B A):

| | MTP | DFlash2 | both (experimental) |
|---|---|---|---|
| code, short prompt | 67.8 | 120.5 | 113.7 |
| prose, short prompt | 49.5 | 50.7 | 48.8 |
| code, 8K prompt (unrelated document + the short task) | 71.0 | 130.1 | not measured |
| prose, 8K prompt (unrelated document + the short task) | 46.8 | 51.6 | not measured |

The 8K rows published with 0.12.0 and 0.12.1 (92.0 / 108.4 / 93.3 code, 143.2 / 141.4 / 131.9 prose) are withdrawn:
those prompts asked the model to continue generated text, and the replies repeated one sentence over and over, which
drafting accepts almost whole. They were not speeds.

## Build

```bash
scripts/check-deps.sh --build --install                          # the Rust toolchains (stable + the kernels' pinned nightly)
cargo build --release -p fe-server --features q4                 # on a DGX Spark
FE_KARCH=sm_120a cargo build --release -p fe-server --features q4  # for RTX cards (sm_120)
```

`cargo build` also compiles the Rust GPU kernels (`kernels/k-q4s`, `k-q4f`, `k-q4df`) and runs CUDA 13's `ptxas` on
them. The CPU expert kernel (`crates/fe-q4cpu`) is built on x86_64 hosts only; elsewhere the engine refuses CPU experts.

## Start

```bash
tools/serve-q4.sh                     # one DGX Spark
tools/serve-q4-3x-rtxpro4000.sh               # every RTX PRO 4000 Blackwell in the machine (Q4_CARDS names others)
tools/serve-q4-16gb-ram.sh              # one 16 GB card + CPU, 1 x 128K
Q4_MODE=4x32k tools/serve-q4-16gb-ram.sh  # the same card, 4 requests x 32K
tools/serve-q4-3x-rtxpro4000.sh --help        # every setting of a launcher
```

Each launcher runs in the foreground and its process becomes the server (Ctrl-C or `kill <pid>` stops it). It answers
on `http://<host>:8000/v1` as model `qwen4-35b-a3b`; `GET /health` turns 200 when it is ready. Like every Ferrite
launcher it listens on all interfaces (`FERRITE_HOST=127.0.0.1` keeps it on the machine) and there is no API key.

Main settings (environment, all optional; `--help` lists the rest):

| Setting | Default | What it does |
|---|---|---|
| `Q4_DRAFT` | `dflash` when the drafter folder is there, else `mtp` | `dflash`, `mtp`, `both` (experimental: each request switches by its acceptance) or `off` |
| `Q4_CACHE` | `1` | prompt cache (below) |
| `Q4_LANES`, `FERRITE_CTX` | `4`, `131072` | requests decoded at once and the context each holds (Spark and several cards) |
| `Q4_MODE` | `1x128k` | one 16 GB card: `1x128k`, `2x64k` or `4x32k` (the card holds one lane layout at a time) |
| `Q4_CARDS`, `Q4_SPLIT` | every RTX PRO 4000 Blackwell; even by weight | several cards: the cards in layer order (nvidia-smi index or UUID) and the first layer of each card after the first |
| `Q4_CPU_REPLICAS` | the largest of 8 / 4 / 2 / 1 that fits | one 16 GB card: copies of each RAM expert, on that many NUMA nodes (more copies, faster decode) |
| `Q4_PIECE_BUSY` | `1024` on a DGX Spark, `256` on the other setups | prompt rows read a pass while other requests generate: larger gives a new prompt its first token sooner and pauses the generating requests longer (about 0.4 s a pass at 1024 on a DGX Spark) |
| `Q4_PARK_GB` | `16` (8 on the 16 GB card) | park pool: conversations a lane gave up keep their state in host memory and resume on any lane |

Every launcher starts the engine with the settings its setup was measured with; each newer engine path that a setup has
not been measured with yet is off in its launcher and can be turned on from the environment (the launcher's
"release settings" lines name them).

**Tensor parallel over three cards (experimental, off by default).** The three-card launcher splits the layers over
the cards. Splitting every layer over three equal cards instead is:

```bash
Q4_TP=3 Q4_TP_SKEW=1 Q4_ASYNC_UP=1 Q4_TP_ARB=16 tools/serve-q4-3x-rtxpro4000.sh
```

`Q4_ASYNC_UP=1` must be given: the launcher sets it to 0 otherwise. `Q4_TP_SKEW=1` also turns on the drafter's window
ring, and skew turns itself off when the MTP drafter is loaded (use DFlash2). This mode's tokens differ from the layer
split's in the last bits (the partial sums are added in another order), and this release's tests do not cover it.

## How each setup works

- **One DGX Spark:** all weights in the Spark's unified memory. Decode and verify steps run as CUDA graphs; four lanes
  decode together, each with its own K/V and prompt cache.
- **Several cards:** the 40 layers are split over the cards in order; only the four 2,048-wide hyper-connection streams
  of each row cross a cut (peer copy where the cards allow it). The last card holds the head and the drafter. The PLE
  table (20.5 GB) and the embedding stay in host memory, where the CPU gathers the rows a step needs (about 2 KB a
  token); prompt-cache snapshots and the park pool are pinned host memory, so the cards keep their memory for K/V.
- **One 16 GB card + CPU:** the card holds the dense trunk, the drafter, the K/V and the routed experts real text picks
  most (a placement in `tools/q4-placements/`, made from routing counts over about a million tokens of agent sessions,
  prose, code and chat; about half of the routed picks land on the card). Every other expert lives in host memory on
  its NUMA node and is computed by pinned CPU workers with the card kernels' exact NVFP4 arithmetic, so **the tokens
  equal running every expert on a card**. Prompt pieces of 512 rows or more copy the layer's RAM experts to the card
  and run them there (prompt staging), with the same bits.

## Measured

How: served through the API, prompt cache off unless the row says otherwise, 256 generated tokens, greedy; a warm-up,
then A B B A with 3 runs a leg; median and min-max. Short prompts are 33-40 tokens (a coding task or a short essay); the
"8K prompt" rows are an unrelated background document followed by the same short tasks: 6,817 (code) and 7,432
(prose) tokens. They measure decoding after a long prompt: the reply is the same kind of text as on a short prompt. A
task about the long prompt itself gets a different reply, and drafting speed depends on the reply: the "8K source file"
rows send a whole source file of this repository (`crates/fe-gguf/src/lib.rs` at v0.12.2) and ask for one of its
functions (`shard_paths`) to be rewritten to return an error instead of panicking, 7,197 tokens; the reply quotes and
changes code and explains it, the drafter gets 2.9 tokens a step instead of 6.2, and it is about half as fast. The
"8K other text" rows are a different unrelated document (7,397 tokens) followed by the short essay task. Both kinds are
correct speeds of their task. Every reply is checked for repetition: a reply that repeats itself would make drafting
look far faster than it is, and the test suite fails such a measurement (`tools/gate`, more than 10% of a reply's
8-word sequences repeated; the replies here repeat none). The DGX Spark 1-request rows of 0.13.1:
A B B A against 0.12.1 (A = 0.12.1, B = 0.13.1), drafting on and off, a fresh server a leg, warm-up then 3 runs a leg
(6 a side); every reply of 0.13.1 is identical to 0.12.1's, and greedy output is identical with drafting on and off.

### One DGX Spark (0.13.1; rows marked 0.12.0 are build `887429b`, rows marked 0.12.1 / 0.12.2 those releases)

| | tok/s |
|---|---|
| code, 1 request, short prompt | 138.7 (138.0-139.9); 0.12.1 125.7 |
| prose, 1 request, short prompt | 58.0 (57.9-58.0); 0.12.1 52.7 |
| code / prose, 1 request, no drafting | 40.4 (39.8-40.4) / 40.3 (40.3-40.4); 0.12.1 37.1 / 37.0 |
| code / prose, 1 request, 8K prompt (unrelated document + the short task) (0.12.2) | 130.4 (129.8-130.7) / 51.7 (51.6-51.8); no drafting 36.6 / 36.5 |
| code, 1 request, 8K source file + a task about it | 73.1 (72.8-73.3); no drafting 39.6; first token 2.0 s; 0.12.1 66.7 |
| prose, 1 request, 8K other text + the short essay task | 51.3 (50.4-51.4); no drafting 39.6; first token 2.0 s; 0.12.1 47.1 |
| code, 4 requests at once, total (0.12.1) | 200.2 (199.7-201.1) |
| prose, 4 requests at once, total (0.12.1) | 122.2 (122.0-122.4) |
| code / prose, 4 requests at once on 8K prompts, total with prompt reading (0.12.1) | 72.0 / 55.4 (0.12.0: 45.8 / 38.9); the last first token after 10.0 / 10.4 s (0.12.0: 19.6 / 19.0 s) |
| prompt reading, 8K / 100K prompt (0.12.1) | about 3,690 / 3,480 tokens/s (first token 1.8-2.0 s at 8K, 28.7 s at 100K) |

### Several cards: three RTX PRO 4000 Blackwell 24 GB, PCIe 4.0, layers 0-14 / 15-29 / 30-39

This release (0.13.1), with the settings of `tools/serve-q4-3x-rtxpro4000.sh`: one request, short code prompt, 256
tokens, DFlash2: 290.0 tok/s (288.1-290.4), against 278.1 (276.9-278.6) for 0.12.1 in the same A B B A run (a fresh
server a leg). 0.12.1 in its own release run: 280.2 (275.2-281.3). Four requests at once on short code (0.12.1): about
420 tok/s in total.

Build `4eac66a` (the same engine settings): no drafting 86.9 code / 87.1 prose; prompt reading at 8K 6,190-6,640
tokens/s (first token 1.04-1.17 s). Prose with DFlash2, requests at once (total): 1: 114.1 (109.3-116.8), 2: 176.0
(175.8-176.0), 4: 241.7 (241.6-241.7).

A fourth, slower card (an RTX 5060 Ti holding layers 0-5) made every cell 4-8% slower: three 24 GB cards already hold
4 x 128K, so it stays out by default.

### One RTX 5060 Ti 16 GB + CPU (build `7fb8082`, 8 copies of each RAM expert, 1 x 128K)

Measured with two AMD EPYC 7313 (16 cores each, 8 NUMA nodes), 256 GB DDR4, the card on PCIe 4.0 x8.

| | tok/s |
|---|---|
| code, 1 request, short prompt, DFlash2 (0.13.1, A B B A against 0.12.1) | 152.9 (152.6-153.3); 0.12.1 147.9 (147.8-148.2) |
| code / prose, 1 request, short prompt, DFlash2 | 149.2 (147.4-151.0) / 64.8 (64.3-65.3) |
| code / prose, 1 request, no drafting | 54.2 (54.2-54.2) / 53.6 (53.4-53.6) |
| code / prose, 1 request, short prompt, DFlash2 (0.12.2) | 146.6 (146.1-147.1) / 63.5 (63.3-63.7) |
| code, 1 request, 8K source file + a task about it, DFlash2 (0.12.2) | 89.9 (89.7-90.2); no drafting 55.8; first token 4.4 s |
| prose, 1 request, 8K other text + the short essay task, DFlash2 (0.12.2) | 58.8 (58.6-58.9); no drafting 53.2; first token 5.1 s |
| prompt reading, 8K / 32K / 100K prompt | 1,361 / 1,399 / 1,398 tokens/s (first token 4.97 / 19.50 / 61.50 s) |
| 1 copy of each RAM expert (about 85 GB less host memory): code / prose, DFlash2 | 128.1 / 56.6 |

Requests at once by `Q4_MODE` (build `5d600b6`, DFlash2, short prompts; total, per request in brackets):

| mode | requests | code | prose |
|---|---|---|---|
| 1 x 128K | 1 | 141.1-141.4 (150.2-150.7) | 63.3-63.8 (64.8-65.3) |
| 2 x 64K | 2 | 182.6-183.5 (98.7-99.4) | 88.7-89.3 (45.8-46.1) |
| 4 x 32K | 4 | 207.1-207.3 (57.0-57.1) | 108.7-108.9 (28.8-28.9) |

### Prompt cache

Each lane keeps snapshots at the end of the system prompt and at every reply start; a later turn of the same
conversation resumes from the longest match. Conversations a lane gives up go to the park pool and resume on any
lane. Replies with the cache equal replies without it, on every turn checked.

| | first token, later turn | first token, cold |
|---|---|---|
| One DGX Spark, 100,085-token conversation | 0.23-0.24 s | 28.7 s |
| One DGX Spark, 13,500-token conversation | 0.18-0.23 s | 4.0 s |
| One DGX Spark, 8 conversations of about 8,900 tokens, back to one of them | 0.23 s | 2.9 s without the park pool |
| One 16 GB card, 13.5K-token chat with a tool call, turns 2 / 3 | 0.45 / 0.29 s | 9.5 s |
| One 16 GB card, 83.6K-token chat, turns 2 / 3 | 0.46-0.48 / 0.38 s | 59.7 s |

## Accuracy

During development the engine was checked layer by layer against a PyTorch implementation of the model that reads
the same NVFP4 checkpoint (a development tool, not part of this repository). Every release-tier output check compares
against fixed reference outputs.

Other checks, each setup: a verify step gives the same bits as plain decode, four requests together give each the
tokens it gets alone, the prompt cache and the chunk size do not change a token, and the CPU expert kernel equals the
card kernels bit for bit (1,048,576 of 1,048,576 outputs). They run as the gate suite's profiles `qwen4-gb10`,
`qwen4-rtxpro4000x3` (several cards) and `qwen4-5060ti` (`tools/gate`); their accuracy cells need the reference's
outputs and report SKIP without them.

## Known limits

- **Text only.** The vision tower is not served.
- **Follow-up turns read the previous reply again.** The chat template drops the previous turn's reasoning from the
  history, so a new turn's prompt no longer matches what was decoded; the cache resumes at the end of the previous
  prompt and reads the reply as prompt (about 0.1 s for a 300-token reply on a DGX Spark).
- **One 16 GB card:** one `Q4_MODE` at a time (every lane has its own K/V), x86_64 with AVX2 only, and prompt
  reading is bound by the experts in host memory (about 1,400 tokens/s).
- **`Q4_DRAFT=both`** is experimental and is not faster than the better single drafter in any measured cell.
- **The DFlash2 drafter's licence is unstated**; MTP is the drafter that ships with the model.
