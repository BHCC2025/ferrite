# GLM-5.3 on Ferrite (engine only, experimental)

Ferrite 0.10.0 adds an engine for GLM-5.3, a 753B-parameter mixture-of-experts model: `fe-server --features glm`,
started with `--engine glm`. The model is far larger than the cards, so the engine splits it between them and the
host: every layer's attention, dense parts and the most-used routed experts run on the cards; the other routed
experts stay in host RAM and are computed there by a CPU pool (`crates/fe-tq`). Nothing is moved after the load.

> **The model is not published, and the converter is not in this repository.** The engine reads one model folder
> format, `glm53-t-v1` (below), made from the released FP8 checkpoint by a quantizer that is not part of Ferrite. Until
> a folder in that format is published, this engine is source code you can read and build, not a setup you can run.

- **Status:** experimental. Developed and measured on one machine (below). One request at a time.
- **Context:** up to 128K tokens (131,072).
- **What it serves:** chat with reasoning ("thinking"), tool calls in GLM's own format (returned as OpenAI tool calls), and
  streaming, through the same OpenAI-compatible API as every other Ferrite engine.

## What it was measured on

One machine, the only one the engine has run on:

| Part | What it is |
|---|---|
| Cards | four: three RTX PRO 4000 Blackwell (24 GB) and one RTX 5060 Ti (16 GB), NVIDIA driver 595.99, CUDA 13 `ptxas` |
| CPU | two sockets, AMD EPYC 7313 (16 cores each), 8 NUMA nodes |
| Memory | 256 GB (16 x 16 GB, all eight channels of each socket populated) |
| OS | Ubuntu 24.04 |
| Disk | the model folder is about 290 GB (20 GB of non-expert tensors, 271 GB of routed experts) |

The folder used there places 3,426 routed experts (48 GiB) on the cards and 16,030 (222 GiB) in RAM. The RAM share is
what makes the host memory size a hard requirement: with less memory the folder needs a different card / RAM split.

## Speed (measured)

Generated tokens per second for one request, served with a 128K-token context window on the machine above, greedy
decoding, the launch settings below. Each figure is the mean of at least 4 runs.

| Request | Tokens/s |
|---|---|
| Code, no drafting (`GLM_DRAFT=0`) | 17.1 |
| Code, drafted (MTP) | 25.0 |
| Agent turn (Pi coding-agent prompt), drafted | 25.0 |
| Prose, drafted | 24.8 |
| Edits (four edit tasks, the model rewriting given code), drafted | 29 to 31 |

Two pass-shape switches each measured **+2.0%** on top of these, with the same output, and are still **off by default**:
`GLM_TQ_CHAIN=1` and `GLM_FILL=1` (below).

Drafting never changes the output: a drafted reply is token for token the reply without drafting.

## Model folder `glm53-t-v1`

Only the routed experts are re-quantized; every other tensor is the released FP8 / BF16 one, byte for byte.

    manifest.json            format "glm53-t-v1", the formats used, the card / RAM pools, one entry per layer
    config/                  config.json, generation_config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja, LICENSE
    heat.safetensors         router pick counts per expert (for placement at load time)
    base/globals.safetensors embeddings, final norm, lm_head (BF16)
    base/Lxx.safetensors     non-expert tensors of layer xx (00-77, 78 = the MTP layer), original names and dtypes
    experts/Lxx.bin          the 256 routed experts of layer xx (03-77, 78), expert after expert
    experts/Lxx.json         index of that file: per expert its pool hint (card or RAM), NUMA node hint, format, offset, CRC-32

Expert weights are in the t layout: rows cut into superblocks of 256 weights, `w = D * sc * (q - 2^(B-1))` with one
float16 `D` per superblock, a signed scale per group of 8, 16 or 32, and B-bit codes (B = 2, 3 or 4). The formats are
mixed per expert (2.2 to 4.6 bits a weight, about 3.15 on average in the folder above). `crates/fe-glmt` and
`crates/fe-tq` hold the card and CPU kernels for it, which compute the same bits.

## Build

```bash
cargo build --release -p fe-server --features glm -p fe-glm
```

As with the other card engines, the kernels are built for the card `nvidia-smi` reports; `FE_KARCH=sm_120a` sets it
when the build machine has no card.

## Start

```bash
M=/path/to/glm53-t-v1-folder
GLM_CUTS=18,38,58 GLM_PF_NEAR=0,1,2,3 GLM_ENGINE_CPU=35 \
GLM_MTP=1 GLM_DRAFT_POLICY=conf GLM_DRAFT_COST=1 GLM_DRAFT_CAL=1 GLM_PREFIX=1 \
GLM_PF_ROWS=8192 GLM_PF_W=1024 GLM_PF_T=128 GLM_PF_CPU_ROWS=800 GLM_PF_CPU_MIN=32 GLM_PF_REG=0 GLM_PF_STAGE_ALL=2 \
GLM_PF_HALVES=1 GLM_PF_ASYNC_Y=1 GLM_PF_SHARED_SIDE=1 GLM_PF_DEAL=1,1,1,1 GLM_PFA2=15 \
GLM_SGU=1 GLM_K2=1 GLM_GW=1 GLM_GD=1 GLM_KCOPY=1 GLM_TQ_REC=1 GLM_HOST_CPUS=1 GLM_RESERVE_MIB=2048 \
target/release/fe-server --engine glm --model-dir $M/config --weights-dir $M \
  --max-model-len 131072 --served-model-name glm-5.3 --host 0.0.0.0 --port 8000
```

These are the settings the speeds above were measured with. Most of them turn on engine paths that passed their
bit checks and are kept off by default in the code until they are measured on more than one machine. The first line is specific to the machine: the layer split for its four cards in chain order (the 16 GB card
first), the NUMA nodes of the cards' socket, and a CPU for the engine thread outside the pool's cores.

Loading reads the whole folder and places the RAM experts on their NUMA nodes: about 30 minutes on the machine above
(measured, model folder on a hard disk).

## Settings

All of them are environment variables read at start. Defaults are the code's; "measured setting" is the value in the
launch command above.

### Placement and memory

| Variable | Default | What it does |
|---|---|---|
| `GLM_CARDS` | every visible card | CUDA ordinals in chain order |
| `GLM_CUTS` | the load planner's split by each card's free memory | first layer of every card but the first (measured setting 18,38,58) |
| `GLM_PF_ROWS` | the context | most rows of one prompt pass (measured setting 8192) |
| `GLM_RESERVE_MIB` | 768 | card memory left free after the load (measured setting 2048) |
| `GLM_MIN_FREE_MIB` | 512 | host memory that must stay free while the RAM experts load |
| `GLM_PF_NEAR` | unset (no host stage) | NUMA nodes of the cards' socket: uploads from the far socket go through a stage there |
| `GLM_ENGINE_CPU` | unset | the CPU the engine thread runs on (left out of the CPU pool) |
| `GLM_HOST_CPUS` | off | `1`: the engine thread during the load and the CUDA driver threads on the second half of the CPUs, or on a CPU list |
| `GLM_LAYERS` | all | load only the first N layers (development) |

### Requests, drafting and the prompt cache

| Variable | Default | What it does |
|---|---|---|
| `GLM_MTP` | off | load the model's MTP layer; drafting is on whenever it is loaded |
| `GLM_DRAFT` | on (with MTP) | `0` switches drafting off |
| `GLM_DRAFT_POLICY` | the cost model's draft count per pass | `conf`: draft chains gated by the draft's confidence (measured setting) |
| `GLM_DRAFT_COST`, `GLM_DRAFT_CAL` | off | `1`: the gated chain's cost-aware stop; hit chances from the measured prior |
| `GLM_DRAFT_COPY` | off | `N`: copy drafting, up to N tokens copied from the prompt where the reply repeats it (edits) |
| `GLM_DRAFT_COPY2` | off | `1`: copy runs by match length, copy against MTP by expected tokens per ms (with `GLM_DRAFT_COPY`) |
| `GLM_PREFIX` | off | `1`: a request that starts with the previous one's tokens resumes at the common prefix (the prompt cache) |
| `GLM_PARK` | off | `RAM_MIB[,DISK_MIB]` (with `GLM_PREFIX=1`): keeps the rows of conversations the cards no longer hold, restored at the longest common prefix; files in `GLM_PARK_DIR` (default `/var/tmp/ferrite/glm-park`) |
| `GLM_HYBRID_ROWS` | 176 | prompts below this many rows go through decode steps, longer ones through the prompt path (same bits) |
| `GLM_GRAPH` | on | `0`: eager launches instead of one CUDA graph per card and step |
| `GLM_SELFCHECK` | off | `1`: after each request its tokens are run again teacher-forced; every greedy token must be the top-1 there |
| `GLM_CTL` | unset | a control file read between requests (`key=value` lines; see `crates/fe-server/src/glm.rs`) |

### Engine paths (same output on or off)

| Variable | Default | What it does |
|---|---|---|
| `GLM_TQ_CHAIN` | off | `1`: the CPU lane of a drafted pass as one chain of calls on the CPU pool. Measured +2.0% |
| `GLM_FILL` | off | `1`: each pass starts with the pending token and the first draft while the deeper drafts are made. Measured +2.0% |
| `GLM_TQ_REC` | off | `1`: the RAM experts' inputs converted and copied off the engine thread |
| `GLM_SGU`, `GLM_K2`, `GLM_GW`, `GLM_GD`, `GLM_KCOPY` | off | `1`: card kernel variants (joined shared-expert GEMM, second kernel set, wide-tile and deep FP8 GEMMs, kernel copies) |
| `GLM_PF_*` (`W`, `T`, `CPU_ROWS`, `CPU_MIN`, `REG`, `STAGE_ALL`, `HALVES`, `ASYNC_Y`, `SHARED_SIDE`, `DEAL`), `GLM_PFA2` | see the code | prompt-path shape: window and tile rows, RAM experts computed in place for short passes, staging, overlap |
| `GLM_TQ_MERGE`, `GLM_LANE_DYN`, `GLM_FILL_B2`, `GLM_FILL_DEPTH`, `GLM_PAR_LAUNCH`, `GLM_CUT_HELP`, `GLM_DENSE_JOIN`, `GLM_DFLAGS`, `GLM_MTP_EARLYCU`, `GLM_PRELAUNCH`, `GLM_FAST_CONF`, `GLM_DRAFT_PROBE` | off | further pass-shape switches; each was measured and none gained enough to keep on |
| `FE_TQ_SMT`, `FE_TQ_XPF`, `FE_TQ_MIRROR`, `FE_TQ_KSB` | off | CPU pool variants (SMT helpers, prefetch, cross-socket mirror rows, superblock passes); measured, not kept |

Every variable above is read in `crates/fe-server/src/glm.rs`, `crates/fe-glm` or `crates/fe-tq`, where the comment next
to it says exactly what it changes.

## Limits

- One request at a time; others wait in the queue.
- No pictures.
- The engine was developed for one machine; another card / RAM mix needs its own `GLM_CUTS`, `GLM_PF_NEAR` and a
  model folder whose card / RAM split fits it.

## Test tools

`crates/fe-glm` has `glm-tf` (teacher-forced runs and the bit checks against a reference dump) and `glm-ramtest`;
`crates/fe-tq` has `tq-check`, `tq-bench`, `tq-batch` and `tq-dec` (the CPU kernels against the reference arithmetic).
`crates/fe-tq/cref` holds a C reference kernel, built only by the test feature `cref`.
`crates/fe-server/tests/glm_tool_args.rs` checks GLM tool calls through the API with the model's tokenizer and template;
set `FE_GLM_DIR` to a `glm53-t-v1` folder's `config/` to run it (it is skipped without one).
