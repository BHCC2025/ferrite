# Changelog

Notable changes to Ferrite, newest release first. Every section below is a tagged release that is published and
available. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.14.4] - 2026-12-31

### Changed

- **Muse-Glimmer-1.5-30B generates faster with several requests at once, with the same output.** Short tasks, greedy,
  DFlash2 drafting, default settings; total tok/s for 4 requests at once, the median of 3 runs, against the same tests
  of 0.14.3:
  - **One RTX PRO 4000 Blackwell**: code 193 -> 209, prose 132 -> 144.
  - **Two RTX PRO 4000 Blackwell, tensor parallel**: code 296 -> 318, prose 203 -> 216.
  - **One DGX Spark**: code 95 -> 100, prose 66 -> 69.
  - **Two DGX Sparks, tensor parallel**: code 140 -> 147, prose 103 -> 108.
- One request at a time is not faster: the same speed on RTX cards and on two DGX Sparks, about 2% slower on one DGX
  Spark (code 42.1 -> 41.1, prose 21.6 -> 21.1).
- What changed:
  - the drafter scores only as many drafts as each request uses, instead of the longest count of all requests;
  - its attention takes two rows a block when three or more requests draft;
  - the generation kernels copy weights and inputs to the GPU's shared memory in separate threads;
  - two cards in one process: a card reads its own half of a sum in place, without a copy to itself.
- docs/muse.md describes `Q4_VERIFY_ROWS`, how many tokens one step checks over all requests. The default stays 16:
  64 is faster for short code tasks and slower for long prompts, 4 at once.
- Known issue in the gate suite's `tools` check, not in the engine: on one card and on one DGX Spark, one of its two
  follow-up conversations still fails, as in 0.14.3 (see there).
- Version 0.14.4. The other models' engines are unchanged.

## [0.14.3] - 2026-12-28

### Changed

- **Muse-Glimmer-1.5-30B generates faster on every setup, with the same output.** Short tasks, greedy, DFlash2 drafting,
  default settings; total tok/s for 1 request and for 4 at once, the median of 3 runs, against the same tests of
  0.14.1 (0.14.2 changed no engine code):
  - **One RTX PRO 4000 Blackwell** (+6% to +18%): code 85 -> 91, 4 at once 168 -> 193; prose 46.0 -> 48.6, 4 at once 112 -> 132.
  - **Two RTX PRO 4000 Blackwell, tensor parallel** (+24% to +52%): code 114 -> 141, 4 at once 197 -> 296; prose 64 -> 80, 4 at once 133 -> 203.
  - **One DGX Spark** (+4% to +12%): code 40.6 -> 42.1, 4 at once 85 -> 95; prose 20.7 -> 21.6, 4 at once 58.6 -> 66.
  - **Two DGX Sparks, tensor parallel** (+15% to +36%): code 47.0 -> 54.0, 4 at once 103 -> 140; prose 29.4 -> 35.5, 4 at once 76 -> 103.
- What changed, each with a switch that turns it off:
  - the DFlash2 drafter's bf16 projections run on tensor cores (`MUSE_DF_GEMVB=0`), on every setup;
  - tensor parallel: a rank computes a layer's query, key, value and gate rows in one launch instead of four, bit for bit
    the same (`MUSE_QKVG1=0`);
  - tensor parallel: the DFlash2 drafter is split over both cards or both DGX Sparks instead of running on the first one
    (`MUSE_DF_TP=0`).
- **Two DGX Sparks: both nodes now need the drafter's folder at the same path.** The launcher stops with a message when
  the second node does not have it; copy the folder there, or set `MUSE_DF_TP=0`.
- docs/muse.md describes `MUSE_DRAFTS` and `Q4_DRAFT_ADAPT`, the settings for how many drafts a step checks.
- Known issue in the gate suite's `tools` check, not in the engine: on one card and on one DGX Spark, one of its two
  follow-up conversations fails. Its made-up tool returns a file's text for a directory listing, and the model keeps checking instead of
  answering. 0.14.2 and 0.14.3 give the same replies there word for word (32 of 32 conversations on one card).
- Version 0.14.3. Prompt reading and the other models' engines are unchanged.

## [0.14.2] - 2026-12-22

### Fixed

- **Muse-Glimmer-1.5-30B: tool calls with a wrong name reach the right tool.** The model often writes a call's name in
  the `tool.function` form of its chat template's examples (`bash.bash`, `bash.exec`, `functions.read`) while the
  message itself is addressed to the plain tool (`bash`). Ferrite passed the written name on, so a coding agent
  answered "tool not found": 42 of 67 calls in a test of 64 requests with four tools, 0 of 67 now. The order is: the
  written name when it is an offered tool, then the tool the message is addressed to, then the one part of a dotted
  name that is an offered tool; any other name is passed on as written. The arguments are now read with that tool's
  schema too.
- The functions of a namespace tool (`{"type": "namespace", "tools": [...]}`) are known to the reply parsers as
  `namespace.function`, so their arguments get the schema's types.

### Added

- Gate suite: a `tools` check (`tools-quick` and two planted faults) in the quick tier of every profile. It sends 32
  requests with a coding agent's four tools, half of them streamed, then goes on with a tool result in two
  conversations. It fails on a tool that was not offered, arguments that do not fit the schema, call markup in the
  answer, or an answer that does not use the result.

### Changed

- Version 0.14.2. No kernel, model or scheduler code changed since 0.14.1.

## [0.14.1] - 2026-12-21

### Changed

- **Muse-Glimmer-1.5-30B reads prompts faster on every setup, with the same output.** Prompt speed with the DFlash2
  drafter loaded, as served, prompt cache off, A B B A against 0.14.0 in this release's tests (3 runs a side, the
  median and the range of the runs; every exactness cell equal to the references, so the tokens are 0.14.0's):
  - **One RTX PRO 4000 Blackwell**: 2,973 tok/s at a 3.3K-token prompt (0.14.0: 2,705), 2,717 at 25K (2,434),
    2,198 at 100K (1,942), +10-13%; a 100K-token prompt's first token after 45.5 s (51.4 s). Without the drafter
    +2-8%.
  - **Two RTX PRO 4000 Blackwell, tensor parallel**: 4,562 tok/s at 3.3K (3,261), 4,352 at 25K (3,046), 3,669 at
    100K (2,621), +40-43%; first token after 0.72 s at 3.3K (1.01 s), 5.74 s at 25K (8.20 s), 27.2 s at 100K
    (38.1 s). Without the drafter +31-33%.
  - **One DGX Spark**: 2,189 tok/s at a 6.4K-token prompt (0.14.0: 1,836), 2,068 at 25K (1,705), +19-21%; first token
    after 2.92 s at 6.4K (3.48 s), 12.1 s at 25K (14.6 s).
  - **Two DGX Sparks, tensor parallel**: 2,957 tok/s at a 6.4K-token prompt (0.14.0: 2,041), 2,858 at 25K (1,964),
    +45%; first token after 2.16 s at 6.4K (3.13 s), 8.74 s at 25K (12.72 s).
  - Decode speed is unchanged (-0.7% to +2.5% in the same tests).
- What changed, each with a switch that turns it off:
  - Prompt attention: 15 rows a block with the next key / value tile loading while one is computed, for the global
    layers (NVFP4 K / V) and the sliding ones (bf16 K / V). `MUSE_PF_ATTN=base`: the 8-row kernels, whose bf16 form
    now also loads the next tile ahead.
  - Two RTX cards (tensor parallel in one process): a prompt piece runs in two row halves on two streams, so one
    half's sums between the cards run while the other half computes (`MUSE_TP_HALVES=0`: whole pieces, which
    still send the first rows of each sum early; `MUSE_TP_OVERLAP=0`: not that either).
  - Two DGX Sparks: the same idea over the link between the nodes (`MUSE_PF_SPLIT=0` on both nodes: whole pieces).
    The link's exchanges use 6 blocks of the GPU for Muse, leaving the rest to the other half's compute
    (`FE_ROCE_CHUNK_GRID=<blocks>` sets another count; other engines keep one block an SM), and the sums arrive in
    bf16, the precision the next step reads them in (`MUSE_SUM16=0`: f32).
  - The DFlash2 drafter's pass over the prompt uses the prompt GEMM kernel for its input layer and skips the context
    rows its ring would overwrite within the same prompt (`MUSE_PFG_WIDE=0` and `MUSE_DFL_SKIP=0`: as before).
  - The fused residual add and norm no longer writes an f32 copy that nothing reads (`MUSE_PF_HF=1`: writes it), the
    norm kernels keep each row in registers, and on one card the attention output projection writes bf16, the
    precision the next step rounds it to (`MUSE_O16=0`: f32; the gain was measured on DGX Spark).
- Muse decode on one card runs each step's layers as a CUDA graph, captured once a shape (`MUSE_GRAPH=0`: decode
  CUDA graphs off, eager launches). Tensor parallel keeps eager launches; `MUSE_TP_SYNC=flags` (two or three cards of
  one machine) syncs the cards on the GPU instead: experimental, opt-in, and not covered by the release tests.
- Version 0.14.1.

### Fixed

- `tools/serve-muse-gb10-tp2.sh` ignored `FERRITE_BIN` and always started the checkout's own build, so the gate
  suite's `--build` / `--ref-build` did not pick the binaries of a `muse-gb10-tp2` run; it now starts `FERRITE_BIN`,
  with `muse-follow` from beside it.

### Added

- Gate suite: `speed-prefill` cells (prompt speed A B B A against `--ref-build`): in the release tier of `muse-gb10`
  and `muse-gb10-tp2`, and with `speed-prefill-dfl` (drafter on) in the full tier of `muse-rtxpro4000` and
  `muse-rtxpro4000-tp2`. `musev-pbench` and `muse-tppbench` take `--dflash` (the drafter loaded as served, with a
  hash of its context after each prompt); `fp4-peak` measures bf16 MMA and read bandwidth by buffer size.

## [0.14.0] - 2026-12-21

### Added

- **Muse-Glimmer-1.5-30B (NVFP4) engine** (`--engine muse`, `cargo build -p fe-server --features muse`): text,
  pictures (JPEG, PNG, WebP, GIF) and short video (animated GIF or WebP) through `image_url` / `video_url` message
  parts (`data:` or `http(s)` URLs), the DFlash2 drafter (lossless), the 13 global layers' K / V in NVFP4 on RTX
  cards (`MUSE_GLOBAL_KV`), a 262,144-token context and 4 requests at once, with the prompt cache. The model is not
  part of Ferrite: the checkpoint and its drafter are downloaded from their own Hugging Face repositories under their
  own terms (Apache 2.0 and the Muse Glimmer Usage Policy). Guide: [docs/muse.md](docs/muse.md). Four setups, short
  code / prose tasks, tok/s at 1 / 2 / 3 / 4 requests at once (total):
  - **One RTX PRO 4000 Blackwell** (`tools/serve-muse-rtxpro4000.sh`): code 85 / 133 / 159 / 169, prose
    46 / 72 / 98 / 114; a 216K-token prompt's first token after 148 s.
  - **Two RTX PRO 4000 Blackwell, tensor parallel in one process over P2P** (`MUSE_TP_WORLD=2
    tools/serve-muse-rtxpro4000-tp3.sh`, or `MUSE_CARDS=a,b` naming the two cards; `--features muse-tp`): code
    113 / 161 / 190 / 197, prose 63 / 93 / 122 / 134; a 216K-token prompt's first token after 101 s, then 75 tok/s.
    The launcher takes three cards by default; three cards work but were slower than two on the test machine, whose
    third card is on PCIe x8.
  - **One DGX Spark** (`tools/serve-muse-gb10.sh`): code 39.5 at 1 request, 83.9 at 4; prose 20.2 / 57.6.
  - **Two DGX Sparks, tensor parallel over the direct link** (`tools/serve-muse-gb10-tp2.sh`, `muse-follow` on the
    second node): code 47.1 at 1 request, 103.3 at 4; prose 29.6 / 75.4.
- **Qwen4-35B-A3B tensor parallel over three RTX PRO 4000 Blackwell (experimental, off by default)**: `Q4_TP=3` with
  `tools/serve-q4-3x-rtxpro4000.sh` splits every layer over the three cards instead of giving each card a run of
  layers (Gated DeltaNet layers by key heads, attention by K / V group, routed experts by id, the output layer by
  vocabulary slice; K / V, prompt-cache snapshots and the park pool on every rank), with `Q4_TP_SKEW`, `Q4_ASYNC_UP`
  and `Q4_TP_ARB` for prompt overlap. Its tokens differ from the layer split's in the last bits (the partial sums
  are added in another order), and this release's tests do not cover it; the layer split stays the default.
- `/health` reports the commit the binary was built from (`build`, from `FE_BUILD_ID` at build time; `dev` otherwise).
- `FE_TEMPLATE_DATE=YYYY-MM-DD` pins the date a chat template writes into the prompt (`strftime_now`), so test
  references stay valid on other days.
- Scheduler: `Q4_DRAFT_LANES` / `Q4_DRAFT_EMA` limit drafting to the requests whose drafts are being accepted once more
  than that many requests decode (default 0: every request drafts, as before; Muse: `MUSE_DRAFT_LANES` /
  `MUSE_DRAFT_EMA`).
- Gate suite: profiles `muse-rtxpro4000`, `muse-rtxpro4000-tp2`, `muse-gb10`, `muse-gb10-tp2`; a `vision` check
  (pictures and video with answer patterns, test pictures made by `tools/gate/vision/make_images.py` and
  `make_video.py`) and a `runaway` check (real tasks with the model's own settings must end by themselves).

### Fixed

- Gate client: `answer()` dropped the first character of every streamed piece, so the later turns of multi-turn
  scenarios were built from cut replies. References made before this release carry those prompts; make them again
  with `--make-refs` before an exact run.
- Chat templates: every dash form of the `{% generation %}` tags is stripped (`{%- generation %}` too).
- The prompt-lookup copier no longer proposes picture rows: with the text before a picture, a non-streamed request
  could send a picture id to the decode step.

### Changed

- Version 0.14.0.
- Qwen4-35B-A3B on one RTX 5060 Ti 16 GB + RAM: about 2% slower than 0.13.1 in this release's speed check (one
  request, short code: 150.2 tok/s, runs 149.7-150.7, against 152.9, runs 152.2-153.2). The other Qwen4 setups
  measured level with 0.13.1 (DGX Spark -0.1%, three RTX PRO 4000 -0.4%).

## [0.13.1] - 2026-12-09

### Changed

- **Qwen4-35B-A3B decodes about 10% faster on one DGX Spark, with the same output bit for bit.** One request, 256
  tokens, DFlash2 drafting, A B B A against 0.12.1 (6 runs a side; every reply identical to 0.12.1's): short code
  138.7 tok/s (0.12.1: 125.7), short prose 58.0 (52.7), an 8K source file with a task about it 73.1 (66.7), 8K other
  text with a short essay task 51.3 (47.1); no drafting 40.4 (37.1). The weights are unchanged. What changed:
  - **Certified FP8 screen of the output layer** (`Q4_LMSCREEN`, on by default): a greedy step first reads an FP8
    (e4m3) copy of the output layer (0.51 GB more memory) with a strict bound on each score's error, then recomputes
    only the tokens that could still win with the full bf16 arithmetic. The chosen token is the same as without the
    screen; a step where the bound cannot settle it uses the full layer. Sampled requests read the full layer as
    before.
  - **Decode expert kernels that work a run of experts at a time** (`Q4F_MOE_GUR`, `Q4F_MOE_DNR`): gate/up and down
    in fewer launches, packed scale loads, the shared expert folded into the same grids. DGX Spark only; the
    discrete-card launchers keep the 0.12.1 expert path until it is timed there.
  - **Drafter and commit replay overlap**: the DFlash2 drafter's uploads are ordered on the engine stream instead of
    waiting for the whole device, no host syncs around its context write (`Q4_DFL_HSYNC`), the linear-attention
    commit replay of all layers in two launches (`Q4_REPLAY_LAY`) and the engine stream at high priority (`Q4_HIPRI`).
- **The other setups gain 3-4%** from the FP8 screen and the drafter overlap (their expert kernels are unchanged):
  short code, one request, DFlash2, A B B A against 0.12.1: three RTX PRO 4000 290.0 tok/s (0.12.1: 278.1), an RTX
  5060 Ti with the CPU 152.9 (147.9). Their exact-output tests match the same references as 0.12.1.
- Version 0.13.1.

## [0.13.0] - 2026-12-07

### Added

- **One-command install for Qwen4-35B-A3B** (`scripts/install-qwen4.sh`;
  `curl -fsSL https://raw.githubusercontent.com/BHCC2025/ferrite/main/scripts/install-qwen4.sh | bash`): picks the
  setup for the machine (one DGX Spark, two or more RTX PRO 4000 Blackwell cards, or one 16 GB RTX 50 card + CPU;
  `--setup` overrides it), checks the GPU, memory, disk and port, builds only the Qwen4 engine from source (into
  `target-q4/`, so a Qwen3.8-27B build in the same folder stays), downloads the checkpoint at its pinned revision,
  starts the server (or a systemd user service with `--service`) and sends a test request. The DFlash2 drafter, whose
  licence is unstated, is downloaded only when the user says yes or passes `--dflash2`. No `sudo`; a second run skips
  finished steps. Tested end to end on one DGX Spark, three RTX PRO 4000 and one RTX 5060 Ti + CPU.
- `scripts/ferritectl.sh`: Qwen4 targets `q4` (this machine's setup), `q4-spark`, `q4-cards`, `q4-16gb`.

### Changed

- `scripts/check-deps.sh --build --features LIST`: cuBLASLt is checked only when the 27B engine (`ferrite`) is built;
  the Qwen4 engine (`q4`) does not link it.
- Version 0.13.0.

## [0.12.3] - 2026-12-07

### Changed

- **Docs (`docs/qwen4.md`): what the Qwen4-35B-A3B 8K speeds measure.** The 8K figures of 0.12.2 (one DGX Spark: 130.4
  tok/s code, 51.7 prose) are an unrelated background document followed by the short tasks, so the reply is the same
  kind of text as on a short prompt; the rows now say so. Added, measured on 0.12.2 (A B B A, drafting on and off),
  a code task about the long prompt itself: a whole source file of this repository (`crates/fe-gguf/src/lib.rs`, 7,197
  tokens with the task) and a request to rewrite one of its functions. The reply quotes and changes code, the drafter
  gets 2.9 tokens a step instead of 6.2, and it is about half as fast: 66.7 tok/s on one DGX Spark and 89.9 on one RTX
  5060 Ti + CPU (no drafting 36.6 / 55.8). A short essay after 7,397 tokens of other unrelated text: 47.2 / 58.8 (no
  drafting 36.5 / 53.2). One RTX 5060 Ti + CPU on 0.12.2, short prompts: 146.6 tok/s code, 63.5 prose. Every reply
  repeats none of its 8-word sequences, and output is identical with drafting on and off. No code change.
- Version 0.12.3.

## [0.12.2] - 2026-12-07

### Fixed

- **Withdrawn: the Qwen4-35B-A3B speeds on 8K prompts published with 0.12.0 and 0.12.1.** The test suite's long prompts
  asked the model to continue generated text with no task, and the replies repeated one sentence over and over (up to
  94% of a reply's 8-word sequences were repeats). Drafting accepts a repeating reply almost whole, so those figures
  were not speeds: one request on an 8K prompt, 108.6 tok/s code / 141.7 prose; the MTP / DFlash2 / both 8K rows
  (92.0 / 108.4 / 93.3 code, 143.2 / 141.4 / 131.9 prose); four requests on 8K prompts, 66.9 / 71.8 (0.12.0: 45.0 /
  50.3). The first-token times and prompt-reading rates were not affected. Measured again on one DGX Spark with real
  tasks after the document (`docs/qwen4.md`):
  - one request, 8K prompt, DFlash2: 130.4 tok/s code, 51.7 prose (no drafting 36.6 / 36.5); MTP 71.0 / 46.8 (an
    unrelated document followed by the short task: see 0.12.3);
  - four requests at once on 8K prompts, total with prompt reading: 72.0 tok/s code, 55.4 prose (0.12.0: 45.8 /
    38.9), the last first token after 10.0 / 10.4 s (0.12.0: 19.6 / 19.0 s).
- **Test suite (`tools/gate`):** the long-prompt speed and streams cells send the document followed by a real task
  (`prompts.bench_task`, the same tasks as the short cells) instead of a bare continuation, and every speed and streams
  cell fails when a reply repeats itself (more than 10% of its 8-word sequences repeat an earlier one), whatever the
  cell expects. The check tests itself at every start.

### Changed

- Version 0.12.2.

## [0.12.1] - 2026-12-07

### Changed

- **Qwen4-35B-A3B on one DGX Spark** (`tools/serve-q4.sh`), the same output tokens as 0.12.0:
  - A prompt that arrives while other requests are generating is read 1,024 rows a pass instead of 256
    (`Q4_PIECE_BUSY`). Four requests on 8K prompts: the last first token after about 10 s instead of 19 s, and 66.9
    tok/s in total on code (was 45.0) and 71.8 on prose (was 50.3), prompt reading included (these two speeds are
    withdrawn: see 0.12.2). The requests already
    generating pause for about 0.4 s a pass while a long prompt is read (about 0.2 s before).
  - Decode kernels: programmatic dependent launch with an L2 weight prefetch (`Q4_PDL`, `Q4_PDL_PF`), the MoE tail
    in one launch for steps of up to 4 rows (`Q4F_MOE_TAIL`, `Q4F_MOE_TAIL_ROWS`) and DFlash2 draft candidates from
    the first 131,072 tokens of the vocabulary (`Q4_DFLASH_VOCAB`; the verify still scores all of them). One request
    125.8 tok/s on code (was 120.4) and 52.8 on prose (was 50.5); 4 requests on short prompts 200.2 / 122.2 tok/s in
    total (was 193.3 / 118.7).
- **Several RTX cards and one 16 GB card + CPU:** their launchers keep the 0.12.0 settings (256-row pieces beside
  decoding lanes, no programmatic dependent launch, MoE tail off, full DFlash2 draft vocabulary) until those are
  measured there; each can be turned on from the environment. Launched without programmatic dependent launch, the
  dense GEMV kernels run their 0.12.0 form (`q4f_gemv*_np`, `q4f_gemv_tc_np`): the new form was 3% slower on the
  RTX 5060 Ti. One 16 GB card + CPU, one request, short code: 147.4 tok/s against 148.6 for 0.12.0 in the same
  A B B A run.
- **Gate suite:** the long-prompt cell (`longmid`) reports how long the decoding requests pause; new speed cells for
  the Spark (`speed-pdl8k-abba`, `speed-mtp-dflash-abba`, `speed-tail4-abba`, `speed-kern-abba`,
  `streams4-drafter-*`); the several-cards ring cells turn the DFlash2 window ring on themselves, so the planted ring
  fault is caught under the launcher's settings.
- `q4f-check` gained `pdl` and `moetail` checks.
- Source comments tidied (`crates/fe-inks/src/taps.rs`, `crates/fe-q4/src/weights.rs`).
- Version 0.12.1.

## [0.12.0] - 2026-12-05

### Added

- **Qwen4-35B-A3B** (experimental): the 40-layer mixture-of-experts model (256 routed experts, 8 a token, Gated
  DeltaNet layers with sparse full-attention layers, four hyper-connection streams, a per-layer n-gram table and an
  MTP block), served from the NVFP4 checkpoint RadixArk/Qwen4-35B-A3B-NVFP4 as shipped (Apache-2.0; nothing is
  re-quantised). `fe-server --features q4`, `--engine q4`; crates `fe-q4` (model, scheduler glue, drafters, prompt
  cache), `fe-q4f` (the fast kernels' host side), `fe-q4cpu` (CPU experts) and the Rust GPU kernels `k-q4s`, `k-q4f`,
  `k-q4df`. Text only. Guide: [docs/qwen4.md](docs/qwen4.md).
  - **One DGX Spark** (`tools/serve-q4.sh`): 4 requests x 128K tokens. One request 120.7 tok/s on code and 50.7 on
    prose with DFlash2 drafting, 36.2 without drafting; 4 requests 196.7 / 118.5 tok/s in total. Prompts are read at
    about 3,690 tokens/s at 8K and 3,480 at 100K.
  - **Several Blackwell RTX cards** (`tools/serve-q4-3x-rtxpro4000.sh`; tested on three RTX PRO 4000 Blackwell 24 GB): the
    layers split over the cards, the n-gram table, embedding and prompt-cache snapshots in host memory; 4 requests x
    128K tokens. One request 280 tok/s on code with DFlash2, about 87 without drafting; 4 requests about 420 tok/s
    in total on code; prompts at 6,200-6,600 tokens/s at 8K.
  - **One RTX 5060 Ti 16 GB and the CPU** (`tools/serve-q4-16gb-ram.sh`, x86_64 with AVX2): the card holds the trunk,
    the drafter, the K/V and the most-used routed experts; the rest are computed on the CPU with the card kernels'
    exact arithmetic (the tokens equal running every expert on a card), and long prompts copy them to the card in
    pieces (prompt staging). 1 x 128K, 2 x 64K or 4 x 32K tokens (`Q4_MODE`). One request 149.2 tok/s on code and
    64.8 on prose with DFlash2, 54.2 / 53.6 without; prompts at about 1,400 tokens/s; 4 x 32K serves 207 tok/s in
    total on code.
  - **Drafting:** the DFlash2 block drafter RadixArk/Qwen4-35B-A3B-Dflash2 (tested at commit cb9d9b2) when its folder
    is beside the checkpoint, else the checkpoint's own MTP block (`Q4_DRAFT`). **DFlash2's licence is unstated**: it
    is a separate download that Ferrite does not ship. Both are lossless; adaptive draft lengths, copy drafts for
    repeated text.
  - **Prompt cache** with snapshots at the end of the system prompt and at every reply start, and a park pool for
    conversations a lane gave up. A 100K-token conversation on a DGX Spark: first token after 28.7 s cold, 0.23-0.24 s
    on later turns. Replies with the cache equal replies without it.
  - **Accuracy:** during development the engine was checked layer by layer against a PyTorch implementation of the
    model; every release-tier output check compares against fixed reference outputs.
  - Every launcher starts the engine with the settings its setup was measured with; newer engine paths not yet
    measured on a setup are off in its launcher and can be turned on from the environment.
- **Gate suite:** profiles `qwen4-gb10`, `qwen4-rtxpro4000x3` (several cards) and `qwen4-5060ti`; host-level local files
  (`~/.config/ferrite-gate/NAME.local.json`); an opt-in engine GPU lock (`engine_lock`, `self_locks`); exact cells can
  require that drafting is unchanged (`drafts_compare_to`).
- `ferrite q4-dump` (fe-cli), and the engine tools `q4-run`, `q4f-check` and `q4cpu-bench`.
- `tools/q4-place-experts.py` and `tools/q4-placements/`: which routed experts the 16 GB card keeps.

### Changed

- **fe-cuda:** a kernel launch with a zero grid dimension is skipped (and counted) instead of failing in the driver;
  allocations are counted (`FE_MEM_LOG` logs them); helpers for PCI bus ids, the stack limit and copies between any
  two pointers.
- **fe-server:** `fe-copy` is always compiled; the Qwen4 chat encoder runs only for a model folder whose tokenizer
  config names Qwen4's tokenizer; `<think>`, `</think>`, `<tool_call>` and `</tool_call>` are kept in streamed text
  (none of them is a special token in any other supported model's tokenizer).
- **k-dflash:** the kernel bodies moved to `kernels.rs` so the Qwen4 drafter kernels can reuse them.
- Version 0.12.0.

## [0.11.0] - 2026-12-02

### Added

- **Inkling-2-Small on two DGX Sparks** (experimental): Thinking Machines Lab's 48-layer mixture-of-experts model
  (384 experts, 8 a token), served across two nodes. Guide: [docs/inkling-2-small.md](docs/inkling-2-small.md).
  - **Weights:** the 2.55 bit-per-weight EXL3 pack Evanguo12/Inkling-2-Small-EXL3-2.55bpw-2Spark (about 185 GiB, on
    both nodes): experts at 1.5 to 4 bits in half-bit steps, one width per expert, 6-bit attention, an 8-bit head.
    fe-exl3 now decodes the 1-bit and half-integer widths (1.5 / 2.5 / 3.5), and fe-moe runs a layer whose experts
    have different widths in one grouped launch, each expert with the bits of its own linear.
  - **Two nodes:** each rank holds half of every expert, half of the attention heads (24 query / 4 key-value heads)
    and half of the vocabulary; only activations cross the RoCE link, two sums a layer. `tools/serve-inks-tp2.sh`
    starts rank 0 and the server on node A and `inks-follow` on node B.
  - **Context and requests:** 128K tokens a request, four requests at once (`INKS_LANES`).
  - **Prompt cache** with a park pool for conversations a lane gave up. A 16K-token chat: first token after 15.5 s
    cold, 0.53-0.68 s on later turns. A 120K-token chat: 158 s cold, 1.0-1.1 s on later turns.
    Resumed turns give the same tokens as a fresh prompt.
  - **Pictures:** the vision encoder runs on rank 0. A chart (300 image tokens) with a 160-token reply takes 6.2 s including
    the encode; asked again, the picture comes from the prompt cache without an encode (3.5 s, the same reply).
  - **Drafting:** the model's own draft head, for a greedy request that is alone on the server; the output is the
    tokens plain decode gives. Copies propose text the reply repeats from the prompt or itself. One stream: 39-55 tok/s on short code
    prompts (29-30 without drafting), 58.7 on long code (27.9), 78.7 when editing a whole file (28.7), 76.3 when repeating a passage (29.2), 36.7 on a
    code / prose mix (31.5), 32.0 on prose (32.0).
  - **Defaults:** prompt attention `INKS_ATTN=tc`, decode attention `INKS_ATTN_DECODE=tcg` (tensor-core attention on the 8
    full-attention layers, the reference kernels on the 40 sliding-window layers: about 6 ms a token faster at short
    context), 6-bit full-attention K/V (`INKS_KV=6bit`). `INKS_ATTN_DECODE=tc` runs tensor-core decode attention on all 48
    layers: the closest to the original model by KL, slightly slower.
  - **Speed:** one stream without drafting 30.6 tok/s on code, 32.0 on prose; four streams 58.3 tok/s in total on code,
    61.2 on prose. A cold prompt is read at about 1,030 tok/s at 16K and 760 at 120K. Load 233-242 s.
  - **Accuracy** (KL, teacher forced): against the exactly decoded pack 0.0031 on code and 0.0048 on prose, below the
    reference's own noise floor (0.0053, 0.0051), and 0.0105 on tool calls; against the original model 0.0140, 0.0418 and 0.0225, most of it
    the cost of the 2.55-bit pack; 0.0089 at 16K and 0.0103 at 32K. Details in the guide.
- **Gate suite** (`tools/gate`): one command that starts a server through its launcher, runs exactness, cache, streams
  and engine self-test checks, and writes one report; profiles for Inkling-2-Mini on one DGX Spark (tested) and
  Inkling-2-Small on two.
- **`scripts/fetch-inkling-small.sh`:** downloads and checks the Inkling-2-Small pack (both nodes) and the serve files
  (node A) at the tested revisions.

### Changed

- **Other engines:** their GPU kernels are unchanged. Every kernel of the Qwen3.8-27B, Inkling-2-Mini, DeepSeek-V4.1-Flash
  Coder, Qwen3.8-Flash-Next and GLM-5.3 engines compiles to the same PTX as in 0.10.0, except the two load-time EXL3
  reconstruct kernels (they now take the bit width at run time). On one DGX Spark Inkling-2-Mini passes its gate suite
  release tier: every stream equals its v0.9.5 reference (greedy, sampled, drafting off, cache off), the prompt logits
  hash to the release values, the three planted faults are caught, and decode and 8K prompt speed match the 0.9.9 build
  within 1% (A B B A; 0.10.0 changed no Mini code).
- Version 0.11.0.
## [0.10.0] - 2026-11-29

### Added

- **A GLM-5.3 engine (experimental): `fe-server --features glm`, started with `--engine glm`.** GLM-5.3 is a 753B-parameter
  mixture-of-experts model, far larger than the cards, so the engine splits it between the cards and host memory:
  - **Cards:** every layer's attention and dense parts, and the most-used routed experts, on four cards in a chain.
  - **RAM:** the other routed experts stay in host memory, on their NUMA nodes, and are computed there by a new CPU
    pool, `crates/fe-tq`. Nothing is moved after the load.
  - **Drafting:** the model's own MTP layer drafts the next tokens (confidence-gated chains), and copy drafting
    (`GLM_DRAFT_COPY`, off by default) copies runs from the prompt for edits. A drafted reply is token for token the
    reply without drafting.
  - **API:** reasoning, GLM tool calls returned as OpenAI tool calls (string arguments byte for byte), streaming, the
    prompt cache (`GLM_PREFIX=1`) and a park pool for earlier conversations (`GLM_PARK`).
  - **New crates:** `fe-glm` (the engine), `fe-glmt` and the kernel crates `k-glm` / `k-glmt` (card kernels),
    `fe-tq` (CPU kernels and pool).
- **The model is not published, and the converter is not in this repository.** The engine reads model folders in the
  `glm53-t-v1` format ([docs/glm.md](docs/glm.md) describes it), made from the released FP8 checkpoint by a quantizer
  that is not part of Ferrite.
- **Speed (measured)** on one machine with four cards (three 24 GB RTX PRO 4000 Blackwell and one 16 GB RTX 5060 Ti) and
  two CPU sockets with 256 GB of memory, one request, a 128K-token context window, the launch settings in
  [docs/glm.md](docs/glm.md):
  - without drafting: 17.1 tokens/s;
  - drafted: 25.0 tokens/s on code, 25.0 on a coding-agent turn, 24.8 on prose;
  - drafted edits: 29 to 31 tokens/s.
- **Two more switches measured +2.0% each, same output, still off by default:** `GLM_TQ_CHAIN=1` (the CPU side of a
  drafted pass as one chain of calls on the pool) and `GLM_FILL=1` (a pass starts with the pending token and the first
  draft while the deeper drafts are made).
- **Engine paths that passed their checks but are off by default** (the measured launch turns them on): `GLM_SGU`,
  `GLM_K2`, `GLM_GW`, `GLM_GD`, `GLM_KCOPY`, `GLM_TQ_REC`, `GLM_HOST_CPUS` and the `GLM_PF_*` prompt-path settings. The full
  list with defaults is in [docs/glm.md](docs/glm.md#settings).

### Changed

- **Other engines:** the shared code changes are additions, and the unit tests of every other crate pass; no output or speed
  measurement of the other engines was made for this release. The additions: `fe-cuda` gains a few
  helpers (current-context save and restore, a stream wait with a time limit, graph node counts), and the server reads
  GLM tool calls and GLM's reasoning switch only when the chat template is GLM's.
- Version 0.10.0.

## [0.9.9] - 2026-11-25

### Changed

- **Inkling-2-Mini: a long conversation with many pictures is no longer refused.** An agent harness resends the whole
  conversation every turn, with every screenshot it has looked at, so 0.9.8's limit of 16 pictures a request stopped long agent
  sessions with an HTTP 400. Now:
  - **Higher defaults:** 64 pictures and 49,152 image tokens a request (`INK_IMAGE_MAX`, `INK_IMAGE_TOKENS`).
  - **Oldest pictures left out:** past either limit, the oldest pictures are left out and each becomes the text "[earlier
    picture omitted]" in place. The response reports the count in `usage.prompt_tokens_details.images_omitted`.
  - **Left out in batches of a quarter of the limit (16 by default),** so the start of the conversation stays the same from
    turn to turn and the prompt cache keeps working. A conversation that adds one screenshot a turn re-processes its prompt
    once at picture 65 and once at picture 81, and resumes from the cache on every turn in between.
  - **The 0.9.8 behaviour on request:** `INK_IMAGE_OVERFLOW=reject` refuses such a request as before.
  - **Other refusals are unchanged:** a broken picture, an `http(s)` or `file` URL, or a file over 20 MiB is still refused.
- **Text-only requests:** no change in output or speed.
- Version 0.9.9.

## [0.9.8] - 2026-11-25

### Added

- **Inkling-2-Mini reads pictures.** A chat request can carry PNG and JPEG pictures as `image_url` parts with `data:` URLs, and the
  model sees them through its own vision encoder, which is now part of the engine. This works on every Inkling target: one RTX PRO
  4000 (24 GB), one RTX 5060 Ti (16 GB) and one DGX Spark.
  - **Accuracy:** the encoder gives the reference implementation's output to within 3.3e-5 (fp32 reference, 7 test pictures). On the
    text after a picture, the KL against the reference is 0.017 on average on the 24 GB card and 0.025 on the 16 GB card. The reference
    run with the model's native activation formats differs from the reference itself by 0.021 on the same prompts.
  - **Speed:** a 1920 x 1080 picture is encoded in about 1.8 s on the cards. The first token of a request with one comes after 3.2 to
    3.6 s.
  - **Prompt cache:** the prompt cache keeps pictures. A later turn about the same picture does not encode it again: the first token
    comes after 0.2 to 0.3 s. A different picture never matches a cached one.
  - **Memory:** the encoder's 605 MiB stay in host memory and are streamed while a picture is encoded. Nothing stays on the card, and the
    128K context is unchanged. On the 16 GB card a few experts may move to host memory during an encode and come back after it.
  - **Large pictures** are shrunk, keeping their shape, to 2,304 image tokens (2560 x 1440 for 16:9; `INK_IMAGE_TOKENS_EACH`).
  - **Limits** (`INK_IMAGE_MAX`, `INK_IMAGE_TOKENS`, `INK_IMAGE_MB`): 16 pictures and 16,384 image tokens a request, 20 MiB a file.
    `http(s)` and `file` URLs get a 400; the server fetches nothing.
  - **Drafting and lanes:** the draft head and several requests at once work with pictures, with the same output as one request alone
    without drafting.
  - EXIF orientation is not applied, the same as in the reference.

### Changed

- **Text-only requests:** no change in output or speed on any target. On a DGX Spark, every cell of the release checks is within 1.5% of
  0.9.7.
- **Other engines:** an image part still becomes a text placeholder, as before.
- Version 0.9.8.

## [0.9.7] - 2026-11-24

### Fixed

- **Inkling-2-Mini: decode with the draft head on a DGX Spark is as fast as in 0.9.5 again, or faster.** With the launcher's defaults
  (four lanes, draft head on), 0.9.6 decoded a short code request at 60 to 62 tokens/s (0.9.5: 71) and code at an 8K context at 85
  (0.9.5: 87). 0.9.7 decodes the short code request at 72 to 73 tokens/s, code at 8K at 88 to 89, prose at 8K at 80, and code and prose
  at 32K at 74 to 75: at or above 0.9.5 in every one of these cold requests. There were two causes:
  - The draft head suspends itself when drafting looks slower than plain decode. Its estimate of the plain decode speed started from a
    fixed guess and was kept for each lane, so each lane suspended drafting again on its first requests. The estimate is now measured
    and shared by the lanes, and a suspension is judged again over a longer window, so a request that drafts well is not held at the
    plain speed.
  - On an integrated GPU the grouped prompt-attention path was also used for the small batches that verify drafts. It is now used from
    64 rows up, as on the discrete cards (`INK_ATTN_GROUP_MIN`).

  Prompt processing keeps the 0.9.6 gain (30% faster than 0.9.5 at 8K, 40% at 32K), four requests at once run as before (about 92
  tokens/s together), and the output is unchanged: greedy and seeded requests give the same tokens.
- The guide said that a short code request runs at 74 tokens/s with the draft head on a DGX Spark. The measured figure is 72 (43 without
  the draft head; four requests at once at 81 to 92 tokens/s together).

### Changed

- RTX PRO 4000 and RTX 5060 Ti: no change in speed or output.
- Version 0.9.7.

## [0.9.6] - 2026-11-24

### Added

- **Inkling-2-Mini serves several requests at once (lanes).** Four requests decode together on the 24 GB card and on a DGX Spark
  (`INK_LANES`, 1 to 8; the 16 GB card keeps one by default, because every extra lane moves about 125 experts to host memory). Each
  lane has its own K/V cache, short-convolution states, draft-head caches and prompt cache, one forward carries the rows of every lane,
  and every stream's tokens are those of the same request alone. On an RTX PRO 4000, four short requests run at 159 to 188 tokens/s
  together instead of 82 to 119 one after another, and the last one starts after at most 0.16 s instead of 6.3 s; one request alone runs
  as fast as before. A long prompt arriving while others decode is prefilled beside them in chunks of `INK_LANE_PREFILL_ROWS` rows (128;
  256 on a DGX Spark). Details: [docs/inkling-2-mini.md](docs/inkling-2-mini.md#several-requests-at-once-lanes).
- **A park pool for more conversations than lanes.** A lane that has to take a new conversation parks the one it held (its global K/V,
  draft context and newest prompt-cache snapshot) in pinned host memory (`FERRITE_PARK_GB`, 8 GB; 16 GB of host memory stays available),
  and a request that continues it brings it back and resumes there. With 8 conversations taking turns on four lanes of an RTX PRO 4000,
  an answer starts after 0.15 / 0.29 / 0.52 s at 10K / 41K / 94K tokens instead of 5.8 / 32 / 111 s. On a DGX Spark parked conversations
  stay in place in its unified memory and are mapped back (16 GB): 0.15 / 0.18 / 0.26 s at 10K / 51K / 118K tokens instead of 5.1 / 39 /
  152 s. `FERRITE_PARK_GB=0` turns it off.
- **The DGX Spark is a supported Inkling-2-Mini target.** Built without `FE_KARCH` (sm_121a), `tools/serve-ink.sh` picks the 24 GB layout,
  prompt chunks of 2,048 rows, four lanes and the park pool in unified memory. A short code request runs at 74 tokens/s with the draft
  head and 43 without; four requests at once at 81 to 92 tokens/s together; the KL figures are those of the RTX build, and prompt logits
  are the same bits at every chunk size. Figures and settings: [docs/inkling-2-mini.md](docs/inkling-2-mini.md#results).
- Gates: `ink-run lanescheck` (multi-lane forwards against single-lane rows, with planted faults), `ink-run pcache --lane N` (the prompt
  cache on a lane other than the first) and a planted fault for the park pool (`INK_PARK_PLANT`).

### Changed

- **Faster prompt processing on Inkling-2-Mini, same bits.** The prompt attention runs one block a group of key tiles and in two
  kernels, the short convolution of a prompt chunk is split over its rows, and the small decode GEMMs stream wider k stages. On a DGX
  Spark a cold 8K prompt prefills 17% faster, 34K 31% and 100K 53% (112 s instead of 172 s); every switch can be turned off for
  comparisons (`INK_ATTN_GROUP`, `INK_ATTN_SPLIT`, `INK_ATTN_ORDER`, `INK_ATTN_UNPACK`, `INK_SCONV_PAR`, `INK_SGEMM_WIDE`).
  On an RTX PRO 4000 a cold 10K prompt prefills at 2,040 tokens/s instead of 1,855 (10% faster) and a 41K prompt at 1,590 instead of
  1,310 (21%); on an RTX 5060 Ti at 1,265 instead of 1,145 (10%) and 920 instead of 800 (15%). Decode without the draft head is 2% faster
  on the RTX PRO 4000 and 3% on the RTX 5060 Ti, and decode with the draft head is as fast as before (within 1%): on these cards batches
  of fewer than 64 rows keep the earlier attention path, which is the faster one for them (`INK_ATTN_GROUP_MIN`).
- **Seeded sampling on Inkling-2-Mini gives the same tokens with the draft head on or off.** Each verified row now draws its token as plain
  decode would and accepts the draft when the drawn token is the draft (as lossless as before: a draft is accepted with its probability).
  Before, a seeded request with the draft head on could change from run to run, because the draft length follows measured times. Greedy
  output and sampled output with the draft head off are unchanged.
- Version 0.9.6.

### Fixed

- `ink-run pcache`: with prompt chunks of 2,048 rows the gate's replies were too short to overwrite the sliding window a resume restores,
  so a broken restore of that window would have passed. The first reply of the series is now longer than the prompt chunk.

## [0.9.5] - 2026-11-23

### Added

- **Inkling-2-Mini has a prompt cache.** A request whose prompt starts with the text of the previous request resumes there and
  prefills only the rest, so a chat or agent turn no longer prefills the whole conversation again. On an RTX PRO 4000, an agent
  conversation of 104,573 tokens takes 131 s to prefill once; each of the next seven turns started its answer after 0.33 to 1.34 s
  instead of 133 to 139 s, with replies identical to the same server with the cache off. The global layers' K/V stays on the card;
  the state later rows overwrite is copied to pinned host memory at the prompt end and every 8,192 tokens (172 MiB a copy, up to
  `INK_PCACHE_GB`, 2 GiB by default). It is on by default; `INK_PCACHE=0` turns it off. It follows one conversation: a different
  conversation starts over. The server reports the reused tokens as `cached` in its log line and in
  `usage.prompt_tokens_details.cached_tokens`. Details and limits: [docs/inkling-2-mini.md](docs/inkling-2-mini.md#prompt-cache).
- `ink-run pcache`, the gate for it: resumed requests against requests prefilled from 0 (chat turns, an identical request, a shorter
  one, a change at the first token, changes behind the 8,192 and 32,768 marks), greedy and sampled, draft head on and off. They are
  bit-identical on the 24 GB layout with 6-bit and bf16 K/V and on the 16 GB layout.

### Fixed

- Inkling-2-Mini: the server's log line counted a keep-alive ping sent during a long prefill as the first token, so it could show
  0.25 s to the first token for a prefill of 131 s. It now reports the first real token.

### Changed

- Cold requests on Inkling-2-Mini: decode speed is unchanged; the first prefill of a conversation is 0.3 to 1.8% slower in the
  measurement, which is about the run-to-run difference of the previous build. Version 0.9.5.

## [0.9.4] - 2026-11-23

### Fixed

- **Inkling-2-Mini no longer stops at the first prompt when its kernels are built with the CUDA 13.0 toolkit, the one a DGX Spark
  ships.** That toolkit's assembler (ptxas 13.0.88) dropped the upper half of an address in the short-convolution kernel
  `ink_sconv`, so the first request ended with CUDA error 700. The kernel now computes the row index in 32 bits and widens it once,
  as it already did for its state array. Addresses and results are the same, and a build with CUDA 13.3 behaves as before. With the
  fix, `ink-run selftest` passes on a DGX Spark at 1,500, 2,048 and 2,600 tokens and at a depth of 32,768 tokens, with the draft
  head on equal to off. The DGX Spark is not a documented Inkling-2-Mini target yet; to try it there, start `tools/serve-ink.sh`
  with `INK_LAYOUT=24gb`, because that system does not report the card's total memory.
- No measured figure changed. Version 0.9.4.

## [0.9.3] - 2026-11-23

### Changed

- **The Intel Arc Pro B70 engine is no longer maintained.** The card it was developed on is no longer available to the project, so
  the engine is not built or tested on later versions. It was last built and run on the card with 0.7.1; the speeds in its guide
  were measured with 0.6.0. The code, [docs/arc-b70.md](docs/arc-b70.md) and the XQ model stay available as they are, and the guide
  names `v0.7.1` as the version to use if a later one does not work. The README table, the quickstart and the XQ model card say
  the same.
- **Model cards updated on Hugging Face.** The Qwen3.8-27B EXL3 card lists the RTX PRO 4000 Blackwell (24 GB) among the cards
  Ferrite runs it on, and two figures now match the repository: KL on two Sparks for code 0.0207 (was 0.0208) and the later-turn
  time to first token 0.3-1.0 s (was 0.4-1.0 s). The XQ card carries the notice above. `scripts/models.manifest` pins the new
  revisions of both model repositories; only `README.md` and `sha256sums.txt` changed in them, no weight file.
- Documentation only. No engine code and no measured figure changed. Version 0.9.3.

## [0.9.2] - 2026-11-23

### Changed

- **Documentation only: every guide now has the same shape and says first what it is, what you need and how to run it.** The guides
  for the RTX 5080 / RTX 5060 Ti, the RTX PRO 4000 Blackwell, the Intel Arc Pro B70, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash Coder and
  Inkling-2-Mini open with a short summary, then requirements, the commands to build, download, start, test and stop, settings,
  results, limits and troubleshooting; engine notes come last. The RTX PRO 4000 guide stands on its own. [TP2.md](TP2.md) opens with
  what two-node mode is and how to serve; its development measurements are labelled as such.
- The README lists one and two DGX Sparks as separate rows, says that Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash Coder are quants
  made for code, and says which guides report accuracy (for those two it has not been measured). More terms in its glossary.
- One home for repeated material: the two-node steps in TP2.md, the server settings and the build command of every setup in
  [docs/quickstart.md](docs/quickstart.md), which also gained "Uninstall" and "Where the log is".
- Figures are labelled with the release they were measured with where they were not re-measured.

### Fixed

- Commands and statements that disagreed between pages: the Flash-Next and Inkling-2-Mini build commands in the quickstart, the
  `bin/fe-server` path left from the release packages, the pinned-version example, DFlash2 described as DGX Spark only (the Arc B70
  uses it), "three rules" for four in the prompt-cache page, the DeepSeek single-request range (114 to 129 tokens/s, as its table
  says), the later-turn time to first token (0.3 to 1.0 s, as measured), the NCCL version wording.
- CREDITS.md: the models table rendered only in part; the Qwen3.8-Flash-Next quant is now credited.
- Launcher messages that named a release package or an incomplete build command. No engine code and no figure changed. Version 0.9.2.

## [0.9.1] - 2026-11-23

### Changed

- **Documentation only: the README says what Ferrite is, what it does and who it is for.** It opens with those three answers
  (and who it is not for), then one table, "What runs where", with every model, its hardware, a headline speed, the requests it
  serves at once and its guide. New sections: "What you get", "Build, download, start" (the build, download and launcher command
  of every setup, and what `scripts/` and `tools/` hold), "Requirements", and "Words used in these docs" (a glossary). The
  Intel Arc Pro B70 and RTX 5080 sections moved into the table and their guides.
- The DGX Spark parts are labelled as such: the README quick start, [docs/quickstart.md](docs/quickstart.md) (now with a table of
  the pages of the other setups), `AGENTS.md` and the project page.
- Corrected: Ferrite is no longer described as a single-model engine, and the limit of 4 requests at once is stated per setup
  (Inkling-2-Mini serves one). No engine code and no figure changed. Version 0.9.1.

## [0.9.0] - 2026-11-23

### Added

- **A fourth model: Inkling-2-Mini** (Thinking Machines Lab, Apache-2.0; the checkpoint as published, NVFP4 and MXFP8 experts and FP8
  attention, 20 GB) on **one card**, an RTX PRO 4000 Blackwell (24 GB) or an RTX 5060 Ti (16 GB), with a 128K context on either:
  `fe-server --engine ink` (`--features ink`), crates `fe-ink` and `fe-inkk`, kernels `k-ink`, `k-inkm` and `k-draft`,
  [docs/inkling-2-mini.md](docs/inkling-2-mini.md). New `scripts/fetch-inkling.sh` (the files pinned to the tested revision, sizes and
  sha256 checked), `tools/serve-ink.sh` (the layout comes from the card's memory) and `tools/bench-ink.py`.
  - The model's own draft head gives lossless speculative decoding: greedy text is the same with it and without it, and the same whatever the
    prompt chunk, the rows beside a token or the cache state (`ink-run selftest` checks all of it, and a 64K and a 128K prompt).
  - Both layouts keep a 6-bit K/V cache mapped as the context grows (1.6 GiB at 128K; `INK_KV=bf16` is the opt-out on the 24 GB card). The 24 GB
    layout keeps the weights as published. The 16 GB layout requantises layers 20-23 to NVFP4 when the model
    loads, parks the experts that do not fit in pinned host memory (more of them as the context
    grows, fewer again when a request ends) and keeps the FP8 draft head at every context up to 128K.
  - Accuracy against the published model (free-running KL on code, prose and a 16K text): 0.004 / 0.008 / 0.009 on the 24 GB layout,
    0.005 / 0.011 on the 16 GB layout.
  - One request, temperature 0, draft head on / off: code 138 / 83 tokens/s on the RTX PRO 4000 and 110 / 69 on the RTX 5060 Ti, an agent
    turn 126 / 83 and 99 / 69, prose 84 / 83 and 69 / 70. A 126K-token prompt prefills at 703 tokens/s on the RTX PRO 4000 and 413 on the RTX
    5060 Ti and then decodes at 117 and 64 tokens/s with the draft head (60 and 45 without it); 8K, 32K and 64K contexts, the effect of the text on
    drafting and the bf16 K/V opt-in in [docs/inkling-2-mini.md](docs/inkling-2-mini.md).
  - The server parses the model's typed replies: reasoning goes to `reasoning_content` and the answer to `content`; tool calls become OpenAI
    `tool_calls` (through the model's own chat template, byte for byte like the Hugging Face one on 28 conversations, with markup spelled in message
    text disarmed); stop strings cut at the exact token. Defaults are the publisher's (temperature 1.0, reasoning effort 0.9) with a 32,768-token cap
    for requests without `max_tokens` (`FE_DEFAULT_TEMPERATURE`, `FE_DEFAULT_REASONING_EFFORT`, `FE_DEFAULT_MAX_TOKENS`); the `inkling-2-mini` profile
    and four Inkling checks are in `tools/conformance`.
  - Known gaps: text only (an image in a request is ignored), one request at a time, no prompt cache.

### Changed

- The draft head's fold tables are computed from two tensors of the checkpoint on the first start and kept beside the model.
- Every engine's chat completion reports `usage.completion_tokens_details.reasoning_tokens` (the tokens inside the reasoning block).
- `fe-cuda`: `Context::device_id`. Version 0.9.0.

## [0.8.1] - 2026-11-21

### Fixed

- **DeepSeek-V4.1-Flash Coder: Engram rows are read in parallel.** Every token reads 48 rows of the 111 GB Engram
  table. They were read one after another, and a row that is not in the page cache waits about 70 us on the SSD, so a
  pass over six drafted tokens could wait some 20 ms before the cards started. Rows in the page cache are now read at
  once on the engine thread and the others together on a pool of reader threads (`DSC_ENGRAM_THREADS`, default 128).
  Eight prompts the server had not seen before, fresh start, temperature 0: 74 -> 87 tokens/s on three cards and
  88 -> 105 on four, with the same text as 0.8.0. Figures in [docs/deepseek-coder.md](docs/deepseek-coder.md)
  re-measured with 0.8.1.

### Changed

- **Source only: Ferrite ships no prebuilt binaries.** `scripts/install.sh` clones the release's tag and builds it
  (rustup, the pinned toolchains and `cargo build`, a few minutes the first time); `--source` is still accepted and
  does the same. The packages attached to releases 0.1.0 to 0.8.0 were withdrawn and `scripts/package-release.sh`
  removed. An install unpacked from one of those packages is upgraded by the same command.

## [0.8.0] - 2026-11-20

### Added

- **A third model: DeepSeek-V4.1-Flash Coder** (the ISTA-DASLab GSQ-RCO Coder IQ2_XXS GGUF, 72 GB) on three 24 GB
  cards, or four with a 16 GB card added: `fe-server --engine dsc` (`--features dsc`), crate `fe-dsc`, kernels
  `k-ds`, `k-dspark` and `k-engram`, [docs/deepseek-coder.md](docs/deepseek-coder.md). New `scripts/fetch-deepseek.sh`
  (the model, the DSpark draft model and the Engram table, ~191 GB, checked against pinned sizes and sha256; it
  writes the tokenizer and serving files with the new `dsc-mkmodel`) and `tools/serve-dsc.sh`.
  - The main card runs the dense part and its share of the experts; the other cards hold experts only and get each
    layer's input card to card. Which experts are on the cards comes from a placement heat measured on real
    workloads (`crates/fe-dsc/heat/coder.cnt`). On three RTX PRO 4000 Blackwell about 1,440 experts stay in pinned
    host memory and are copied to a card when picked; a fourth card holds them all.
  - DSpark speculative decoding and drafts copied from the context, lossless (greedy output is the same as plain
    decoding).
  - One request, thinking off, three / four cards: Python 94 / 109, Rust 96 / 115, HTML and JavaScript 108 / 130,
    chat 43 / 69 tokens/s.
  - `FERRITE_SLOTS=2-4`: several requests at once, each with the same text as alone; one drafter pass serves all of
    them. Four code requests total 116 / 141 tokens/s on three / four cards: on this model several requests add
    little over one.
  - The protections of [docs/harness.md](docs/harness.md) on every request, also with several at once: the
    reasoning cap (the engine closes the block itself), the loop breaker, the repeated-sentence rule, the first-token
    stop ban, enforced `tool_choice` in the DSML tool-call format, the watchdog and the finite check. A tool call
    that starts to repeat itself is rewound to where the cycle began and continued with sampling
    (`loop_rules.call_recover`, on in `crates/fe-server/sampling.deepseek-v4.1-flash-coder.json`).
  - The tokenizer is built from the GGUF with the think and DSML marks as single tokens (split into pieces they
    made replies run away and broke tool calls).
- `tools/conformance/profiles/deepseek-v4.1-flash-coder.json`: the conformance suite for this model.
- GGUF GPU kernels for the IQ2_XXS, IQ2_XS, IQ1_M and MXFP4 types (`k-gguf`, `fe-ggq`). AVX2 CPU kernels for the
  same types are in `fe-ggq` too; the DeepSeek engine does not use them by default (copying a spilled expert to a
  card measured faster).

### Changed

- The server's guard can rewind: an engine that holds back the tokens of a building tool-call cycle can take them
  back and continue with sampling. Engines that do not enable it behave as before.

## [0.7.2] - 2026-11-19

### Added

- **The `rtx-pro-4000` preset: Qwen3.8-27B on one RTX PRO 4000 Blackwell (24 GB).** New `tools/serve-pro4000.sh`
  and [docs/rtx-pro-4000.md](docs/rtx-pro-4000.md). `scripts/serve.sh` and `scripts/ferritectl.sh start` pick it by
  the card's name, and `scripts/ferritectl.sh start rtx-pro-4000` names it. It is the arrangement of the 16 GB
  preset (`tools/serve-5080.sh`, unchanged) with the extra memory put to use:
  - **Prompt-weight layers stay on the card** (`FERRITE_RESIDENT`, default `auto`; `FE_PROMPT_RESIDENT` in the
    engine, default 0). With a 128K context 27 of the 64 layers are resident, so a prompt's pass over the bus moves
    only the others, and the streamed layers upload a ring ahead of the layer at work. On the card, against the
    16 GB preset with 0.7.0: the first token of a short prompt comes after 0.70 s instead of 1.19 s, a 2K prompt is
    processed at about 2,700 tokens/s instead of 1,599, and a 2,118-token prompt reaches its first token in 0.79 s
    instead of 1.23 s. The server uses 22.2 GB of the card. Where a layer's bytes are kept does not change what is
    computed.
  - `SLOTS` 2-4 share one pool of 4 x 32,768 tokens and keep 47 copy rows a request.
- **Decode plans for 70-SM cards** (`crates/fe-exl3/src/plans.rs`, tuned on the RTX PRO 4000 Blackwell at its
  145 W limit). Such a card used the DGX Spark's table before. Same binary, old table against new: plain decoding
  36.5 to 40.3 tokens/s, code at 2K context 183 to 197, a 500-token edit 464 to 484. With the whole preset, against
  the 16 GB preset with 0.7.0: code at 2K / 16K / 56K context 184 / 160 / 137 to 200 / 171 / 143 tokens/s, edits
  462 to 501, plain decoding 40.1. **This changes numerics, on 70-SM cards only**: the plans fix the order of the
  sums. KL divergence against 0.7.0 on the card is 0.0004 (code), 0.0010 (text) and 0.0005 (16K context), and
  against BF16 it is 0.0208 / 0.0427 / 0.0229 (0.7.0: 0.0207 / 0.0427 / 0.0230). A greedy reply can differ from
  0.7.0's at a token whose two best candidates are nearly tied (4 of 10 test requests did). `FE_EXL3_TABLE=gb10`
  selects the 0.7.0 numerics. Cards with 84, 36 or 48 SMs keep their tables.
- **Prompt kernels for 70 SMs.** The NVFP4 GEMMs take the mbarrier pipeline and prompt groups run the next chunk's
  GDN projection beside the recurrence. A 16K / 56K / 110K prompt takes 5.06 / 25.49 / 71.92 s instead of
  5.41 / 26.85 / 74.62 s, with the same bits.
- **A 262,144-token context starts on the 24 GB card** (`CTX=262144`: 13 resident layers, 22.2 GB in use). A
  10-fact needle test over a 240,524-token prompt found 10 of 10; the prompt took 279 s (863 tokens/s) and each
  further question 3 s from the prompt cache. This is a feasibility measurement: the default stays 131,072.

### Changed

- A correction to the 0.7.1 entry, which says the Arc B70 protections were each tested "with greedy and sampled
  requests": that holds for the reasoning cap, the forced repetition and `tool_choice` `required`. The
  named-function call was confirmed to return a valid call; the request modes of that check were not recorded.
- **What this release was verified on.**
  - One RTX PRO 4000 Blackwell 24 GB, on a build of these changes on top of 0.7.0 (the 0.7.2 source itself, which
    also holds the 0.7.1 changes, was not rebuilt on the card). Unit and end-to-end tests: 141 pass, 1 ignored; the
    scheduler's 12 pass; `ferrite selftest` passes. With `FE_EXL3_TABLE=gb10` ten greedy requests give the text of
    the 0.7.0 build, with this preset and with the 16 GB preset: resident layers, the ring ahead, the prompt
    kernels and the arrival fix change no text. With the card's table 6 of the 10 are identical. Drafting on and
    off give the same text, a repeated request the same text, one slot and four slots the same text
    (`tools/bench/lanes.py --gate`: 0 mismatches). A 5-fact needle test over 120,287 tokens found 5 of 5. The
    protections fire.
  - The conformance suite on that build with the card's table: quick tier 53 runs, 1 failed (`special_content`,
    streamed with thinking); heavy tier 12 runs, 1 failed (`long_write_big`). Both cases sample their reasoning,
    and both also fail with the 0.7.0 numerics under other seeds. `long_write_big` was then run with 20 seeds a
    table on three cards: 18 of 20 passed with the card's table and 16 of 20 with the 0.7.0 numerics (Fisher exact
    test, two-sided p = 0.66); with 6 earlier runs a table it is 21 of 26 for each. The failures are of the same
    two kinds with either table (a staged write left open after 6 turns; an edit call with a malformed argument).
    The cards reached 88-90 C with no thermal slowdown.
  - DGX Spark (aarch64), the published source: build and unit tests pass. One node: the package gives the same
    greedy text as the 0.7.1 package on four prompts. `tools/bench/lanes.py --gate` passes with 0 mismatches over
    1, 2 and 4 requests and 2K and 16K shared prefixes, and its texts equal those of the 0.7.1 package. The
    arrival fix makes no difference there: the prefix was shared in every set before and after, four requests
    with a 16K shared prefix total 114-116 tokens/s (0.7.1: 114-115; series of 5 sets, alternating), and the last
    first token comes after 7.2 s with both. Two nodes, started with `tools/serve-tp2.sh`: a greedy reply is
    identical to the 0.7.1 package's, and a request without sampling fields runs with its mode's profile. The
    speed runs, the long gates and the conformance suite were not run again on the Sparks.
  - Not built and not run for this release: the RTX 5080 and RTX 5060 Ti 16 GB (their preset and decode tables are
    unchanged; they get the arrival fix), the Intel Arc Pro B70 and Flash-Next. The shared code that changed is
    the arrival fix: the server now tells an engine when a request arrives (`Engine::incoming`), which the Arc
    and Flash-Next engines ignore, and the 27B scheduler waits on it.

### Fixed

- **Requests sent together share their prefix.** A worker woken from idle started its first forward once no
  request had arrived for 5 ms (20 ms at most). Rendering and tokenizing a 16K-token prompt takes longer than
  that, so of several requests sent at the same moment the first could start alone, and the others then computed
  the text they share again. On the RTX PRO 4000, two requests with a 16K shared prefix: in 2 of 5 sets nothing
  was shared and the last first token came after 22.5 s instead of 7.0-7.4 s. The server now holds a marker from
  the moment it has a request's body until the request is submitted, and a worker woken from idle waits while one
  is held, 250 ms at most (`FE_ARRIVAL_MAX_MS`). A lone request is not delayed. After the fix 5 of 5 sets of two
  and of four requests share the prefix. Four requests with a 2K shared prefix on that card total 255 tokens/s
  with this release's preset; the 16 GB preset gave 186 (measured with 0.6.0), and the difference includes the
  preset's other gains. This is in the scheduler every Qwen3.8-27B target uses.

## [0.7.1] - 2026-11-19

### Added

- **The Intel Arc Pro B70 engine has the protections of the other engines.** `--engine xe` now uses the guard the
  27B and Flash-Next engines share: the reasoning cap, with the block closed by the engine
  (`FE_MAX_REASONING_TOKENS`), the loop breaker and the repeated-sentence rule (`FE_LOOP_BREAKER`, `FE_LOOP_RULES`),
  never a stop token as the first token of a reply, `tool_choice` `required` or a named function limited to the
  offered names, and a non-finite check on the logit rows the host picks from (`FE_FINITE_CHECK`). A protection acts
  at the token where it fires: the rows a verify window accepted past that token are not kept. What fired is
  reported as on the other engines (the request-capture meta file). In 0.7.0 this engine ignored these settings.
- **Sampling defaults per mode on the Arc B70.** New `crates/fe-server/sampling.qwen3.8-27b-xq.json`, with the
  values of the 27B file. `scripts/serve-xe.sh` uses it when the XQ folder has no `sampling.json`
  (`FE_SAMPLING_JSON=<file>` names another). A request that leaves its sampling fields out now gets the profile of
  its mode, `x-sampling-effective` reports it, and `temperature: 0` keeps the greedy path with no penalty added.
- **[docs/arc-b70.md](docs/arc-b70.md#recommended-settings)** has a "Recommended settings" section.

### Changed

- The Arc engine crates take a per-request gate from the server (`fe_xe::specgen::Spec` and `fe_xdf::spec::DfSpec`
  have a `gate` field; `None`, the default, is the 0.7.0 behaviour).
- **What this release was verified on.**
  - One Intel Arc Pro B70 32 GB at the documented settings (180 W cap, 2000 MHz), XQ 5.0 bpw, DFlash2 drafting,
    128K context, one request at a time: greedy replies to a six-prompt set (code, prose, chat, edit, tool call,
    thinking) are byte-identical to 0.7.0. Code at 2K context is 168.8 tok/s before and after. A reply that repeats
    its prompt went from 257.8 to 248.5 tok/s, the loop detector's own cost on repetitive text. The protections
    fire: with `FE_MAX_REASONING_TOKENS=48` the block is closed at 48 reasoning tokens and the answer follows, a
    forced repetition is ended by the loop breaker, and `tool_choice` `required` and a named function return a
    call to an offered function, each with greedy and sampled requests. `x-sampling-effective` shows the profile.
    The conformance suite's quick tier: 53 runs, 0 failed. The 100 unit tests of the Arc build pass.
  - Not exercised on the Arc B70 with protections firing: more than one slot (`FERRITE_SLOTS` above 1), MTP
    drafting (`FERRITE_DRAFT=mtp`) and plain decoding (`FERRITE_PLAIN=1`). The heavy conformance tier, a soak and
    KL divergence were not run for this release.
  - DGX Spark (aarch64), the published source: build and unit tests pass. The package on one node gives the same
    greedy text as the 0.7.0 package on four prompts. On two nodes, started with `tools/serve-tp2.sh` at its
    defaults and no `sampling.json` in the model folder: a request without sampling fields and with thinking off
    runs with the non-thinking profile, a `temperature: 0` request gets no presence penalty, and a greedy reply is
    identical to the 0.7.0 package's on two nodes. The speed runs, the long gates and the conformance suite were
    not run again on the Sparks.
  - RTX cards and Flash-Next: not built and not run for this release. Their engine code is unchanged since 0.7.0.

### Fixed

- **The two-node DGX Spark launcher loads the sampling file.** `tools/serve-tp2.sh` now calls `fl_sampling` like
  `scripts/serve.sh`. In 0.7.0 a two-node server whose model folder had no `sampling.json` ran with the built-in
  defaults; it now gets the 27B profiles and protections from `crates/fe-server/sampling.qwen3.8-27b.json`.

## [0.7.0] - 2026-11-19

### Added

- **Sampling defaults per mode.** The server reads `sampling.json` from the model folder: one set of values for
  replies that think and one for replies that do not, applied to the fields a request leaves out. A field the
  client sends always wins. The files for both models hold the base models' published settings (thinking: temperature
  1.0, top_p 0.95, top_k 20; non-thinking: 0.7, 0.8, 20 and presence penalty 1.5) and are in `crates/fe-server/`
  (`sampling.qwen3.8-27b.json`, `sampling.qwen3.8-flash-next.json`); `scripts/serve.sh` and `tools/serve-fnext.sh`
  use them when the model folder has none, and `FE_SAMPLING_JSON=<file>` names another. The values a request ran with
  are written to the log and returned in the `x-sampling-effective` response header, with the origin of each.
- **A `temperature: 0` request keeps the fast greedy path** (`greedy_keeps_fast_path`, on by default;
  `FE_GREEDY_FAST_PATH=0` turns it off): the defaults add no presence, frequency or repetition penalty to it, and a
  penalty the client sends itself still applies. Qwen3.8-27B on one RTX PRO 4000 Blackwell 24 GB with the defaults
  live: code at 2K context 184 tok/s and edits 462 tok/s, the same as without the defaults; with the non-thinking
  presence penalty applied to such requests they ran at 147-153 and 152-157.
- **Protections for coding agents, in both engines.** One guard per request, shared by the 27B and the Flash-Next
  engine, is fed the accepted tokens one at a time:
  - a reasoning block still open after 8,192 tokens is closed by the engine and the model answers
    (`FE_MAX_REASONING_TOKENS`, 0 = off);
  - a loop breaker for exact repeating cycles: it closes a reasoning block; in an answer it boosts the sampling for
    96 tokens and ends the reply with `finish_reason: "length"` if the cycle returns; tool-call arguments are held
    to a far stricter rule (`FE_LOOP_BREAKER`, `FE_LOOP_RULES`);
  - a repeated-sentence rule for replies that keep coming back to the same sentences without a verbatim cycle,
    never inside a code block or a tool call;
  - the first token of a reply is never a stop token;
  - `tool_choice` `required` and named functions are enforced: the reply starts inside the call, and with several
    tools the name is limited to the ones offered;
  - a watchdog: a reply that produces no token for 60 s after its first one is ended (`FE_NO_TOKEN_TIMEOUT`), with an
    optional wall-clock limit (`FE_REPLY_WALL_LIMIT`); a pick from non-finite logits ends the request with an error
    instead of text (`FE_FINITE_CHECK`).

  A protection acts at the token where it fires: the tokens a verify step accepted past it are given back. With
  protections firing, greedy replies are identical with drafting on and off, and alone and with four requests at
  once (both engines, RTX PRO 4000 Blackwell 24 GB: one card for the 27B, two for Flash-Next), and a request on
  which none fires gets the tokens it got before. Drafting goes on after the cap closes a block: with the cap set to
  48 tokens and a long code answer after it, the 27B decoded the answer at 612 characters a second against 153 with
  drafting off, and Flash-Next at 129-131 tok/s against 94, the same text in both.
- **Tool-call arguments stream as they are written** (Qwen XML calls). On Flash-Next an 86-line file write arrives
  as 414 argument deltas.
- **Request capture** for replay (`FE_DUMP_REQUESTS=<dir>`: each chat-completions body and a small `.meta.json`
  with the outcome), and an **SSE keep-alive** comment every 10 s of silence, from the moment a request is queued.
- **[docs/harness.md](docs/harness.md)**: agent harness settings that were tested end to end, with a Pi extension
  that gives the model's shell commands a default and a maximum run time
  ([docs/harness/pi/bash-timeout.ts](docs/harness/pi/bash-timeout.ts)).
- **An API conformance suite**, [tools/conformance](tools/conformance/README.md): tool calls, streaming, stopping,
  loops, sampling defaults, caching and liveness against any OpenAI-compatible server, Python standard library only,
  one profile file a model. On this release (RTX PRO 4000 Blackwell 24 GB, fresh servers):
  - Qwen3.8-27B, one card: quick tier 53 runs, 0 failed; heavy tier with six runs a loop case 12 runs, 0 failed.
  - Qwen3.8-Flash-Next, two cards: quick tier 53 runs, 3 failed, all three the model: two special-content runs
    with thinking on, where the model ended its reply inside the reasoning block, and one translation prompt that
    ran to the token limit (see [docs/flash-next.md](docs/flash-next.md#the-coder-file-is-for-code)); heavy tier
    12 runs, 0 failed.
- **Recommended settings** in [docs/model-card.md](docs/model-card.md#recommended-settings) and
  [docs/flash-next.md](docs/flash-next.md#recommended-settings): what the server applies by default, the greedy
  rule, the protections and their switches.

### Changed

- **Non-thinking replies get the non-thinking settings.** A request that leaves its sampling fields out used to run
  with the values of `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20) in either mode. With the
  shipped `sampling.json` a reply that does not think now runs at temperature 0.7, top_p 0.8, top_k 20 and presence
  penalty 1.5.
- **Flash-Next applies the same protections and defaults as the 27B**, through the same code. On Flash-Next a
  sampled request decodes one token a step (about 72 tok/s on two RTX PRO 4000 Blackwell 24 GB, against 173-194
  for a greedy request with MTP drafting), so a client that wants the drafting speed sends `temperature: 0`.
- **[docs/flash-next.md](docs/flash-next.md) says what the Coder file is for.** Short coding prompts ended on their
  own in 176 of 176 runs; general-chat prompts ran to a 1,024-token limit in 39 of 112 (two RTX PRO 4000 Blackwell
  24 GB).
- Speed is unchanged where no protection fires. Qwen3.8-27B on one RTX PRO 4000 Blackwell 24 GB: code 184 tok/s at
  2K context and 160 at 16K, prose 66-78, edits 462, prompt processing 1,599 tok/s at 2K and 2,714 at 16K, first
  token of a short prompt after 1.19 s. Flash-Next on two: one code request 173-194 tok/s, one prose request
  132-136, four code requests 206-220 in total, first token after 0.12-0.13 s.
- **What this release was verified on.**
  - RTX PRO 4000 Blackwell 24 GB (x86-64), both engines: every gate and figure in this entry, run on this release's
    changes on top of the 0.6.0 code. The published source also carries the 0.6.1 fixes; that combination was built
    and unit-tested on x86-64 with both engines and was not run on these cards again.
  - DGX Spark (aarch64), the published source: build, unit tests and `ferrite selftest` pass. On one node: greedy
    text identical to 0.6.1 with the sampling file present and absent, with DFlash2 drafting, MTP drafting, drafting
    off and the prompt cache off; repeated requests identical; four requests at once identical to each alone; with
    protections firing, the same text with drafting on and off and with one and four slots; the non-finite check;
    the release gate's API checks; speed as in 0.6.1 (code 160 tok/s, four requests 286, edits 316, prompt
    processing about 2,500 tok/s at 2K). The conformance quick tier on one node: 53 runs, 2 failed, both at the
    default sampling: a `special_content` run with thinking on, where the model wrote an example call before the
    real one, and a `cut_off_call` run, where the model made a short `bash` call instead of the long write the case
    expects. On two nodes: greedy text identical to 0.6.1, repeated requests identical, four requests at once
    identical to each alone, speed as in 0.6.1 (code 268 tok/s, four requests 473); the other two-node checks
    (no sampling file, drafting off, protections firing, the conformance suite, the release gate) were not run.
  - Intel Arc Pro B70: not rebuilt and not run for this release. Its kernels are unchanged since 0.6.1, and the
    server code was type-checked with `--features xe` without building them.

### Fixed

- **Flash-Next: a sampled request could read another request's logits.** The copy of the logit row to the host is
  part of a captured step graph, and a graph captured for a greedy request was reused for sampled ones: a sampled
  request that followed a greedy one on the same slot drew its first token from the previous request's row (a wrong
  first token, or an empty one-token reply), and in two cases every token. Step graphs are now kept apart by that
  copy. Present in 0.6.0, where the regression check fails 82 of 100, 24 of 25 and 2 of 2 cases; all pass now (two
  RTX PRO 4000 Blackwell 24 GB, fresh servers).
- **Text that looks like tool-call markup inside a call argument** stays part of the argument when its tags are
  balanced.

## [0.6.1] - 2026-11-15

### Fixed

- **A crash under mixed traffic.** A request with `temperature` above 0 that arrived while other requests were
  drafting (several greedy file edits at once, say) could crash the engine. The server then answered every request
  with an error while `/health` still said ok. Sampled requests now copy only their own rows to the host, into a
  buffer sized for the step.
- **Greedy text no longer depends on the settings.** `FERRITE_CACHE=0` and every `FERRITE_DRAFT` mode (`dflash`,
  `mtp`, `auto`, `off`) give the same text for every prompt, including prompts with a system message and thinking
  turns. Before, a prompt was cut at its turn boundaries only with the cache on, which could change near ties.
  `tools/bench/modes.py` checks it.
- **Two Sparks with several requests are back to full speed.** Four code requests went from 444 to 467 tok/s and
  four edits from 426 to 472: the verify-row split for three or more streams now applies to one node only.
- **The server's memory levels off** under mixed traffic instead of growing by gigabytes an hour: captured GPU
  graphs are capped (`FE_GRAPH_MAX`, 128), and on Flash-Next the step-graph cache too.
- **The prompt cache no longer fails a request** when the conversation it needed had to leave the cache pool. The
  prompt is computed in full instead.
- **Clear errors instead of late or vague ones.**
  - A taken port fails in a second, before the model loads.
  - Kernels built for another card stop at start with the `FE_KARCH=... cargo build` command that fixes them, on
    both CUDA engines.
  - A missing or cut-off model file is named, and the launchers check the model folders before loading.
  - A prompt in the last positions of the context gets a 400 that says how long a prompt may be, not a 500.
  - `logprobs` / `top_logprobs` get a 400 (not supported) instead of a reply without them. An unknown message role
    gets a 400 that names it. Request bodies above 32 MB get a 413.
  - Flash-Next running out of card memory at load names the settings to lower.
- **Flash-Next stops a dropped prompt.** When a client disconnects during its prompt, the prompt stops between
  layers instead of running to the end. A dropped 100K-token prompt used to hold up the next request for about a
  minute.
- **The installer installs the latest release.** It used to ask for 0.5.2, which was never published, and fell
  back to a source build without saying why. Run over an older install it now upgrades, keeping the old folder as
  `~/ferrite-<version>`. It also no longer reports success when another program answers on the port.
- **Downloads recover by themselves.**
  - `scripts/fetch-models.sh` retries a failed transfer, fetches again any file whose size or sha256 is wrong, and
    deletes the partial files an interruption leaves.
  - It stops before downloading when the disk is too small, and follows symlinked model files.
  - `scripts/fetch-flashnext.sh` downloads in parallel ranges that resume and retry, so a dropped connection no
    longer ends the run.
- **Builds without `FE_KARCH`** compile the kernels for the card `nvidia-smi` reports on the build machine, and say
  so in a build warning. Before, they were built for the DGX Spark, and an RTX build failed only on the card.
- **Fixes for the RTX 5080 / 5060 Ti preset.**
  - `DRAFT=off` now turns drafting off.
  - `FE_KVQ=0` picks a context that fits.
  - A second launcher on a busy card stops with a message instead of waiting silently.
  - `SLOTS=abc` and similar bad settings are refused.
- **Smaller fixes.**
  - The server log has no colour codes when it is written to a file.
  - `fetch-models.sh` names the right launcher for the machine at the end.
  - Source builds are free of compiler warnings.
  - The release tarball's documentation links all resolve.

### Changed

- **Every launcher listens on `0.0.0.0` by default**, so other machines on your network can use the server:
  `scripts/serve.sh`, `tools/serve-tp2.sh`, `tools/serve-5080.sh` (RTX 5080 and 5060 Ti), `tools/serve-fnext.sh`
  and `scripts/serve-xe.sh`. There is no API key: use it on a trusted network or firewall the port.
  `FERRITE_HOST=127.0.0.1` keeps a server on its own machine. Each launcher says so when it starts.
- **The launchers behave the same way on every target.**
  - Before the model loads, they check the port, the GPU lock, the model files and the memory.
  - A busy card stops a second launcher at once and names the process holding it (`FERRITE_LOCK_WAIT=1` waits
    instead).
  - Locks are per card: the node lock is held shared, plus the card's own lock. A 27B server on one card and
    Flash-Next on another run side by side, while whole-node jobs still exclude both.
  - The launcher's process becomes the server, so Ctrl-C, `kill <pid>` or `kill $!` stop it and free the card.
- **`scripts/serve.sh` refuses to start when memory is short**, as the installer does, instead of only warning
  (`FERRITE_FORCE=1` overrides). On an RTX 50 card it starts the RTX preset by itself.
- **The RTX preset sizes the context to the card's free memory**: 128K on an empty card, and less (with a message
  saying so) when a desktop or another program holds part of it. A `FERRITE_CTX` that cannot fit is refused before
  loading.
- **When the engine stops**, after a crash or when the second node of a two-node server is gone, the server
  reacts. `/health` and new requests answer 503 with the reason, and the process exits with status 70 so a
  supervisor can restart it. On two nodes the other node's process exits too.
- **The prompt cache also works with MTP drafting** (`FERRITE_DRAFT=mtp` / `auto`) on every device
  (`FE_CACHE_MTP=0` turns that off).
- **Follow-up turns resume closer to the end of the previous one.** Turn boundaries sit on a 32-row grid, so an
  agent conversation recomputes only the last reply and the new message. On one Spark, 8 turns behind a
  6.5K-token system prompt took 9.3 s of time to first token in total before and 7.2 s now, with the same text.
  This moves where some prompts are cut, so greedy text can differ slightly from 0.6.0's. It is the same in every
  cache and drafting mode.
- **Flash-Next keeps its host memory flat over long runs**: fixed C-heap thresholds, on by default for Flash-Next
  (`FERRITE_MALLOC=1` / `0` turns them on or off for any engine; on the 27B engine they cost about 1.6% of decode
  speed). On Flash-Next they make fresh-prompt processing about 8-10% slower than the figures in
  docs/flash-next.md, which were measured before; `FERRITE_MALLOC=0` restores those speeds, at the cost of slowly
  growing host memory.
- **`/health` reports the server version**, and `fe-server --version` names the release, the engines and the
  kernels' GPU architecture.
- **Documentation.**
  - The speed tables were re-measured with the shipped `tools/bench` clients, each with the command that
    reproduces it: two Sparks, one Spark, agents, RTX 5080, RTX 5060 Ti, Arc B70 and Flash-Next.
  - A "Clean machine" section lists the system packages, how to get `ptxas` and cuBLASLt from NVIDIA's repository
    (no full toolkit), and the `FE_KARCH` of every card. It was tested in clean Ubuntu 24.04 and 26.04 containers.
  - Two Sparks need no sudo for NCCL: NVIDIA's `nvidia-nccl-cu13` wheel works (tested with NCCL 2.32.6).
  - The Arc B70 page lists the power and clock settings its numbers were measured with, and notes that the first
    request after a new build takes about 30 s.
  - A cooling note covers several cards in adjacent slots.
- **The release tarball carries every launcher, every doc page, `CHANGELOG.md` and the benchmark clients.**
  `tools/bench/agents.py` and `mixed.py` quote a fixed copy of the repository files they need, so they run from
  the tarball and their prompts do not change between releases.
- **`tools/bench/quickbench.py --mode code|prose [--runs N]`** runs without the menu and prints the median. With
  several requests it prints the decode aggregate the docs quote, next to the wall-clock rate.
- **`tools/bench/edit.py`** uses CPython 3.12.3's sources whatever Python runs it. **`tools/bench/sweep.py`**
  labels a run with the server's own `/health`.

### Added

- **`scripts/ferritectl.sh start|stop|restart|status|log [spark|tp2|rtx|fnext|b70]`** runs any target's server in
  the background, with one log and pid file per port. The installer uses it.
- **`tools/release-gate.sh TARGET SERVER|URL`** checks a server from another machine on the network: `/health`,
  `/v1/models`, a request, a streamed request, a burst of sampled and greedy requests, and the mixed-load repro.
  Given a host instead of a URL, it also starts and stops the server.
- **`fe-server --version`** and **`ferrite --version`**.
- **`FERRITE_PLAIN=1`** on `scripts/serve-xe.sh` serves plain decoding on the Arc B70.
- **`scripts/check-deps.sh`** reads the kernels' architecture from the binary. With `--build` it names any
  missing system packages in one apt line and checks for cuBLASLt. It also has an Arc B70 mode, and finds a
  pip-installed NCCL.
- **`tools/bench/modes.py`** checks that greedy text is the same across cache and drafting settings.
  **`tools/bench/mixed.py`** sends sampled and greedy requests together, as a crash check and a soak with a fixed
  greedy probe. **`tools/bench/agentturns.py`** measures time to first token turn by turn in a growing agent
  conversation.

## [0.6.0] - 2026-11-14

### Added

- **Qwen3.8-Flash-Next on one or two RTX 5060 Ti 16 GB** (experimental): a second engine in the same server,
  `fe-server --engine fnext` (build with `--features fnext`), for Qwen's 48-block hybrid MoE in the ISTA-DASLab
  GSQ-RCO Coder IQ1_M GGUF (58.4 GB), with Rust kernels for its GGUF quant types. The always-used weights, the K/V
  cache and the GDN state are on the card; the routed experts stay in the memory-mapped GGUF and fill LRU slots on
  the card, the ones that miss are computed on the CPU; the PLE n-gram table is read a few rows a token. Two cards
  run in tensor parallel (half the heads and half the experts each). Lossless MTP drafting, several requests at once
  (up to 8 slots), the prompt cache, 128K context. See [docs/flash-next.md](docs/flash-next.md).
  - Two cards (EPYC 7313 host, 128K context configured, greedy, 256 tokens): code 135 tok/s and prose 110 with MTP
    drafting, 75 without; prompt processing 1,434 tok/s at 2K and 2,467 at 16K; four requests at once 194-201 tok/s
    total on code.
  - One card inside a 28 GiB memory limit (standing in for a 32 GB machine): code 84-85 tok/s and prose 67 with MTP drafting, 45-46 without; prompt processing 1,340 tok/s at 2K and
    1,880 at 16K.
- **`scripts/fetch-flashnext.sh`** downloads the ISTA-DASLab IQ1_M files exactly as published, the MTP draft file
  and the tokenizer files, checks every size and sha256, and lays them out for **`tools/serve-fnext.sh`**, which
  picks the one-card or the two-card preset from the visible cards and the request slots from the host memory.
- **The MTP draft file** (`BHCC2025/Qwen3.8-Flash-Next-MTP-GGUF`, 1.5 GB): Qwen's MTP head, read from the official
  checkpoint and converted with llama.cpp's converter, as one small GGUF beside the ISTA files (which carry no MTP
  block). Without it Flash-Next runs without speculative decoding. `FNEXT_DRAFT=<path>` names another one,
  `FNEXT_DRAFT=none` skips it.

### Changed

- **GDN overlap in prompt groups on the RTX 5060 Ti 16 GB.** The chunked GDN kernel launches one block a value
  head: 48 blocks, which on 36 SMs is a full wave and a second one of 12. In a prompt group the next chunk's input
  norm and GDN projection now start on a second stream as the recurrence is launched and take the SMs that wave
  leaves idle. The same kernels on the same inputs, so the replies are the same text. Prompt processing goes from
  about 1,890 to 1,940 tokens per second at 16K (128K context configured), 1,470 to 1,510 at 56K and 1,040 to
  1,070 at 110K. `FE_GDN_OVERLAP=0` turns it off. Cards with 48 SMs or more are unchanged.

## [0.5.1] - 2026-11-12

### Changed

- **Faster prompt MLP on the RTX 5060 Ti 16 GB.** The NVFP4 GEMMs take the mbarrier pipeline on that card (36 SMs):
  the same bits as the default pipeline, the MLP 17% faster. Prompt processing goes from about 1,780 to 1,890
  tokens per second at 16K (128K context configured), 1,420 to 1,470 at 56K and 1,020 to 1,040 at 110K.
  `FE_FP4_KERNEL` picks another variant. The other targets are unchanged.

## [0.5.0] - 2026-11-12

### Added

- **Prompt groups on cards that stream their prompt weights** (the RTX 5080 preset, `tools/serve-5080.sh`). A long
  prompt that is alone on the card runs its chunks layer by layer, so the 16.8 GB of NVFP4/FP8 prompt weights cross
  the bus once a group instead of once a chunk. The replies are the same text as before, the prompt cache's
  snapshots inside a group hold the state they would have without it, and a cancelled request stops it between
  layers. `FE_PROMPT_GROUP=0` turns it
  off. See [docs/rtx-5080.md](docs/rtx-5080.md).
  - RTX 5060 Ti 16 GB (4-lane link, 128K context configured): prompt processing goes from about 790 to 1,780
    tokens per second at 16K, 800 to 1,420 at 56K and 650 to 1,020 at 110K, in the memory that is free anyway. In
    an agent-style soak the median time to first token of a turn went from 4.9 s to 2.6 s.
  - RTX 5080: about 8% at 16K, within 1% on longer prompts (its link already keeps up with the computation).
- **Four requests at once on the RTX 5060 Ti 16 GB** (`SLOTS=4`) checked: the lanes gate passes, 155 tokens per
  second in total with a 2K shared prefix.

The DGX Spark and Arc Pro B70 engines are unchanged.

## [0.4.3] - 2026-11-11

### Changed

- **Decode plans for the RTX 5060 Ti 16 GB.** The EXL3 decode kernels have a plan table tuned on the card (36 SMs);
  until now it ran with the DGX Spark's. Code generation goes from 139 to 155 tokens per second at 2K context
  (121 to 136 at 16K, 86 to 97 at 56K) and 500-token edits from 343 to 357. Replies with drafting on and off are
  the same text. See [docs/rtx-5080.md](docs/rtx-5080.md). The DGX Spark and RTX 5080 engines are unchanged.

## [0.4.2] - 2026-11-11

### Changed

- **Model cards use the model id `qwen3.8-27b`.** The cards of both quants on Hugging Face (and their copies in
  `docs/`) showed the old ids `spark` and `b70` in their serve examples. `scripts/models.manifest` pins the
  re-uploaded revisions; only the card and the checksum list changed there, the weights are the same files.

## [0.4.1] - 2026-11-11

### Changed

- **The default model id is `qwen3.8-27b` on every target.** It was `spark` on the CUDA engine and `b70` on the Intel
  Arc Pro B70 engine, names that only made sense on those machines. `/v1/models`, `/health` and the replies report
  the new id; requests may still name any model, so existing clients keep working. `FERRITE_MODEL_ID` (or
  `--served-model-name`) sets another id, for example `FERRITE_MODEL_ID=spark` to keep the old one.

### Fixed

- **RTX 5080 preset without the NVIDIA checkpoint.** `PROMPT=bf16` (also the fallback when the checkpoint is
  missing) ran out of device memory while loading, because bf16 copies of the prompt weights were built on the
  card. On small-memory devices the prompt now goes through the EXL3 weights on the decode kernels, as
  [docs/rtx-5080.md](docs/rtx-5080.md) describes (`FE_BF16=1` brings the copies back).

### Added

- **RTX 5060 Ti 16 GB results** in [docs/rtx-5080.md](docs/rtx-5080.md): the RTX 5080 build runs on it, with
  measured speeds and the prompt chunk size that suits its 8-lane link.

## [0.4.0] - 2026-11-11

### Added

- **Up to four requests at once on the Intel Arc Pro B70** (`FERRITE_SLOTS=4` with `scripts/serve-xe.sh`). Each
  request gets a lane with its own conversation state; lanes that decode together share one verify window, so the
  weights are read once for all of them (four lanes total about 1.4x the speed of one request), and a prompt that
  starts like another lane's reuses that part in whole prompt windows. Every lane's text is what the same request
  gives alone. `/health` reports `max_batch_size` 4 in this mode. See [docs/arc-b70.md](docs/arc-b70.md).

## [0.3.0] - 2026-11-11

### Added

- **NVIDIA RTX 5080 target (experimental).** The CUDA engine serves Qwen3.8-27B on one RTX 5080 (16 GB) with 128K
  context, built from source for `sm_120a` (`FE_KARCH`). See [docs/rtx-5080.md](docs/rtx-5080.md).
  - A 6-bit K/V cache (`FE_KVQ`, new Rust kernels), NVFP4/FP8 prompt weights streamed from pinned host memory, and
    the embedding table and prompt cache pool in host memory.
  - MTP drafting with copy rows, and `tools/serve-5080.sh` to start it.
- **Up to four requests at once on the RTX 5080** from one shared pool of context (`SLOTS=4`, `FE_POOL`): a request
  that fits a unit runs beside others, a longer one takes the whole pool and runs alone.
- **Shared prefix computed once.** Requests that arrive together and start with the same text (parallel lanes of one
  job, agents with one system prompt) prefill that text once, wherever it ends
  ([docs/prompt-cache.md](docs/prompt-cache.md)).
- `tools/bench/lanes.py`: a benchmark and gate for N requests sharing a prefix.
- A "Supported systems" table in the README: Ferrite runs on Linux only.

### Changed

- Three or more streams decoding at once share 32 verify rows with DFlash2 drafting (48 for one or two), which raises
  their total speed. Set `FE_VERIFY_ROWS` / `FE_VERIFY_GAIN` to fix them.
- `/health`: `max_batch_size` is the number of requests the loaded engine decodes at once (a larger
  `--max-concurrent` is clamped to it), and a test pins the field names (`max_batch_size`, `max_model_len`,
  `running`, `queued`).
- The DGX Spark package is `ferrite-0.3.0-dgx-spark-aarch64.tar.gz`; the one-line installer installs 0.3.0.

### Fixed

- Captured CUDA graphs were never released, so many different batch shapes could fill device memory. They are now
  dropped when memory runs low.
- Prompt attention with the quantized K/V cache: a kernel written during this release read staged data too early.

## [0.2.0] - 2026-11-10

### Added

- **Intel Arc Pro B70 engine (experimental).** Ferrite serves Qwen3.8-27B on one Arc Pro B70 (32 GB) with
  `fe-server --engine xe`. The kernels are Rust compiled to SPIR-V and loaded through Level Zero. Built from source
  with `--features xe`; one request at a time. See [docs/arc-b70.md](docs/arc-b70.md).
  - XQ 5.0 bpw weights for decode and int8 prompt processing.
  - Lossless DFlash2 and MTP drafting, a prefix cache and 128K context.
  - New crates `fe-xe`, `fe-xdf`, `fe-xq`, `fe-ze` and `fe-kbuild-xe`, and the kernel sources in `kernels-xe`.
  - `scripts/serve-xe.sh` starts the server.
- **XQ model.** [`BHCC2025/Qwen3.8-27B-XQ-5.0bpw-mix`](https://huggingface.co/BHCC2025/Qwen3.8-27B-XQ-5.0bpw-mix)
  on Hugging Face, described in [docs/model-card-xq.md](docs/model-card-xq.md). `scripts/fetch-models.sh xq` fetches
  it and checks its sha256 sums.
- `fe-server`: engines may report their own timings in a response.
- This changelog.
- Prebuilt DGX Spark package `ferrite-0.2.0-dgx-spark-aarch64.tar.gz`; the one-line installer now installs 0.2.0.
  The Arc Pro B70 engine is built from source.

### Changed

- `fe-server`: streamed responses declare `charset=utf-8`.

## [0.1.0] - 2026-11-09

First release: an LLM inference engine for NVIDIA DGX Spark (GB10), written in Rust down to the GPU kernels, serving
Qwen3.8-27B behind an OpenAI-compatible API.

### Added

- Serving on one Spark, or on two over RoCE (tensor parallel), with 128K context and up to 4 concurrent requests.
- EXL3 3.0 bpw decode and NVFP4/FP8 prompt processing.
- Lossless speculative decoding: DFlash2 block drafting with verify trees, copy rows, and the model's MTP head as a
  fallback.
- A prompt cache for agents: turn snapshots, parked conversations and one shared system prompt
  ([docs/prompt-cache.md](docs/prompt-cache.md)).
- Model [`BHCC2025/Qwen3.8-27B-EXL3-3.0bpw-mix`](https://huggingface.co/BHCC2025/Qwen3.8-27B-EXL3-3.0bpw-mix),
  fetched and sha256-checked by `scripts/fetch-models.sh`.
- One-line install (`scripts/install.sh`), an agent-led install guide ([AGENTS.md](AGENTS.md)) and a prebuilt
  `ferrite-0.1.0-dgx-spark-aarch64.tar.gz` (aarch64, CUDA 13, kernels for `sm_121a`).

[0.14.4]: https://github.com/BHCC2025/ferrite/releases/tag/v0.14.4
[0.14.3]: https://github.com/BHCC2025/ferrite/releases/tag/v0.14.3
[0.14.2]: https://github.com/BHCC2025/ferrite/releases/tag/v0.14.2
[0.14.1]: https://github.com/BHCC2025/ferrite/releases/tag/v0.14.1
[0.14.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.14.0
[0.13.1]: https://github.com/BHCC2025/ferrite/releases/tag/v0.13.1
[0.13.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.13.0
[0.12.3]: https://github.com/BHCC2025/ferrite/releases/tag/v0.12.3
[0.12.2]: https://github.com/BHCC2025/ferrite/releases/tag/v0.12.2
[0.12.1]: https://github.com/BHCC2025/ferrite/releases/tag/v0.12.1
[0.12.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.12.0
[0.11.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.11.0
[0.10.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.10.0
[0.9.9]: https://github.com/BHCC2025/ferrite/releases/tag/v0.9.9
[0.9.8]: https://github.com/BHCC2025/ferrite/releases/tag/v0.9.8
[0.9.7]: https://github.com/BHCC2025/ferrite/releases/tag/v0.9.7
[0.9.6]: https://github.com/BHCC2025/ferrite/releases/tag/v0.9.6
[0.9.5]: https://github.com/BHCC2025/ferrite/releases/tag/v0.9.5
[0.9.4]: https://github.com/BHCC2025/ferrite/releases/tag/v0.9.4
[0.9.3]: https://github.com/BHCC2025/ferrite/releases/tag/v0.9.3
[0.9.2]: https://github.com/BHCC2025/ferrite/releases/tag/v0.9.2
[0.9.1]: https://github.com/BHCC2025/ferrite/releases/tag/v0.9.1
[0.9.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.9.0
[0.8.1]: https://github.com/BHCC2025/ferrite/releases/tag/v0.8.1
[0.8.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.8.0
[0.7.2]: https://github.com/BHCC2025/ferrite/releases/tag/v0.7.2
[0.7.1]: https://github.com/BHCC2025/ferrite/releases/tag/v0.7.1
[0.7.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.7.0
[0.6.1]: https://github.com/BHCC2025/ferrite/releases/tag/v0.6.1
[0.6.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.6.0
[0.5.1]: https://github.com/BHCC2025/ferrite/releases/tag/v0.5.1
[0.5.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.5.0
[0.4.3]: https://github.com/BHCC2025/ferrite/releases/tag/v0.4.3
[0.4.2]: https://github.com/BHCC2025/ferrite/releases/tag/v0.4.2
[0.4.1]: https://github.com/BHCC2025/ferrite/releases/tag/v0.4.1
[0.4.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.4.0
[0.3.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.3.0
[0.2.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.2.0
[0.1.0]: https://github.com/BHCC2025/ferrite/releases/tag/v0.1.0
