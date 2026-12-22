# Gate suite

One command that starts a server through its normal launcher, checks it, stops it and writes one report. Python 3
standard library and the launcher only; it runs on the machine that serves, next to the server.

```bash
tools/gate/run.py --profile inkling-gb10 --tier release --list     # the cells of a tier and its estimated wall time
tools/gate/run.py --profile inkling-gb10 --tier quick              # after a change
tools/gate/run.py --profile inkling-gb10 --tier release --ref-build /path/to/release-checkout   # before a release
tools/gate/run.py --profile inkling-gb10 --tier full --ref-build /path/to/release-checkout      # new engine or hardware
tools/gate/run.py --profile inkling-gb10 --make-refs --release v0.9.5 --build /path/to/v0.9.5-checkout
```

- `--build DIR`: the Ferrite checkout whose binaries are tested (default: this one). The launcher always comes from this
  checkout, so a release build can be run with today's launcher.
- `--refs TAG`: the release whose references the exactness checks compare with (default: the profile's `refs`).
- `--ref-build DIR`: that release's build, for the A B B A speed cell (arm A). Without it the speed cell runs arm B only.
- `--only RX`, `--skip RX`: cells by name.
- `--param KEY=JSON`: override a key of every selected cell, e.g. one drafting mode of the speed cell again:
  `--tier release --only '^speed-cold$' --param 'drafts={"on": {}}'`.
- Output: `out/PROFILE-TIER-TIME/report.md` (one table, plus the speed and streams tables), `results.jsonl` (one record a
  cell, with every measurement), `run.log`, and the log of every server start and engine command. Exit status 0 only when
  nothing failed.

## Tiers

| tier | when | what |
|---|---|---|
| `quick` | after a change | the address scan, one selftest, the lanes check and its planted fault, exactness (greedy, 37 streams), seeded sampling 4 at once, streams 1 and 4, a 4-turn chat with thinking and a tool, tool use (32 requests with a coding agent's tools) and its two planted faults |
| `release` | before a release | quick, plus the deep selftest, the logit hashes against the release, one prompt-cache engine check and its planted fault, exactness sampled with drafting, with drafting off and with the cache off (the smaller scenario set), a prose streams cell, the deep chat with the cache on, alternating conversations at one size with the pool on and off, the park planted fault, and one speed A B B A (short and 8K, drafting on and off) against the release build |
| `full` | a new engine, new hardware or a structural change | every cell: all selftest sizes, every prompt-cache lane, every exactness setting on all scenarios, 8 lanes and 1 lane, alternating at 50K and 118K, the deep chat with the cache off, the prefill-rows sweep, speed with 32K |

A cell's `tier` names the smallest tier that runs it (default `full`); a list (`["release"]`) means exactly those tiers,
for the smaller form of a cell that the full tier runs whole. `est_s` is the cell's measured time, which `--list` sums.

## What it checks

Through the OpenAI API (`gatelib/checks_api.py`), for any engine:

| check | what | passes when |
|---|---|---|
| `exact` | the scenarios below on a multi-request server, greedy or seeded sampling | every stream's text and finish equal the same request alone on the reference release; with `drafts_compare_to`, every one-at-a-time request (evict, park8) also drafted and accepted exactly as in the cell saved with `drafts_save_as` (a drafter-state change that must not change drafting) |
| `seeded` | 16 seeded sampled requests (top-p, top-k, min-p, penalties), alone and 4 at once | the text of each equals the reference |
| `streams` | 1, 2, 4, 6 or 8 requests started together; total and per-stream tok/s, time to first token | every stream's text equals the same prompt alone |
| `pcache_chat` | a 5-turn chat at a deep context (88K) with thinking and a tool; tokens cached and first-token time each turn | later turns are cached (`expect_cached`); every reply equals the same chat on a server with the cache off (`compare_to`) |
| `tools` | (`gatelib/checks_tools.py`) 32 requests with a coding agent's four tools (read, bash, edit, write), sampled with the model's own settings, half of them streamed, then two conversations that go on with a tool result; no references | every call names an offered tool, its arguments are JSON that fits the schema, the finish is `tool_calls`, no call markup in the answer, 90% of the replies call a tool, and the answers use the tool's result |
| `alternating` | N conversations taking turns, one request at a time; switch time from the server log's first-token line | informational; with `compare_to`, replies equal another variant's (pool on against pool off) |
| `longmid` | a long prompt arriving while N streams decode: its first token, the streams' rate before and during, and the pauses (p95, longest) between their streamed chunks while it is read | informational |
| `speed` | short / 8K / 32K x code / prose, drafting on and off, one unscored then `runs` scored requests a cell, legs A B B A | informational; the table shows medians, min-max, B against A, the decode rate of each leg, and `steady: NO` when the two legs of one build differ by more than 10% (measure that cell again) |

`exact` scenarios: `diff4` / `diff8` (4 or 8 different prompts together), `same4`, `stagger` (4 prompts 0.7 s apart),
`longmid` (3 long replies and a 30K prompt arriving after 2 s), `drop` (a client that goes away mid-stream, a queued one
that goes away while waiting, both sent again), `evict` (5 conversations on 4 slots, 2 turns), `park8` (8 conversations,
3 turns, round robin).

Engine self-tests (`gatelib/checks_engine.py`) also take `requires` (paths or globs; a missing one reports the check as
`SKIP`, so a profile can list checks for engine pieces that are not built yet), `bounds` (numbers a regex pulls from the
output, each within `min` / `max`; a missing number fails), `{out}` (this run's output folder, for a tool that writes files
a later check reads) and `tp2: true` (rank 1 on the profile's `peer` over ssh, rank 0 here, `{rank}` = 0 / 1; the tool
must be byte-identical at the same path on both nodes and both GPUs idle; rank 1 is stopped by its recorded pid). An API
cell, or the profile's `launch.requires`, with a missing path reports `SKIP` instead of starting a server.

Engine self-tests (`gatelib/checks_engine.py`) are commands in the profile: a check passes when its output matches
`pass` and not `fail`, and with `compare` when its (key, value) lines equal another check's run or the release's
references. The ULEA scanner (`engine/uleascan.py`) flags the address truncation the CUDA 13.0 assembler produced
(`cuobjdump` from the CUDA toolkit).

## Planted faults

A cell or engine check with `"expect": "red"` runs with a fault switched on (for example a state that is not restored)
and must fail. The report shows `RED` when it did and `NOT-RED` when it did not; `NOT-RED` fails the run, because a
check that cannot see the fault it is meant to catch proves nothing.

## References

`--make-refs` runs every request of the exactness checks alone, one after the other, on the release build with the
profile's `refs_make` variants, and the engine checks marked `make_ref`, and writes them to `refs/PROFILE/TAG/`
(`GATE_REFS` moves it). It refuses to overwrite a tag unless `--force` is given; a check never makes or replaces a
reference. Each file records the corpus digest it was made with.

## Prompts

`gatelib/corpus.py` generates every long prompt (code and prose) from frozen word lists with its own random generator:
no third-party text, nothing read from the repository, the same bytes on every machine. `python3 gatelib/corpus.py`
checks its digest; a changed generator stops the suite until `MANIFEST` and the references are renewed.
`python3 gatelib/corpus.py --dump 8000 code KEY` prints a piece.

The corpus is template text: a reply that simply continues it loops (one sentence over and over), and a drafter turns a
looping reply into a speed several times the real one. So speed and streams cells never use a bare continuation: a
long-prompt cell sends the document as background and then a real task (`prompts.bench_task`, the same tasks as the
short cells), and its answer is written fresh. Every speed and streams cell also measures how much of each reply repeats
itself (the share of its word 8-grams that repeat an earlier 8-gram of the same reply) and **fails** above 10%, whatever
the cell expects: a speed on a looping reply is never reported. Real replies repeat 0-1%. The guard checks itself at
every start.

## Profiles

One JSON file per engine and hardware in `profiles/`. What belongs to one machine (the model folder, a reference-logits
folder, the port) is merged over it from `~/.config/ferrite-gate/NAME.local.json` (one copy per machine, so every new
worktree finds it; `GATE_LOCAL_DIR` names another folder), then from a git-ignored `profiles/NAME.local.json` in the
checkout (it wins). `GATE_MODEL_DIR` and `GATE_PORT` also work. Keys:

- `launch`: the launcher command (`{root}` is this checkout, `{build}` the tested build, `{port}`, `{model_dir}`), a
  `prefix` (e.g. `choom -n 500 --` on unified memory), `env`, variables to `unset` so the launcher's defaults are what is
  tested, ready and stop timeouts, `min_mem_available_gb`, and `startup_log` patterns the report quotes.
- `request`: the request fields for `exact`, `thinking_off`, `thinking_low`, `thinking_none`.
- `variants`: named environments (`default` must exist); every cell names one.
- `refs`, `refs_make`: the default reference release and the variants the references are made with.
- `engine`: the self-test tool, its environment and `checks` (tier, cmd, env, pass / fail / show patterns, compare,
  `expect`).
  `"engine_lock": true` (opt-in) runs every local engine command holding the node's GPU lock (`FERRITE_GPU_LOCK`,
  default `/var/tmp/ferrite-gpu.lock`) exclusively, waiting up to `engine_lock_wait_s` (default 3600) for it. Mark a
  check whose tool takes the lock itself (kl.sh, tp2.sh, the serve scripts) `"self_locks": true`: it is never wrapped,
  since locking around a tool that locks again deadlocks (the 0.9.8 round hung on it). tp2 checks are not wrapped.
- `cells`: the API cells in run order (consecutive cells with the same variant share one server start), each with its
  `tier` and `est_s` (see Tiers).
- `context`: the context limit in tokens; a cell that needs more is reported as `SKIP`.
- `tested`: false marks a profile that was written from the launcher and guide and never run.

## Adding a model

1. Copy the nearest profile to `profiles/NAME.json`; set `name`, `model`, `hardware`, `context`, `launch` (the normal
   launcher, the variables to `unset`, the listen address and port variables) and `"tested": false`.
2. Put the machine's folders in `~/.config/ferrite-gate/NAME.local.json` (`{"paths": {"model_dir": "..."}}`).
3. Fill `request` (how this model switches thinking) and `variants` (one environment per server setting to test:
   one request at a time, cache off, drafting off, pool off, each planted fault).
4. List the engine's own self-tests under `engine.checks`, and every planted-fault switch as a check or cell with
   `"expect": "red"`.
5. `run.py --profile NAME --tier full --list`, then make references from the last release:
   `run.py --profile NAME --make-refs --release TAG --build <release checkout>`.
6. A new model or new kernels: `tools-quick` must pass before the model serves anyone. The other checks compare text with
   references, so a call that is wrong the same way every time passes them.
7. Run the quick tier, then the full tier once; check that the `startup_log` patterns show the settings and that the
   first-token columns are filled (they come from the server log's `done:` line). Write each cell's seconds into
   `est_s`, choose the release cells so that `--tier release --list` stays under 45 minutes, set `"tested": true`
   and state the wall times in the table above.

| profile | state |
|---|---|
| `inkling-gb10` | run on one DGX Spark: quick 7 minutes, release 43.5 minutes (engine checks 10, API cells 16, speed A B B A 17.5), full 3 hours 20 minutes (engine 40 minutes, API cells 100, speed 62) |
| `inkling-small-tp2` | being built with the engine (2026-12-01): component checks (fe-exl3, fe-moe, fe-inks tools) run; D0 / D1 / KL need the E255 oracle dumps, API cells the TP2 launcher; `untested_note` says what is left |
| `qwen27b-spark`, `qwen27b-tp2`, `qwen27b-cards`, `flashnext-rtx16`, `deepseek-coder-cards` | untested: written from the launchers and guides, never run (`untested_note` in each says what to confirm) |
