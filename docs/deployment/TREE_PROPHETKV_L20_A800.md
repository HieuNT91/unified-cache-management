# tree-prophetkv on L20 and A800

## Sampled runs with separate thinking and answer limits

Use [tree_prophetkv_sampled.sh](../../scripts/launcher/tree_prophetkv_sampled.sh)
in a fresh checkout of `prophetkv/tp2-router-data`. The launcher loads the
[A800](../../config/.env.a800.tree-prophetkv-sampled.example) or
[L20](../../config/.env.l20.tree-prophetkv-sampled.example) settings directly.
It reads the existing prepared inputs and uses new result and cache paths.

| Server | Dataset | TP2 pairs | Seeds | Answers per method | Total |
|---|---|---|---|---:|---:|
| a800 | LongBench v2, 503 questions | 0–1, 2–3 | 0–7 | 4,024 | 28,168 |
| l20 | RULER, 13 tasks × 500 questions | 0–1, 2–3, 4–5, 6–7, 8–9 | 0 | 6,500 | 45,500 |

Each server finishes a fresh no-cache baseline before starting Tree-ProphetKV.
For each prompt, the worker runs 5, 10, 20, 40, 60 and 80% in order for one
seed before advancing to the next seed. It uses 4096-token chunks, BF16 and
automatic KV allocation at 95%. The eight LongBench seeds are recorded in the
new run while the four-seed preparation and original prompt tokens stay intact.

All methods use temperature 0.6, top-p 0.95, top-k 20 and min-p 0. Thinking
can close naturally or reach 4096 content tokens. There is no loop breaker.
Answers get up to 512 content tokens even after early closure. The budget
reserves extra room for delimiters, the transition and any RULER prefix.

This profile skips checking and recording the repeated position list at each
layer on both ranks. The global selection, agreement between ranks, prefill
counts and KV alignment checks remain in place. Per-layer position lists
cannot be recovered from the saved diagnostics.

Run `bash scripts/launcher/tree_prophetkv_sampled.sh a800 start` from the
checkout on A800, or replace `a800` with `l20` on L20. Use `status` to see
the mean across all available rollouts and the breakdown by seed and task.
Use `status_same_count` to compare only matching prompt, seed and token
identities across all seven methods. This intersection is empty until all
methods have at least one rollout in common. Use `stop` to pause and `resume`
to continue from committed results.

### Switching the sampled A800 run between four and eight GPUs

The existing four-GPU run must have finished its 4,024 no-cache rollouts.
Use the same checkout and experiment directory throughout. Stop the original
supervisor before pulling the updated branch in that checkout.

```bash
RUN=/mnt/sde/jh/projects/unified-cache-management/.worktrees/tree-prophetkv-sampled4096-512-v1
LAUNCH="$RUN/scripts/launcher/tree_prophetkv_sampled.sh"
bash "$LAUNCH" a800 stop &&
git -C "$RUN" pull --ff-only origin prophetkv/tp2-router-data
```

After the update, use the following command to resume on GPU pairs 0–1, 2–3,
4–5 and 6–7. All requested UUIDs must be available at hardware preflight.

```bash
bash "$LAUNCH" a800 resume8
```

To release GPUs 4–7, stop the whole run and wait for the owned processes to
exit before resuming on pairs 0–1 and 2–3. The original `resume` and `resume4`
are equivalent on A800.

```bash
bash "$LAUNCH" a800 stop && bash "$LAUNCH" a800 resume4
```

To expand again, use `stop &&` followed by `resume8` with the same launcher.
Use `status` or `status_same_count` in either mode. The supervisor runs in the
background. The requested GPU count describes the latest launch. If fewer
prompts remain than TP2 pairs, only pairs with work start an engine.

The original settings, plan, devices and protocol stay unchanged. Each
eight-GPU attempt records a snapshot of pending prompt ordinals under
`tree/assignments/`. The four pairs take turns in ascending ordinal order.
Each worker checks the snapshot hash and embeds its assignment in the engine
initialization receipt referenced by every result. A four-GPU resume returns
to the original two-way assignment, even if another pair started a prompt.
An interrupted prompt rebuilds its temporary KV. Only missing method/seed
answers are submitted. Work interrupted before publication can be repeated.
Keep the updated checkout for all future resumes, reports and exports.

## Greedy sweeps on seed 0

Use [tree_prophetkv_greedy.sh](../../scripts/launcher/tree_prophetkv_greedy.sh)
with `l20` for RULER or `a800` for LongBench v2. Both profiles use temperature 0,
chunk size 4096 and 5, 10, 20, 40, 60 and 70% recomputation.

| Option | Thinking cap | Total output cap | No-cache |
|---|---:|---:|---|
| Default | 2048 | 3000 | Read seed 0 from `BASELINE_DIR` |
| `--thinking-4096` | 4096 | 5120 | Run a fresh baseline before the six Tree settings |

Keep the same option for `start`, `status`, `status same count`, `resume` and
`stop`. The launcher checks the dataset and generation profile against the saved
run before reporting or stopping. For a new 4096 run, set `PREPARED_DIR` directly
or use the path recorded by `PREPARED_FROM`. A configured 4096 run can resume from
its own settings while those prepared inputs remain available.

When creating a 2048 run, the controller checks whether the original Tree run
already finished the same seed-0 sweep on the same inputs and devices. It uses
the completion receipt tied to the original plan. If the sweep is complete,
it stops before creating a new run. To intentionally remeasure TTFT with the
updated implementation, prefix the new run's `start` command with
`TREE_RERUN_COMPLETED=1`. Existing experiments resume normally. The override
does not bypass baseline identity checks or replace any results.

Both status modes check token hashes across methods for each prompt and seed.
The default shows all available results. `status same count` uses the intersection
of committed answers. The LongBench decode exporter also reads the configured
no-cache source. When transferring a run, a matching copy in `baseline-source/`
can replace an unavailable external path. The pinned plan hash must match.

## Original multi-seed and non-greedy launchers

Run only `tree-prophetkv`, using complete prepared inputs manually copied from
the completed no-cache run. The launcher never copies inputs, tokenizes,
prepares, reruns no-cache, extracts features or runs independent feature probes.
Existing no-cache results remain in their original experiment directory.

| Server | Inputs | TP2 pairs | Ratios | Answers/prompt | Total new answers |
|---|---|---:|---|---|---:|
| L20 | RULER thinking, 13 × 500 prompts | 5 | 5, 20, 40, 60% | 1, seed 0 | 26,000 |
| A800 | LongBench v2 thinking, all 503 prompts | 2 | 5, 20, 40, 60% | 2, seeds 0–1 | 4,024 |

Both use Qwen3-32B BF16, TP2, automatic KV allocation at 95% memory, and the exact
UUID pairs supplied in the env templates. The L20 window remains 82,304 tokens;
A800 remains 131,072. Thinking policy and original token IDs are preserved from
preparation (15,000 thinking-content / 16,384 total output budget). LongBench's
prepared four-seed receipt stays unchanged; the new schedule selects seeds 0–1.

## Configuration and manual input copy

From the new source checkout, create the appropriate local env file:

```bash
# On L20
cp config/.env.l20.tree-prophetkv.example config/.env.l20.tree-prophetkv
# On A800
cp config/.env.a800.tree-prophetkv.example config/.env.a800.tree-prophetkv
```

Review the model/Python/project paths in these templates:
[L20](../../config/.env.l20.tree-prophetkv.example),
[A800](../../config/.env.a800.tree-prophetkv.example).
Each points to a **new** experiment and cache directory. Do not point
`EXPERIMENT_DIR` at the completed no-cache run.

Manually copy the **contents of the complete prepared folder** to
`$EXPERIMENT_DIR/prepared` before configuring. In particular, these files must
exist directly under `PREPARED_DIR`: `preparation.json`, `manifest.jsonl`,
`samples/`, and any other files from the original prepared directory. Do not copy
the old result/settings/cache directories into the new experiment.

| Server | Existing prepared source | New default destination |
|---|---|---|
| L20 | `/data/jh/unified-cache-management/inputs/ruler-l40-tp2-thinking-500-v3` | `/data/jh/unified-cache-management/outputs/ruler-l20-tp2-thinking-tree-prophetkv-500-v1/prepared` |
| A800 | `/mnt/sde/jh/projects/unified-cache-management/.data/prepared/longbench-v2-a800-tp2-4seed-v3` | `/mnt/sde/jh/projects/unified-cache-management/.results/longbench-v2-a800-tp2-tree-prophetkv-2seed-v1/prepared` |

A800 no-cache results remain at
`.results/longbench-v2-a800-tp2-4seed-v3`. The old worktree's root `.env.a800`
is not loaded automatically; these launchers use the new files under `config/`.
Exported variables override env file values; `UCM_ENV_FILE` can explicitly select
another file. Always review exported `EXPERIMENT_DIR`, `PREPARED_DIR`,
`CACHE_ROOT`, `PERCENTAGES` and UUID settings when switching runs.

## Commands

After the manual input copy, optional CPU-only `configure` adopts the existing
inputs and records their identities. `start` also configures if necessary, then
starts a detached CPU supervisor and one GPU worker per supplied TP2 pair.
No command named `prepare` or `features` exists in this launcher.

```bash
# L20: RULER thinking
bash scripts/launcher/l20_ruler_thinking_tree_prophetkv.sh configure
bash scripts/launcher/l20_ruler_thinking_tree_prophetkv.sh start
bash scripts/launcher/l20_ruler_thinking_tree_prophetkv.sh status

# A800: LongBench v2 thinking
bash scripts/launcher/a800_longbench_tree_prophetkv.sh configure
bash scripts/launcher/a800_longbench_tree_prophetkv.sh start
bash scripts/launcher/a800_longbench_tree_prophetkv.sh status
```

Both launchers also accept `detach` (same as `start`), `resume`, `stop` and
`report`. Resume keeps committed answers and runs only missing method/seed
records. It uses saved receipt identities without repeating the initial full
sample scan; workers still validate each consumed input. Source updates do not
rewrite configure-time provenance; each engine records its actual source.
Changing ratios, seeds, paths or UUID assignments requires a new experiment.
A completed experiment cannot be restarted.

## Chunk size 1024

Select `KV_CHUNK_SIZE="1024"` with the new
[L20 env](../../config/.env.l20.tree-prophetkv.chunk1024.example) or
[A800 env](../../config/.env.a800.tree-prophetkv.chunk1024.example).
Both reuse the original experiment's prepared folder directly, and use fresh
result/cache roots containing `chunk1024`. L20 keeps seed 0 and 500 inputs per
task; A800 uses seed 0 only (one rollout per question) and all 503 inputs,
for 2,012 answers across four ratios. Its fresh result/cache roots contain
`chunk1024-1seed-v1`; the prepared folder still comes from the original two-seed
run. Ratios remain 5/20/40/60%, BF16/TP2,
95% automatic KV, the original UUID pairs, thinking policy and output budgets.

The runtime derives boundaries at multiples of 1024 up to the existing suffix
start, retaining the final shorter block-aligned context chunk. Prepared files,
token IDs, token/input hashes, question positions and suffix are unchanged.
Adoption checks the S4 budgets against the new boundaries. Scheduler dispatch,
population, F3 capture and sparse reads all use that same runtime layout. Each
construction receipt records both prepared and runtime boundaries. F3 still
uses its local window of 16 and first 16 layers; S4 remains inside each ratio's
budget. New caches are constructed from the smaller chunks; no old KV/F3 is reused.

Copy only the chosen env example to its name without `.example`, then run:

```bash
# L20, from its updated checkout
UCM_ENV_FILE=config/.env.l20.tree-prophetkv.chunk1024 bash scripts/launcher/l20_ruler_thinking_tree_prophetkv.sh configure
UCM_ENV_FILE=config/.env.l20.tree-prophetkv.chunk1024 bash scripts/launcher/l20_ruler_thinking_tree_prophetkv.sh start

# A800, from its updated checkout
UCM_ENV_FILE=config/.env.a800.tree-prophetkv.chunk1024 bash scripts/launcher/a800_longbench_tree_prophetkv.sh configure
UCM_ENV_FILE=config/.env.a800.tree-prophetkv.chunk1024 bash scripts/launcher/a800_longbench_tree_prophetkv.sh start
```

Use the same env for `status` and `resume`. Existing exported variables override
env files; clear old experiment/prepared/cache/seed/ratio/chunk overrides before
switching runs. Omitting `KV_CHUNK_SIZE` preserves the prepared layout of existing
runs. Adding, removing or changing the chunk override on resume is rejected;
do not edit old settings or receipts to convert a running experiment.

## Chunk sizes 2048 and 512

These variants follow the final chunk-1024 configuration from chat
`Merge tree rmask method` (`01a16c5b-da6f-74b2-bb23-7ede10e3eb98`),
including its A800 update to one rollout per question, seed 0.
Only `KV_CHUNK_SIZE` and the new result/cache names differ from the 1024 envs.
The existing shell launchers and runtime layout path are shared.

| Chunk size | L20 RULER thinking | A800 LongBench v2 thinking |
|---|---|---|
| 2048 | [L20 env](../../config/.env.l20.tree-prophetkv.chunk2048.example) | [A800 env](../../config/.env.a800.tree-prophetkv.chunk2048.example) |
| 512 | [L20 env](../../config/.env.l20.tree-prophetkv.chunk512.example) | [A800 env](../../config/.env.a800.tree-prophetkv.chunk512.example) |

Each variant keeps L20 at 13 × 500 inputs / 26,000 answers and A800 at
503 inputs / 2,012 answers, with seed 0, ratios 5/20/40/60%, the same GPU UUID
pairs, BF16/TP2, 95% automatic KV, thinking policy and output budgets.
Both read the same original prepared folders as chunk 1024 without modifying
them. KV/F3 are constructed under the variant's fresh cache root.

From the updated checkout on each server, choose `chunk=2048` or `chunk=512`.
Run each variant separately on the assigned GPU pairs:

```bash
# L20
chunk=2048  # Use 512 for the other variant.
cp -n "config/.env.l20.tree-prophetkv.chunk${chunk}.example" \
      "config/.env.l20.tree-prophetkv.chunk${chunk}"
unset EXPERIMENT_DIR CACHE_ROOT PREPARED_DIR PERCENTAGES KV_CHUNK_SIZE
unset ANSWER_SEEDS ANSWERS_PER_QUESTION SAMPLES_PER_TASK TP SEED
export UCM_ENV_FILE="$PWD/config/.env.l20.tree-prophetkv.chunk${chunk}"
bash scripts/launcher/l20_ruler_thinking_tree_prophetkv.sh configure
bash scripts/launcher/l20_ruler_thinking_tree_prophetkv.sh start

# A800
chunk=2048  # Use 512 for the other variant.
cp -n "config/.env.a800.tree-prophetkv.chunk${chunk}.example" \
      "config/.env.a800.tree-prophetkv.chunk${chunk}"
unset EXPERIMENT_DIR CACHE_ROOT PREPARED_DIR PERCENTAGES KV_CHUNK_SIZE
unset ANSWER_SEEDS ANSWERS_PER_QUESTION SAMPLES_PER_TASK TP SEED
export UCM_ENV_FILE="$PWD/config/.env.a800.tree-prophetkv.chunk${chunk}"
bash scripts/launcher/a800_longbench_tree_prophetkv.sh configure
bash scripts/launcher/a800_longbench_tree_prophetkv.sh start
```

Keep the selected env for `status`, `resume`, `stop` and `report`.
Changing chunk size requires the corresponding fresh experiment/cache roots;
resume rejects a changed chunk size for an existing experiment.

## Additional LongBench seeds 2 and 3

The A800 launcher accepts `ANSWER_SEEDS="2 3"` (or CLI `--answer-seeds 2 3`).
`ANSWERS_PER_QUESTION` remains 2: it counts this run's selected seeds, not the
largest seed plus one. Seeds must be distinct, ascending, nonnegative integers,
and present in the original prepared receipt. Defaults remain seeds 0–1.
Explicit seed selection is limited to LongBench tree collections; the shared
non-tree collection and RULER schedules are unchanged.

Use [the seed23 env template](../../config/.env.a800.tree-prophetkv.seed23.example).
It creates separate experiment/cache roots ending in `tree-prophetkv-seed23-v1`
and directly reads the old `tree-prophetkv-2seed-v1/prepared` folder. No input
copy or preparation is needed. The old settings, receipts, inputs and answers
remain untouched. The new run schedules 503 × 4 ratios × 2 seeds = 4,024 answers,
with the same two TP2 pairs, BF16, 95% KV budget and thinking policy.

After updating code on A800, run when the original workers have exited:

```bash
cd /mnt/sde/jh/projects/unified-cache-management/.worktrees/tree-prophetkv-a800-v1
cp -n config/.env.a800.tree-prophetkv.seed23.example config/.env.a800.tree-prophetkv.seed23
(
set -e
unset EXPERIMENT_DIR CACHE_ROOT PREPARED_DIR ANSWER_SEEDS ANSWERS_PER_QUESTION PERCENTAGES
export UCM_ENV_FILE="$PWD/config/.env.a800.tree-prophetkv.seed23"
bash scripts/launcher/a800_longbench_tree_prophetkv.sh configure
bash scripts/launcher/a800_longbench_tree_prophetkv.sh start
bash scripts/launcher/a800_longbench_tree_prophetkv.sh status
)
```

Keep exported path/seed variables unset unless deliberately overriding this env.
To resume this new run, select the same `UCM_ENV_FILE` and invoke `resume`.
Changing the seed schedule of an existing experiment is rejected. Report and
NPZ export retain the actual seed IDs; if the original four-seed no-cache results
are copied into this new run's `baseline-source/`, they select only seeds 2–3.
The launcher does not merge the two experiment directories or copy old answers.

Logs live at `$EXPERIMENT_DIR/tree/supervisor.log` and
`$EXPERIMENT_DIR/tree/cached-*-group*.log`. `status.json`/`status.md` show committed
answer counts, accuracy and TTFT by ratio. Final reports require all scheduled
answers and owned engine exit; they do not replay diagnostics or import the old
no-cache measurements.

## Cache and method behavior

Each worker constructs fresh KV and F3 for one prompt, reuses them across that
prompt's ratios and seeds, then deletes them after retirement. A resumed attempt
reconstructs cache for prompts with missing answers. F3 is method metadata,
recorded during chunk construction; it does not require a separate feature
extraction job. Its values/checksums and KV immutability are checked before reuse
and after answers. Native answer diagnostics retain the method evidence.

Construction and warmup are outside answer TTFT. Internal S4 probing, F3 loading,
tree selection and masked repair remain inside the method's timed answer path.
See [the method guide](../TREE_RMASK.md) for exact semantics. S4 is included in
the percentage budget; adoption fails with the prompt/ratio identified if a
budget cannot hold all required S4 tokens. Inputs are never changed to make a
budget fit.

Initial adoption validates the complete manifest, consumed sample hashes,
model/tokenizer hashes, task/source membership, thinking policy and all selected
budgets. It accepts an experiment containing only its manually copied
`prepared/` folder, and rejects old result directories or nonempty cache roots.
Prepared contents and preparation receipts remain read-only.

These are server launch instructions. Local TP4 evidence is separate from
L20/A800 TP2 capacity and stability; see the validation limits below.

Initial launcher validation on 2026-10-24: 87 CPU tests passed, covering both new launchers,
read-only input adoption, two-seed scheduling from four-seed preparation,
method dispatch, F3 warmup/readiness/immutability/retirement, resume and seeded
reporting, plus existing TP2, thinking, v3, naive-reuse and tree-method regressions.
Shell/Python syntax, CLI help and diff checks passed at that stage.

## L20 RMASK workspace OOM (2026-10-29)

The copied `.analysis/bug-reportt/bug_report` contains two CUDA OOM failures at
`tree-prophetkv-60`, with 1024-token chunks: `qa_1-001` in attempt `36990a72`
(group 1), and `niah_single_2-005` in attempt `5221519d` (group 0).
Both tracebacks end at `rmask_attention` gathering `k[kv_idx]`/`v[kv_idx]`.
They request 446/444 MiB for a tensor while only 400/323.94 MiB is free.
`EngineDeadError` is the resulting engine failure. The third attempt's logs
(`8559729c`) end during population; they do not establish recovery or completion.

Previously all active chunks' allowed-key lists were concatenated into a
single K/V gather. Each later chunk repeats the exact prefix and previously
recomputed keys, multiplying temporary VRAM as the number of chunks and repair
ratio increase. The failing allocation occurs inside masked attention after
cache loading; it is separate from the earlier transfer-timeout issue below.

RMASK now packs consecutive chunks into calls with at most `len(k)` gathered
rows each. A chunk's keys remain together, in the same order, with the same
causal positions. Full Q/O tensors, query offsets and maximum query length are
retained so the existing kernel selection and tile configuration are unchanged.
Temporary gathered K/V tensors are released between calls. For a 65,536-token
Qwen3-32B BF16 TP2 prompt, this bounds these extra gathers to 64 MiB each for K
and V (128 MiB together); it is not a bound on total engine VRAM.

Selection, ratios, original tokens, masks, suffix attention, native decode,
95% automatic KV allocation and the 82,304-token window are unchanged. More
kernel launches can affect latency; GPU memory peaks and throughput have not
been measured for this fix.

After transferring the updated source to the checkout recorded in the log,
`/data/jh/unified-cache-management/.worktrees/tree-prophetkv-l20-v1`, use the
existing run's env and the launcher's owned-process `stop`/`resume` commands.
For the chunk1024 run, retain its existing `UCM_ENV_FILE` selection and confirm
`EXPERIMENT_DIR` still names
`/data/jh/unified-cache-management/outputs/ruler-l20-tp2-thinking-tree-prophetkv-chunk1024-500-v1`.
Do not configure a replacement run or rewrite settings, prepared inputs, source
receipts or accepted answers. Resume skips committed method/seed records;
new workers import the fix and record their actual execution source. No remote
update, stop/resume, push or GPU execution was performed for this fix.

Validation: 36 focused CPU tests passed across `test_tree_prophetkv`,
`test_tree_collection` and `test_positional_kernel_dispatch`. Two existing
connector/population tests could not run because the local environment lacks
vLLM. The new 64K/1024-chunk fixture fails before the fix (497,450 gathered rows)
and passes with every call bounded to 64,512 rows. Dense-mask comparisons cover
5/20/40/60/100% repair, later prefill steps, untouched suffix output and immutable
input K/V. Six FP32/GQA cases also pass with the actual kernels under Triton's
CPU interpreter, including both default tile sizes and explicit kernel modes.
These checks do not establish L20 CUDA/BF16 stability or numerical equivalence
of generated answers.

## L20 pinned transfer pool (2026-10-24)

The reported `niah_single_3-004` read at40% timed out in `PC::S2D` after120,000ms
on both TP2 ranks, followed by `Incomplete external cache load`. This establishes
a transfer timeout, not whether storage, memory pressure or device transfer caused it.

Tree collection engines with `hardware_profile=l20-tp2` and `tp=2` now explicitly
set the native PcStore `buffer_number=1152`. Qwen3-32B BF16 uses8 MiB per all-layer
KV block per TP2 rank: the reserved pinned pool falls from32 GiB to9 GiB per rank,
or from320 GiB to90 GiB across the five pairs. The pool covers the maximum1,024
context blocks per RULER prompt. These are reserved-pool sizes, not a cap on total
host memory: native code can allocate extra buffers when its pool is exhausted.
The source tree-rmask branch similarly limits the transfer pool for its4B profile;
the memory figures here are recalculated for32B TP2.

Pinned buffers are transfer staging, not a retained KV cache. Files still live at
`CACHE_ROOT`; each read uses the file backend. Reducing pinned allocation leaves
more RAM available to other processes and the OS page cache, but has not been
shown to eliminate the server timeout. A800, local TP4 and other L20 methods keep
their existing buffer configuration. Backend timeout remains120 seconds; no load
batching, RPC deadline change or automatic retry is introduced by this fix.

Validation:26 focused CPU tests passed, including pool geometry, Python-to-native
buffer configuration, isolation from other profiles/methods, collection resume
and transfer-failure handling. No L20 GPU run or server stability test was performed.

After publishing this source update, run the following **on L20** in the checkout
from the failing log. The `stop` command checks owned process identities. Do not
change the env, settings, plan, prepared inputs or accepted results, and do not
configure a fresh experiment. A new engine builds cache for the remaining work
and records `buffer_number: 1152` in `sessions/*/initialization.json`; its backend
startup log reports `Set UC::BufferNumber to 1152`.

```bash
(
set -e
cd /data/jh/unified-cache-management/.worktrees/tree-prophetkv-l20-v1
bash scripts/launcher/l20_ruler_thinking_tree_prophetkv.sh stop
git pull --ff-only origin prophetkv/tp2-router-data
bash scripts/launcher/l20_ruler_thinking_tree_prophetkv.sh resume
bash scripts/launcher/l20_ruler_thinking_tree_prophetkv.sh status
)
```

## Explicit local GPU validation

The opt-in arguments `--local-validation --validation-prompt-ids ID ID` allow a
small, declared selection from existing prepared inputs on one TP4 group of
RTX 4500 Ada GPUs. Set `TP=4` and exactly four full UUIDs in a separate validation
env. This uses the real launcher/controller/worker, BF16, 4 GiB CPU offload per
rank and the unchanged 82,304/131,072 execution windows and answer budgets.
All output/cache paths must be new. No input copying or preparation is performed.
The selection and local profile become frozen run parameters; use the same flags
on resume. This is not the server's default configuration and does not establish
L20/A800 TP2 capacity, I/O contention or full-cohort stability.

### Local GPU test limits (2026-10-24)

The authorized local matrix completed on four RTX 4500 Ada GPUs, TP4 BF16 and
4 GiB/rank CPU offload. It exercised the `13982dd` integration with the scoped
local-progress callback. Original input tokens, thinking policy, output budgets
and execution windows were unchanged. This does not establish server TP2 capacity
or the I/O contention of five simultaneous L20 pairs.

The L20 launcher completed all **8/8** answers for `niah_single_1-000` and
`qa_2-000`, at 5/20/40/60% and seed 0. Duplicate launch was rejected. An intentional
stop after the first accepted answer and subsequent resume preserved all three
accepted artifact checksums and skipped that completed method/seed. All accepted
answers passed native diagnostics, four-rank agreement, cache immutability and
retirement with no pending transfers. The supervisor completed, owned engines
exited, and no cache files remained. Prepared manifest, preparation receipt and
both consumed sample hashes were unchanged. No no-cache answers or independent
feature probes ran. Seven of the eight answers scored correct; QA at 5% scored 0.
These two prompts are runtime validation, not an accuracy benchmark.

The A800 launcher completed all **16/16** answers for `longbench-v2-461`
(10,150 input tokens) and `longbench-v2-498` (114,688 input tokens), with seeds 0–1
at all four percentages. It used an isolated source snapshot, excluding unrelated
workspace study changes. An intentional stop/resume preserved all 15 accepted
artifact checksums and skipped the five completed answers, restarting at
40%/seed 1. All answers passed native diagnostics, four-rank agreement, cache
immutability and transfer retirement. The longest answer produced 9,331 tokens
and closed thinking naturally. At completion the owned engines exited and no
cache files remained; preparation receipts, manifest and consumed sample hashes
were unchanged. No no-cache answers or independent feature probes ran. Six of
sixteen answers scored correct; this small cohort is not an accuracy benchmark.

Local evidence lives under `outputs/tree-launcher-local-validation-20261024/`:
`l20/final.md`, `a800/final.md`, both `*-test-evidence.json` files, and the
stop/resume checksum receipts. These generated artifacts remain outside Git.

Local validation writes `sessions/*/answer-progress.json` after the first output,
every 30 seconds and on completion. It records method, seed, token count, phase
and elapsed time; production server generation does not enable this callback.
The scoped follow-up passed 23 focused CPU tests in an isolated source snapshot.

An additional opt-in CUDA test passed four BF16/GQA cases against a dense FP32
reference, using the real ragged kernel and FlashAttention suffix merge. It covers
context-only repair, mixed context/suffix rows, later suffix steps, and both tile
sizes. Maximum absolute error was 0.005821 (test tolerances: atol 0.008, rtol 0.02).
Run `tests/test_tree_attention_cuda.py` only with explicitly assigned GPU UUIDs
and `UCM_TREE_CUDA_TEST=1`; ordinary CPU test discovery skips it.

While this matrix ran, the branch gained the L20 buffer change (`bcf23c0`),
task-report changes (`97483d1`, `e8e5cb2`), and duplicate-write fix (`24d65f0`).
A clean staged snapshot based on `24d65f0` passed **94 focused CPU tests**, including
new temporary-store and buffer behavior, collection/resume, method checks and
reports. The GPU matrix above did not exercise those later runtime changes;
additional GPU validation of the duplicate-write fix is not established here.

The local test has not reproduced or established a fix for the reported L20
cache-load failure. Runtime errors now include the backend error, rank, request
and failed block count while retaining the fatal incomplete-load check. No
automatic retry or server timeout increase was introduced to hide failures.
Existing layer-mean results were preserved when its authorized local job stopped.

Initial integration validation (`13982dd`): 181 focused CPU tests passed in an isolated checkout of
the staged tree, without the unrelated uncommitted study modules. This includes
method math/native evidence, persistent setup, temporary cache retirement,
chunked prefill, transfer failure diagnostics, TP2/server launchers, thinking
policies and local validation-profile guards. Staged Python 3.10/shell syntax,
document links and diff checks passed.

## L20 duplicate KV publication fix (2026-10-24)

The copied worker logs and session receipts distinguish two failures. The first
attempt had native load timeouts. Three later failures, with 1152 buffers/rank,
occurred in `Engine.begin` before any answer for the failing prompt. Their
inventories contain every expected 8 MiB shard plus 14 or 15 staging files for
already-existing shard names. Several staging mtimes are 3–6 seconds newer than
the corresponding published file. `vt-001` populated 890 block occurrences per
rank but had 797 unique blocks; `vt-004` populated 826 with only 655 unique blocks.
The receipts' hashes for the relevant cache/connector source match the code
preceding this fix. The old receipts do not retain the readiness snapshot, so
they cannot identify every shard that triggered the metadata comparison.

Tree F3 requires full chunk computation, including shared prefixes. PcStore
0.3.0 retires dump tasks after device-to-host transfer and queues file publication
separately. A repeated prefix dump can therefore replace an already-published
file after readiness. Temporary tree stores now remember submitted `(key, shard)`
pairs for the current prompt namespace and submit each only once, including
before the first file exists. F3 computation is unchanged. Submission failures
remain fatal at retirement; readiness, file sizes, cache immutability and
read-only inference checks remain required. The tracking set resets on the next
namespace after transfer retirement. Other temporary methods and persistent
setup stores retain their existing policies.

Immutability errors now include the changed shard count and up to ten filenames
with before/after size and mtime, which are also retained in failure receipts.
The exact commit passed 65 CPU tests across temporary tree writes, collection, original
token metadata, temporary sweep and tree method suites. A controlled asynchronous
file-queue fixture reproduces the old failure and passes with the fix. These
checks do not constitute an L20 GPU rerun or establish a fix for the separate
native load timeout. No prepared inputs or accepted answers need regeneration;
updated runtime code takes effect in newly started worker processes on resume.
