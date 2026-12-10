# AdaTreev1.3

Run **no-cache + AdaTree** with Qwen3-32B BF16. The default uses the chunk-4096
three-leaf accuracy policy and the 0412 generation settings on both datasets.
The tree chooses the repair budget. The upstream `treekv_qc` method selects
tokens within that budget using the positive part of mean reader attention
minus first-reader attention, the F3 tree and mandatory S4 tokens. The
implementation follows [treekv-qc at 8f2c46d](https://github.com/HieuNT91/unified-cache-management/tree/8f2c46d6ff4530cb2e5500c3943fe0d70d860159).
Decoding is greedy (temperature 0) with up to 2048 thinking tokens and 3000
total output tokens. Thinking closes at the native delimiter or at the cap.

## 1. Create the environment

Follow [docs/create_env.md](docs/create_env.md).

## 2. Download and prepare data

Follow [docs/download_and_prepare_data.md](docs/download_and_prepare_data.md).

## 3. Run

On L20, the RULER launcher reuses the 0412 prepared inputs, model and ten GPU
UUIDs in five TP2 groups. On A800, the LongBench v2 launcher uses four GPUs in
two TP2 groups. Both read the original greedy run's `settings.json`. Set
`SETTINGS_0412` if the file has moved. On other hosts, set local paths and
GPU UUIDs in `config/.env`. The UUID count must equal `NUMBER_GPUS`.

Use `--cached-only` on start and resume to run AdaTree alone. The default also
runs the no-cache baseline after AdaTree completes.

### LongBenchV2

```bash
bash run.sh start longbench-v2
```

The default covers 503 inputs with answer seed 0. The engine window is 131072
tokens, with up to 114688 input tokens. The default result directory is
`results/adatree-v1.3/longbench-v2/chunk4096-seeds-0/`.

### RULER64K

```bash
bash run.sh start ruler
```

Defaults: 13 tasks × 500 inputs, preparation seed 42 and answer seed 0.
`RULER_SAMPLES_PER_TASK` and `PREPARATION_SEED` in `run.sh` must match preparation.
RULER uses the original 65536-token input bound and an 82304-token engine window.
The default result directory is `results/adatree-v1.3/ruler/chunk4096/`.

On chunk 4096, E and L are the effective attended fractions at layers 17 and
43 (one-based). For each layer, sum the native attention over 64-token windows
in the eligible context after the first KV chunk. If a window contains a
fraction w of the eligible tokens and a fraction p of the eligible attention,
the effective attended fraction is 1 / Σ(p²/w). The tree chooses 5% repair if
max(E,L) ≤ 0.38, otherwise 20% if (3E+L)/4 ≤ 0.40, otherwise 60%.

Wait for a run to finish before reusing its GPUs. Setting `CHUNK_SIZE=2048`
selects the existing D60/T5_1/D20 tree.
Use `bash run.sh resume DATASET` for missing answers or `bash run.sh stop DATASET`
to stop a run. Keep the same configuration when resuming; change `RUN_NAME` to
start a separate run.

```bash
python status.py                                      # all runs, full results
python status.py results/adatree-v1.3/ruler/chunk4096
python status.py results/adatree-v1.3/ruler/chunk4096 --mode same-input
```

Reports include accuracy, TTFT, thinking/answer tokens and per-task counts.
The default `full` mode uses all committed answers; `same-input` compares the
intersection of prompt/seed/token identities. TTFT includes online routing and
excludes independent KV construction.
