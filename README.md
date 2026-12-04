# AdaTreev1.2

Run **no-cache + AdaTree** with Qwen3-32B BF16. The default uses the chunk-4096
three-leaf accuracy policy and the 0412 generation settings on both datasets.
Decoding is greedy (temperature 0) with up to 2048 thinking tokens and 3000
total output tokens. Thinking closes at the native delimiter or at the cap.

## 1. Create the environment

Follow [docs/create_env.md](docs/create_env.md).

## 2. Download and prepare data

Follow [docs/download_and_prepare_data.md](docs/download_and_prepare_data.md).

## 3. Run

Set paths and GPU UUIDs in `config/.env`. Edit `TP`, `NUMBER_GPUS`, `CHUNK_SIZE`
and `GPU_MEMORY_UTILIZATION` at the top of `run.sh`. TP supports 1/2/4; the UUID
count must equal `NUMBER_GPUS`. For H20 TP1, use `TP=1`, `NUMBER_GPUS=1` and one
GPU UUID. No CPU offload is used; vLLM checks available KV capacity.

### LongBenchV2

```bash
bash run.sh start longbench-v2
```

The default covers 503 inputs with answer seed 0. The engine window is 131072
tokens, with up to 114688 input tokens. The default result directory is
`results/adatree-v1.2/longbench-v2/chunk4096-seeds-0/`.

### RULER64K

```bash
bash run.sh start ruler
```

Defaults: 13 tasks × 500 inputs, preparation seed 42 and answer seed 0.
`RULER_SAMPLES_PER_TASK` and `PREPARATION_SEED` in `run.sh` must match preparation.
RULER uses the original 65536-token input bound and an 82304-token engine window.
The default result directory is `results/adatree-v1.2/ruler/chunk4096/`.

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
python status.py results/adatree-v1.2/ruler/chunk4096
python status.py results/adatree-v1.2/ruler/chunk4096 --mode same-input
```

Reports include accuracy, TTFT, thinking/answer tokens and per-task counts.
The default `full` mode uses all committed answers; `same-input` compares the
intersection of prompt/seed/token identities. TTFT includes online routing and
excludes independent KV construction.
