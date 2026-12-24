# TreeKV — tái sử dụng KV theo chunk, so với full / ProphetKV / CacheBlend

Một runtime duy nhất (vLLM 0.9.2 + connector UCM 0.3.0) cho bài toán: prompt dài được ghép từ các chunk
đã có KV cache (mỗi chunk được encode **một mình**, vị trí gốc), phần hậu tố (câu hỏi) luôn tính mới.
Mỗi method chọn một tập token ngữ cảnh để **tính lại** ở mọi layer; phần còn lại dùng KV cũ.
Mọi method dùng chung engine, chung prompt token id, chung lịch chunked prefill — chỉ khác cách chọn:

| method | chọn token nào để tính lại |
|---|---|
| `full` | không tái sử dụng: prefill dày toàn prompt, không connector |
| `prophetkv` | ProphetKV: các hàng câu hỏi dò cache cũ qua mọi layer; top-k theo attention trung bình |
| `cacheblend` | CacheBlend (code tác giả, `check_layers=[1]`): tính lại layer 0–1 cho mọi token; top-k theo độ lệch value layer 1 |
| `treekv` | của ta: dò từ token câu hỏi đầu tiên tới hết prompt; cây Cartesian-min trên độ liên kết ghi lúc dựng chunk; top-k theo nhu cầu; 4 token đầu mỗi chunk (S4) bắt buộc và **tính trong ngân sách**; question mask + RMASK khi tính lại |
| `treekv_qc` | **bản khuyến nghị**: `treekv` với điểm dò riêng theo câu hỏi, `max(p − p_μ, 0)`: `p` là attention trung bình của các hàng đọc, `p_μ` là attention tại đúng các vị trí đó khi thay query thật bằng **query trung bình μ** của model (mốc "không câu hỏi"). Cây của `treekv_qc`: gốc chia thẳng ra các chunk, S4 không nằm trong trung bình của nút nào. Phần còn lại giống hệt `treekv`. Cần file μ của model, xem [Bước sinh μ](#bước-sinh-μ-một-lần-cho-mỗi-model) |
| `epic` | EPIC / LegoLink (ICML'25), cùng ngân sách: các token đầu mỗi chunk, chia theo độ dài chunk |
| `infoflow` | InfoFlow KV (ICML'26, code tác giả): câu hỏi dò cache cũ tới layer 25; top-k theo chuẩn L2 attention layer 22–25 |

Ngân sách: `floor(ratio × eligible)` token, `eligible` = mọi token ngữ cảnh tái sử dụng (chunk 0 là tiền tố
chính xác, không tính). Hậu tố luôn được tính. Tập chọn cố định một lần trước layer 0, rồi được tính lại ở
mọi layer với attention nhân quả theo vị trí gốc (kernel FA2 ragged-positions của Hieu,
`ucm/sparse/prophetkv/causal_fa2_kernel.py`).

### Độ trung thành với code gốc

- **ProphetKV** lấy từ code UCM của tác giả (`ucm/sparse/prophetkv`, giấy phép MIT trong `licenses/`).
- **CacheBlend** theo `blender.py` của LMCache v0.3.3 và fork vLLM của bài báo: layer 0 tính lại cho mọi token
  ngữ cảnh, K/V tươi layer 0 và 1 ghi đè vào cache; điểm = Σ_{head,dim}(V_tươi − V_cũ)² ở layer 1. Khác biệt
  so với code gốc (đều cần để đặt chung khung đo):
  1. mask nhân quả theo vị trí gốc (code status-2 của bài dùng mask bottom-right);
  2. hậu tố không bao giờ là ứng viên (luôn được tính);
  3. token được chọn được tính lại cả ở layer 0–1 (thừa một ít, không đổi kết quả chọn);
  4. top-k ổn định (argsort ổn định) thay vì `torch.topk`, để kiểm chứng tái lập được.
- **TreeKV**: mask chỉ thuộc về TreeKV; decode không mask.

## Cài đặt

Linux + CUDA, Python 3.10, **vLLM 0.9.2, torch 2.7.0, transformers 4.53.2, uc-manager 0.3.0**
(`runner.config.VERSIONS`; runner từ chối chạy nếu lệch).

```bash
# cu126: Ampere/Ada/Hopper. cu128: Blackwell (sm_120).
bash scripts/setup_ucm_env.sh cu126 /path/to/envs/ucm092 $(which conda) --ucm-sdist /usr/local/cuda-12.6
# hoặc dùng bản uc-manager đã build sẵn (site-packages tarball):
bash scripts/setup_ucm_env.sh cu128 /path/to/envs/ucm092 $(which conda) --ucm-tar ucm_site_packages.tgz
```

`scripts/env/ucm092.common.txt` ghim các gói còn lại; `requirements.txt` chỉ ghi ba gói chính.
Repo này cung cấp runtime Python và các patch vLLM trong tiến trình; thư viện native (`ucmpcstore`) đến từ
uc-manager đã cài. Không sửa env đã cài.

## Model hỗ trợ (`runner/profiles.py`)

| profile | checkpoint | cửa sổ engine | ghi chú |
|---|---|---|---|
| `qwen3-4b-instruct-2507` | Qwen3-4B-Instruct-2507 | 73 728 | RoPE gốc |
| `llama-3.1-8b-instruct` | Llama-3.1-8B-Instruct | 73 728 | RoPE llama3 gốc |
| `qwen3-32b` | Qwen3-32B | 131 072 | YaRN 4× |

Profile được nhận từ `config.json` của checkpoint. `--max-model-len` đổi cửa sổ (LongBench v2: 116 736).
Bộ nhớ: Llama-8B ở 64K cần card ≥ 32 GB với TP1; LongBench v2 (≤ 114 688 token vào) cần ≥ 32 GB cho Qwen3-4B,
và TP2 cho Llama-8B.

## Bước sinh μ (một lần cho mỗi model)

`treekv_qc` cần query trung bình μ của từng head ở từng layer. μ chỉ phụ thuộc model: không phụ thuộc benchmark,
chunk size hay ngân sách, nên chỉ phải tính một lần trước khi chạy.

| profile | file μ |
|---|---|
| `qwen3-4b-instruct-2507` | có sẵn trong repo |
| `llama-3.1-8b-instruct` | có sẵn trong repo |
| `qwen3-32b` | **chưa có, phải tự sinh** bằng lệnh dưới |

```bash
export PYTHONPATH=$PWD
python -m runner.calibrate_null_mu MODEL                                   # CPU, float32
python -m runner.calibrate_null_mu MODEL --device cuda --dtype bfloat16    # một GPU chứa đủ model
python -m runner.calibrate_null_mu MODEL --device auto --dtype bfloat16    # chia nhiều GPU, cần `pip install accelerate`
```

- **Đầu vào:** `runner/null_mu/calibration_text.jsonl`, 1000 đoạn văn bản chung (định nghĩa và đầu vào của các tác vụ
  Natural Instructions), không lấy từ benchmark nào ở đây. Lệnh ghép các đoạn, cắt thành 33 chuỗi 2048 token và chạy
  model một lượt.
- **Cách tính:** trung bình query (sau `q_norm` với Qwen3, trước RoPE) trên 66 528 token, bỏ 32 token đầu mỗi chuỗi.
- **Đầu ra:** `runner/null_mu/<profile>.pt`, khoảng 0.5 MB với hai model có sẵn. Khi chạy, μ được xoay RoPE theo vị trí
  của từng hàng đọc.
- Thiếu file μ thì `run.sh sweep` có `treekv_qc` dừng ngay từ đầu và in ra lệnh cần chạy. Hash của file μ nằm trong định
  danh sweep, nên các shard của một bảng phải dùng cùng một file.

## Chuẩn bị dữ liệu

Layout "plain": không chèn dấu chunk; ranh giới là metadata. Ngữ cảnh kết thúc ở
`min(token câu hỏi đầu, len − 256)` làm tròn xuống bội 64; chunk dài đúng `C` (chunk cuối ≤ `C`);
hậu tố ≥ 256 token và chứa trọn câu hỏi. Token id và hậu tố giống hệt nhau giữa các chunk size.

```bash
export CUDA_VISIBLE_DEVICES=
python scripts/prepare_ruler.py --data RULER/data/<qwen|llama-3>/65536 --model MODEL --chunk-size 4096 \
    --samples 100 --output prepared/ruler_c4096
python scripts/prepare_longbench_v2.py --data LongBench-v2/data.json --model MODEL --chunk-size 4096 \
    --output prepared/longbench_c4096   # mẫu 0-shot chính thức, cắt giữa về 114 688, không thinking, ra 2048
```

## Chạy

```bash
export CUDA_VISIBLE_DEVICES=GPU-<uuid>          # UUID, đúng --tp card
PYTHON_BIN=/path/to/envs/ucm092/bin/python bash run.sh sweep \
    --model MODEL --manifest prepared/ruler_c4096/manifest.jsonl --chunk-size 4096 \
    --cache-root /big/disk/cache --output runs/qwen_ruler_c4096/s00 --shard 0 --shards 26 \
    [--methods full prophetkv cacheblend treekv treekv_qc] [--percentages 10 20 30] [--tp 2] [--max-model-len 116736]
```

Mỗi shard: một engine dày cho `full`, rồi một engine cache cho các method còn lại. Với từng prompt: dựng
cache tạm của prompt (ngoài TTFT, có ghi độ liên kết cho TreeKV), rồi mỗi cấu hình: một request **prime**
(1 token) và một request **đo**; xoá cache khi xong prompt. Mỗi kết quả đo được kiểm chứng trên CPU
(`runner/verify.py`): phát lại top-k từ điểm đã xuất (ProphetKV/CacheBlend), kiểm S4 ⊆ chọn và đúng ngân
sách (TreeKV), kiểm từng layer ở từng bước prefill tính lại đúng tập đã chọn.

Nhiều shard trên nhiều GPU: `scripts/queue_worker.sh QUEUE ROOT GPU_UUID [TP]` (claim nguyên tử, mỗi shard
chạy đúng một lần, đánh dấu done/failed). Gộp bảng: `python scripts/collect.py ROOT/<bảng> --manifest ...
[--final]` (kiểm các shard cùng định danh sweep, mỗi prompt đo đúng một lần; ra accuracy theo subtask và
TTFT ghép cặp, tăng tốc so với full).

Kết quả mỗi ô: `OUT/<cấu hình>/<chỉ số prompt>/{result,diagnostics}.json`; tổng hợp sống trong
`OUT/<cấu hình>/live_aggregation.*`.

## Kết quả treekv_qc (Overall, 10 / 20 / 30%)

Qwen3-4B-Instruct-2507 và Llama-3.1-8B-Instruct, chunk độc lập, cùng khung đo cho mọi method.

| bảng | full | treekv_qc | treekv | ProphetKV | InfoFlow |
|---|---|---|---|---|---|
| Qwen RULER 64K c512 | 90.2 | 84.0 / 85.1 / 86.8 | 75.2 / 83.0 / 86.0 | 63.7 / 65.8 / 69.6 | 64.0 / 68.3 / 71.4 |
| Qwen HELMET RAG 32K (\*) | 62.7 | 33.5 / 46.5 / 53.8 | 25.4 / 36.9 / 43.1 | 31.9 / 41.9 / 44.2 | 29.2 / 35.8 / 41.5 |
| Qwen LongBench 2Wiki/HotpotQA/MuSiQue | 42.4 | 39.7 / 42.1 / 42.0 | 36.6 / 39.5 / 41.5 | 38.4 / 40.8 / 41.2 | 39.5 / 41.5 / 42.4 |
| Llama RULER 64K c512 | 85.3 | 77.1 / 81.5 / 82.7 | 73.6 / 78.9 / 80.1 | 50.4 / 60.1 / 65.1 | 42.6 / 51.5 / 59.6 |
| Llama HELMET RAG 32K (\*) | 69.7 | 52.8 / 58.6 / 62.8 | 50.8 / 59.2 / 59.4 | 44.2 / 51.7 / 52.5 | 42.2 / 44.7 / 48.9 |
| Llama LongBench v1 c512 (\*) | 50.6 | 48.1 / 48.5 / 48.5 | 47.4 / 48.2 / 48.0 | 46.6 / 47.8 / 48.5 | 46.5 / 47.8 / 48.2 |

(\*) Cột `treekv_qc` của bảng này đo với cây trước đó (chung cây với `treekv`).

## Kiểm thử

```bash
python -m unittest discover -s tests     # CPU
```
