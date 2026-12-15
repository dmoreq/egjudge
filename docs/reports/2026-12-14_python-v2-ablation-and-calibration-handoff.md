# Handoff: Thử nghiệm Đa nhánh, Hiệu chuẩn Ngưỡng & Tái huấn luyện `python-6l` v2

- **Ngày**: `2026-12-14`
- **Repository**: `engram-judge` (`HEAD` `7e4e107` trên `main`, phiên bản `v1.1.5`)
- **Trạng thái**: **Đang thực thi** (`2026-12-14`) — xem §9 để biết trạng thái từng gói.
- **Báo cáo kết quả**: [`2026-12-14_python-v2-ablation-comparison.md`](2026-12-14_python-v2-ablation-comparison.md)

## TL;DR

Tài liệu này mô tả kế hoạch thử nghiệm có kiểm soát toàn bộ các phương án hiệu chuẩn ngưỡng, AST veto, dữ liệu repo thật (loại bỏ competitive programming) và metadata/AST cho mã nguồn do coding agent sinh ra, phân bổ trên 6 Colab profile trước khi chọn checkpoint thắng cuộc. Điểm xuất phát hiện tại trên `bench/` (`252`-pair snapshot): `python-6l` INT8 đạt `S1` AUC `0.824` / F1 `0.672` (`30.74 MB` disk, `9.6 ms` p50 Metal, `125.8 MB` RSS) và `rust-6l` INT8 đạt `S1` AUC `0.985` / F1 `0.786` (oracle F1 `0.977` ở `t=0.69`; `29.28 MB` disk, `41.4 ms` p50 Metal, `124.6 MB` RSS); mục tiêu cổng ship chính là Python `S1` AUC `>= 0.94`, F1 `>= 0.88` và Rust `S1` F1 `>= 0.92`.

---

## 1. Baseline, Dirty-Tree Scope & Bằng chứng Thực nghiệm

### 1.1 Trạng thái Git và Dirty Tree (`HEAD` `7e4e107`)

Implementer phải giữ nguyên và kiểm toán các thay đổi đang mở dưới đây, tuyệt đối không ghi đè hoặc `git checkout --`:

| Trạng thái | Đường dẫn | Phạm vi ghi nhận |
| :--- | :--- | :--- |
| Modified | `.gitignore` | Cập nhật ignore cho `bench/results/` và `bench/.corpus/` |
| Modified | `Cargo.toml` | Khớp cấu hình hiện hành (`version = "1.1.5"`, `edition = "2021"`, `rust-version = "1.90"`) |
| Modified | `docs/models/python-6l.md` | Bổ sung bảng kết quả `v1.1.5` external suite (`bench/`) |
| Modified | `docs/models/rust-6l.md` | Bổ sung bảng kết quả `v1.1.5` external suite (`bench/`) |
| Modified | `docs/reports/2026-12-14_model-engineering-playbook.md` | Bổ sung mục 1.3 Head-to-Head vs Kaggle LLMs |
| Untracked | `bench/` | Bộ benchmark thực thi (`README.md`, `manifest.json`, `datasets/`, `scripts/`, `results/`) |
| Untracked | `docs/reports/2026-12-14_kaggle-llm-head-to-head-benchmark.md` | Báo cáo đối chiếu 5 LLM trên tập `252` cặp |

Checkpoint đã cài sẵn cục bộ tại `~/.engram/judge/models/`: `index.json`, `python-6l/`, `rust-6l/`.

### 1.2 Năm lỗi & độ lệch dữ liệu cần xử lý ở `WP-01`

1. **Độ lệch snapshot giữa `bench/datasets/` và `bench/results/`**:
   - `bench/datasets/` (build lúc `14:44`) hiện có **`312` cặp**: `python_all.jsonl` = `219` (`s1_semantic=100`, `s4_near_miss=80`, `s5_boilerplate=39`) và `rust_all.jsonl` = `93` (`s1_semantic=60`, `s4_near_miss=20`, `s5_boilerplate=13`). Cổng độ dài đạt chuẩn trong `bench/manifest.json`: Python `auc_abs_diff = 0.4958` / `auc_min_max = 0.504`, Rust `0.500` / `0.5217`.
   - `bench/results/arm-*.jsonl` (`13:56`–`14:07`) và `docs/reports/2026-12-14_kaggle-llm-head-to-head-benchmark.md` được đo trên snapshot cũ **`252` cặp** (`python`: `s1=84, s4=58, s5=39`; `rust`: `s1=40, s4=18, s5=13`). Phải chạy lại baseline trên tập `312` cặp trước khi so sánh bất kỳ nhánh mới nào.
2. **Lệch ngưỡng quyết định (đo trực tiếp trên `bench/results/arm-metal.jsonl`)**:

| Ngôn ngữ / Lát (`n`) | AUC hiện tại | F1 hiện tại (`t`) | Precision / Recall | Oracle F1 (`t` tối ưu) | Trung vị score (`pos` vs `neg`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Rust `s1_semantic` (`40`) | `0.985` | `0.786` (`0.53`) | `0.647` / `1.000` (`FP=12`) | **`0.977`** (`0.69`) | `0.788` vs `0.571` (`neg_max=0.680`) |
| Rust `s5_boilerplate` (`13`) | `1.000` | `0.625` (`0.53`) | `0.455` / `1.000` | **`1.000`** (`0.69`) | `0.813` vs `0.608` (`neg_max=0.680`) |
| Python `s1_semantic` (`84`) | `0.824` | `0.672` (`0.52`) | `0.519` / `0.952` (`FP=37`) | **`0.796`** (`0.76`) | `0.835` vs `0.720` (`neg_max=0.884`) |
| Python `s5_boilerplate` (`39`) | `0.941` | `0.691` (`0.52`) | `0.528` / `1.000` | **`0.865`** (`0.85`) | `0.923` vs `0.736` (`neg_max=0.890`) |

3. **Lỗ hổng `Hybrid` Veto trong `bench/scripts/run_judge_bench.py`**:
   - `arm-hybrid.jsonl` cho **`0` khác biệt quyết định** so với `arm-metal.jsonl`.
   - Dù bản vá `canonicalize()` (`14:53`) đã chuẩn hóa format Python qua `ast.unparse`, tập `OPS` tại `bench/scripts/run_judge_bench.py` vẫn thiếu các toán tử `is`, `is not`, `in`, `not in` (vốn được `bench/scripts/mutate.py` `PY_COMPARE_SWAPS` sinh ra). Phía Rust cũng chưa có alpha-normalisation nên cặp clone đổi tên + mutant 1 vị trí cho `len(changes) > 1` và bị bỏ sót.
4. **Cần kiểm toán lát Python `s4_near_miss`**:
   - Trên snapshot `252` cặp, cả `eg-judge` và toàn bộ 5 LLM đều có `MCC = 0.000` (`18` cặp âm trong `arm-metal.jsonl` có score cụm `0.846..0.847`). Cần kiểm toán toàn bộ `80` dòng trong `bench/datasets/python_s4_near_miss.jsonl` (`40` pos / `40` neg) về mapping nhãn và kiểm thử thực thi.
5. **Lỗi hygiene chặn commit ở `bench/scripts/build_datasets.py`**:
   - Dòng `43–44` hardcode đường dẫn tuyệt đối cá nhân cho `ENV_PATH` và `KAGGLE_BIN`. Phải chuyển sang biến môi trường hoặc cờ CLI trước khi commit `bench/`, nếu không `tests/scripts/hygiene_check.sh` sẽ báo lỗi `private-leakage`.

### 1.3 Trạng thái Đội Colab Hiện tại (`2026-12-14`)

Kết quả đọc từ `colab profiles --json` và `colab -p <name> usage` / `sessions`:

| Profile | Gói / Số dư (`compute units`) | Tốc độ tiêu thụ | Session đang chạy hiện tại | Ghi chú |
| :--- | :--- | :--- | :--- | :--- |
| `albert.doanm` | Free (`0.00`) | `0.08/hr` | `s26-cpu-albert-doanm` (`CPU Standard`) | Cần hỏi xác nhận trước khi tái dùng/tắt |
| `hanhnguyenvlvl` | Free (`0.00`) | `0.08/hr` | `s26-cpu-hanhnguyenvlvl` (`CPU Standard`) | Cần hỏi xác nhận trước khi tái dùng/tắt |
| `mquy.doan` | Free (`0.00`) | `0.08/hr` | `s26-cpu-mquy-doan` (`CPU Standard`) | Cần hỏi xác nhận trước khi tái dùng/tắt |
| `qd.game.only` | Free (`0.00`) | `0.08/hr` | `s26-cpu-qd-game-only` (`CPU Standard`) | Cần hỏi xác nhận trước khi tái dùng/tắt |
| `qd.hermes` | Free (`0.00`) | `0.08/hr` | `s26-cpu-qd-hermes` (`CPU Standard`) | Cần hỏi xác nhận trước khi tái dùng/tắt |
| `quy.doanm` | Free (`0.00`) | `0.08/hr` | `s26-cpu-quy-doanm` (`CPU Standard`) | Cần hỏi xác nhận trước khi tái dùng/tắt |

**Cảnh báo tiền kiểm**: Cấm chạy `colab stop --all` trước khi chủ sở hữu xác nhận quyền xử lý 6 session `s26-cpu-*` đang hoạt động.

---

## 2. Quyết định Đã khóa & Bất biến Bắt buộc

### 2.1 Quyết định từ `/grill-me`

- **Đối tượng mục tiêu**: Code trong repository thật do coding agent sinh ra; **loại bỏ hoàn toàn** dữ liệu competitive programming.
- **Phạm vi cập nhật model**: Chỉ retrain **`python-6l` v2** theo công thức Rust (`jhu-clsp/ettin-encoder-32m` 10L -> BI-6L self-KD -> per-row INT8). Giữ nguyên weights **`rust-6l`**, chỉ hiệu chuẩn lại ngưỡng.
- **Ranh giới kiến trúc `S4`**: Giữ `eg-judge` thuần bi-encoder (không thêm crate parser vào `Cargo.toml`). Tầng AST veto nằm ở `engram` (caller) và được kiểm chứng qua `Hybrid-AST` trong `bench/`.
- **Phân tách 3 tập repo MIT/Apache-2.0**: Train, Dev-Calibration, và Frozen Test (`bench/`: `cattrs`, `requests`, `clap`, `ripgrep`) phải tách biệt tuyệt đối ở mức repository.
- **Mục tiêu hiệu chuẩn**: Tối ưu **Balanced F1** trên tập Dev-Calibration (không chạm `bench/`).
- **Compute & Dữ liệu**: Train GPU trên 6 Colab profile; sinh `~2k–5k` agent-style LLM rewrites cục bộ qua Kaggle Model Proxy (`bench/scripts/llm_client.py`).
- **Cổng ship & Phát hành**: Dùng `bench/` làm cổng ship chính; tập `s1_multilang`/`s1_balanced` chỉ để đối chiếu lịch sử. Lưu Language Factory vào `scripts/`, xác minh đạt cổng cục bộ rồi **chờ chủ sở hữu phê duyệt trước khi đẩy lên Hugging Face Hub**.

### 2.2 Bất biến Không thể Nhân nhượng

1. **Ràng buộc `AGENTS.md` §1 & §4**: Không mạng/ghi đĩa/`unsafe` trong `src/`, MSRV `1.90`, mỗi file `.rs` `<= 500` dòng, `tests/scripts/allowlist_check.sh`, `tests/scripts/write_path_check.sh`, và `tests/scripts/hygiene_check.sh` phải xanh.
2. **Zero Leakage**: `eval_hash_collisions = 0` và `eval_repo_collisions = 0` trên cả văn bản thô lẫn văn bản đã chuẩn hóa giữa Train, Dev và `bench/`.
3. **Giấy phép sạch**: Chỉ dùng repo/teacher/corpus giấy phép MIT, Apache-2.0, BSD, hoặc Unlicense.
4. **Bẫy `ettin-encoder-32m` `model.` prefix**: Phải strip tiền tố `model.` và assert `0` khóa thiếu trong `embeddings.*`, `layers.*`, `final_norm.*` (tuyệt đối không dùng `strict=False` âm thầm).
5. **Export & Parity**: Xóa `"truncation"` khỏi `tokenizer.json` khi export; kiểm tra PyTorch F32 vs Rust F16 parity `max |delta| <= 2e-3`; chạy `scripts/quantize.py --verify` (`>= 0.99` cosine, `<= 0.05` sai số tương đối theo hàng).
6. **Quy tắc Không Nới Cổng (No-Gate-Relaxation)**: Nếu một kiểm tra hoặc cổng ship thất bại, báo cáo nguyên văn lỗi; tuyệt đối không hạ ngưỡng hay thay lát eval để ép đạt.
7. **Kỷ luật `colab-operator` §4**: Không truyền secret (`.env`, API key) qua `--env` hoặc upload lên Colab; mọi lệnh đều dùng `-p <name> -s <name> --timeout 0` kèm log `flush=True` mỗi 60 giây (`%`, `ETA`, RAM/VRAM); `colab download` xong mới `colab stop -s <name>`; không chạy `colab update --install`.

---

## 3. Ma trận Thực nghiệm Đầy đủ (10 Nhánh So sánh)

```mermaid
flowchart LR
    A["3-Pool MIT/Apache Repos"] --> B["Colab Wave 1: CPU Data + Local LLM"]
    B --> C["Colab Wave 2: T4 GPU Opt-0..Opt-5"]
    C --> D["Local M3: INT8 + Dev Calibration + Opt-6"]
    D --> E["Frozen bench/ Comparison -> Owner Pick"]
```

| Nhánh (`Arm`) | Loại | Dữ liệu & Biểu diễn đầu vào | Ngữ cảnh / Veto lúc Serve | Mục đích kiểm chứng |
| :--- | :--- | :--- | :--- | :--- |
| `B0` | Baseline | `python-6l` v1 (`t=0.52`), `rust-6l` v1 (`t=0.53`) | Raw code, `P1` | Baseline v1.1.5 trên `bench/` `312` cặp |
| `B1` | Calibration | Trọng số v1 giữ nguyên; fit lại ngưỡng Dev | Raw code, `P1` | Tách riêng lợi ích của sửa ngưỡng |
| `B2` | Hybrid Baseline | Trọng số `B1` + `Hybrid-AST` veto nâng cấp | Raw code + AST veto | Đo trần hệ ghép trước khi retrain |
| `Opt-0` (`py-v2-raw-512`) | Retrain Offline | Repo Python thật (`git refactors + AST transforms + hard negatives + boilerplate`), `$0` LLM | Raw code, `P1` (`512`) | Chứng minh giá trị dữ liệu offline thuần |
| `Opt-1` (`py-v2-hybrid-512`) | Retrain Hybrid | `Opt-0` + `~2k–5k` LLM agent rewrites đa họ | Raw code, `P1` (`512`) | Đo lợi ích từ Type-4 agent rewrites |
| `Opt-2` (`py-v2-ast-dualview-512`) | AST Train-time | `Opt-1` + loss bất biến `raw <-> alpha-renamed` & đối chiếu mutant (`A4` style) | **Raw code thuần**, `P1` (`512`) | Ép bất biến đổi tên biến mà 0 tốn phí serve |
| `Opt-3` (`py-v2-meta-header-512`) | Header Serve-time | `Opt-1` + header `20–40` token (arity, callees, control-flow), `50%` prefix dropout | Đo cả `Opt-3-raw` và `Opt-3-hdr` | Kiểm chứng giá trị metadata từ đồ thị `engram` |
| `Opt-4` (`py-v2-ast-meta-512`) | Kết hợp | `Opt-2` + `Opt-3` (dual-view + header + `50%` dropout) | Đo cả `Opt-4-raw` và `Opt-4-hdr` | Chạy có điều kiện nếu `Opt-2` & `Opt-3` đều thắng `Opt-1` |
| `Opt-5` (`py-v2-best-1024`) | Window `1024` | Cấu hình tốt nhất trên Dev ở `max_len=1024` | Raw/Header tùy nhánh thắng | Chỉ kích hoạt nếu kiểm toán token Python cho thấy `p95 > 512` (hoặc `> 5%` bị cắt) |
| `Opt-6` (`late-fusion-v1`) | Ensembling `engram` | Bi-encoder tốt nhất + AST veto + callee Jaccard + arity + CFG skeleton (fit trên Dev) | Raw code + đặc trưng xác định `engram` | Đo trần end-to-end khi `engram` kết hợp tín hiệu |

---

## 4. Kế hoạch Phân bổ 6 Colab Profile (CPU / GPU / TPU)

### 4.1 Nguyên tắc chọn phần cứng (Gói Free `0.00 compute units`)

| Phần cứng | Nơi chạy | Bài toán phù hợp | Giới hạn / Ràng buộc |
| :--- | :--- | :--- | :--- |
| **Colab CPU** (`Standard`) | 6 profile | Clone repo, khai thác git refactor, AST transform, sinh mutant, chạy unit test xác thực, dedup, trích metadata header | Không dùng để train ModernBERT; dùng tối đa 6 luồng song song |
| **Colab GPU** (`--gpu T4`, 16 GB) | 4–6 profile | **Động cơ train chính**: `ettin-encoder-32m` 10L teacher & BI-6L self-KD (`FP16` AMP, batch `32–64`, `< 6 GB` VRAM, ~10–25 phút/run) | `L4`/`A100`/`H100` cần số dư `> 0.00` nên loại khỏi kế hoạch trừ khi nạp credit |
| **Colab TPU** (`--tpu v5e1`) | Overflow dự phòng | Chỉ dùng khi một profile hết quota `T4` và chạy shape tĩnh (`128`/`256`/`512`) với `torch_xla` (cache teacher embeddings hoặc fallback train) | Không dùng cho script ngắn hoặc shape động vì tốn phí biên dịch XLA |
| **Apple M3 Cục bộ** | Host | Gọi Kaggle Model Proxy (giữ `.env` an toàn), lượng tử hóa INT8 (`scripts/quantize.py --verify`), kiểm parity F16, đo `p50`/`p95` Metal/CPU, Peak RSS, đánh giá `bench/` | Nguồn sự thật duy nhất cho latency, RSS và cổng ship |

### 4.2 Lịch phân bổ theo Wave trên 6 Profile

| Wave | `albert.doanm` | `hanhnguyenvlvl` | `mquy.doan` | `qd.game.only` | `qd.hermes` | `quy.doanm` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Wave 0** (Host + Preflight) | Kiểm tra `whoami`/`usage`/`sessions` & xác nhận số phận `s26-cpu-*` | Tương tự | Tương tự | Tương tự | Tương tự | Tương tự + probe thử `--gpu T4` / `--tpu v5e1` |
| **Wave 1** (6x CPU + Local Proxy) | Shard 1 Python Train offline (git refactors + AST transforms) | Shard 2 Python Train (same-repo hard negatives + boilerplate) | Tập Dev-Calibration Python (repo riêng biệt) | Tập Dev-Calibration Rust (repo riêng biệt) | Thực thi & kiểm chứng `~2k–5k` LLM rewrites (từ Proxy cục bộ) | Dedup toàn cục, zero-leakage audit, length-balance, token audit, build header |
| **Wave 2A** (`T4` GPU chính) | Train `Opt-0` (10L -> BI-6L) | Train `Opt-1` (10L -> BI-6L) | Train `Opt-2` (10L -> BI-6L) | Train `Opt-3` (10L -> BI-6L) | Chờ `Opt-4` (hoặc slot dự phòng `T4`/`v5e1` nếu profile khác hết quota) | Chờ `Opt-5` (`1024`) hoặc cache embedding Dev trên `T4`/`v5e1` |
| **Wave 2B** (`T4` / `v5e1` bổ sung) | Tải artifact + `stop` | Tải artifact + `stop` | Tải artifact + `stop` | Tải artifact + `stop` | Chạy `Opt-4` (nếu `Opt-2` & `Opt-3` đều thắng `Opt-1` trên Dev) | Chạy `Opt-5` (nếu audit `p95 > 512`) + verify sạch session |
| **Wave 3** (Local M3) | — | — | — | — | — | INT8 quantize, parity, fit ngưỡng Dev + `Opt-6`, chạy `bench/` 1 lần, viết báo cáo |

Mẫu lệnh chuẩn cho mỗi worker Colab (chạy song song bằng `COLAB_CLI_PROFILE`):

```bash
COLAB_CLI_PROFILE=albert.doanm colab new -s py-v2-opt0 --gpu T4
COLAB_CLI_PROFILE=albert.doanm colab upload -s py-v2-opt0 train_bundle.tar.gz /content/train_bundle.tar.gz
COLAB_CLI_PROFILE=albert.doanm colab exec -s py-v2-opt0 --timeout 0 -f scripts/run_colab_arm.py
COLAB_CLI_PROFILE=albert.doanm colab download -s py-v2-opt0 /content/out/opt0_6l.tar.gz .tmp/artifacts/opt0_6l.tar.gz
COLAB_CLI_PROFILE=albert.doanm colab stop -s py-v2-opt0
```

Mọi script chạy quá `60` giây trên Colab bắt buộc in log có `flush=True` mỗi `60` giây gồm: kết quả hiện tại, `%` hoàn thành, `ETA`, và mức RAM/VRAM.

---

## 5. Các Gói Công việc (`WP-01` .. `WP-08`)

Mọi gói công việc không tầm thường phải qua vòng **Peer-Review Độc lập** (chuyên gia đánh giá chỉ nhận deliverable + tiêu chí nghiệm thu, không nhận lập luận của tác giả; tối đa `2` vòng sửa cho code/script, `3` vòng cho thiết kế dữ liệu/báo cáo).

| ID | Nội dung & File tái sử dụng | Tiêu chí Nghiệm thu Thực thi (Executable) | Reviewer Độc lập & Ranh giới Commit |
| :--- | :--- | :--- | :--- |
| **`WP-01`** | **Audit `bench/`, sửa Hygiene & nâng cấp `Hybrid-AST` Veto**: Sửa hardcode path dòng 43–44 `bench/scripts/build_datasets.py` thành env/CLI; kiểm toán `80` dòng `python_s4_near_miss.jsonl`; mở rộng `single_site_veto` (`bench/scripts/run_judge_bench.py`) thêm `is`/`is not`/`in`/`not in` cho Python và alpha-normalisation cho Rust; chạy lại `B0` trên đủ `312` cặp. | `bash tests/scripts/hygiene_check.sh bench/scripts/build_datasets.py` đạt `PASS`; `arm-hybrid.jsonl` trên `312` cặp có `veto_count > 0` ở cả Python và Rust `S4`; cập nhật `bench/results/` cho `312` cặp. | Reviewer: **Benchmark & Audit Specialist** (kiểm tra ground truth `S4` & logic veto). Commit `chore(bench): audit s4, fix path hygiene, and upgrade hybrid ast veto`. |
| **`WP-02`** | **Tạo tập Dev-Calibration & Recalibrate `rust-6l` (`B1`, `B2`)**: Dùng `bench/scripts/corpora.py`, `extract_python.py`, `extract_rust.py`, `mutate.py`, `harness.py` để tạo tập Dev từ repo MIT/Apache-2.0 **khác** `cattrs`/`requests`/`clap`/`ripgrep`. Fit ngưỡng Balanced F1 cho `python-6l` v1 và `rust-6l` v1; đo `B1` và `B2` trên `bench/`. | `eval_repo_collisions = 0` & `eval_hash_collisions = 0`; length-only AUC của Dev nằm trong `[0.46, 0.54]`; `rust-6l` (`B1`) đạt `Rust S1 F1 >= 0.92` trên `bench/`. | Reviewer: **Data Leakage & Calibration Reviewer**. Commit cùng hoặc ngay sau `WP-01`. |
| **`WP-03`** | **Đóng gói Language Factory vào `scripts/`**: Chuẩn hóa pipeline tái lập: crawler repo MIT/Apache-2.0, bộ sinh cặp offline (git refactors, AST semantic transforms, same-repo length-matched hard negatives, boilerplate shorts), kiểm định zero-leakage & length-balance, bộ trích metadata header (`20–40` token + `50%` dropout), và script train `ettin-32m` 10L -> BI-6L -> rank self-KD (khẳng định strip `model.` và xóa `"truncation"`). | Dry-run trên tập mẫu `100` cặp chạy xanh cục bộ; unit test cho zero-leakage & header formatter pass; `bash tests/scripts/hygiene_check.sh scripts/` đạt `PASS`. | Reviewer: **ML Systems & Code Quality Reviewer**. Commit `feat(scripts): add reproducible language factory pipeline`. |
| **`WP-04`** | **Tạo Python Train Corpus (Wave 1 trên 6 Colab CPU + Proxy cục bộ)**: Thu thập bulk offline pairs từ các repo Python MIT/Apache-2.0 tách biệt; gọi Kaggle Model Proxy cục bộ (`bench/scripts/llm_client.py`) sinh `~2k–5k` agent-style rewrites đa họ trong ngân sách chốt; verify thực thi trên `qd.hermes`; audit phân phối BPE token (`p50`/`p90`/`p95`/`max`) để quyết định kích hoạt `Opt-5` (`1024`). | Artifact `.tmp/data/py_v2_train/` có `eval_hash_collisions = 0` và `eval_repo_collisions = 0` đối với cả Dev và `bench/`; tỉ lệ rewrite qua được kiểm tra thực thi `>= 90%`; biên bản token audit ghi nhận rõ `p95`. | Reviewer: **Data Quality & Licence Auditor**. Không commit raw corpus lớn vào git; lưu manifest thống kê. |
| **`WP-05`** | **Train & Chưng cất Đa nhánh trên Colab GPU `T4` (Wave 2)**: Chạy song song `Opt-0`..`Opt-3` (và có điều kiện `Opt-4`, `Opt-5`) trên 6 profile. Tải toàn bộ checkpoint F16 + log metric về `.tmp/checkpoints/` và `colab stop` sạch toàn bộ VM. | `colab -p <name> sessions` trống trên cả 6 profile sau Wave 2; mọi nhánh có đủ log loss/dev AUC và checkpoint F16 hợp lệ. | Reviewer: **Training Run Auditor** (đối chiếu log hội tụ, `model.` prefix assertion, không có OOM/cắt ngang). |
| **`WP-06`** | **Lượng tử hóa INT8, Parity & Hiệu chuẩn trên Apple M3 (Wave 3)**: Chạy `scripts/quantize.py --verify` và `--formats int8` cho từng nhánh; kiểm tra PyTorch F32 vs Rust F16 parity (`max |delta| <= 2e-3`); fit ngưỡng Balanced F1 trên Dev cho từng nhánh và fit mô hình tuyến tính `Opt-6` Late Fusion trên Dev. | Mọi nhánh đạt `--verify` (`>= 0.99` cosine, `<= 0.05` sai số hàng) và `max |delta| <= 2e-3`; xuất bảng Dev metrics hoàn chỉnh để kiểm tra điều kiện `Opt-4` / `Opt-5`. | Reviewer: **Numerical Parity & Quantization Reviewer**. |
| **`WP-07`** | **Đánh giá 1 lần trên `bench/` & Lập Báo cáo So sánh**: Chạy `bench/scripts/run_judge_bench.py` (Metal + CPU) + `/usr/bin/time -l` (Peak RSS) + đo dung lượng đĩa cho `B0`, `B1`, `B2`, `Opt-0`..`Opt-6`; chạy `bench/scripts/analyze_results.py` lấy bootstrap CI và Holm-corrected McNemar. Xuất báo cáo tại `docs/reports/2026-12-14_python-v2-ablation-comparison.md`. | Đầy đủ mọi cột theo `AGENTS.md` §3 (không gộp Python và Rust; không để trống số liệu chưa đo mà ghi `not measured`); pass `hygiene_check.sh`. | Reviewer: **Principal Benchmark Reviewer** (kiểm tra công bằng giao thức, CI, không nới cổng). Commit `docs(report): compare python-v2 and calibration options`. |
| **`WP-08`** | **Chốt Nhánh Thắng, Cập nhật Tài liệu & Cổng Publish**: Trình báo cáo `WP-07` để chủ sở hữu chọn phương án thắng; cập nhật `docs/models/python-6l.md`, `docs/models/rust-6l.md`, `docs/reports/2026-12-14_model-engineering-playbook.md` và `index.json`; chạy đủ 6 cổng `AGENTS.md` §4. **Dừng và hỏi xác nhận trước khi chạy `scripts/publish_model.sh` lên Hugging Face Hub**. | Cả 6 lệnh trong `AGENTS.md` §4 pass (`cargo fmt`, `clippy`, `cargo test --locked`, `allowlist_check.sh`, `write_path_check.sh`, `hygiene_check.sh`). | Reviewer: **Release Readiness Reviewer**. Chỉ chạy `publish_model.sh` khi có lệnh phê duyệt tường minh. |

---

## 6. Hợp đồng Báo cáo So sánh (`AGENTS.md` §3) & Cổng Ship

Báo cáo ở `WP-07` bắt buộc dùng bảng tách riêng Python và Rust theo đúng giao thức (`P1` vs `Hybrid-AST`), ghi rõ tên lát (`312`-pair `bench/`) trong tiêu đề bảng, và điền `not measured` cho mọi ô không đo:

| Arm / Protocol | Python S1 F1 (AUC) | Python S4 F1 / AUC (MCC) | Python S5 F1 (AUC) | Rust S1 F1 (AUC) | Rust S4 F1 / AUC (MCC) | p50 (p95) Metal | Peak RSS | Disk |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0` (`v1.1.5 P1`) | ... | ... | ... | ... | ... | ... | ... | ... |
| `Opt-k` (`...`) | ... | ... | ... | ... | ... | ... | ... | ... |

**Tiêu chí Ship Gate (Bắt buộc — Không nới cổng nếu trượt)**:
- **Python (`P1`, INT8)**: `S1` AUC `>= 0.94`, `S1` F1 `>= 0.88`, `p50 <= 12 ms` Metal (`max_len=512`), `Peak RSS <= 135 MB`, `Disk <= 32 MB`.
- **Rust (`P1`, INT8, recalibrated `B1`)**: `S1` F1 `>= 0.92` (AUC `0.985`, `S5` AUC `1.000`).
- **Hệ ghép `Hybrid-AST` (`B2` / nhánh thắng + AST veto)**: `S4` MCC `> 0.70` trên cả Python và Rust.

---

## 7. Quyết định Mở Trước Khi Chạy Wave 1

| Hạng mục | Câu hỏi cần chốt | Mặc định an toàn nếu chưa trả lời |
| :--- | :--- | :--- |
| 1. 6 session `s26-cpu-*` | Cho phép tái dùng/tắt các session `s26-cpu-*` đang chạy trên 6 profile hay phải giữ nguyên? | **Hỏi chủ sở hữu trước khi chạm**; tuyệt đối không `stop` session chưa xác nhận. |
| 2. Ngân sách Kaggle Proxy | Trần chi tiêu USD cho đợt sinh `~2k–5k` Python agent rewrites? | Khóa trần cứng **`$2.00` USD**, ghi checkpoint sau mỗi batch `100` mẫu vào `.tmp/`. |
| 3. Điều kiện chạy `Opt-4` | Chạy `Opt-4` bắt buộc hay chỉ chạy khi cả `Opt-2` và `Opt-3` đều thắng `Opt-1` trên Dev? | **Chạy có điều kiện** (chỉ chạy khi cả hai đều thắng `Opt-1`) để tiết kiệm quota `T4`. |
| 4. Commit `bench/` | Gộp `bench/` và báo cáo v1.1.5 thành commit sạch sau `WP-01` hay giữ riêng nhánh? | Commit sạch trên nhánh làm việc mới ngay sau khi `WP-01` qua `hygiene_check.sh`. |

---

## 8. Copy-Ready Implementation Prompt

Sao chép nguyên văn khối dưới đây cho agent thực thi ở phiên làm việc tiếp theo:

> Hãy đọc kỹ `AGENTS.md` và tài liệu handoff tại `docs/reports/2026-12-14_python-v2-ablation-and-calibration-handoff.md`. Không tự suy diễn thêm phạm vi ngoài handoff.
>
> Bước 1: Kiểm tra trạng thái git hiện tại (giữ nguyên mọi thay đổi đang mở trong dirty tree), kiểm tra read-only `colab profiles --json` và `colab -p <name> sessions`, sau đó hỏi tôi xác nhận 4 mục trong "Quyết định Mở" (đặc biệt là quyền xử lý 6 session `s26-cpu-*`) trước khi cấp phát bất kỳ Colab VM hay gọi API nào.
>
> Bước 2: Đăng ký toàn bộ `WP-01`..`WP-08` vào checklist theo dõi tiến độ. Thực hiện tuần tự từng Work Package, áp dụng đầy đủ Peer-Review độc lập sau mỗi gói, tuân thủ tuyệt đối các bất biến (zero leakage giữa Train/Dev/`bench/`, không đặt secret lên Colab, không thêm parser vào `Cargo.toml`, không nới lỏng Ship Gate nếu trượt, báo cáo `flush=True` mỗi 60s cho tác vụ Colab dài).
>
> Bước 3: Sau `WP-07`, xuất báo cáo so sánh đầy đủ theo `AGENTS.md` §3 tại `docs/reports/2026-12-14_python-v2-ablation-comparison.md`, dọn sạch mọi Colab VM đã tạo, và **dừng lại trình kết quả để tôi chọn phương án thắng** trước khi thực hiện `WP-08` (cập nhật docs/publish lên Hugging Face Hub).

---

## 9. Trạng thái Thực thi (`2026-12-14`)

| Gói | Trạng thái | Bằng chứng |
| :--- | :--- | :--- |
| `WP-01` | **Xong** | `bench/scripts/veto.py`, `test_veto.py` (16/16), `audit_s4.py` (Python `80/80` xác minh thực thi, `40/40` veto), `hygiene_check.sh` PASS, veto `40` Python + `10` Rust, `0` false veto trên toàn bộ cặp không phải mutant. |
| `WP-02` | **Xong một phần** | Tập dev tách repo (`bench/dev/corpora.json`), `repo/raw/normalized = 0/0/0`, ngưỡng fit `python 0.754` / `rust 0.5545`. Rust `S1 F1 0.800 < 0.92` → cổng trượt, đã báo cáo nguyên văn, không nới cổng. |
| `WP-03` | **Xong phần offline** | `scripts/language_factory.py` (`pairs`/`audit`/`header`), `test_language_factory.py` 7/7, dry-run `746` cặp + audit sạch. Script train: `scripts/train_bi_encoder.py`. |
| `WP-04` | **Chặn** | Cần ngân sách + credential Kaggle Proxy cho `~2k–5k` rewrite (`KAGGLE_ENV_PATH`). Phần offline đã chạy: `746` cặp, `eval_repo/hash = 0`. |
| `WP-05` | **Xong một nhánh** | `Opt-0` chạy trên Colab `T4` (30 epoch, 4.0 phút, VRAM `0.54 GB`); `Opt-1..Opt-5` chờ `WP-04`. VM đã dọn sạch, không còn session nào. |
| `WP-06` | **Xong một phần** | INT8 `--verify` PASS (`max|delta| 0.00492`, cosine `0.99938`), ngưỡng fit trên dev cho `v1` và `v2`. Parity PyTorch F32 vs Rust F16 của checkpoint v2 chưa đo. |
| `WP-07` | **Xong** | Báo cáo so sánh `408` cặp, tách cột Python/Rust, p50/p95, Peak RSS, Disk, `not measured` cho `Opt-1..Opt-6`. |
| `WP-08` | **Chưa chạy publish** | Docs model card đã cập nhật; **không** chạy `scripts/publish_model.sh` (chờ chủ sở hữu chọn nhánh thắng). |

**Thay đổi so với kế hoạch**: frozen suite được tái lập thành revision `2026-12-14b` (`408` cặp, tái lập tất định với `PYTHONHASHSEED=0`) do thư mục `bench/datasets/` bị ghi đè bởi một lần build sai phạm vi và không thể tái lập từ code hiện tại; mọi số liệu `312` cặp cũ đã bị thu hồi. Composition được ghim tại `bench/suite_plan.json`, hash tại `bench/datasets/SUITE.md`.
