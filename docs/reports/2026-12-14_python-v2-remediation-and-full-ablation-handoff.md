# Handoff Khắc phục & Thử nghiệm Đầy đủ (`RM-01` .. `RM-07`)

- **Ngày**: `2026-12-14`
- **Nhánh / Revision**: `bench/py-v2-ablation` (`HEAD` `87f45e5` trên `main` `7e4e107`)
- **Trạng thái**: **Đang thực thi** — xem §8 cho trạng thái từng gói.

## TL;DR

Đợt thực thi Wave 1 trước đó **chưa đạt nghiệm thu** (`5` lỗi Critical, `4` lỗi Important): `bench/datasets/*.jsonl` bị staged xóa, số liệu `312` vs `408` cặp mâu thuẫn giữa các tài liệu, `scripts/train_bi_encoder.py` chưng cất từ frozen zero-shot MLM `ettin-32m` trên `746` cặp (`53.6%` là `S4` mutants) làm tụt `S1`, `Opt-1..Opt-6` chưa chạy, và tập Dev Rust quá nhỏ (`n=20`). Handoff này chốt `7` gói khắc phục tuần tự (`RM-01`..`RM-07`) để sửa toàn bộ lỗi lõi, chạy đủ tất cả nhánh trên 6 Colab profile, và xuất báo cáo so sánh chuẩn `AGENTS.md` §3 trước khi bạn chọn nhánh thắng.

---

## 1. Baseline, Snapshot Nghiệm thu & Tài sản Cần Bảo toàn

### 1.1 Snapshot Git & Cảnh báo Concurrent Writer

- **Git baseline**: Nhánh `bench/py-v2-ablation`, commit `87f45e5`, `18` file đang staged (trong đó `10` file ở `bench/datasets/` và `bench/manifest.json` bị staged `D`), `3` file unstaged (`CHANGELOG.md`, `Cargo.toml`, `README.md`).
- **Cảnh báo tiến trình ghi đồng thời**: `bench/results/` ghi nhận timestamp `16:31` (`arm-metal.jsonl` `120 KB`) lệch với `16:22` (`arm-b1-metal.jsonl` `146 KB`). Implementer phải xác nhận không còn tiến trình nền nào đang ghi vào `bench/` trước khi bắt đầu `RM-01`.

### 1.2 Tài sản Đã Kiểm chứng (Giữ nguyên)

| Hạng mục | Trạng thái & Bằng chứng |
| :--- | :--- |
| **6 cổng `AGENTS.md` §4** | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --locked` (`85` tests), `allowlist_check.sh`, `write_path_check.sh`, `hygiene_check.sh` đều **PASS**. |
| **Hạ tầng Veto & Audit** | `bench/scripts/veto.py`, `bench/scripts/test_veto.py` (`16/16` pass; `S4` MCC Python `0.951`, Rust `1.000`, `0` false vetoes), `bench/scripts/audit_s4.py`, `bench/scripts/leakage_check.py`, `bench/scripts/fit_threshold.py`. |
| **Đội Colab sạch** | `colab -p <name> sessions` trống trên cả `6` profile (`albert.doanm`, `hanhnguyenvlvl`, `mquy.doan`, `qd.game.only`, `qd.hermes`, `quy.doanm`); gói Free `0.00 compute units`. |
| **Kaggle Proxy `.env`** | File `../engram/bench/kaggle-eval/.env` **đã tồn tại** trên máy cục bộ (`_env_candidates()` trong `bench/scripts/build_datasets.py` tự nhận diện). `WP-04` chỉ chờ chốt trần chi tiêu USD. |

### 1.3 Bảng Kiểm kê Toàn bộ Lỗi (`C1`–`C5`, `I1`–`I4`)

| Mã | Mức độ | Bằng chứng quan sát được | Gói xử lý |
| :--- | :--- | :--- | :--- |
| `C1` | Critical | `10` file staged `D` (`bench/datasets/*.jsonl`, `bench/manifest.json`); link `../manifest.json` trong `bench/datasets/SUITE.md` chết; `bench/dev/leakage.json` vẫn ghi `frozen_pairs: 311`. | `RM-01` |
| `C2` | Critical | Số liệu `312` cặp (đã thu hồi) vẫn nằm trong `README.md`, `docs/reports/2026-12-14_model-engineering-playbook.md`, `docs/reports/2026-12-14_kaggle-llm-head-to-head-benchmark.md`; `docs/models/python-6l.md` lệch `0.578` vs `0.599`; `CHANGELOG.md` đề `1.1.6` khi `Cargo.toml` là `1.1.5`. | `RM-01`, `RM-07` |
| `C3` | Critical | `Opt-1..Opt-6` đều `not measured`; cả `3` ship gate chất lượng FAIL (`Python S1` AUC `0.728 < 0.94`, F1 `0.720 < 0.88`, `Rust S1` F1 `0.800 < 0.92`). | `RM-02`, `RM-04`, `RM-05`, `RM-06` |
| `C4` | Critical | `scripts/train_bi_encoder.py` đi sai công thức: (a) dòng `184`, `197–221` distill từ frozen zero-shot MLM `ettin-32m` thay vì 10L teacher fine-tuned; (b) dòng `74–78` cắt cứng `[:layers]` thay vì Block Influence và mutate `teacher.config` in-place; (c) train `746` cặp có `400/746` (`53.6%`) `S4` mutants + `relu(cos - 0.1)` dòng `230` đè `S1`; (d) thiếu `Opt-2`/`Opt-3`. | `RM-03` |
| `C5` | Critical | Chưa đo PyTorch F32 vs Rust F16 parity (`max \|delta\| <= 2e-3`) cho `Opt-0`, nhưng đã sửa sớm model card `docs/models/python-6l.md`, `README.md`, `CHANGELOG.md` trước khi chọn winner. | `RM-01`, `RM-03`, `RM-06`, `RM-07` |
| `I1` | Important | Tập Dev Rust (`bench/dev/thresholds.json`) chỉ có `n=20` cặp non-`S4` (`10` pos / `10` neg -> `t=0.5545`), khiến Rust `B1` trên `bench/` chỉ đạt `F1=0.800` dù AUC đạt `0.991`. | `RM-02` |
| `I2` | Important | `scripts/language_factory.py` dòng `106–112` drop ngẫu nhiên từng token trong header thay vì dropout `50%` full-header vs `50%` raw ở cấp snippet; thiếu bộ khai thác git-refactor / AST-transform quy mô lớn. | `RM-03`, `RM-04` |
| `I3` | Important | `bench/scripts/bootstrap_delta.py` dòng `75` resample theo từng cặp thay vì cluster theo `source_id` như docstring nêu, và thiếu `p_holm`; `docs/reports/2026-12-14_python-v2-ablation-comparison.md` §2 thiếu cột CPU `p50`/`p95`. | `RM-03`, `RM-06` |
| `I4` | Important | Mới dùng `1` phiên `T4` (`4` phút) cho `Opt-0`; chưa tận dụng 6 Colab profile cho Wave 1 (CPU data) và Wave 2 (GPU ablation). | `RM-04`, `RM-05` |

---

## 2. Bất biến Bắt buộc

1. **Single-Writer Guard**: Xác nhận không có tiến trình nào khác ghi vào `bench/` trước khi sửa/chạy bất kỳ script nào.
2. **Zero Leakage (`0/0/0`)**: `repo_collisions = 0`, `raw_hash_collisions = 0`, `normalized_hash_collisions = 0` giữa Train, Dev, và frozen `bench/` (`408` pairs, revision `2026-12-14b`).
3. **Công thức Huấn luyện Chuẩn Playbook §7**: Fine-tune **10L MIT `ettin-encoder-32m` teacher** -> tính **Block Influence (BI)** trên Dev để chọn 6 layers (giữ nguyên `layer_types` theo từng layer, không mutate `teacher.config` in-place) -> **1,200-step rank self-distillation** -> xóa `"truncation"` trong `tokenizer.json` -> kiểm parity PyTorch F32 vs Rust F16 (`max |delta| <= 2e-3`) -> `scripts/quantize.py --verify` + `--formats int8`.
4. **Cân bằng Tập Train (`Opt-0..Opt-5`)**: Tối thiểu `>= 10,000` cặp Python sạch; `>= 75%` `S1` (semantic positives + same-repo length-matched hard negatives), `<= 15%` `S5` boilerplate, `<= 10%` `S4` mutants; cấm dùng loss `relu(cos - 0.1)` không chặn trên batch nặng mutant.
5. **Cách ly Secret & Chống Nới Cổng**: Không upload `.env` hay API key lên Colab (chạy Kaggle Proxy cục bộ qua `../engram/bench/kaggle-eval/.env`). Nếu cổng nào trượt, báo cáo nguyên văn — cấm hạ ngưỡng hay đổi lát để ép pass.
6. **Ràng buộc `AGENTS.md` §1/§3/§4**: Không thêm parser crate vào `Cargo.toml`; báo cáo luôn tách cột Python/Rust, có cả Metal và CPU `p50`/`p95`, Peak RSS, Disk, và `p_holm`.

---

## 3. Các Gói Khắc phục & Thử nghiệm (`RM-01` .. `RM-07`)

Mỗi gói không tầm thường bắt buộc qua **Peer-Review Độc lập** (reviewer chỉ nhận deliverable + tiêu chí nghiệm thu; tối đa `2` vòng sửa code, `3` vòng thiết kế/báo cáo).

| ID | Nội dung chính | Tiêu chí Nghiệm thu Thực thi | Reviewer & Ranh giới Commit |
| :--- | :--- | :--- | :--- |
| **`RM-01`** | **Khôi phục `bench/` (`408` cặp `2026-12-14b`) & Dọn trôi tài liệu (`C1`, `C2`, `C5`)**: Tái lập/unstage xóa `bench/datasets/*.jsonl` + `bench/manifest.json` khớp digest `SUITE.md`; chạy lại `leakage_check.py` trên bản `408` cặp; revert phần sửa sớm ở `README.md`, `CHANGELOG.md`, `docs/models/python-6l.md`, `docs/reports/2026-12-14_model-engineering-playbook.md` chờ `RM-07`. | `bench/datasets/` đủ `408` cặp khớp SHA-256 trong `SUITE.md`; `leakage_check.py` trả `0/0/0`; `audit_s4.py` pass; link `../manifest.json` hợp lệ. | Reviewer: **Benchmark & Audit Specialist**. Commit `chore(bench): restore 408-pair frozen suite and revert premature doc edits`. |
| **`RM-02`** | **Mở rộng Dev Rust & Chạy `Opt-6` Baseline (`I1`, `C3`)**: Bổ sung repo Rust MIT/Apache-2.0 tách biệt khỏi `clap`/`ripgrep` vào `bench/dev/corpora.json` để đạt `>= 100` cặp non-`S4` (nhiều same-repo hard negatives); recalibrate `B1`/`B2` cho Rust; xây và đo `Opt-6` (`late-fusion-v1`: score bi-encoder + AST veto + callee Jaccard + arity + CFG skeleton fit trên Dev). | Dev Rust `>= 100` cặp non-`S4`, length-only AUC `[0.46, 0.54]`, `leakage_check.py` `0/0/0`; `B1` Rust trên `bench/` đạt `S1 F1 >= 0.92`; ghi nhận kết quả `Opt-6` trên `B1`. | Reviewer: **Data Leakage & Calibration Reviewer**. Commit `feat(bench): expand rust dev calibration and add opt6 late fusion`. |
| **`RM-03`** | **Sửa Lõi `train_bi_encoder.py`, `language_factory.py`, Parity & Bootstrap (`C4`, `C5`, `I2`, `I3`)**: Sửa `scripts/train_bi_encoder.py` theo đúng Playbook §7 (`10L teacher fine-tune` -> `BI-6L` trên Dev -> `1,200-step rank self-KD`, hỗ trợ `--arm opt0..opt5`); sửa `scripts/language_factory.py` dùng snippet-level `50%` full-header vs `50%` raw dropout + miner offline quy mô lớn (git commits + AST transforms + same-repo hard negatives); thêm `scripts/verify_parity.py`; sửa `bench/scripts/bootstrap_delta.py` cluster theo `source_id` + `p_holm`. | Unit tests `test_language_factory.py` + `test_veto.py` + test cluster bootstrap pass; dry-run `train_bi_encoder.py` `10` steps kiểm tra không mutate `teacher.config`, strip `model.`, không có `"truncation"`; `hygiene_check.sh` PASS. | Reviewer: **ML Systems & Numerical Reviewer**. Commit `fix(scripts): implement 10L-to-BI-6L self-KD, full-header dropout, parity, and cluster bootstrap`. |
| **`RM-04`** | **Wave 1 — Xây Train Corpus `>= 12,000` cặp trên 6 Colab CPU + Proxy Cục bộ (`C3`, `I4`)**: Phân 4 shard repo Python MIT/Apache-2.0 lên `albert.doanm`, `hanhnguyenvlvl`, `mquy.doan`, `qd.game.only`; sinh `~2k–5k` LLM agent rewrites trên host qua `../engram/bench/kaggle-eval/.env` (trong trần chi tiêu); `qd.hermes` verify thực thi/AST `>= 90%`; `quy.doanm` dedup toàn cục, check `0/0/0` leakage vs Dev & `bench/`, cân bằng lớp (`>= 75%` `S1`, `<= 10%` `S4`), audit BPE token (`p50/p90/p95/max`), sinh header `Opt-3`. | Tổng `>= 12,000` cặp sạch tại `.tmp/data/py_v2_train/`; `leakage_check.py` `0/0/0` vs Dev & `bench/`; tỉ lệ rewrite pass kiểm tra `>= 90%`; log phân phối độ dài token quyết định `Opt-5`. | Reviewer: **Data Quality & Licence Auditor**. Dọn sạch 6 CPU VM sau Wave 1. |
| **`RM-05`** | **Wave 2 — Train Song song `Opt-0..Opt-5` trên 6 Colab GPU `T4` (`C3`, `I4`)**: `albert.doanm` (`Opt-0` offline `>= 10k`), `hanhnguyenvlvl` (`Opt-1` hybrid + LLM rewrites), `mquy.doan` (`Opt-2` train-time AST dual-view invariance + bounded mutant contrast; raw serving), `qd.game.only` (`Opt-3` structured header + 50% full-header dropout), `qd.hermes` (`Opt-4` có điều kiện nếu `Opt-2` & `Opt-3` đều thắng `Opt-1` trên Dev, không thì slot dự phòng `T4`), `quy.doanm` (`Opt-5` `1024` nếu `p95 > 512`, không thì cache embedding Dev / slot dự phòng `T4`/`v5e1`). | Tải đủ checkpoints + log telemetry (60s `flush=True`) về `.tmp/checkpoints/`; `colab -p <name> sessions` trống trên cả `6` profile. | Reviewer: **Training Run Auditor** (xác nhận log hội tụ teacher -> BI-6L -> rank KD, `0` OOM/cắt ngang). |
| **`RM-06`** | **Wave 3 — Quantize, Parity, Eval 1 lần `bench/` & Báo cáo So sánh (`C3`, `C5`, `I3`)**: Chạy `scripts/quantize.py --verify` + `--formats int8`, `scripts/verify_parity.py` (`max \|delta\| <= 2e-3`), fit ngưỡng Balanced F1 trên Dev, re-fit `Opt-6` trên nhánh raw tốt nhất; chạy `bench/` (`408` pairs) đủ Metal + CPU `p50`/`p95`, Peak RSS, Disk, cluster CI + `p_holm`. Xuất `docs/reports/2026-12-14_python-v2-ablation-comparison.md`. **DỪNG CHỜ CHỦ SỞ HỮU CHỌN WINNER**. | Đủ số liệu `B0`, `B1`, `B2`, `Opt-0..Opt-6` (chỉ nhánh không kích hoạt mới ghi `not measured` kèm lý do); `verify_parity.py` & `quantize.py --verify` PASS mọi nhánh; `hygiene_check.sh` PASS. | Reviewer: **Principal Benchmark Reviewer**. Commit `docs(report): complete python-v2 multi-arm ablation comparison`. |
| **`RM-07`** | **Đóng gói Phát hành Sau khi Chọn Winner (`C2`, `C5`)**: Chỉ chạy sau khi bạn chọn nhánh thắng; cập nhật đồng bộ `docs/models/python-6l.md`, `docs/models/rust-6l.md`, `docs/reports/2026-12-14_model-engineering-playbook.md`, `README.md`, `CHANGELOG.md`, `Cargo.toml` cùng revision `408` cặp; chạy đủ 6 cổng `AGENTS.md` §4; **hỏi xác nhận cuối trước khi chạy `scripts/publish_model.sh`**. | Cả 6 lệnh trong `AGENTS.md` §4 PASS; mọi tài liệu đồng nhất số liệu `408` cặp; không có chỉnh sửa ngoài phạm vi đã duyệt. | Reviewer: **Release Readiness Reviewer**. Chỉ `publish_model.sh` khi có lệnh tường minh. |

---

## 4. Phân bổ 6 Colab Profile (CPU Wave 1 -> GPU `T4`/`v5e1` Wave 2 -> M3 Wave 3)

```mermaid
flowchart LR
    W1["Wave 1: 6x Colab CPU + Host Proxy"] --> W2["Wave 2: 6x Colab T4 (v5e1 overflow)"]
    W2 --> W3["Wave 3: Local M3 INT8 + Parity + bench/"]
    W3 --> STOP["RM-06 Report -> Owner Pick Winner"]
```

| Profile (`0.00` free tier) | Wave 1 (CPU `Standard`) | Wave 2 (GPU `--gpu T4`, `--tpu v5e1` overflow) |
| :--- | :--- | :--- |
| `albert.doanm` | Shard 1 Python offline (`pallets/flask`, `werkzeug`, `jinja`) | Train `Opt-0` (`py-v2-raw-512`: 10L -> BI-6L -> rank KD) |
| `hanhnguyenvlvl` | Shard 2 Python offline (`encode/httpx`, `httpcore`, `psf/black`) | Train `Opt-1` (`py-v2-hybrid-512`: `Opt-0` + LLM rewrites) |
| `mquy.doan` | Shard 3 Python offline (`jsonschema`, `multidict`, `yarl`) + hard negatives | Train `Opt-2` (`py-v2-ast-dualview-512`: dual-view invariance) |
| `qd.game.only` | Mở rộng Dev Rust (`>= 100` non-`S4` pairs) + Rust offline shards | Train `Opt-3` (`py-v2-meta-header-512`: 50% full-header dropout) |
| `qd.hermes` | Verify thực thi/AST cho `~2k–5k` LLM rewrites từ host Proxy | Train `Opt-4` (nếu `Opt-2` & `Opt-3` > `Opt-1` trên Dev) hoặc slot `T4` dự phòng |
| `quy.doanm` | Dedup toàn cục, `leakage_check.py`, length-balance, token audit, header | Train `Opt-5` (`1024`, nếu `p95 > 512`) hoặc Dev cache / `v5e1` overflow |

Mọi script Colab chạy `> 60s` phải truyền `--timeout 0`, đặt tên session tường minh (`-p <profile> -s <session>`), in log `flush=True` mỗi `60` giây (`%`, `ETA`, RAM/VRAM), tải artifact về `.tmp/` trước khi `colab stop`, và xác nhận `colab -p <profile> sessions` trống.

---

## 5. Hợp đồng Bảng So sánh (`AGENTS.md` §3) & Ship Gates

Báo cáo ở `RM-06` bắt buộc giữ nguyên khung cột dưới đây trên frozen suite `408` cặp (`2026-12-14b`), tách riêng Python và Rust, ghi cả `p50 (p95)` Metal lẫn CPU, Peak RSS, Disk, và `p_holm` trong bảng delta ghép cặp:

| Arm / Protocol | Python S1 F1 (AUC) | Python S4 F1 / AUC (MCC) | Python S5 F1 (AUC) | Rust S1 F1 (AUC) | Rust S4 F1 / AUC (MCC) | p50 (p95) Metal | p50 (p95) CPU | Peak RSS (MB) | Disk (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0` (`v1.1.5 P1`) | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| `Opt-0..Opt-6` | ... | ... | ... | ... | ... | ... | ... | ... | ... |

**Ship Gates (Không nới cổng nếu trượt)**:
- **Python (`P1`, INT8)**: `S1` AUC `>= 0.94`, `S1` F1 `>= 0.88`, Metal `p50 <= 12 ms` (`max_len=512`), Peak RSS `<= 135 MB`, Disk `<= 32 MB`.
- **Rust (`P1`, INT8, recalibrated `B1`)**: `S1` F1 `>= 0.92` (`S1` AUC `>= 0.985`, `S5` AUC `1.000`).
- **Hệ ghép `Hybrid-AST` (`B2` / nhánh thắng + AST veto)**: `S4` MCC `> 0.70` trên cả Python và Rust.

---

## 6. Quyết định Mở Trước Khi Bắt đầu `RM-01` / `RM-04`

| Hạng mục | Câu hỏi cần chốt | Mặc định an toàn nếu chưa trả lời |
| :--- | :--- | :--- |
| 1. Ngân sách Kaggle Proxy | Trần chi tiêu USD cho đợt sinh `~2k–5k` Python agent rewrites qua `../engram/bench/kaggle-eval/.env`? | Khóa trần cứng **`$2.00` USD**, lưu checkpoint sau mỗi batch `100` cặp vào `.tmp/`. |
| 2. Lưu `bench/datasets/*.jsonl` trong git | Giữ tracked trong git (`408` cặp, `~400 KB`) hay gitignore và rebuild bằng lệnh trong `SUITE.md`? | **Giữ tracked trong git** để `audit_s4.py`, `leakage_check.py` và link `SUITE.md` chạy offline ngay không cần mạng. |
| 3. Thay đổi `Cargo.toml` đang unstaged | Giữ sửa `description` trong `RM-01` hay dời sang `RM-07` cùng `CHANGELOG.md`? | Giữ tách thành commit metadata nhỏ hoặc dời sang `RM-07`; **bắt buộc** revert `CHANGELOG.md` `[1.1.6]` và `README.md` (`312` cặp) về sạch cho tới `RM-07`. |

---

## 7. Copy-Ready Implementation Prompt

> Hãy đọc kỹ `AGENTS.md` và tài liệu handoff khắc phục tại `docs/reports/2026-12-14_python-v2-remediation-and-full-ablation-handoff.md`. Không tự suy diễn ngoài phạm vi handoff.
>
> Bước 1: Kiểm tra không có tiến trình nào đang ghi vào `bench/`, xác nhận read-only `colab profiles --json` và `colab -p <name> sessions` trên cả 6 profile, rồi hỏi tôi xác nhận 3 mục trong "Quyết định Mở" (đặc biệt là trần chi tiêu Kaggle Proxy qua `../engram/bench/kaggle-eval/.env`) trước khi chạy `RM-04`.
>
> Bước 2: Đăng ký toàn bộ `RM-01`..`RM-07` vào checklist theo dõi tiến độ. Thực hiện tuần tự từng gói từ `RM-01` đến `RM-06`, áp dụng đầy đủ Peer-Review Độc lập sau mỗi gói, tuân thủ mọi bất biến (10L teacher fine-tune -> BI-6L -> 1,200-step rank self-KD, `>= 10k` cặp train với `>= 75%` `S1`, parity F16 `<= 2e-3`, zero leakage `0/0/0`, zero secret lên Colab, không nới cổng nếu trượt).
>
> Bước 3: Sau `RM-06`, xuất báo cáo so sánh đầy đủ theo `AGENTS.md` §3 tại `docs/reports/2026-12-14_python-v2-ablation-comparison.md` (có đủ Metal + CPU `p50`/`p95`, Peak RSS, Disk, cluster CI, `p_holm`), dọn sạch toàn bộ Colab VM, và **dừng lại trình kết quả để tôi chọn nhánh thắng** trước khi thực hiện `RM-07`.

---

## 8. Trạng thái Thực thi (`2026-12-14`, nhánh `bench/py-v2-ablation`)

| Gói | Trạng thái | Bằng chứng đo được |
| :--- | :--- | :--- |
| `RM-01` | **Xong** | `bench/datasets` = `408` cặp (`python 319`, `rust 89`), tái lập tất định hai lần liên tiếp: `python 6e7f5df7…`, `rust 79faeb70…` (pin trong `SUITE.md` + `bench/manifest.json`); `bench/rewrites.lock.jsonl` read-only; `leakage_check` dev↔bench `0/0/0`, train↔bench `0/0/0`; `audit_s4` Python `80/80`, Rust `16/16`. README/CHANGELOG/playbook/head-to-head/`docs/models/python-6l.md` đã revert về `HEAD` (bản sao ở `.tmp/pre-rm01/`). Commit `55176ef`. |
| `RM-02` | **Xong (có cảnh báo)** | Dev Rust mở rộng lên `11` repo, `104` cặp non-`S4` (44 `S1` + 60 `S5`), length gate đạt, leakage `0/0/0`; ngưỡng Rust `0.5545 -> 0.747`. `B1` Rust trên `bench/`: `S1` F1 `0.723` (P 1.000 / R 0.567), `S5` F1 `0.889` — **cổng `S1 F1 >= 0.92` vẫn trượt**. Lý do đo được: positive `S1` của `bench/` gồm `24` cross-family rewrite điểm `0.53–0.75`, còn dev Rust chỉ có natural refactor ≥ `0.747`. `Opt-6` (`late_fusion.py`) fit trên dev: dev accuracy `1.0`; trên `bench/`: Python `S1` F1 `0.953` (AUC `0.999`), Rust `S1` F1 `0.983` (AUC `1.000`). |
| `RM-03` | **Xong** | `train_bi_encoder.py` viết lại theo Playbook §7: teacher 10L fine-tune → BI trên dev (deepcopy config, giữ `layer_types` theo từng layer) → `1,200`-step rank self-KD; `--arm opt0..opt5`. Dry-run Colab: giữ layer `[2,4,5,6,7,8]`, `layer_types = [sliding,sliding,sliding,full,sliding,sliding]`, `38` tensor, không có prefix `model.`, `tokenizer.json` không có `"truncation"`, `lazy.weight_prefix = ""`. Header dropout đổi sang snippet-level `50%` full-header vs raw. `verify_parity.py` + cluster bootstrap (`clusters` theo `source_id`) + `holm_adjust.py` (`p_holm`) đã thêm. Commit `8425c4c`. |
| `RM-04` | **Đang chạy** | Miner offline: `759` cặp sạch từ `9` repo (`383` pos / `376` neg, verify thực thi `100%`); corpora train mở rộng lên `29` repo; job `29`-repo còn đang chạy. **Chưa đạt `>= 12,000` cặp** và chưa gọi proxy rewrite. |
| `RM-05` | **Chặn** | `colab new --gpu T4` trả `HTTP 503` (capacity / ToS chưa chấp nhận trên profile). Session CPU dùng cho dry-run đã `stop`. |
| `RM-06` | **Chưa chạy** | Báo cáo đầy đủ (Metal + CPU `p50/p95`, `p_holm`) chưa xuất vì thiếu `Opt-0..Opt-5`. |
| `RM-07` | **Chưa chạy** | Chờ chọn winner. |

**Phát hiện cần sửa ở vòng sau (không nới cổng)**: `callee_jaccard` tách `S1` của `bench/` gần như hoàn hảo (positive median `1.000`, negative `0.000`, AUC `0.844`), nên `Opt-6` đạt `AUC 0.999` nhờ negative hiện tại *không chia sẻ callee*. Miner cần sinh negative cùng-repo có overlap callee để suite không bị một heuristic đơn giản bão hoà.
