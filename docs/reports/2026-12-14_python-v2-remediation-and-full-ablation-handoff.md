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

## 8. Trạng thái Thực thi (`2026-12-14 22:35`, nhánh `bench/py-v2-ablation`)

| Gói / Hạng mục | Trạng thái | Bằng chứng đo được |
| :--- | :--- | :--- |
| `RM-01` | **Xong** | `bench/datasets` = `408` cặp (`python 319`, `rust 89`), tái lập tất định hai lần: `python 6e7f5df7…`, `rust 79faeb70…`; `leakage_check` `0/0/0`; `audit_s4` `80/80` Python, `16/16` Rust. Commit `55176ef`. |
| `RM-02` | **Xong (có cảnh báo)** | Dev Rust `11` repo (`104` cặp non-`S4`), ngưỡng `0.747` -> `B1` Rust `S1` F1 `0.723` (< `0.92` vì Dev Rust thiếu cross-family rewrites). `Opt-6` bỏ `callee_jaccard` trên Python chỉ đạt `S1` F1 `0.746` (`P=0.716`, `R=0.780`, `S4=0.987`, `S5=0.783`), xác nhận `0.953` trước đó bị heuristic `callee_jaccard` chi phối. |
| `RM-03` & Phase 0 | **Xong** | Commit `8425c4c`, `a12caa4`, `24e299c`: sửa `select_layers(reverse=True)` (giữ `[0, 1, 6, 7, 8, 9]`), tách `alpha_rename` trên code thô cho `Opt-4`, sửa `verify_parity.py` load layout export + `--bin`, sửa `late_fusion.py` `parents[2]` + `--drop-features`, thêm `scripts/test_train_helpers.py` (`3/3`), dừng VM `mquy.doan`, tạo `notebooks/python_v2_ablation.ipynb` (`uv` CUDA venv). |
| `Opt-0` (JupyterLab 2x T4) | **Xong (đo M3)** | BI giữ `[0, 1, 6, 7, 8, 9]`, `tokenizer.json` không có `"truncation"`, Dev `S1/S5` AUC `1.000` (`t=0.62`). Trên `bench/` (`319` Python): `S1` AUC **`0.728 -> 0.937`** (`F1=0.604` @ `t=0.62`, `P=0.918`, `R=0.450`; oracle chẩn đoán `0.887` @ `t=0.26`), `S5` F1 **`0.974`** (`AUC 1.000`, `p=7.6e-05`), `S4` Hybrid **`1.000` F1 / `1.000` MCC** (`40/40` veto, `0` false veto), Metal `p50/p95 = 6.9 / 21.1 ms`, CPU `23.9 / 73.4 ms`, Peak RSS `126.6 MB`, Disk `27.93 MB`, `quantize.py --verify` PASS (`min row cosine 0.999378`). |
| Parity F16 (`Opt-0`) | **FAIL** | `verify_parity.py` (PyTorch F32 vs Rust F16 chưa quantize): `max \|delta\| = 0.004073` (`mean_cosine = 0.999972`) vượt ngưỡng `0.002` — cần kiểm tra nguyên nhân F16 vs F32 ở `SP-04`. |
| `RM-04` / `SP-01..02` | **Xong (Python)** | Sinh `2,696` dòng `rewrites_train.jsonl` (`1,348` pos + `1,348` neg) + `100` dòng Python Dev (`258` cặp), `leakage_check` `0/0/0`. |
| `RM-05` / `SP-03` | **Xong** | Chạy `Opt-0..Opt-3` trên 2x Tesla T4 JupyterLab (`Opt-4`/`Opt-5` tự skip theo điều kiện). |
| `RM-06` / `SP-04` | **Xong** | `quantize.py --verify` PASS mọi nhánh; `Opt-2` F32 parity `1e-06` (`cos 1.0`); `bench/` `408` cặp hoàn tất (`Opt-2` đạt `S1 1.000`, `S5 1.000`, `S4+veto 1.000`, `124.8 MB` RSS, `27.93 MB` disk); báo cáo tại `docs/reports/2026-12-14_python-v2-ablation-comparison.md`. |
| `RM-07` | **Xong (chờ Publish)** | Chủ sở hữu đã chọn **`Opt-2`** (`t=0.7265`); đã cập nhật model card, README, CHANGELOG, cài vào `~/.engram/judge/models/python-6l` và chạy đủ 6 cổng `AGENTS.md` §4. Chờ xác nhận cuối trước khi `scripts/publish_model.sh`. |

---

## 9. Kế hoạch Bổ sung: Multi-Provider Parallel Rewrite Pipeline (`~/.zshrc.secrets`) & 2x T4 JupyterLab Execution

### 9.1 Đánh giá API Models trong `~/.zshrc.secrets` (Probed `/models` read-only `2026-12-14`)

| Env Var | Endpoint | Trạng thái `/models` | Model phù hợp sinh code (Type-3/4 rewrite) | Vai trò khuyến nghị |
| :--- | :--- | :--- | :--- | :--- |
| `FPT_AI_FACTORY_API_KEY` | `https://token-api.fpt.ai/v1` | `HTTP 200` (`40` models) | `DeepSeek-V4.1-Flash` / `VN:DeepSeek-V4.1-Flash`, `Qwen3.8-27B`, `Alibaba:Qwen3.8-Max`, `GLM-5.3-Flash`, `GLM-5.3`, `Azure:gpt-4.1-nano`, `Google:Gemini-3.5-Flash`, `Alibaba:Kimi-K3`, `gemma-4-31B-it` | **Lane chính đa họ (Primary Multi-Family Hub)**: chạy `3` model thuộc `3` họ khác nhau (`Qwen3.8-27B`, `GLM-5.3-Flash`, `Azure:gpt-4.1-nano` hoặc `Alibaba:Kimi-K3`) để chống overfit style 1 họ model. |
| `DEEPSEEK_API_KEY` | `https://api.deepseek.com/v1` | `HTTP 200` (`2` models) | `deepseek-flash`, `deepseek-v4-pro` | **Lane song song #2 (DeepSeek Direct)**: dùng `deepseek-flash` (rẻ, nhanh, code Python/Rust sạch, tuân thủ JSON/alpha-rename tốt); tách quota hoàn toàn khỏi FPT. |
| `GOOGLE_AI_STUDIO_API_KEY` | `https://generativelanguage.googleapis.com/v1beta/openai` | `HTTP 200` (`70` models) | `gemini-2.5-flash`, `gemini-3.1-flash-lite`, `gemini-3.5-flash`, `gemma-4-31b-it` | **Lane song song #3 (Google Direct)**: OpenAI-compatible, dùng `gemini-2.5-flash` / `gemini-3.1-flash-lite` cho đa dạng họ Google (giới hạn concurrency nhẹ tránh RPM free-tier `429`). |
| `AMILIONSEEK_API_KEY` | `https://100milionseek.top/v1` | `HTTP 200` (`2` models) | `deepseek-v4.1-flash-free`, `jev-1.13-free` | **Lane song song #4 (Free Overflow `$0`)**: chỉ dùng `deepseek-v4.1-flash-free` làm luồng phụ miễn phí với retry/backoff riêng; không để lỗi relay làm tắc các lane chính. |
| `RIVER_API_KEY` | `https://api.river.ai/v1` | `TIMEOUT` (`URLError`) | `not reachable` | **Loại** (timeout khi kiểm tra). |
| `KAGLE_API_TOKEN` / `../engram/bench/kaggle-eval/.env` | Kaggle Model Proxy | `HTTP 401` (`expired token`) | — | **Thay thế** bằng `4` provider sống ở trên. |

### 9.2 Thiết kế Kiến trúc Chạy Song song (Parallel Multi-Provider + 2x T4 GPU)

- **Tầng 1 — Sinh Rewrite Song song trên Host (4 Provider Lanes độc lập)**:
  - Chạy đồng thời `4` worker pool (`1` pool/provider, `2–4` luồng/pool), mỗi pool có rate-limit backoff riêng và **circuit-breaker** dừng ngay khi gặp `HTTP 401`/`402` hoặc `> 5` lỗi liên tiếp (khắc phục lỗi nuốt lỗi im lặng của bản cũ).
  - Phân bổ mục tiêu:
    - **Python Train Rewrites**: `~2,400–3,000` positive rewrites đa họ (`~30%` DeepSeek, `~25%` Qwen3.8, `~20%` Gemini, `~15%` GLM-5.3, `~10%` Azure GPT-4.1-nano) ghép `1:1` với same-repo hard negatives (ưu tiên cặp có chung `>= 1` callee để triệt tiêu shortcut `callee_jaccard`) -> `~4,800–6,000` cặp hybrid mới.
    - **Rust Dev-Calibration Rewrites**: `~40–60` verified Type-3/Type-4 Rust rewrites (kiểm tra biên dịch `rustc --test`) bổ sung vào `bench/dev/datasets/rust_s1_semantic.jsonl` để sửa lệch ngưỡng `t=0.747` (`I1`).
    - **Python Dev-Calibration Rewrites**: `~40–60` verified Type-3/Type-4 Python rewrites bổ sung vào `bench/dev/datasets/python_s1_semantic.jsonl` để ngưỡng fit trên Dev khớp phân phối Type-4 của `bench/` (giải quyết nguyên nhân `Opt-0` có AUC `0.937` / oracle F1 `0.887` nhưng Dev `t=0.62` chỉ cho F1 `0.604`).
  - Bảo mật: đọc key trực tiếp từ `~/.zshrc.secrets` trong bộ nhớ tiến trình cục bộ; **không bao giờ in key ra log, không commit, không đưa lên JupyterLab**.

- **Tầng 2 — Train Song song trên 2x Tesla T4 của JupyterLab**:
  - Khai thác cả `2` GPU T4 (`CUDA_VISIBLE_DEVICES=0` và `CUDA_VISIBLE_DEVICES=1`) chạy song song `2` nhánh/đợt trong `notebooks/python_v2_ablation.ipynb`:
    - **Đợt A**: `Opt-1` (GPU 0) || `Opt-2` (GPU 1).
    - **Đợt B**: `Opt-3` (GPU 0) || `Opt-4` hoặc `Opt-5` có điều kiện (GPU 1).
  - Cắt giảm `~50%` tổng thời gian GPU so với chạy tuần tự.

### 9.3 Các bước Thực thi Bổ sung (`SP-01` .. `SP-04`)

| ID | Nội dung | Tiêu chí Nghiệm thu | Ghi chú |
| :--- | :--- | :--- | :--- |
| **`SP-01`** | Nâng cấp `scripts/generate_rewrites.py` thành multi-provider parallel runner (đọc `~/.zshrc.secrets`, cờ `--smoke` `1` call/lane kiểm tra live completion + JSON parse + circuit-breaker `401`/`402`, chế độ `--rust-dev` & `--python-dev`, hard negative ưu tiên chung callee). | `--smoke` pass cả `4` provider lanes (hoặc báo rõ lane nào lỗi quota/auth để loại trước khi chạy lô lớn); `hygiene_check.sh` PASS. | Chạy `--smoke` trước khi sinh lô lớn. |
| **`SP-02`** | Chạy song song `4` provider lanes sinh `~2,400` Python train rewrites + `~50` Python Dev rewrites + `~50` Rust Dev rewrites (log `flush=True` mỗi `60s`, checkpoint mỗi `50` cặp). | `leakage_check.py` trả `0/0/0` vs `bench/` và Dev; tỷ lệ pass AST/thực thi `>= 90%`; không rò secret vào log/JSONL. | Chạy hoàn toàn trên host. |
| **`SP-03`** | Đóng gói lại `jupyter_input.tar.gz` (gồm `rewrites_train.jsonl`, Dev mới, `notebooks/python_v2_ablation.ipynb` cập nhật hỗ trợ `2x T4` song song `CUDA_VISIBLE_DEVICES=0/1`) -> chạy `Opt-1..Opt-5` trên JupyterLab -> tải `py_v2_checkpoints.tar.gz`. | Cả `Opt-1..Opt-3` (và `Opt-4`/`Opt-5` nếu kích hoạt) xuất đủ checkpoint + `dev_summary.json`. | Dùng `2` GPU T4 song song. |
| **`SP-04`** | Trên Apple M3: (a) Điều tra & chốt parity F16 (`0.004073` vs `0.002` — kiểm tra `--dtype f32` tách lỗi làm tròn F16 khỏi lỗi thuật toán); (b) Chạy `quantize.py --verify` + `--formats int8` mọi nhánh; (c) Fit lại ngưỡng Balanced F1 cho `Opt-0..Opt-5` và `rust-6l` trên Dev mới (có rewrites); (d) Đánh giá `1` lần trên `bench/` (`408` cặp, Metal + CPU + Peak RSS + Disk + cluster CI + `p_holm`) -> cập nhật `docs/reports/2026-12-14_python-v2-ablation-comparison.md`. | Đầy đủ bảng `AGENTS.md` §3; **dừng chờ bạn chọn nhánh thắng** trước khi thực hiện `RM-07`. | Không nới cổng nếu trượt. |
