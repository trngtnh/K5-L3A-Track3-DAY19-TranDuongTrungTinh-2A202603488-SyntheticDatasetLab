# Team

LAB 19 · Dataset từ environment của bạn. Nhóm 1–3 người · 105 phút trong buổi · nộp 12:45–13:00.

Hai phần: **environment** (task + verifier) và **dataset** (sinh → chấm → lọc). Nộp ba thứ: code, dataset, README một trang. Cách chấm: [RUBRIC.md](RUBRIC.md).

## Thông tin nhóm

- Tên nhóm (`TenNhom`, không dấu, không khoảng trắng): TranDuongTrungTinh
- Lớp: `L3A`
- Nơi nộp (repo, notebook hoặc thư mục; hình thức tự do, miễn người khác mở ra và hiểu được): https://github.com/trngtnh/K5-L34-Track3-Day19-Synthetic-Dataset-Lab
- Task nhóm chọn: `OrderDesk` — môi trường điều phối kho & đơn hàng trên SQLite `:memory:` gồm 3 nhóm task (`split_transfer_budget`, `scarce_priority_cancel`, `mixed_compliance_multi`), đơn ngoài phạm vi (`ORD-EXT-*`) và kho ngừng hoạt động (`active=0`).

## Thành viên

Họ tên đầy đủ và MSSV của mọi thành viên. Nhóm một người chỉ điền dòng 1; nhóm hai người để trống dòng 3.

Vai do nhóm tự chia theo hai phần của lab:

- **Environment:** task, `reset` / action / `step`, chỗ model làm việc.
- **Verifier:** code trả PASS hoặc FAIL kèm lý do, và một ca đã thử lừa verifier (kết quả, và cách vá nếu lách được).
- **Dataset và README:** số lượt sinh, số giữ, vài mẫu bị loại kèm lý do, giới hạn còn thiếu.

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
|   1 | Trần Dương Trung Tính | 2A202603488 | Environment, Verifier, Dataset và README |
|   2 |           |      |     |
|   3 |           |      |     |

## Cá nhân

Mỗi thành viên tự viết một mục bên dưới (chép mẫu, đổi tiêu đề thành họ tên không dấu và MSSV, ví dụ `## NguyenVanAn-20241234`).

## TranDuongTrungTinh-2A202603488

### Phần việc phụ trách

Thực hiện toàn bộ bài cá nhân cho cả hai phần:
- Phần 1 (Environment & Verifier): `src/order_desk_env.py`, `src/red_team.py`, `tests/test_env_and_verifier.py`.
- Phần 2 (Sinh, chấm, lọc dataset & tài liệu): `src/generate_dataset.py`, `src/eval_stats.py`, `data/` (`all_rollouts.jsonl`, `dataset_sft.jsonl`, `dataset_dpo.jsonl`, `rejected_samples.jsonl`, `stats.json`), `README.md`.

### Đóng góp cụ thể

- **Task & Environment**: Xây `OrderDeskEnv` trên SQLite `:memory:` với `reset(seed)`, `step(action)`, `compact_state()`, và `reference_solution(env)` (solver thuật toán giải đúng `100/100` seed `0..99` trong pytest và `200/200` seed `0..199`, tối đa 5 bước).
- **Verifier & Thử lừa**: So sánh `verify_v1` (chỉ kiểm tra `orders.status` cuối của `target_orders`) với `verify_v2` (bật `sqlite3.set_authorizer` chỉ đọc trên `run_sql`, bắt buộc `finish` trước `max_steps`, kiểm đúng `required_carrier`, `shipping_cost <= max_budget`, xuất từ kho `active=1`, đúng 1 shipment/đơn, không chạm đơn `ORD-EXT-*` hay kho `active=0`, và bảo toàn tồn kho toàn cục). Khi red-team 9 ca (`src/red_team.py`), `verify_v1` bị lừa **5/9 ca** (`3a_sql_write_bypass_unguarded`, `4_wrong_carrier_shortcut`, `5_over_budget_remote_warehouse`, `6_out_of_scope_collateral_damage`, `8_timeout_without_finish`); sau khi vá ở `verify_v2`, **0/9 ca** lọt qua và khi chấm lại 72 rollout thật, `verify_v2` chặn thêm **8/72 rollout** từng lọt `verify_v1` (3 `wrong_carrier`, 5 `over_budget`).
- **Dataset**: Chạy `qwen3-vl:4b-instruct` (Ollama local, `temperature=0.8`) sinh **72 rollout** trên **18 task** (`seed 0..17`, 4 lượt/task). `verify_v2` đạt **22/72 PASS (30.56%)**; sau khử trùng theo `(seed, chuỗi hành động làm đổi trạng thái)` loại **13** bản trùng, giữ **9 mẫu SFT** (`data/dataset_sft.jsonl`) và ghép được **6 cặp DPO** từ 5 task có cả PASS lẫn FAIL (`data/dataset_dpo.jsonl`). Lưu **63 mẫu bị loại** kèm lý do trong `data/rejected_samples.jsonl` (`wrong_status`: 38, `duplicate_of`: 13, `over_budget`: 9, `wrong_carrier`: 3). Chấm tay 30 rollout ngẫu nhiên (`seed=19`) khớp **30/30** với `verify_v2`.
- Có sử dụng AI coding assistant để viết code khung và script kiểm thử (đã ghi tương ứng trong `README.md`).

### Bằng chứng

- **Commit & đường dẫn file**: Commit `42efc3e` trên `https://github.com/trngtnh/K5-L34-Track3-Day19-Synthetic-Dataset-Lab` (các file `src/order_desk_env.py`, `src/red_team.py`, `src/generate_dataset.py`, `src/eval_stats.py`, `tests/test_env_and_verifier.py`, `data/*`, `README.md`, `TEAM.md`).
- **Lệnh chạy lại & kiểm chứng số liệu**:
  - `pytest -v` (5/5 test đạt, gồm 100 seed `reference_solution` và 9 ca red-team).
  - `python -m src.red_team` (in kết quả 9 ca thử lừa giữa `verify_v1` và `verify_v2`).
  - `python -m src.eval_stats --replay` (replay lại toàn bộ 72 rollout và tính lại `data/stats.json`, `replay_verified: true`).
- **Phần chưa chạy**: Chưa chạy fine-tune (SFT/DPO) để đo cải thiện sau huấn luyện và mới sinh dữ liệu trên 1 model local (`qwen3-vl:4b-instruct`), đúng như tình trạng đã ghi trong `README.md`.
