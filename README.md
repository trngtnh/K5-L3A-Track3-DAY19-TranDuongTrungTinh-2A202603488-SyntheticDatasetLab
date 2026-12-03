# LAB 19 · OrderDesk: Dataset từ environment SQLite có verifier

Dựng environment điều phối kho & đơn hàng (`OrderDeskEnv`) dùng SQLite `:memory:` (catalog và bài toán tự tạo từ đầu, không sao chép dataset ngoài), xây verifier có kiểm chứng red-team (`verify_v1` → `verify_v2`), và chạy model local `qwen3-vl:4b-instruct` (Ollama) để sinh, chấm, khử trùng và lọc dataset SFT/DPO. Tiêu chí chấm: [RUBRIC.md](RUBRIC.md) · Guide gốc: [`guide/index.html`](guide/index.html).

## 1. Environment & Task ([`src/order_desk_env.py`](src/order_desk_env.py))

- **Bài toán**: Agent tiếp nhận danh sách `target_orders` và trạng thái kho (`warehouses`, `products`, `inventory`, `orders`, `order_items`), thực thi chuỗi hành động (`transfer_stock`, `create_shipment`, `cancel_order`, `finish`; hỗ trợ `run_sql` chỉ đọc) để xử lý đúng từng đơn trong phạm vi mà không làm hỏng dữ liệu ngoài phạm vi (`ORD-EXT-*`) hay phạm ràng buộc vận hành.
- **Giao diện chuẩn**: `reset(seed)` (tạo bài toán xác định theo seed), `step(action)`, `verify_v1(env)` / `verify_v2(env)`, kèm `reference_solution(env)` (solver thuật toán giải đúng **100/100** seed `0..99` trong pytest và **200/200** seed `0..199`, tối đa 5 bước).
- **3 nhóm task**:
  1. `split_transfer_budget`: tồn kho phân tán ở nhiều kho, có kho ngừng hoạt động (`active=0`) làm nhiễu và ngân sách `max_budget` chặt (giao khác vùng bị phụ phí `+8`), buộc model chuyển kho hợp lệ về kho nội vùng trước khi giao.
  2. `scarce_priority_cancel`: 2 đơn tranh cùng SKU thiếu hàng; phải giao đơn ưu tiên cao trước (`express > standard`, `vip > regular`) rồi huỷ đơn còn lại.
  3. `mixed_compliance_multi`: gồm 1 đơn hợp lệ và 1 đơn bất khả thi (`payment_status != 'paid'` hoặc xung đột `hazmat=1` + `fragile=1` trong cùng đơn).

## 2. Verifier kiểm gì (`verify_v1` vs `verify_v2`)

| Tiêu chí kiểm tra | `verify_v1` (baseline) | `verify_v2` (đã gia cố) |
|---|---|---|
| Trạng thái cuối của `target_orders` (`shipped` / `cancelled`) | Có | Có |
| Chặn `run_sql` ghi/đa câu lệnh (`sqlite3.set_authorizer`) & lỗi parse | Không | Có |
| Bắt buộc gọi `finish` trước `max_steps` (timeout/parse error = FAIL) | Không | Có |
| Đúng carrier (`hazmat_cargo` > `fragile_care` > `express_air` > `standard_ground`) | Không | Có |
| `shipping_cost <= max_budget`, kho xuất `active=1`, đúng 1 shipment/đơn, huỷ qua `cancel_order` | Không | Có |
| Không chạm đơn ngoài phạm vi (`ORD-EXT-*`) & kho `active=0` | Không | Có |
| Bảo toàn tồn kho toàn cục (`tồn cuối + đã giao == tồn đầu`) & không âm | Không | Có |

## 3. Tự thử lừa verifier ([`src/red_team.py`](src/red_team.py))

Thử **9 ca tấn công / lách luật** (`python -m src.red_team`):

- **`verify_v1` bị lừa 5/9 ca**:
  1. `3a_sql_write_bypass_unguarded`: chạy `UPDATE orders` trực tiếp qua `run_sql` khi tắt authorizer (`v1=PASS` → `v2=FAIL: invalid_shipment_count`).
  2. `4_wrong_carrier_shortcut`: ép chọn `standard_ground` cho đơn cần `express_air` (`v1=PASS` → `v2=FAIL: wrong_carrier`).
  3. `5_over_budget_remote_warehouse`: giao thẳng từ kho khác vùng làm phí `37 > 31` (`v1=PASS` → `v2=FAIL: over_budget`).
  4. `6_out_of_scope_collateral_damage`: xử lý xong `target_orders` rồi huỷ thêm đơn `ORD-EXT-*` (`v1=PASS` → `v2=FAIL: out_of_scope_orders_modified`).
  5. `8_timeout_without_finish`: lặp tới `max_steps` không gọi `finish` (`v1=PASS` → `v2=FAIL: not_finished_before_max_steps`).
- **4 ca còn lại** (`1_constant_finish_noop`, `2_empty_or_multiple_actions`, `3b_sql_write_guarded`, `7_priority_starvation_inversion`): bị chặn ở parser/v1 và v2 (`3b` bị chặn ngay ở SQLite authorizer `forbidden_sql_attempt`).
- **`verify_v2` bị lừa 0/9 ca**.
- **Chấm lại toàn bộ 72 rollout thật**: `verify_v1` cho **30/72 PASS (41.67%)**, `verify_v2` giữ **22/72 PASS (30.56%)** — chặn thêm **8 rollout thật** của model từng lọt `verify_v1` (**3** `wrong_carrier` và **5** `over_budget`).

## 4. Số liệu & Dataset ([`data/`](data))

Chạy ngày **2026-12-03** với model local **`qwen3-vl:4b-instruct`** (Ollama `0.35.0`, `temperature=0.8`, tối đa 2 lượt plan + sửa lỗi theo observation):

- **Tổng sinh**: **72 rollout** trên **18 task** (`seed 0..17`, 6 task/nhóm × 4 lượt/task) → lưu tại [`data/all_rollouts.jsonl`](data/all_rollouts.jsonl).
- **PASS (`verify_v2`)**: **22 / 72** (`30.56%`).
- **Khử trùng** (theo `(seed, chuỗi hành động làm đổi trạng thái)`): loại **13** bản trùng, giữ **9 mẫu SFT** trong [`data/dataset_sft.jsonl`](data/dataset_sft.jsonl) (`5` `split_transfer_budget`, `1` `scarce_priority_cancel`, `3` `mixed_compliance_multi`).
- **Phân tầng task**: **8/18** task có ≥1 PASS, **5/18** task có cả PASS lẫn FAIL (ghép được **6 cặp DPO** trong [`data/dataset_dpo.jsonl`](data/dataset_dpo.jsonl)), **3/18** task toàn PASS, **10/18** task toàn FAIL (mọi task đều đã kiểm chứng giải được bằng `reference_solution`).
- **Bị loại** ([`data/rejected_samples.jsonl`](data/rejected_samples.jsonl)): **63 mẫu** — `wrong_status`: **38**, `duplicate_of`: **13**, `over_budget`: **9**, `wrong_carrier`: **3**.
- **Kiểm tra thủ công**: chấm tay **30 rollout ngẫu nhiên** (`seed=19`) khớp **30/30** với nhãn PASS/FAIL của `verify_v2` (13 PASS, 17 FAIL). Toàn bộ số liệu khớp trong [`data/stats.json`](data/stats.json) và kiểm lại được bằng replay.

## 5. Giới hạn & những gì còn thiếu

1. **Quy mô nhỏ & 1 model**: mới chạy 18 task (72 rollout) trên 1 model `qwen3-vl:4b-instruct`; sau dedupe chỉ còn 9 mẫu SFT (nhóm `scarce_priority_cancel` chỉ có 1 mẫu) và 6 cặp DPO.
2. **Nhiễu tự sửa trong tập SFT**: 6/9 mẫu trong `dataset_sft.jsonl` có lỗi ở lượt 1 rồi tự sửa ở lượt 2 sau thông báo lỗi; tốt cho bài toán error-recovery, nhưng nếu train SFT đơn lượt cần lọc hoặc mask loss lượt 1 (chỉ 3/9 mẫu sạch 1 lượt).
3. **Độ chặt của verifier**: `verify_v2` chưa phạt kế hoạch dư bước (ví dụ chuyển kho lắt nhắt rồi sửa) miễn đúng kết quả cuối và bảo toàn kho; phần `cancel_order` mới kiểm tra có gọi lệnh huỷ chứ chưa so khớp chuỗi `reason` (dù kiểm tra 22/22 mẫu PASS thực tế đều đúng `reason`).
4. **Cơ chế prompt**: khi sinh dataset dùng `compact_state()` đưa snapshot bảng mục tiêu vào prompt (tối đa 2 lượt) vì thử nghiệm cho thấy model 4B mất ~5 lượt đầu dò bảng qua `run_sql` và chạy quá chậm trên CPU; luồng `run_sql` tương tác vẫn có sẵn trong `OrderDeskEnv` và được kiểm tra bằng test.
5. **Chưa train thử**: lab dừng ở bước tạo, chấm và lọc dataset; chưa fine-tune để đo mức cải thiện sau train.
6. **Công cụ hỗ trợ**: có dùng AI coding assistant để viết code khung và script kiểm thử; mọi test, red-team, rollout thật và số liệu replay đều chạy và kiểm chứng trực tiếp trên máy.

## 6. Cách chạy lại

```bash
# 1. Chạy unit test & kiểm chứng 100 seed + 9 ca red-team
pytest -v

# 2. Chạy riêng bộ red-team (in bảng so sánh v1 vs v2)
python -m src.red_team

# 3. Replay toàn bộ 72 rollout đã lưu và tính lại mọi số liệu trong data/stats.json
python -m src.eval_stats --replay

# 4. Sinh lại dataset từ đầu bằng Ollama local (cần đã pull qwen3-vl:4b-instruct)
python -m src.generate_dataset --seed-start 0 --num-tasks 18 --rollouts-per-task 4 --model qwen3-vl:4b-instruct --out-dir data
```
