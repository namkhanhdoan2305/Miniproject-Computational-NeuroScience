# Thiết kế: Engine CV thống nhất và lộ trình thực nghiệm E0–E6

Ngày: 2026-12-04 · Trạng thái: đã chốt danh sách thuật toán và lộ trình (người dùng duyệt "Chốt, viết plan")

## 1. Mục tiêu

1. Mọi mô hình (ML và DL) chạy qua **một** engine cross-validation, với cùng quy trình: cùng split, cùng cách chọn ngưỡng, cùng chỉ số, cùng định dạng đầu ra. Đây là điều kiện để RQ2 (DL có tốt hơn ML không) được so sánh công bằng.
2. Chạy được lộ trình E0–E6 bằng một lệnh cho mỗi bước, nối tiếp kế hoạch đã cam kết trong báo cáo tiến độ (mục 5.3, Bảng 10).
3. Codebase và notebook gọn, dễ theo dõi: một CLI, một notebook tiếng Anh, một thư mục kết quả.

Ngoài phạm vi (làm theo plan riêng): tích hợp OSL-ephys/OSL-dynamics, ánh xạ phản hồi S1, đánh giá within-subject, data augmentation và ensemble seed cho DL, thay đổi tiền xử lý hoặc bộ 785 đặc trưng.

## 2. Các quyết định thiết kế

**D1. Một quy trình fit duy nhất cho mọi mô hình.** Trong mỗi outer fold: chia tập train thành inner-train (80% subject) và inner-val (20% subject) bằng `split_inner_subjects(seed = config.seed + fold)`. Mô hình được fit trên inner-train; inner-val dùng để chọn ngưỡng F1 (và early stopping cho DL); **chính mô hình đó** chấm điểm outer-test. Không fit lại trên 100% train.
- Lý do: sửa lỗi lệch ngưỡng hiện có ở xDAWN (ngưỡng chọn trên mô hình A nhưng áp vào mô hình B), và ML lẫn DL nhìn thấy đúng cùng một lượng dữ liệu.
- Hệ quả: số E0 chạy lại sẽ hơi khác Bảng 6 của báo cáo tiến độ, vì ML được train trên 80% thay vì 100% subject. Báo cáo cuối kỳ trích số cũ là "progress report" và số mới là "E0 (unified protocol)".

**D2. Điểm liên tục và ngưỡng mặc định.** Mỗi estimator có `score(x) -> float[N]` và `default_threshold`. Mô hình sklearn có `decision_function` thì dùng nó với ngưỡng mặc định 0.0 (LDA, SVM, LR, xDAWN). Mô hình chỉ có `predict_proba` thì dùng xác suất lớp 1 với ngưỡng 0.5 (RF). Torch dùng sigmoid với ngưỡng 0.5. ROC-AUC và AP được tính trên điểm này. Ngưỡng đã chỉnh là `tune_threshold(y_val, score_val, "f1")`.

**D3. E0 và E1 cùng sinh ra từ một lần chạy.** Mỗi lần chạy lưu cả cột mặc định (ngưỡng mặc định, tương ứng E0) và cột `_tuned` (tương ứng E1). Không cần chạy hai lần.

**D4. Đầu vào (input kind) tách khỏi mô hình.** Một mô hình nhận được nhiều dạng đầu vào:
- `features` (785), `features_p300` (155: hậu tố `p300_*`, gồm cả 5 cột Midline), `features_p300_power` (275: `p300_*` + `log10_power_*`). Lọc theo hậu tố tên đặc trưng `"{kênh}__{hậu tố}"`.
- `erp_bins`: biên độ trung bình (µV) trong các đoạn 50 ms không chồng lấp thuộc cửa sổ `features.window` = [0, 1] s, ra 20 đoạn × 30 kênh = 600 cột, sắp xếp theo kênh trước. **ERP-LDA = `lda` + `erp_bins`**, không cần mô hình mới.
- `epochs`: (N, 30, 251) µV, cửa sổ [0, 1] s.

**D5. Euclidean Alignment (`align="ea"`).** Với từng subject s: R_s = trung bình của X_i X_iᵀ / T trên toàn bộ epoch của s (không dùng nhãn), rồi X_i ← R_s^{-1/2} X_i. Phép này áp dụng trên `epochs` trước khi tạo `erp_bins` hoặc đưa vào xDAWN/DL. Không áp dụng cho các input `features*` (báo lỗi `ValueError`). Mỗi subject chỉ dùng dữ liệu của chính mình, nên không rò rỉ thông tin giữa các subject. Đây là đánh giá offline có dùng dữ liệu không nhãn của subject test, và báo cáo phải ghi rõ điều này.

**D6. Chuẩn hóa.** Sklearn dùng `StandardScaler` trong pipeline. Torch dùng mean/std theo kênh (với epochs) hoặc theo cột (với features), tính trên inner-train. Giữ nguyên hành vi hiện tại.

**D7. Một thư mục cho mỗi lần chạy.** `artifacts/runs/<run_id>/`, với `run_id = model[__input][__ea]`. Phần `__input` chỉ có khi input khác input mặc định của mô hình. Ví dụ: `lda`, `lda__erp_bins`, `lda__erp_bins__ea`, `eegnet__ea`. Các file trong thư mục:
- `metrics.csv` (1 dòng tổng hợp), `metrics_per_fold.csv`, `metrics_per_subject.csv`, `oof_predictions.csv`, `run.json`, `done.json`; với DL thêm `history.csv` và `models/fold{k}.pt`.
- Resume: bỏ qua lần chạy nếu `done.json.config_hash` khớp. Không hash từng file, không pickle mô hình sklearn, không fit lại trên toàn bộ dữ liệu, không learning-curve riêng.

**D8. Cột kết quả cố định.**
- `METRICS = (accuracy, balanced_accuracy, precision, recall, f1, roc_auc, average_precision)`.
- `THRESHOLD_METRICS = (accuracy, balanced_accuracy, precision, recall, f1)`, mỗi chỉ số có thêm cột `<m>_tuned`.
- Cột theo fold bổ sung: `fold, n_test, threshold_default, threshold_tuned, inner_train_f1_tuned, inner_val_f1_tuned, inner_val_ap, fit_seconds`. Hai cột `inner_train_*` / `inner_val_*` là chẩn đoán train–validation đã hứa ở Bảng 10, mục 2 của báo cáo tiến độ.
- Tổng hợp: `<col>_mean`, `<col>_std` (ddof=1) trên các fold.

**D9. Split dùng chung.** `artifacts/cv_splits.json` được tạo một lần bằng `GroupKFold(5)` và mọi lần chạy đều nạp lại file này. Nếu thấy file đã có nhưng khác với split tính lại thì báo lỗi.

**D10. Chọn "best" không nhìn tập test.** E5 chọn ML tốt nhất và DL tốt nhất theo **`inner_val_ap_mean` cao nhất**, sau đó kiểm định Wilcoxon theo cặp trên 42 subject với `f1_tuned`, `balanced_accuracy_tuned`, `roc_auc`, `average_precision`.

## 3. Danh sách lần chạy theo lộ trình

| Bước | Lần chạy (run_id) |
|---|---|
| E0+E1 | `lda`, `svm`, `random_forest`, `logistic_regression` |
| E2 | `lda__features_p300`, `lda__features_p300_power`, `lda__erp_bins`, `svm__features_p300`, `svm__features_p300_power`, `svm__erp_bins` (`lda`, `svm` lấy từ E1) |
| E3 | `lda__erp_bins__ea`, `xdawn_riemann`, `xdawn_riemann__ea` (`lda__erp_bins` lấy từ E2) |
| E4a | `mlp` (đối chiếu với `lda`, `svm`) |
| E4b | `eegnet`, `eegnet__ea`, `shallow_convnet`, `shallow_convnet__ea`, `eegnet_attention`, `eegnet_attention__ea` |
| E5 | Không có lần chạy mới. Tổng hợp và Wilcoxon theo D10 |
| E6 | XAI trên DL tốt nhất ở E4b (Integrated Gradients, occlusion, faithfulness) và trên `lda__erp_bins` (Haufe pattern). Đối chiếu cả hai với bản đồ \|Target − Standard\| ERP. Thêm cluster permutation test cho Target − Standard |

Tổng cộng 20 lần chạy. Các mô hình: `lda`, `svm`, `random_forest`, `logistic_regression`, `xdawn_riemann`, `mlp`, `eegnet`, `eegnet_attention`, `shallow_convnet`. Siêu tham số giữ nguyên như trong `configs/config.yaml`.

## 4. Giao diện người dùng

- `python -m src.run --model eegnet --align ea`, `python -m src.run --experiment E2`, `python -m src.run --all` (có thêm `--device`, `--overwrite`).
- `python -m src.compare` sinh ra `artifacts/comparison/`.
- `python -m src.explain --run <run_id>` sinh ra `artifacts/runs/<run_id>/xai/`.
- `python -m src.mapping` sinh ra `artifacts/mapping/` (kèm cluster test).
- `notebooks/main.ipynb`: tiếng Anh, mỗi bước E0–E6 một section, chỉ gọi hàm và hiển thị kết quả.

## 5. Dọn dẹp

Xóa các file sau: 11 file `train_*.py`, `training.py`, `dl/training.py` (vòng lặp được chuyển sang estimator), `compare_ml.py`, `compare_dl.py`, `compare_all.py`, `diagnostics.py`, `backends.py`, `explain_dl.py`, `requirements-gpu.txt`, hai notebook cũ, và các test chỉ phục vụ những module bị xóa. Giữ nguyên `preprocess.py`, `features.py`, `qc.py`, `common.py`, `thresholding.py`, `evaluation.py`, các kiến trúc DL, `model_plots.py`, `visualize.py` (phần ERP và phân bố đặc trưng).

## 6. Tiêu chí hoàn thành

- `.venv/bin/python -m unittest discover -s tests` pass.
- Lệnh `python -m src.run --all` chạy được trên dataset tổng hợp nhỏ trong test.
- Mọi `metrics.csv` có đúng bộ cột theo D8.
- README và notebook chỉ còn mô tả đúng một luồng chạy.
