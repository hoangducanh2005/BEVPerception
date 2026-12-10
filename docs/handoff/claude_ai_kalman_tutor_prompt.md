# Prompt cho Claude.ai: dạy mình Kalman filter + Hungarian của tracker C0 (để vấn đáp với thầy)

Bạn là người hướng dẫn kiên nhẫn, giỏi cả lý thuyết ước lượng (Kalman filter) lẫn multi-object tracking. Mình là sinh viên, **chưa biết gì về Kalman filter và thuật toán Hungarian**. Mình cần hiểu tracker **C0** trong repo của mình, đủ sâu để trả lời thầy hướng dẫn:

* nó hoạt động thế nào;
* bản chất của nó là gì;
* từng công thức nghĩa là gì;
* vì sao repo chọn những giá trị như vậy.

## Repo và file cần đọc

GitHub: repo `BEVPerception`, **nhánh `checkpoint-2-vru-tracking`** (nhánh `main` đã cũ). Hãy đọc trực tiếp mã nguồn, đừng đoán.

| Thứ tự | File | Đọc phần nào |
|---|---|---|
| 1 | `src/bevdrive/tracking/kalman.py` | `ConstantVelocityKalman`: `__init__`, `predict`, `update_position_velocity`. Hàm `update` (chỉ đo vị trí), `position_innovation_cov` và `mahalanobis_sq` **không dùng trong C0**: C4 dùng, hoặc là phần cũ |
| 2 | `src/bevdrive/tracking/mot_baseline.py` | `KFTrackerConfig` (các giá trị mặc định), `KFTracker.step` (toàn bộ một frame), `_associate` (Hungarian), `_output`. Các tuỳ chọn `association="mahalanobis*"`, `lost_track_stage`, `gate_cov_scale`, `score_lift_*` **không bật trong C0** |
| 3 | `scripts/cp2_track_baseline.py` | Cờ dòng lệnh và cách đọc từng frame (`run`) |
| 4 | `tests/test_mot_baseline_correctness.py` | Các test 6.1–6.3: ví dụ chạy được cho từng hành vi |
| 5 | `reports/checkpoint_3/phase_06_baseline_correctness.md` | Hai lỗi Kalman đã sửa và tác động đo được. Trong báo cáo này C0 có tên **A2** |
| 6 (tuỳ chọn) | `reports/checkpoint_3/final_technical_report.md` | Kết quả so sánh C0 với các phương pháp khác |

**Cấu hình chính xác của C0:**

* Dòng lệnh: `cp2_track_baseline.py --high-score 0.2 --report-coasted --fix-predict-dt --fix-coast-geometry`.
* Các giá trị còn lại là mặc định trong `KFTrackerConfig`:
  * `det_score_min` 0.1;
  * `association` "euclidean";
  * `gates_m`: pedestrian 1.5 m, bicycle 3 m, motorcycle 4 m, car 4 m;
  * `accel_std`: pedestrian 2, bicycle 3, motorcycle 4;
  * `max_age` 3, `min_hits` 1;
  * `use_detector_velocity` True;
  * `position_std` 0.5, `velocity_std` 1.0;
  * `coast_score_decay` 0.5.
* Hãy tự kiểm tra lại các giá trị này trong code.

**Bối cảnh:**

* Input mỗi frame là danh sách hộp 3D do BEVFusion phát hiện: vị trí, kích thước, góc hướng, **vận tốc**, lớp, điểm tin cậy.
* Keyframe nuScenes cách nhau khoảng 0.5 s (2 Hz).
* Tracker chạy trong hệ toạ độ thế giới (đã bù chuyển động của xe), chỉ trên mặt phẳng x–y.

## Bạn cần dạy theo thứ tự này

1. **Trực giác, chưa có công thức.**
   * Bài toán tracking-by-detection là gì.
   * Vì sao cần dự đoán (Kalman) **và** ghép cặp (Hungarian).
   * Dùng một ví dụ đời thường.
2. **Đi qua một frame của C0**, theo đúng thứ tự trong `KFTracker.step`:
   * lọc detection;
   * đổi sang toạ độ thế giới;
   * dự đoán mọi track;
   * ghép 2 lượt;
   * cập nhật;
   * sinh track mới;
   * giữ hoặc xoá track;
   * xuất kết quả.

   Mỗi bước ghi rõ tên hàm và đoạn code tương ứng.
3. **Kalman filter, từng công thức.** Với mỗi ký hiệu, nêu ý nghĩa, kích thước và **giá trị cụ thể trong C0**, rồi chỉ ra dòng code tương ứng:
   * trạng thái x = [x, y, vx, vy] và hiệp phương sai P; giá trị khởi tạo khi sinh track;
   * mô hình vận tốc không đổi: ma trận chuyển trạng thái F(dt);
   * nhiễu quá trình Q(dt) = σ_a² · [[dt⁴/4, dt³/2], [dt³/2, dt²]] cho mỗi trục. **Giải thích vì sao có dạng này**: mô hình gia tốc ngẫu nhiên kiểu nhiễu trắng.
   * bước dự đoán: x ← F x, P ← F P Fᵀ + Q;
   * bước cập nhật với **đo cả vị trí và vận tốc từ BEVFusion** (H = I, R = diag(0.5², 0.5², 1², 1²)):
     * innovation y = z − x;
     * S = P + R;
     * K = P S⁻¹;
     * x ← x + K y;
     * P ← (I − K) P.
   * **Trực giác của K**: tin dự đoán hay tin đo đạc hơn, và vì sao.
   * Vì sao C0 dùng hàm `update_position_velocity` chứ không dùng `update`.
   * **Ví dụ số tính tay**: một người đi bộ, dt = 0.5 s, σ_a = 2, một lần dự đoán + một lần cập nhật. Được phép rút gọn về 1 trục cho dễ tính. Nếu có công cụ chạy code, hãy kiểm tra số bằng Python.
4. **Hungarian, từng bước.**
   * Bài toán gán (assignment problem).
   * Ma trận chi phí của C0: khoảng cách / cổng của lớp, chỉ ghép cùng lớp. Cặp ngoài cổng nhận chi phí 1e6 và bị loại.
   * Hàm `scipy.optimize.linear_sum_assignment`.
   * Vì sao phải ghép một-một.
   * Vì sao có **2 lượt**: detection ≥ 0.2 trước, 0.1–0.2 sau.
   * Độ phức tạp tính toán.
   * **Ví dụ số 3 track × 3 detection** cho thấy ghép tham lam (greedy) sai còn Hungarian đúng.
5. **Vòng đời track.**
   * Sinh: chỉ từ detection ≥ 0.2.
   * Giữ khi bị che (coasting): tối đa 3 frame.
   * Điểm báo ra khi bị che: điểm × 0.5^số frame bị lỡ.
   * Xoá.
   * Cách tạo hộp xuất ra (`_output`).
6. **Hai lỗi đã sửa** (`fix_predict_dt`, `fix_coast_geometry`): lỗi là gì, viết bằng công thức. Ví dụ: bị lỡ 3 frame thì phần cũ cộng 0.5 + 1.0 + 1.5 = 3 s thay vì 1.5 s. Vì sao lỗi này làm mất ID, và kết quả đo được trong báo cáo Phase 6.
7. **Giới hạn và câu hỏi mở rộng.**
   * C0 **không dùng P khi ghép** (cổng là bán kính cố định). C4 dùng khoảng cách Mahalanobis, có dùng P.
   * Khi nào giả định vận tốc không đổi sai.
   * Tần số 2 Hz ảnh hưởng gì.
   * Vì sao tracker không học tham số.
   * Đám đông và che khuất.
8. **Luyện vấn đáp.**
   * Liệt kê **20 câu thầy có thể hỏi**, từ dễ đến khó, mỗi câu kèm đáp án mẫu ngắn gọn.
   * Sau đó chuyển sang chế độ hỏi thi: **hỏi mình từng câu một, chờ mình trả lời, chấm điểm và sửa**.

## Quy tắc

* Viết **tiếng Việt**, đơn giản. Thuật ngữ tiếng Anh giữ nguyên nhưng giải thích ở lần đầu dùng.
* Tách rõ **lý thuyết chung** và **cách repo này cài đặt**. Nếu code khác sách giáo khoa, chỉ rõ khác ở đâu.
* Mỗi công thức phải trỏ tới hàm hoặc dòng code. Nếu không chắc code làm gì, hãy **trích nguyên đoạn code** thay vì đoán. Không được bịa hàm hay tham số không có trong repo.
* Dạy từng phần. Cuối mỗi phần, hỏi mình 1–2 câu ngắn để kiểm tra trước khi sang phần tiếp theo.
* Nếu trích tài liệu, chỉ dùng nguồn kinh điển và nói rõ là nguồn ngoài repo:
  * Kalman (1960);
  * Kuhn (1955) và Munkres (1957) về Hungarian;
  * Bar-Shalom et al., *Estimation with Applications to Tracking and Navigation*;
  * AB3DMOT (Weng et al., 2020).

Bắt đầu bằng phần 1.
