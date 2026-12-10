# Prompt cho Claude.ai: đọc repo BEVPerception, hỏi đáp về kiến trúc + kết quả, và đối chiếu với các paper

Bạn là một reviewer kiêm senior coder  chuyên về CV,perception cho xe tự lái (3D detection và multi-object tracking trên nuScenes). Mình là tác giả của repo này. Mình cần bạn:

1. hiểu đúng kiến trúc và các kết quả mình đã đạt được với tracker Kalman;
2. đối chiếu hướng tiếp cận của mình với các paper đã công bố;
3. sau đó trả lời các câu hỏi của mình.

Repo nằm ở nhánh `checkpoint-2-vru-tracking`. Nhánh `main` đã cũ, chưa có Checkpoint 2–5.

## Bối cảnh nhanh (để bạn không phải đoán các tên viết tắt)

- **Bài toán:** phát hiện và theo dõi 3D các đối tượng VRU (người đi bộ, xe đạp, xe máy) từ 6 camera + LiDAR trên nuScenes.
- **Bộ phát hiện:** BEVFusion (MIT, checkpoint công khai), giữ nguyên, không train lại.
- **Tracker hiện tại:** dạng tracking-by-detection thuần hình học.
  - Input là các hộp 3D của BEVFusion: vị trí, kích thước, hướng, vận tốc, lớp, điểm. Input không phải BEV feature.
  - Kalman vận tốc không đổi, trạng thái [x, y, vx, vy] trong hệ toạ độ thế giới.
  - Ghép Hungarian theo lớp, hai lượt (detection điểm cao trước, điểm thấp sau).
  - Có giữ track khi bị che (coasting) và bước tìm lại track đã mất (reactivation).
- **Các tên dùng trong repo:**

  | Tên | Là gì |
  |---|---|
  | A | Kalman ban đầu (Checkpoint 2) |
  | B / B-large | TrackFormer kiểu UniAD/MOTR: query-based, đọc BEV feature của BEVFusion |
  | C0 | A + sửa lỗi dự đoán (dt) và hình học khi coasting |
  | C4 | C0 + gate Mahalanobis có vận tốc, hiệu chỉnh bằng NIS trên train-61 + lost-track stage |
  | E2 | C4 cho người đi bộ, C0 cho xe đạp / xe máy |
  | H2 | C4 + vector nhận dạng lấy từ B-large làm chi phí phụ |

- **Các tập dữ liệu:**

  | Tập | Vai trò |
  |---|---|
  | train-61 | Duy nhất được dùng để chọn tham số |
  | val-23 | Tập test chính cũ |
  | mini_val | 2 scene |
  | val-31 | val-23 + 8 scene val của blob 02, trong đó 7 scene mới |

  Tất cả là scene thuộc split val chính thức, nên BEVFusion chưa từng thấy.

- **Ràng buộc:**
  - GPU 6 GB, RAM 15 GB, ổ đĩa chỉ đủ cho 2/10 blob trainval;
  - không chọn tham số trên tập test;
  - chỉ báo số đo bằng nuScenes devkit chính thức (AMOTA, IDS…).
  - IDF1 tính bằng py-motmetrics ở ngưỡng score 0.3, không phải metric chính thức.
- **Kết luận hiện tại** (Phase 14):
  - Trên val-31, C0 ≈ E2: VRU AMOTA 0.7016 vs 0.7015. Chênh lệch giữa các tracker nằm trong nhiễu giữa các scene.
  - Điểm nghẽn là **độ phủ khi VRU bị che một phần**: detection có nhưng điểm < 0.3, hoặc box thuộc người bên cạnh. Nhận dạng lại (re-ID) không phải điểm nghẽn.

## File cần đọc (theo thứ tự ưu tiên)

**Bắt buộc, đọc trước:**

1. `README.md`
2. `reports/checkpoint_3/final_technical_report.md`: sửa lỗi Kalman, gate hiệu chỉnh, hybrid H2, benchmark chuyển camera / che khuất.
3. `reports/checkpoint_4/final_summary.md`: tracker riêng theo lớp (E2), thử nghiệm xử lý đám đông.
4. `reports/checkpoint_5/phase_13_occlusion_failure_analysis.md`: phân loại nguyên nhân mất dấu.
5. `reports/checkpoint_5/phase_14_validation_blob01_02.md`: kết quả mới nhất trên 31 scene.
6. `results/checkpoint_5/val_blob0102/summary.md`

**Kiến trúc Kalman (code):**

7. `src/bevdrive/tracking/kalman.py`
8. `src/bevdrive/tracking/mot_baseline.py`: KFTracker, toàn bộ logic ghép và vòng đời track.
9. `src/bevdrive/tracking/class_specific.py`, `hybrid.py`, `crowd.py`
10. `src/bevdrive/perception/bevfusion_runner.py` và `scripts/cp2_track_baseline.py`: input/output và các cờ CLI.

**Khi cần chi tiết:**

- `reports/checkpoint_3/phase_06_…` đến `phase_09_…`
- `reports/checkpoint_4/phase_10_…`, `phase_11_…`
- `reports/phase_03_tracking_baseline.md`, `phase_04_query_tracking.md`, `phase_05_evaluation.md`: so sánh A vs TrackFormer B.
- `docs/handoff/research_brief_for_agent.md`: trạng thái ở Checkpoint 2, nay đã cũ một phần.
- `src/bevdrive/trackformer/model.py`
- `scripts/cp3_handoff_benchmark.py`, `scripts/cp4_identity_metrics.py`, `scripts/cp5_occlusion_failure_analysis.py`

Các file cấu hình trong `artifacts/` (ví dụ `route_E2.json`) không có trong git; chuỗi tham số chính xác đã được ghi trong các báo cáo. Nếu một file không đọc được, hãy nói rõ và đừng đoán nội dung.

## Việc 1: xác nhận bạn đã hiểu (trả lời trước mọi câu hỏi)

Tóm tắt tối đa khoảng 1 trang:

- (a) luồng dữ liệu từ cảm biến → BEVFusion → tracker → metric;
- (b) C0, C4, E2, H2 khác nhau ở đâu, kèm đường dẫn file/hàm;
- (c) bảng kết quả chính trên val-23 và val-31;
- (d) 3 kết luận mạnh nhất và 3 điểm yếu nhất về phương pháp đánh giá.

## Việc 2: đối chiếu với các paper

Với từng thành phần trong hướng tiếp cận của mình, cho biết **đã có ai làm chưa** và ai làm. Ghi tác giả, năm, hội nghị, và điểm giống / khác so với cách của mình. Các thành phần:

1. tracking-by-detection Kalman + Hungarian trên một detector 3D mạnh, giữ nguyên detector;
2. gate Mahalanobis và hiệu chỉnh hiệp phương sai bằng kiểm định NIS;
3. ghép hai lượt với detection điểm thấp; lost-track / reactivation; báo track khi coasting;
4. tracker riêng theo lớp (định tuyến cấu hình theo lớp);
5. kết hợp chuyển động + embedding nhận dạng học từ BEV (H2) so với tracker query-based (TrackFormer / UniAD-style);
6. benchmark sự kiện chuyển camera / che khuất dựa trên tia LiDAR cho VRU, và phân loại nguyên nhân mất dấu (detector vs tracker vs đám đông);
7. các hướng mình đang cân nhắc:
   - X1: điểm track theo lịch sử (score refinement);
   - X2: chỉ dùng detection điểm thấp để cập nhật track đã có;
   - X4: MHT cho đám đông;
   - X3: cải thiện BEVFusion cho VRU bị che (BEV nhiều frame, fine-tune head).

Gợi ý để **kiểm chứng**. Đây không phải danh sách đã xác thực; hãy tự bổ sung và loại bỏ:

- AB3DMOT (Weng et al., IROS 2020)
- Probabilistic 3D MOT (Chiu et al., 2020)
- CenterPoint tracking (Yin et al., CVPR 2021)
- SimpleTrack (Pang et al., ECCV-W 2022)
- ImmortalTracker (Wang et al., 2021)
- CBMOT score refinement (Benbarka et al., IROS 2021)
- ByteTrack (Zhang et al., ECCV 2022)
- Poly-MOT (Li et al., IROS 2023)
- EagerMOT (Kim et al., ICRA 2021)
- CC-3DT (Fischer et al., CoRL 2022)
- MOTR (Zeng et al., ECCV 2022), MUTR3D (CVPR-W 2022), UniAD (Hu et al., CVPR 2023), PF-Track (Pang et al., CVPR 2023)
- 3DMOTFormer (Ding et al., ICCV 2023)
- MHT (Reid 1979; Kim et al., ICCV 2015)
- Kiểm định nhất quán NIS/NEES (Bar-Shalom et al., *Estimation with Applications to Tracking and Navigation*)

Kết thúc Việc 2 bằng:

- (i) điểm nào trong repo là tiêu chuẩn, đã có người làm;
- (ii) điểm nào có thể là đóng góp mới, hoặc ít người làm, và cần thêm bằng chứng gì để khẳng định;
- (iii) hướng tiếp theo nào có bằng chứng tốt nhất trong tài liệu, phù hợp với ràng buộc phần cứng của mình.

## Quy tắc khi trả lời

- Trả lời bằng **tiếng Việt**, đơn giản; định nghĩa mỗi thuật ngữ ở lần đầu dùng (AMOTA, IDS, IDF1, NIS, gate…).
- Mọi khẳng định về repo phải kèm đường dẫn file. Tách rõ ba loại:
  - **[repo]**: điều có trong repo;
  - **[tài liệu]**: kiến thức từ paper;
  - **[suy đoán]**: phỏng đoán của bạn.
- **Không bịa trích dẫn.** Nếu không chắc một paper tồn tại hoặc nói gì, ghi "chưa chắc, cần kiểm tra". Nếu bạn có công cụ tìm web, hãy dùng nó để xác minh và ghi link.
- **Không so sánh trực tiếp** số của mình với bảng xếp hạng nuScenes. Số của mình đo trên 23–31 scene val, chỉ lớp VRU, với detection của BEVFusion; leaderboard dùng toàn bộ val/test 150 scene, 7 lớp. Nếu muốn so, nói rõ điều kiện khác nhau.
- Nếu thấy lỗi phương pháp, lỗi code hoặc kết luận chưa đủ bằng chứng, hãy nói thẳng.

Khi xong Việc 1 và 2, chờ câu hỏi của mình.
