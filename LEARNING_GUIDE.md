# Hướng dẫn đọc code và thuyết trình TrafficSignalControl-ML

Tài liệu này giúp bạn nắm nhanh toàn bộ kiến trúc mã nguồn (`src/`) và trả lời trực tiếp 5 câu hỏi thuyết trình cho cả **FT**, **MP** và **Q-Learning**.

---

## 1. Thứ tự đọc 6 file trong `src/`

1. **[src/sumo_env.py](src/sumo_env.py)** (276 dòng): Môi trường SUMO dùng chung. Đọc `get_state()`, `step()`, `_run_signal()` và phần kiểm tra mạng trong `__init__()`.
2. **[src/ft.py](src/ft.py)** (12 dòng): Baseline Fixed-Time.
3. **[src/mp.py](src/mp.py)** (59 dòng): Baseline Max-Pressure.
4. **[src/q_learning.py](src/q_learning.py)** (351 dòng): Tabular Q-Learning chuẩn (`encode_state`, `choose_action`, `update_q_value`, `train`).
5. **[src/evaluate.py](src/evaluate.py)** (187 dòng): Trình đánh giá công bằng cho cả FT/MP/QL, tự lưu kết quả vào `results/<map>/<name>_seed<seed>/` và cập nhật `results/summary.csv` (`greedy_steps`, `run_evaluation`).
6. **[src/evaluation_metrics.py](src/evaluation_metrics.py)** (254 dòng): Công thức tính metric thống nhất từ XML/CSV và đọc/ghi bảng tổng hợp `results/summary.csv` (`trip_metrics`, `signal_metrics`, `read_metrics`, `upsert_summary`, `read_summary`).

---

## 2. Bản đồ thuyết trình 5 câu hỏi cốt lõi (theo `AGENTS.md`)

| Câu hỏi | Mở file & hàm | Giải thích ngắn gọn |
|---|---|---|
| **1. Input lấy ở đâu?** | [SumoEnv.get_state](src/sumo_env.py#L182) | Đọc `getLastStepHaltingNumber()` trên từng boundary lane `incoming`, `outgoing` và pha xanh hiện tại `phase`. |
| | [build_encoding](src/q_learning.py#L39) & [encode_state](src/q_learning.py#L59) | QL cộng số xe dừng theo từng edge, chia bin bằng `QUEUE_BINS = (0, 4)` và nối ID pha xanh gốc. |
| **2. Action / pha chọn ở đâu?** | **FT:** [fixed_time](src/ft.py#L4) | Xoay vòng tuần tự trong `env.actions` (Cologne1: `0..7`, Ingolstadt1: `0, 2, 4`), không nhìn hàng đợi. |
| | **MP:** [choose_action](src/mp.py#L43) | Chọn pha có `pressure` lớn nhất (hòa thì lấy pha đầu tiên trong `env.actions`). |
| | **QL:** [choose_action](src/q_learning.py#L90) / [greedy_steps](src/evaluate.py#L44) | Khi train dùng `epsilon-greedy` (RNG riêng). Khi evaluate luôn đặt `epsilon=0` và khóa bảng Q. |
| **3. Công thức chính nằm ở đâu?** | **MP:** [calculate_pressures](src/mp.py#L17) | `P(a) = sum w_ij * (q_i - q_j)` cho các movement nhận `G`, với `w_ij = 1 / d_i` tính bằng `Fraction`. |
| | **QL:** [update_q_value](src/q_learning.py#L103) | `target = r` nếu `done=True`, ngược lại `target = r + gamma * max Q(s', a')`; cập nhật `Q[s,a] += alpha * (target - Q[s,a])`. |
| **4. SUMO nhận lệnh ở đâu?** | [SumoEnv.step](src/sumo_env.py#L237) & [_run_signal](src/sumo_env.py#L213) | Nếu đổi pha: đóng xanh bằng vàng 3s → all-red tối thiểu 1s → giữ đỏ tiếp đến khi [_junction_vehicles](src/sumo_env.py#L191) rỗng → mở pha xanh mới 30s. Gọi `setRedYellowGreenState()` và `simulationStep()` từng giây. |
| **5. Reward & kết quả tính ở đâu?** | [SumoEnv.step](src/sumo_env.py#L266-L267) | `reward = -queue_seconds / elapsed` (trung bình âm số xe dừng trên mọi giây trong bước). |
| | [read_metrics](src/evaluation_metrics.py#L150) & [upsert_summary](src/evaluation_metrics.py#L186) | Toàn bộ metric đánh giá (Waiting, Travel, Time Loss, Queue, Throughput, Teleport) tính chung tại `trip_metrics()` và `signal_metrics()`, rồi ghi vào `result.json` và `results/summary.csv`. |

---

## 3. Điểm lưu ý an toàn pha đèn

- Chỉ các pha xanh bảo vệ (`G`) mới là action hợp lệ; mọi đèn nhường đường (`g`, `s`) trong XML gốc đã bị đóng thành `r` tại [SumoEnv.__init__](src/sumo_env.py#L53-L56) và kiểm tra chéo với ma trận xung đột `foes` ở [SumoEnv.__init__](src/sumo_env.py#L103-L112).
- Không bao giờ chuyển thẳng giữa hai pha xanh khác nhau: bắt buộc qua vàng 3s, đỏ tối thiểu 1s và chờ nút trống (kể cả phần đuôi xe dài qua đoạn ra ngắn).
- Tham số `gamma=0.95` giảm giá theo **số lần ra quyết định** (một lần giữ pha dài 30s, một lần đổi pha dài 34s hoặc hơn nếu chờ giải tỏa nút).
