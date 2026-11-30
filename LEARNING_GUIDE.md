# Hướng dẫn đọc code và thuyết trình TrafficSignalControl-ML

Tài liệu này giúp bạn nắm nhanh toàn bộ kiến trúc mã nguồn (`src/`) và trả lời trực tiếp 5 câu hỏi thuyết trình cho cả **FT**, **MP** và **Q-Learning**.

---

## 1. Thứ tự đọc 6 file trong `src/`

1. **[src/sumo_env.py](src/sumo_env.py)** (274 dòng): Môi trường SUMO dùng chung. Đọc `get_state()`, `step()`, `_run_signal()` và phần kiểm tra mạng trong `__init__()`.
2. **[src/ft.py](src/ft.py)** (12 dòng): Baseline Fixed-Time.
3. **[src/mp.py](src/mp.py)** (59 dòng): Baseline Max-Pressure.
4. **[src/q_learning.py](src/q_learning.py)** (484 dòng): Tabular Q-Learning + 3 trục cải tiến khi train (`encode_state`, `choose_action`, `update_q_value`, `train`).
5. **[src/evaluate.py](src/evaluate.py)** (194 dòng): Trình đánh giá công bằng cho cả FT/MP/QL + tùy chọn `--guard-seconds` (`greedy_steps`, `run_evaluation`).
6. **[src/evaluation_metrics.py](src/evaluation_metrics.py)** (164 dòng): Công thức tính metric thống nhất từ XML và CSV (`trip_metrics`, `signal_metrics`, `read_metrics`).

---

## 2. Bản đồ thuyết trình 5 câu hỏi cốt lõi (theo `AGENTS.md`)

| Câu hỏi | Mở file & hàm | Giải thích ngắn gọn |
|---|---|---|
| **1. Input lấy ở đâu?** | [SumoEnv.get_state](src/sumo_env.py#L179) | Đọc `getLastStepHaltingNumber()` trên từng boundary lane `incoming`, `outgoing` và pha xanh hiện tại `phase`. |
| | [build_encoding](src/q_learning.py#L71) & [encode_state](src/q_learning.py#L132) | QL cộng số xe dừng theo từng edge, chia bin bằng `queue_bins`, nối ID pha gốc (và mã `overdue_edge` nếu bật `--overdue-state`). |
| **2. Action / pha chọn ở đâu?** | **FT:** [fixed_time](src/ft.py#L4) | Xoay vòng tuần tự trong `env.actions` (Cologne1: `0..7`, Ingolstadt1: `0, 2, 4`), không nhìn hàng đợi. |
| | **MP:** [choose_action](src/mp.py#L43) | Chọn pha có `pressure` lớn nhất (hòa thì lấy pha đầu tiên trong `env.actions`). |
| | **QL:** [choose_action](src/q_learning.py#L168) / [greedy_steps](src/evaluate.py#L31) | Khi train dùng `epsilon-greedy` (RNG riêng). Khi evaluate luôn đặt `epsilon=0` và khóa bảng Q. |
| **3. Công thức chính nằm ở đâu?** | **MP:** [calculate_pressures](src/mp.py#L17) | `P(a) = sum w_ij * (q_i - q_j)` cho các movement nhận `G`, với `w_ij = 1 / d_i` tính bằng `Fraction`. |
| | **QL:** [update_q_value](src/q_learning.py#L185) | `target = r` nếu `done=True`, ngược lại `target = r + gamma * max Q(s', a')`; cập nhật `Q[s,a] += alpha * (target - Q[s,a])`. |
| **4. SUMO nhận lệnh ở đâu?** | [SumoEnv.step](src/sumo_env.py#L235) & [_run_signal](src/sumo_env.py#L211) | Nếu đổi pha: đóng xanh bằng vàng (8s Cologne1 / 6s Ingolstadt1) → all-red tối thiểu 2s → giữ đỏ tiếp đến khi [_junction_vehicles](src/sumo_env.py#L189) rỗng → mở pha xanh mới 30s. Gọi `setRedYellowGreenState()` và `simulationStep()` từng giây. |
| **5. Reward & kết quả tính ở đâu?** | [SumoEnv.step](src/sumo_env.py#L264-L265) | `reward = -queue_seconds / elapsed` (trung bình âm số xe dừng trên mọi giây trong bước). |
| | [reward_components](src/q_learning.py#L46) & [read_metrics](src/evaluation_metrics.py#L132) | QL có thể cộng thêm phạt starvation; toàn bộ metric đánh giá (Waiting, Travel, Time Loss, Queue, Throughput, Teleport) tính chung tại `trip_metrics()` và `signal_metrics()`. |

---

## 3. Bốn trục cải tiến Q-Learning để thực nghiệm và hiểu bản chất

| Trục RL | Tham số / Code liên quan | Bản chất cần hiểu |
|---|---|---|
| **1. Biểu diễn State** | `--queue-bins` (`0 4` vs `0 4 14`), `--overdue-state`, [EdgeDemand](src/q_learning.py#L99) | **Đánh đổi giữa *State Aliasing* và *Độ thưa bảng Q*:** State thô quá (`0 4`) gộp chung kẹt nhẹ với kẹt nặng; state chi tiết quá làm bảng Q phình to và khó phủ đủ trong 15 episode. Thêm `overdue_edge` bổ sung thông tin thời gian chờ đúng chỗ giúp phá vòng lặp kẹt một pha. |
| **2. Hàm thưởng (Reward)** | `--starvation-lambda`, [reward_components](src/q_learning.py#L46) | **Reward shaping:** Reward gốc `-mean_queue` chỉ phạt tổng hàng đợi hiện tại nên dễ bỏ đói nhánh ít xe. Cộng phạt tuổi chờ `>= 300 s` đổi thang giá trị Q, nhưng cần đủ trọng số và số lần cập nhật mới đổi được thứ tự hành động tối ưu. |
| **3. Khám phá & Khởi tạo** | `--exploration-strategy`, `--initial-q`, [episode_epsilon](src/q_learning.py#L57) | **Exploration–Exploitation & Optimistic Init:** Vì reward luôn `<= 0`, đặt `initial_q=0.0` khiến các cặp chưa thử có vẻ "tốt hơn" các cặp đã học (`Q < 0`). `untried-first` ép thử mọi pha khi khám phá, có thể làm loãng kinh nghiệm khi ngân sách ngắn. |
| **4. Ràng buộc lai khi đánh giá** | `--guard-seconds` trong [greedy_steps](src/evaluate.py#L31) | **RL thuần vs Hybrid Rule:** Guard ép chọn pha phục vụ edge quá hạn 300s tại lúc evaluate. Điều này giúp thấy rõ ranh giới giữa hành vi tự học của agent và luật bảo vệ gắn thêm bên ngoài. |

---

## 4. Điểm lưu ý an toàn pha đèn

- Chỉ các pha xanh bảo vệ (`G`) mới là action hợp lệ; mọi đèn nhường đường (`g`, `s`) trong XML gốc đã bị đóng thành `r` tại [SumoEnv.__init__](src/sumo_env.py#L52-L55) và kiểm tra chéo với ma trận xung đột `foes` ở [SumoEnv.__init__](src/sumo_env.py#L102-L111).
- Không bao giờ chuyển thẳng giữa hai pha xanh khác nhau: bắt buộc qua vàng, đỏ tối thiểu 2s và chờ nút trống (kể cả phần đuôi xe dài qua đoạn ra ngắn).
- Tham số `gamma=0.95` giảm giá theo **số lần ra quyết định** (một lần giữ pha dài 30s, một lần đổi pha dài 38–40s hoặc hơn nếu chờ giải tỏa nút).
