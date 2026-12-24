# Hướng dẫn đọc code và thuyết trình TrafficSignalControl-ML

Tài liệu này giúp bạn nắm nhanh toàn bộ kiến trúc mã nguồn (`src/`, `tools/`) và trả lời trực tiếp 5 câu hỏi thuyết trình cho **FT**, **MP**, **Q-Learning** và **SARSA**. Xem báo cáo kết quả tổng hợp tại [REPORT.md](REPORT.md).

---

## 1. Thứ tự đọc 7 file trong `src/` và 2 công cụ trong `tools/`

1. **[src/sumo_env.py](src/sumo_env.py)** (304 dòng): Môi trường SUMO dùng chung. Đọc `get_state()`, `max_incoming_waiting_time()`, `step()`, `_run_signal()`, `_junction_vehicles()` và kiểm tra xung đột mạng trong `__init__()`.
2. **[src/ft.py](src/ft.py)** (12 dòng): Baseline Fixed-Time.
3. **[src/mp.py](src/mp.py)** (59 dòng): Baseline Max-Pressure.
4. **[src/q_learning.py](src/q_learning.py)** (465 dòng): Tabular Q-Learning (`Off-policy`: `build_encoding`, `encode_state`, `compute_reward`, `choose_action`, `update_q_value`, `train`).
5. **[src/sarsa.py](src/sarsa.py)** (217 dòng): Tabular SARSA (`On-policy`: tái sử dụng môi trường/state/reward của Q-Learning, khác đúng hàm `update_sarsa_value` và cách chọn trước `next_action`).
6. **[src/evaluate.py](src/evaluate.py)** (191 dòng): Trình đánh giá công bằng cho cả FT/MP/QL/SARSA, khóa bảng Q khi evaluate (`epsilon=0`, kiểm tra SHA-256), lưu kết quả vào `results/<map>/<name>_seed<seed>/` và cập nhật `results/summary.csv`.
7. **[src/evaluation_metrics.py](src/evaluation_metrics.py)** (254 dòng): Công thức tính metric thống nhất từ XML/CSV và đọc/ghi `results/summary.csv` (`trip_metrics`, `signal_metrics`, `read_metrics`, `upsert_summary`, `read_summary`).
8. **[tools/plot_comparison.py](tools/plot_comparison.py)** (206 dòng): In bảng so sánh và vẽ 6 chỉ số đánh giá giữa FT, MP, QL và SARSA.
9. **[tools/plot_learning.py](tools/plot_learning.py)** (323 dòng): Vẽ 8 biểu đồ phân tích quá trình học và hội tụ cho cả Q-Learning và SARSA (Average Queue, Epsilon, Mean Q-value, Action Distribution, **Q-table Heatmap**, Maximum No-Green Time, **Mean Absolute TD Error**, **Policy Change Rate**).

---

## 2. Bản đồ thuyết trình 5 câu hỏi cốt lõi (theo `AGENTS.md`)

| Câu hỏi | Mở file & hàm | Giải thích ngắn gọn |
|---|---|---|
| **1. Input lấy ở đâu?** | [SumoEnv.get_state](src/sumo_env.py#L197) | Đọc `getLastStepHaltingNumber()` trên từng boundary lane `incoming`, `outgoing` và pha xanh hiện tại `phase`. |
| | [SumoEnv.max_incoming_waiting_time](src/sumo_env.py#L207) | Đọc `getWaitingTime()` lớn nhất (giây) của xe trên các làn đầu vào để phục vụ Reward 3 (`queue_wait`). |
| | [build_encoding](src/q_learning.py#L52) & [encode_state](src/q_learning.py#L103) | Mặc định đã chốt `phase_demand`: `(top1_phase, current_phase, current_phase_level)` (3 chiều). Hỗ trợ thêm `phase_demand_wait` (4 chiều, nối thêm `overdue_phase` nếu pha khác có xe chờ và `no_green >= overdue_seconds`). |
| **2. Action / pha chọn ở đâu?** | **FT:** [fixed_time](src/ft.py#L4) | Xoay vòng tuần tự trong `env.actions` (Cologne1: `0..7`, Ingolstadt1: `0, 2, 4`), không nhìn hàng đợi. |
| | **MP:** [choose_action](src/mp.py#L43) | Chọn pha có `pressure` lớn nhất (hòa thì lấy pha đầu tiên trong `env.actions`). |
| | **QL:** [choose_action](src/q_learning.py#L158) / [greedy_steps](src/evaluate.py#L44) | Khi train dùng `epsilon-greedy` (RNG khám phá riêng). Khi evaluate luôn đặt `epsilon=0` và khóa bảng Q. |
| **3. Công thức chính nằm ở đâu?** | **MP:** [calculate_pressures](src/mp.py#L17) | `P(a) = sum w_ij * (q_i - q_j)` cho các movement nhận `G`, với `w_ij = 1 / d_i` tính bằng `Fraction`. |
| | **QL Reward:** [compute_reward](src/q_learning.py#L88) | 3 chế độ chọn qua `--reward`: `delta_queue` (`Q_t - Q_{t+1}`), `mean_queue` (`-Q_tb`), **`queue_wait` (`-Q_tb - lambda * W_max`, bản chốt với `lambda=0.1`)**. |
| | **QL Update (Off-policy):** [update_q_value](src/q_learning.py#L171) | `target = r` nếu `done=True`, ngược lại `target = r + gamma * max Q(s', a')`; cập nhật `Q[s,a] += alpha * (target - Q[s,a])`. |
| | **SARSA Update (On-policy):** [update_sarsa_value](src/sarsa.py#L21) | `target = r` nếu `done=True`, ngược lại `target = r + gamma * Q(s', a')` với `a'` được chọn thực tế bằng cùng `epsilon-greedy`. |
| **4. SUMO nhận lệnh ở đâu?** | [SumoEnv.step](src/sumo_env.py#L265) & [_run_signal](src/sumo_env.py#L241) | Nếu đổi pha: vàng 3s → all-red tối thiểu 1s → giữ đỏ tiếp đến khi [_junction_vehicles](src/sumo_env.py#L219) rỗng → xanh mới 30s. Gọi `setRedYellowGreenState()` và `simulationStep()` từng giây. |
| **5. Reward & kết quả tính ở đâu?** | [run_episode](src/q_learning.py#L289) | Gọi `max_incoming_waiting_time()` (khi dùng `queue_wait`), tính `compute_reward()`, cập nhật Q và ghi cột `max_wait`, `reward` vào `actions.csv`. |
| | [read_metrics](src/evaluation_metrics.py#L150) & [upsert_summary](src/evaluation_metrics.py#L185) | Toàn bộ metric đánh giá (Waiting, Travel, Time Loss, Queue, Throughput, Completion, Teleport) tính chung tại `trip_metrics()` và `signal_metrics()`, rồi ghi vào `result.json` và `results/summary.csv`. |

---

## 3. Điểm lưu ý an toàn pha đèn

- Chỉ các pha xanh bảo vệ (`G`) mới là action hợp lệ; mọi đèn nhường đường (`g`, `s`) trong XML gốc đã bị đóng thành `r` tại [SumoEnv.__init__](src/sumo_env.py#L64-L67) và kiểm tra chéo với ma trận xung đột `foes` ở [SumoEnv.__init__](src/sumo_env.py#L114-L123).
- Không bao giờ chuyển thẳng giữa hai pha xanh khác nhau: bắt buộc qua vàng 3s, đỏ tối thiểu 1s và chờ nút trống (kể cả phần đuôi xe dài qua đoạn ra ngắn).
- **Lưu ý thiết kế cần giải thích rõ khi thuyết trình:**
  - `SumoEnv.step()` trả về reward mặc định là `-mean_queue`, nhưng [run_episode](src/q_learning.py#L289) tính lại reward theo cấu hình `--reward` thông qua [compute_reward](src/q_learning.py#L88) (`queue_wait`, `mean_queue`, hoặc `delta_queue`).
  - Tham số `gamma=0.95` giảm giá theo **số lần ra quyết định** (giữ pha dài 30s, đổi pha dài 34s hoặc hơn nếu chờ giải tỏa nút).
  - State `phase_demand` là biểu diễn nén nên **không thỏa tính chất Markov tuyệt đối** (hai tình huống hàng đợi/thời gian chờ khác nhau có thể chung một khóa state).

---

## 4. Chuỗi 4 công thức RL & ví dụ tính tay từ dữ liệu thật

1. **Tổng phần thưởng có giảm giá (Discounted Return):** $G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \cdots$
2. **Hàm giá trị hành động (Action-Value):** $Q^\pi(s,a) = \mathbb{E}_\pi[G_t \mid S_t=s, A_t=a]$
3. **Sai số Temporal Difference (TD Error):** $\delta = r + \gamma \max_{a'} Q(s',a') - Q(s,a)$ (khi `done=True` thì $\delta = r - Q(s,a)$)
4. **Cập nhật Q-Learning (Off-policy):** $Q(s,a) \leftarrow Q(s,a) + \alpha \delta$

**Ví dụ tính tay kiểm chứng trực tiếp** từ `experiments/stage1/train_ingolstadt1_r3_pd_ep100/episode_100/actions.csv` (quyết định đầu tiên):
- `state = (-1, 0, 0)`, `action = 4`, `Q_old = -155.4445`, `reward = -2.5824`, `max Q(s', a') = -171.3029`, `alpha = 0.1`, `gamma = 0.95`.
- $\text{Target} = -2.5824 + 0.95 \times (-171.3029) \approx -165.3202$.
- $Q_{\text{new}} = -155.4445 + 0.1 \times (-165.3202 - (-155.4445)) \approx \mathbf{-156.4321}$ (khớp đúng giá trị lưu trong CSV).

---

## 5. Lệnh demo trực quan bằng `sumo-gui`

```powershell
# Ingolstadt1 — so sánh trực tiếp FT, MP và QL đã chốt (r3_pd_ep100)
.\.venv\Scripts\python.exe src/evaluate.py --algorithm FT --map ingolstadt1 --seed 42 --gui
.\.venv\Scripts\python.exe src/evaluate.py --algorithm MP --map ingolstadt1 --seed 42 --gui
.\.venv\Scripts\python.exe src/evaluate.py --algorithm QL --map ingolstadt1 --seed 42 --name QL_r3_pd_ep100 --model .\experiments\stage1\train_ingolstadt1_r3_pd_ep100\ingolstadt1_q_table.json --gui

# Cologne1 — so sánh trực tiếp FT, MP và QL đã chốt (r3_pd_ep100)
.\.venv\Scripts\python.exe src/evaluate.py --algorithm FT --map cologne1 --seed 42 --gui
.\.venv\Scripts\python.exe src/evaluate.py --algorithm MP --map cologne1 --seed 42 --gui
.\.venv\Scripts\python.exe src/evaluate.py --algorithm QL --map cologne1 --seed 42 --name QL_r3_pd_ep100 --model .\experiments\stage1\train_cologne1_r3_pd_ep100\cologne1_q_table.json --gui
```
