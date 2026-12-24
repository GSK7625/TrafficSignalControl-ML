# Báo cáo tổng hợp đồ án: TrafficSignalControl-ML

**Tên đề tài:** *Ứng dụng thuật toán Q-Learning trong điều khiển tín hiệu đèn giao thông thích ứng trên môi trường mô phỏng SUMO.*

- **Công nghệ:** Python, SUMO + TraCI (`libsumo` khi chạy không GUI, `traci` khi chạy `--gui`), Matplotlib.
- **Thuật toán chính:** Tabular Q-Learning (`QL`).
- **Thuật toán đối chứng:** Fixed-Time (`FT`), Max-Pressure (`MP`).
- **Bản đồ:** `ingolstadt1` (3 pha xanh: `0, 2, 4`; 1.716 xe) và `cologne1` (8 pha xanh: `0..7`; 2.015 xe).
- **Thời gian mô phỏng:** 3.600 giây/lượt (an toàn pha: chỉ dùng pha xanh bảo vệ `G`, vàng 3s, đỏ tối thiểu 1s và chờ giải tỏa nút tại [SumoEnv._junction_vehicles](src/sumo_env.py#L219)).
- **Kiểm thử tự động:** `pytest` đạt **93/93 test pass**.

---

## 1. Mô hình hóa bài toán thành MDP

| Thành phần | Thiết kế trong code |
|---|---|
| **State (`phase_demand`, chốt)** | `(top1_phase, current_phase, current_phase_level)` — pha có hàng đợi lớn nhất, pha xanh hiện tại, và mức hàng đợi tương đối của pha hiện tại (`0`: rỗng, `1`: dưới một nửa max, `2`: từ một nửa max trở lên). Cài đặt tại [encode_state](src/q_learning.py#L103). |
| **State (`phase_demand_wait`, thử nghiệm)** | Thêm chiều thứ 4 `overdue_phase` (pha khác có xe chờ và không được xanh $\ge 120$ giây, hoặc `-1`). |
| **Action** | Chỉ các pha xanh bảo vệ hợp lệ (`ingolstadt1`: `(0, 2, 4)`; `cologne1`: `(0..7)`). Không coi vàng/đỏ là action. |
| **Reward (3 chế độ tại [compute_reward](src/q_learning.py#L88))** | • **Reward 1 (`delta_queue`):** $r = Q_t - Q_{t+1}$<br>• **Reward 2 (`mean_queue`):** $r = -\overline{Q}$<br>• **Reward 3 (`queue_wait`, chốt):** $r = -\overline{Q} - \lambda W_{\max}$ với $\lambda = 0.1$, trong đó $W_{\max}$ là thời gian chờ liên tục lớn nhất trên làn đầu vào ([max_incoming_waiting_time](src/sumo_env.py#L207)). |
| **Cập nhật Bellman ([update_q_value](src/q_learning.py#L171))** | `Q[s,a] += alpha * (target - Q[s,a])`; với `done=True` thì `target = r`, ngược lại `target = r + gamma * max_a' Q[s',a']`. |
| **Khám phá & Đánh giá** | Khi train dùng `epsilon-greedy` giảm tuyến tính (RNG riêng). Khi evaluate khóa bảng Q, `epsilon=0`, kiểm tra SHA-256 file model tại [src/evaluate.py](src/evaluate.py). |

---

## 2. Giai đoạn 1 — Cải thiện State và Reward (gỡ lỗi bỏ đói pha)

**Vấn đề ban đầu:** Trên `ingolstadt1`, các mô hình `QL` cũ bỏ đói pha 4 tới **2.932–3.600 giây** (`completion` chỉ ~51%–72%, `undeparted` tới 424–772 xe).

### A. Sàng lọc 4 biến thể (30 episode, `decay=25`, đánh giá `seed=42`)

#### `ingolstadt1`
| Mô hình | Reward / State | Compl% | Valid | Wait (s) | Queue | Undep | Q States | Max No-Green (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **FT** | — | 99,1% | 1.701 | 21,7 | 6,67 | 1 | — | 69 |
| **MP** | — | 99,1% | 1.701 | 24,4 | 4,64 | 1 | — | 238 |
| `r1_pd` | `delta_queue` + `pd` | 66,3% | 1.137 | 10,5 | 3,92 | 534 | 15 | 2.932 |
| `r2_pd` | `mean_queue` + `pd` | 66,5% | 1.141 | 7,3 | 4,08 | 532 | 14 | 3.566 |
| **`r3_pd`** | **`queue_wait` + `pd`** | **94,3%** | **1.618** | **60,2** | **21,62** | **51** | **15** | **522** |
| `r3_pdw` | `queue_wait` + `pdw` | 41,3% | 709 | 5,5 | 62,29 | 927 | 37 | 3.430 |

#### `cologne1`
| Mô hình | Reward / State | Compl% | Valid | Wait (s) | Queue | Undep | Q States | Max No-Green (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **FT** | — | 96,9% | 1.952 | 112,3 | 58,15 | 8 | — | 239 |
| **MP** | — | 98,4% | 1.983 | 38,4 | 19,50 | 5 | — | 2.281 |
| `r1_pd` | `delta_queue` + `pd` | 84,5% | 1.703 | 36,9 | 25,01 | 222 | 61 | 3.600 |
| `r2_pd` | `mean_queue` + `pd` | 19,4% | 390 | 10,3 | 145,51 | 1.455 | 65 | 3.600 |
| `r3_pd` | `queue_wait` + `pd` | 30,3% | 611 | 7,0 | 150,26 | 1.179 | 64 | 3.600 |
| `r3_pdw` | `queue_wait` + `pdw` | 23,7% | 477 | 36,2 | 145,81 | 1.368 | 279 | 3.600 |

### B. Mở rộng `r3_pd` lên 100 episode (`decay=80`, bản chốt cho cả 2 bản đồ)

| Bản đồ | Mô hình | Compl% | Valid | Wait (s) | Travel (s) | Loss (s) | Queue | Undep | Max No-Green (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ingolstadt1` | `r3_pd` (30 ep) | 94,3% | 1.618 | 60,2 | 90,0 | 69,8 | 21,62 | 51 | 522 |
| `ingolstadt1` | **`r3_pd_ep100`** | **97,4%** | **1.672** | **32,9** | **66,0** | **45,3** | **4,91** | **8** | **298** |
| `cologne1` | `r3_pd` (30 ep) | 30,3% | 611 | 7,0 | 29,5 | 11,3 | 150,26 | 1.179 | 3.600 |
| `cologne1` | **`r3_pd_ep100`** | **90,1%** | **1.815** | **114,8** | **152,8** | **130,2** | **51,12** | **87** | **3.140** |

*(Tất cả lượt trên đều có `teleports = 0`, `collisions = 0`.)*

**Bài học RL rút ra:**
1. **Reward Design & Starvation:** Thêm phạt $-\lambda W_{\max}$ (`queue_wait`) giúp `ingolstadt1` giảm thời gian bỏ đói từ **3.566s → 298s**, `undeparted` từ **532 → 8 xe**, và đạt `queue = 4,91` (thấp hơn FT `6,67`).
2. **Ngụy biện chọn mẫu (Survivorship Bias):** `r1_pd` / `r2_pd` có `Wait(s)` rất thấp (`7,3–10,5s`) chỉ vì `average_waiting_time` chỉ tính trên xe hoàn thành hợp lệ — bỏ qua hàng trăm xe chưa kịp xuất phát (`undeparted`).
3. **Curse of Dimensionality:** Thêm `overdue_phase` làm số state tăng **2,5×** trên `ingolstadt1` (`15 → 37`) và **4,3×** trên `cologne1` (`64 → 279`), làm loãng dữ liệu huấn luyện ở 30 episode.
4. **Cần đủ episode cho reward âm:** Trên bản đồ 8 pha (`cologne1`), `r3_pd` cần nhiều episode hơn (100 ep, `decay=80`) để thoát kẹt lặp 1 pha (`30,3% → 90,1%`, `queue` giảm từ `150,26 → 51,12`, thấp hơn FT `58,15`).

---

## 3. Giai đoạn 2 — Trực quan hóa quá trình học

Sinh bằng [tools/plot_learning.py](tools/plot_learning.py) từ dữ liệu `training.csv`, `episode_XXX/q_table.json` và `actions.csv`:

| Biểu đồ | `ingolstadt1` (`r3_pd_ep100`) | `cologne1` (`r3_pd_ep100`) |
|---|---|---|
| 1. Average Queue theo Episode | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/01_avg_queue_by_episode.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/01_avg_queue_by_episode.png) |
| 2. Epsilon theo Episode | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/02_epsilon_by_episode.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/02_epsilon_by_episode.png) |
| 3. Mean Q-value theo Episode | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/03_qvalue_by_episode.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/03_qvalue_by_episode.png) |
| 4. Action Distribution (Eval) | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/04_action_distribution.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/04_action_distribution.png) |
| 5. **Q-table Heatmap (Top 12)** | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/05_qtable_heatmap.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/05_qtable_heatmap.png) |
| 6. Maximum No-Green Time | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/06_max_no_green.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/06_max_no_green.png) |

**Cách đọc Q-table Heatmap khi thuyết trình:** Mỗi hàng là một trạng thái `(top1_phase, current_phase, current_phase_level)` kèm số lần ghé thăm `(n=...)`; mỗi cột là một pha xanh. Ô có giá trị cao nhất được in đậm và gắn dấu `*` — chính là pha mà agent tham lam (`epsilon=0`) sẽ chọn khi gặp trạng thái đó.

---

## 4. Giai đoạn 3 — Thực nghiệm siêu tham số và Độ ổn định nhiều seed

Biểu đồ tổng hợp 4 trục tham số: [stage3_hyperparams_ingolstadt1.png](experiments/stage3/stage3_hyperparams_ingolstadt1.png).

### A. Ảnh hưởng của từng siêu tham số (100 ep, đánh giá `seed=42`, dấu `*` là bản gốc)

| Trục thí nghiệm | Giá trị | Compl% | Valid | Wait (s) | Queue | Undep | Max No-Green (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Số episode (`ingolstadt1`)** | `ep=10` / `ep=30` / `ep=50` / **`ep=100*`** | 65,0% / 66,3% / 65,0% / **97,4%** | 1.116 / 1.138 / 1.116 / **1.672** | 8,3 / 13,0 / 8,3 / **32,9** | 4,42 / 4,72 / 4,42 / **4,91** | 553 / 533 / 553 / **8** | 3.566 / 2.936 / 3.566 / **298** |
| **Số episode (`cologne1`)** | `ep=10` / `ep=30` / **`ep=50`** / `ep=100*` | 33,3% / 79,3% / **96,4%** / 90,5% | 670 / 1.597 / **1.943** / 1.823 | 22,9 / 93,1 / **67,6** / 117,0 | 61,54 / 55,00 / **34,47** / 51,43 | 1.225 / 319 / **12** / 81 | 3.600 / 2.398 / 3.600 / 3.140 |
| **Learning rate (`alpha`)** | `0.01` / **`0.1*`** / `0.5` | 53,7% / **97,4%** / **98,1%** | 921 / **1.672** / **1.683** | 1,6 / 32,9 / **21,7** | 17,30 / **4,91** / 7,06 | 732 / 8 / **2** | 3.600 / 298 / **136** |
| **Discount (`gamma`)** | `0.5` / `0.85` / **`0.95*`** / `0.99` | 97,1% / 97,1% / **97,4%** / 66,0% | 1.666 / 1.666 / **1.672** / 1.133 | 23,8 / 23,8 / 32,9 / 10,7 | **4,63** / **4,63** / 4,91 / 4,56 | 18 / 18 / **8** / 537 | **239** / **239** / 298 / 3.060 |
| **Epsilon decay** | **`20`** / `50` / `80*` | **98,9%** / 94,3% / 97,4% | **1.697** / 1.619 / 1.672 | **21,5** / 35,0 / 32,9 | 5,40 / 5,29 / **4,91** | **1** / 49 / 8 | **272** / 516 / 298 |

### B. Độ ổn định theo **SUMO seed** (5 seed: `42..46`, cố định model `exp_seed=7`)

| Bản đồ | Thuật toán | Compl% (TB ± SD) | Wait (s) (TB ± SD) | Queue (TB ± SD) | MaxGap (min..max s) |
|---|---|---:|---:|---:|---:|
| `ingolstadt1` | **FT** | 98,86 ± 0,28% | 22,28 ± 0,41 | 6,71 ± 0,06 | 68..69 |
| `ingolstadt1` | **MP** | 97,58 ± 0,90% | 27,77 ± 3,16 | 4,55 ± 0,28 | 238..574 |
| `ingolstadt1` | **QL (`r3_pd`)** | **97,05 ± 1,58%** | 31,49 ± 11,39 | **4,89 ± 0,24** | 234..834 |
| `cologne1` | **FT** | 96,77 ± 0,21% | 110,05 ± 1,39 | 57,00 ± 0,73 | 239..242 |
| `cologne1` | **MP** | 98,28 ± 0,10% | 43,03 ± 5,26 | 20,59 ± 1,09 | 2.281..3.600 |
| `cologne1` | **QL (`r3_pd`)** | **86,29 ± 7,15%** | 103,03 ± 11,43 | **50,10 ± 11,56** | 2.198..3.208 |

### C. Độ ổn định theo **Exploration seed** (`ingolstadt1`, n=3: `7, 17, 27`, SUMO `seed=42`)

| `exploration_seed` | Compl% | Valid | Wait (s) | Queue | Undep | Max No-Green (s) |
|---|---:|---:|---:|---:|---:|---:|
| `7*` | 97,4% | 1.672 | 32,9 | 4,91 | 8 | 298 |
| `17` | 91,3% | 1.566 | 29,1 | 4,54 | 107 | 578 |
| `27` | 36,5% | 627 | 1,4 | 15,94 | 1.031 | 3.600 |
| **TB ± SD** | **75,08 ± 33,52%** | — | **21,12 ± 17,20** | **8,46 ± 6,48** | — | **1.492 ± 1.831** |

**Kết luận về độ ổn định:**
- **SUMO seed** tạo biến thiên thật ở cả hai bản đồ nhưng ở mức nhỏ (trên `ingolstadt1`, QL đạt `97,05 ± 1,58%`). Ngoài ra, trên `cologne1` cùng model và `seed=42` vẫn có dao động nhẹ nội tại của SUMO (`1.815` vs `1.823` xe).
- **Exploration seed** tạo biến thiên **rất lớn** (`36,5% – 97,4%`, SD `33,52%`) — khẳng định kết quả tốt phụ thuộc mạnh vào quỹ đạo khám phá khi học, chứ không thể kết luận chỉ từ 1 lần train duy nhất.

---

## 5. Hạn chế và hướng phát triển

- **Hạn chế của Tabular Q-Learning:** Dễ nhạy với `exploration_seed`, mất thông tin chi tiết khi rời rạc hóa state (`phase_demand`), và khó mở rộng khi số pha/làn tăng (**Curse of Dimensionality**).
- **Hướng mở rộng:**
  1. **SARSA (On-policy):** Đổi công thức cập nhật từ `max Q(s', a')` sang `Q(s', a')` (hành động thực tế chọn ở bước sau) để so sánh trực tiếp Off-policy vs On-policy.
  2. **DQN:** Thay bảng Q bằng mạng nơ-ron để nhận vector hàng đợi & thời gian chờ liên tục mà không bị bùng nổ không gian trạng thái.
  3. **Đa nút giao (`cologne3`):** Nghiên cứu phối hợp nhiều nút giao (Multi-Agent RL).

---

## 6. Dữ liệu thô liên quan

- Kết quả đánh giá chính thức: `results/summary.csv` và `results/<map>/QL_r3_pd_ep100_seed42/`.
- Thực nghiệm Giai đoạn 1: `experiments/stage1/`.
- Biểu đồ Giai đoạn 2: `experiments/stage2/`.
- Thực nghiệm & CSV Giai đoạn 3: `experiments/stage3/` ([hyperparam_summary.csv](experiments/stage3/hyperparam_summary.csv), [sumo_seeds_summary.csv](experiments/stage3/sumo_seeds_summary.csv), [exploration_seeds_summary.csv](experiments/stage3/exploration_seeds_summary.csv)).
