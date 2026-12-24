# Báo cáo tổng hợp đồ án: TrafficSignalControl-ML

**Tên đề tài:** *Ứng dụng thuật toán Q-Learning trong điều khiển tín hiệu đèn giao thông thích ứng trên môi trường mô phỏng SUMO.*

- **Công nghệ:** Python, SUMO + TraCI (`libsumo` khi chạy không GUI, `traci` khi chạy `--gui`), Matplotlib.
- **Thuật toán chính:** Tabular Q-Learning (`QL`, Off-policy) và mở rộng Tabular SARSA (`SARSA`, On-policy).
- **Thuật toán đối chứng:** Fixed-Time (`FT`), Max-Pressure (`MP`).
- **Bản đồ:** `ingolstadt1` (3 pha xanh: `0, 2, 4`; 1.716 xe) và `cologne1` (8 pha xanh: `0..7`; 2.015 xe).
- **Thời gian mô phỏng:** 3.600 giây/lượt (an toàn pha: chỉ dùng pha xanh bảo vệ `G`, vàng 3s, đỏ tối thiểu 1s và chờ giải tỏa nút tại [SumoEnv._junction_vehicles](src/sumo_env.py#L219)).
- **Kiểm thử tự động:** `pytest` đạt **97/97 test pass**.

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

*(Tất cả lượt trên đều có `teleports = 0`, `collisions = 0`. Lưu ý: giữa bản `30 ep` và `100 ep`, lịch `decay_episodes` cũng tăng từ `25 → 80`, nên mức cải thiện phản ánh cả số episode lẫn thời gian khám phá dài hơn.)*

**Bài học RL rút ra:**
1. **Reward Design & Starvation:** Thêm phạt $-\lambda W_{\max}$ (`queue_wait`) giúp `ingolstadt1` giảm thời gian bỏ đói từ **3.566s → 298s**, `undeparted` từ **532 → 8 xe**, và đạt `queue = 4,91` (thấp hơn FT `6,67`).
2. **Ngụy biện chọn mẫu (Survivorship Bias):** `r1_pd` / `r2_pd` có `Wait(s)` rất thấp (`7,3–10,5s`) chỉ vì `average_waiting_time` chỉ tính trên xe hoàn thành hợp lệ — bỏ qua hàng trăm xe chưa kịp xuất phát (`undeparted`).
3. **Curse of Dimensionality:** Thêm `overdue_phase` làm số state tăng **2,5×** trên `ingolstadt1` (`15 → 37`) và **4,3×** trên `cologne1` (`64 → 279`), làm loãng dữ liệu huấn luyện ở 30 episode.
4. **Cần đủ episode cho reward âm:** Trên bản đồ 8 pha (`cologne1`), `r3_pd` cần nhiều episode hơn (100 ep, `decay=80`) để thoát kẹt lặp 1 pha (`30,3% → 90,1%`, `queue` giảm từ `150,26 → 51,12`, thấp hơn FT `58,15`).

---

## 3. Giai đoạn 2 — Trực quan hóa quá trình học và hội tụ

Sinh bằng [tools/plot_learning.py](tools/plot_learning.py) từ dữ liệu `training.csv`, `episode_XXX/q_table.json` và `episode_XXX/actions.csv`:

| Biểu đồ | `ingolstadt1` (`r3_pd_ep100`) | `cologne1` (`r3_pd_ep100`) |
|---|---|---|
| 1. Average Queue theo Episode | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/01_avg_queue_by_episode.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/01_avg_queue_by_episode.png) |
| 2. Epsilon theo Episode | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/02_epsilon_by_episode.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/02_epsilon_by_episode.png) |
| 3. Mean Q-value theo Episode | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/03_qvalue_by_episode.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/03_qvalue_by_episode.png) |
| 4. Action Distribution (Eval) | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/04_action_distribution.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/04_action_distribution.png) |
| 5. **Q-table Heatmap (Top 12)** | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/05_qtable_heatmap.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/05_qtable_heatmap.png) |
| 6. Maximum No-Green Time | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/06_max_no_green.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/06_max_no_green.png) |
| 7. **Mean Absolute TD Error** | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/07_td_error_by_episode.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/07_td_error_by_episode.png) |
| 8. **Policy Change Rate** | [PNG](experiments/stage2/ingolstadt1_r3_pd_ep100/08_policy_change_rate.png) | [PNG](experiments/stage2/cologne1_r3_pd_ep100/08_policy_change_rate.png) |

**Đánh giá hội tụ thực tế (ep 1–10 so với ep 81–100):**
- **`ingolstadt1`:** Mean `|TD error|` giảm từ `18,83` → `13,23` (ep 100: `10,75`), nhưng **Policy Change Rate** vẫn ở mức **`25,0%`** trong 20 episode cuối (chỉ 1/20 lượt đổi không có state nào đổi action).
- **`cologne1`:** Mean `|TD error|` dao động cao (`82,93` → `93,23`, ep 100: `85,60`) và **Policy Change Rate** ở mức **`28,45%`** (0/20 lượt đứng yên). Điều này chứng minh **chưa đủ bằng chứng hội tụ hoàn toàn ở 100 episode** — giải thích vì sao `ep=50` trên `cologne1` vẫn có thể cao hơn `ep=100`.

### Thí nghiệm kiểm chứng hội tụ (`200` episode + `alpha` decay `0.1 → 0.01` trên `ingolstadt1`)

Cùng cấu hình `exp_seed=7`, reward `queue_wait`, state `phase_demand`, đánh giá `seed=42` (`teleports=0, collisions=0`):

| Cấu hình | Compl% | Valid | Wait (s) | Queue | Undep | Max No-Green (s) | Mean `\|TD error\|` (20 ep cuối / ep cuối) | Policy Change Rate (20 ep cuối / ep cuối) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `100 ep`, `alpha=0.1` cố định (`decay=80`) | **97,4%** | **1.672** | **32,9** | 4,91 | **8** | **298** | `13,23` / `10,75` | `25,00%` (1/20 lượt 0%) / `46,67%` |
| `200 ep`, `alpha: 0.1 → 0.01` (`decay=160`) | 96,4% | 1.655 | 48,2 | **4,87** | 37 | 306 | **`10,78` / `9,46`** | **`22,00%`** (0/20 lượt 0%) / **`13,33%`** |

Biểu đồ hội tụ `200 ep + alpha decay`: [07_td_error_by_episode.png](experiments/stage3/plots_alpha_decay_ep200/07_td_error_by_episode.png), [08_policy_change_rate.png](experiments/stage3/plots_alpha_decay_ep200/08_policy_change_rate.png).

**Nhận xét:** Giảm dần `alpha` và tăng gấp đôi episode giúp `|TD error|` giảm rõ (`13,23 → 10,78`, ep cuối `9,46`) và làm dịu dao động policy ở ep cuối (`46,67% → 13,33%`). Tuy vậy, *Policy Change Rate* trung bình 20 ep cuối vẫn quanh `22%` do 3 nguyên nhân gốc: state nén `phase_demand` không thỏa tính chất Markov tuyệt đối, `sumo_seed` đổi theo từng episode (`seed + episode - 1`), và `epsilon_min = 0.05` vẫn tiếp tục khám phá. Đồng thời, TD error thấp hơn trên state nén không đảm bảo mọi chỉ số đánh giá đều tốt hơn (`Queue` giảm nhẹ `4,91 → 4,87`, nhưng `Wait` tăng `32,9s → 48,2s`).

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

**Kết luận về độ ổn định & chẩn đoán nguyên nhân:**
- **Phân tích nguyên nhân `exp_seed=27` thất bại (`36,5%`):**
  - `exp_seed=7` và `exp_seed=17` đều phủ **45/45** cặp `(state, action)` và tại trạng thái `(0, 2, 0)` (pha 0 đông nhất, pha 2 đang rỗng) đều học đúng việc chuyển sang pha 0 (`Q = [-199.1, -210.1, -210.7]` ở seed 7).
  - Ngược lại, `exp_seed=27` chỉ phủ **45/48** cặp và tại `(0, 2, 0)` học sai thành `Q = [-197.5, -186.2, -203.5]` (**pha 2 thắng pha 0**). Khi chạy greedy, agent tự khóa vào vòng lặp giữ pha 2 **117 lần liên tiếp** (`eval_dist={2: 118, 4: 2}`), bỏ đói hoàn toàn pha 0 và pha 4 (`undeparted = 1.031` xe).
- **Kiểm chứng tái lập `cologne1` (`1.815` vs `1.823` xe):** Hai lần chạy độc lập dùng **cùng file `cologne1_q_table.json` (cùng SHA-256), cùng `seed=42`, cùng `SUMO 1.28.0`** vẫn cho `[(1823, 51.434), (1815, 51.122)]`; điểm tách đầu tiên xảy ra ở quyết định thứ 36 (`t=26408.0`, pha 4). Đây là biến thiên nội tại có thật của mô phỏng SUMO trên `cologne1`.
- **Tổng kết:** `SUMO seed` tạo biến thiên nhỏ (`ingolstadt1` QL: `97,05 ± 1,58%`), còn `exploration_seed` tạo biến thiên rất lớn (`36,5% – 97,4%`, SD `33,52%`) do quỹ đạo khám phá quyết định thứ tự cập nhật bảng Q âm.

---

## 5. So sánh On-policy (SARSA) và Off-policy (Q-Learning)

Cài đặt tại [src/sarsa.py](src/sarsa.py) — dùng chung môi trường, state `phase_demand`, reward `queue_wait` ($\lambda = 0.1$), `100` episode, `decay=80`, `seed=23423`, `exploration_seed=7` và đánh giá công bằng qua [src/evaluate.py](src/evaluate.py) (`seed=42`, `teleports=0`, `collisions=0`).

- **Q-Learning (Off-policy):** $Q(s,a) \leftarrow Q(s,a) + \alpha\big[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big]$
- **SARSA (On-policy):** $Q(s,a) \leftarrow Q(s,a) + \alpha\big[r + \gamma Q(s',a') - Q(s,a)\big]$ (với $a'$ được chọn thực tế theo chính sách $\epsilon$-greedy)

| Bản đồ | Thuật toán | Compl% | Valid | Wait (s) | Queue | Undep | Max No-Green (s) | Phân bố pha |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ingolstadt1` | **FT** | 99,1% | 1.701 | 21,72 | 6,67 | 1 | 69 | Đều |
| `ingolstadt1` | **MP** | 99,1% | 1.701 | 24,38 | 4,64 | 1 | 238 | — |
| `ingolstadt1` | `QL_r3_pd_ep100` | 97,4% | 1.672 | 32,93 | **4,91** | 8 | 298 | `{0:51, 2:32, 4:24}` |
| `ingolstadt1` | **`SARSA_r3_pd_ep100`** | **98,4%** | **1.688** | **30,33** | 5,10 | 8 | **272** | `{0:45, 2:36, 4:25}` |
| `cologne1` | **FT** | 96,9% | 1.952 | 112,32 | 58,15 | 8 | 239 | Đều |
| `cologne1` | **MP** | 98,4% | 1.983 | 38,36 | 19,50 | 5 | 2.281 | — |
| `cologne1` | **`QL_r3_pd_ep100`** | **90,5%** | **1.823** | 117,02 | 51,43 | **81** | **3.140** | Phủ 8/8 pha |
| `cologne1` | `SARSA_r3_pd_ep100` | 78,7% | 1.586 | **105,72** | **49,26** | 370 | 3.600 | Bỏ quên pha 0 |

### Độ ổn định theo `exploration_seed` của SARSA trên `ingolstadt1` (`n=3`: `7, 17, 27`, SUMO `seed=42`)

| `exploration_seed` | Compl% | Valid | Wait (s) | Queue | Undep | Max No-Green (s) |
|---|---:|---:|---:|---:|---:|---:|
| `7*` | 98,4% | 1.688 | 30,3 | 5,10 | 8 | **272** |
| `17` | 91,6% | 1.571 | 24,4 | **4,54** | 98 | 850 |
| `27` | **99,1%** | **1.701** | **23,2** | 4,71 | **1** | 306 |
| **SARSA (TB ± SD)** | **96,35 ± 4,17%** | — | **25,97 ± 3,83** | **4,78 ± 0,29** | — | **476 ± 324** |
| *Đối chiếu QL (TB ± SD)* | *75,08 ± 33,52%* | — | *21,12 ± 17,20* | *8,46 ± 6,48* | — | *1.492 ± 1.831* |

*(Cả 3 lượt evaluate đều có `teleports = 0`, `collisions = 0`. Riêng trong lúc **train** `sarsa_exp_27` ở episode 46/100 với `epsilon=0.459`, `sumo_seed=23468` có ghi nhận 1 va chạm/teleport trong nút giao giữa `h7480c2:1` và xe buýt `50_frequency1.21`; 99 episode train còn lại đều bằng 0.)*

**Nhận xét ngắn:** Trên bản đồ nhỏ 3 pha (`ingolstadt1`), qua kiểm chứng `n=3` `exploration_seed` (`7, 17, 27`), **SARSA ổn định hơn rõ rệt so với Q-Learning** (`96,35 ± 4,17%` vs `75,08 ± 33,52%`, không bị sập ở `exp_seed=27` như QL `36,5%`). Trên bản đồ 8 pha (`cologne1`), Q-Learning (Off-policy) học lạc quan theo `max Q(s', a')` nên phủ đủ cả 8/8 pha và đạt `90,5%`, trong khi SARSA bỏ quên pha 0 (`78,7%`, dù hàng đợi trung bình thấp hơn chút: `49,26` vs `51,43`) — riêng kết quả `cologne1` hiện mới chạy với 1 cặp seed (`exp_seed=7`, `eval seed=42`).

Biểu đồ học SARSA (8 ảnh/bản đồ): `experiments/stage4_sarsa/plots_ingolstadt1/` và `experiments/stage4_sarsa/plots_cologne1/`.

---

## 6. Hạn chế và hướng phát triển

- **Hạn chế của Tabular Q-Learning & SARSA:** Dễ nhạy với `exploration_seed`, mất thông tin chi tiết khi rời rạc hóa state (`phase_demand`), và khó mở rộng khi số pha/làn tăng (**Curse of Dimensionality**).
- **Hướng mở rộng:**
  1. **DQN:** Thay bảng Q bằng mạng nơ-ron để nhận vector hàng đợi & thời gian chờ liên tục mà không bị bùng nổ không gian trạng thái.
  2. **Đa nút giao (`cologne3`):** Nghiên cứu phối hợp nhiều nút giao (Multi-Agent RL).

---

## 7. Dữ liệu thô liên quan

- Kết quả đánh giá chính thức: `results/summary.csv`, `results/<map>/QL_r3_pd_ep100_seed42/`, `results/<map>/SARSA_r3_pd_ep100_seed42/`.
- Thực nghiệm Giai đoạn 1: `experiments/stage1/`.
- Biểu đồ Giai đoạn 2: `experiments/stage2/`.
- Thực nghiệm & CSV Giai đoạn 3: `experiments/stage3/` ([hyperparam_summary.csv](experiments/stage3/hyperparam_summary.csv), [sumo_seeds_summary.csv](experiments/stage3/sumo_seeds_summary.csv), [exploration_seeds_summary.csv](experiments/stage3/exploration_seeds_summary.csv), [convergence_summary.csv](experiments/stage3/convergence_summary.csv), [plots_alpha_decay_ep200/](experiments/stage3/plots_alpha_decay_ep200/)).
- Thực nghiệm & biểu đồ SARSA: `experiments/stage4_sarsa/` ([exploration_seeds_summary.csv](experiments/stage4_sarsa/exploration_seeds_summary.csv)).
