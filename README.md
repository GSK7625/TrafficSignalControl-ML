# TrafficSignalControl-ML

Dự án học Python, SUMO và TraCI qua bài toán điều khiển đèn giao thông một nút giao trên `cologne1` (8 pha xanh) và `ingolstadt1` (3 pha xanh).

Các thuật toán đối chứng và học tăng cường:
- **Fixed-Time (`FT`)**: Xoay vòng tuần tự các pha xanh hợp lệ, mỗi pha 30 giây.
- **Max-Pressure (`MP`)**: Chọn pha có tổng chênh lệch hàng đợi `(vào - ra)` lớn nhất.
- **Tabular Q-Learning (`QL`)**: Học bảng Q Off-policy qua tương tác với SUMO.
- **Tabular SARSA (`SARSA`)**: Học bảng Q On-policy dùng chung môi trường/state/reward để so sánh với Q-Learning.

---

## 1. Cài đặt và kiểm tra

Yêu cầu: Python 3.11 và SUMO (`sumo.exe`, `sumo-gui.exe` có trong `PATH`).

```powershell
# Tạo môi trường (nếu chưa có .venv)
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Chạy toàn bộ bộ test
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider

# Mở giao diện desktop Tkinter để chạy đánh giá, huấn luyện và xem biểu đồ
.\.venv\Scripts\python.exe tools/gui.py
```

---

## 2. Chạy đánh giá và tự động lưu kết quả vào `results/`

Mọi lượt đánh giá đều dùng chung [src/evaluate.py](src/evaluate.py) để bảo đảm cùng bản đồ, nhu cầu xe, chuyển pha an toàn và cách đo metric.

Mặc định khi chạy qua CLI:
- Kết quả chi tiết được lưu vào `results/<map>/<name>_seed<seed>/` (với `--name` mặc định bằng `--algorithm`).
- Bảng tổng hợp `results/summary.csv` được tự động cập nhật.
- **Lưu ý:** chạy lại cùng `(map, name, seed)` sẽ **ghi đè** kết quả cũ của khóa đó. Khi thử nghiệm biến thể/cải tiến mới, đặt tên riêng bằng `--name` để giữ cả bản cũ lẫn bản mới.

```powershell
# Đánh giá FT và MP trên cologne1 (tự lưu vào results/cologne1/FT_seed42 và MP_seed42)
.\.venv\Scripts\python.exe src/evaluate.py --algorithm FT --map cologne1 --seed 42
.\.venv\Scripts\python.exe src/evaluate.py --algorithm MP --map cologne1 --seed 42

# Thêm --gui để mở giao diện sumo-gui xem trực tiếp xe và đèn tín hiệu
.\.venv\Scripts\python.exe src/evaluate.py --algorithm MP --map cologne1 --seed 42 --gui
```

---

## 3. Huấn luyện Q-Learning và so sánh kết quả

Train bằng [src/q_learning.py](src/q_learning.py), sau đó đánh giá bằng [src/evaluate.py](src/evaluate.py) (nên đặt `--name` theo biến thể/cải tiến nếu có nhiều model):

```powershell
# Train Q-Learning đã chốt (Reward 3 queue_wait, state phase_demand, 100 episode)
.\.venv\Scripts\python.exe src/q_learning.py ingolstadt1 --episodes 100 --decay-episodes 80 --reward queue_wait --wait-weight 0.1 --state phase_demand --output .\experiments\train_ql_i1

# Tùy chọn khác: --reward {delta_queue,mean_queue,queue_wait} --state {phase_demand,phase_demand_wait}

# Đánh giá model vừa train (tự lưu vào results/ingolstadt1/QL_r3_pd_ep100_seed42 và cập nhật results/summary.csv)
.\.venv\Scripts\python.exe src/evaluate.py --algorithm QL --map ingolstadt1 --seed 42 --name QL_r3_pd_ep100 --model .\experiments\train_ql_i1\ingolstadt1_q_table.json

# Train và đánh giá SARSA (On-policy) với cùng cấu hình để so sánh với Q-Learning
.\.venv\Scripts\python.exe src/sarsa.py ingolstadt1 --episodes 100 --decay-episodes 80 --reward queue_wait --wait-weight 0.1 --state phase_demand --output .\experiments\train_sarsa_i1
.\.venv\Scripts\python.exe src/evaluate.py --algorithm SARSA --map ingolstadt1 --seed 42 --name SARSA_r3_pd_ep100 --model .\experiments\train_sarsa_i1\ingolstadt1_q_table.json
```

So sánh tất cả các lần đã lưu trong `results/summary.csv` và vẽ 6 biểu đồ phân tích quá trình học:

```powershell
# Vẽ 6 biểu đồ quá trình học (Queue, Epsilon, Q-value, Action Distribution, Q-table Heatmap, Max No-Green)
.\.venv\Scripts\python.exe tools/plot_learning.py --train-dir .\experiments\train_ql_i1 --eval-dir .\results\ingolstadt1\QL_r3_pd_ep100_seed42 --output-dir .\experiments\plots_ql_i1

# Vẽ đường cong học nhanh từ training.csv
.\.venv\Scripts\python.exe tools/plot_comparison.py train .\experiments\train_ql_i1\training.csv --output .\experiments\train_curve.png

# So sánh mọi thuật toán/biến thể đã lưu trên cologne1 (seed 42)
.\.venv\Scripts\python.exe tools/plot_comparison.py compare --map cologne1 --seed 42 --output .\results\cologne1_compare_seed42.png

# Hoặc chỉ in bảng và lọc một số tên cụ thể
.\.venv\Scripts\python.exe tools/plot_comparison.py compare --map cologne1 --seed 42 --names FT MP QL_r3_pd_ep100
```

---

## 4. Cách đọc metric trong `result.json` và `results/summary.csv`

| Chỉ số | Ý nghĩa và phạm vi tính |
|---|---|
| `completion_rate`, `throughput` | Tỷ lệ và tốc độ (xe/giờ) xe **hoàn thành hợp lệ** (đến đích trong giờ mô phỏng, không bị xóa, chưa từng teleport). |
| `average_waiting_time`, `average_travel_time`, `average_time_loss` | Giây/xe tính **chỉ trên nhóm xe hoàn thành hợp lệ** (không gán `0` cho xe chưa xong; bằng `null`/ô trống nếu không có xe nào xong). |
| `average_queue_length` | Số xe dừng trung bình theo từng giây trên toàn bộ các làn vào được đo (tính cả lúc vàng và đỏ). |
| `teleports`, `collisions` | Số lần SUMO kích hoạt teleport / va chạm ghi nhận qua TraCI và `statistics.xml`. |
| `unfinished`, `undeparted` | Số xe đã vào mạng nhưng chưa đến đích, và số xe chưa kịp xuất phát. |

Xem tiếp [LEARNING_GUIDE.md](LEARNING_GUIDE.md) để đọc code theo luồng thuyết trình và [REPORT.md](REPORT.md) để xem báo cáo thực nghiệm Giai đoạn 1–3. Toàn bộ lịch sử và dữ liệu thô Stage 1–8 cũ vẫn được giữ tại Git tag `archive/full-history`.
