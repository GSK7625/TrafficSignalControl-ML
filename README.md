# TrafficSignalControl-ML

Dự án học Python, SUMO và TraCI qua bài toán điều khiển đèn giao thông một nút giao trên `cologne1` (8 pha xanh) và `ingolstadt1` (3 pha xanh).

Các thuật toán đối chứng và học tăng cường:
- **Fixed-Time (`FT`)**: Xoay vòng tuần tự các pha xanh hợp lệ, mỗi pha 30 giây.
- **Max-Pressure (`MP`)**: Chọn pha có tổng chênh lệch hàng đợi `(vào - ra)` lớn nhất.
- **Tabular Q-Learning (`QL`)**: Học bảng Q qua tương tác với SUMO, kèm **4 trục cải tiến** để tìm hiểu bản chất RL (State, Reward, Exploration/Init, Guard).

---

## 1. Cài đặt và kiểm tra

Yêu cầu: Python 3.11 và SUMO (`sumo.exe`, `sumo-gui.exe` có trong `PATH`).

```powershell
# Tạo môi trường (nếu chưa có .venv)
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Chạy toàn bộ bộ test
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
```

---

## 2. Chạy FT, MP và xem trực quan bằng `--gui`

Mọi lượt đánh giá đều dùng chung [src/evaluate.py](src/evaluate.py) để bảo đảm cùng bản đồ, nhu cầu xe, chuyển pha an toàn và cách đo metric. Thư mục đầu ra phải là thư mục mới (ví dụ dưới `.\experiments\`).

```powershell
# Đánh giá FT và MP trên cologne1 (hoặc đổi sang ingolstadt1)
.\.venv\Scripts\python.exe src/evaluate.py --algorithm FT --map cologne1 --seed 42 --output .\experiments\ft_c1
.\.venv\Scripts\python.exe src/evaluate.py --algorithm MP --map cologne1 --seed 42 --output .\experiments\mp_c1

# Thêm --gui để mở giao diện sumo-gui xem trực tiếp xe và đèn tín hiệu
.\.venv\Scripts\python.exe src/evaluate.py --algorithm MP --map cologne1 --seed 42 --gui --output .\experiments\mp_c1_gui
```

---

## 3. Tự huấn luyện và thử nghiệm 4 trục cải tiến Q-Learning

Train bằng [src/q_learning.py](src/q_learning.py), sau đó đánh giá bằng [src/evaluate.py](src/evaluate.py):

```powershell
# Train QL-Original (15 episode, seed mặc định 23423, exploration_seed 7)
.\.venv\Scripts\python.exe src/q_learning.py cologne1 --episodes 15 --output .\experiments\train_orig

# Đánh giá model vừa train
.\.venv\Scripts\python.exe src/evaluate.py --algorithm QL --map cologne1 --seed 42 --model .\experiments\train_orig\cologne1_q_table.json --output .\experiments\ql_orig
```

Các cờ thử nghiệm cải tiến theo 4 trục bản chất RL:

```powershell
# Trục 1 — State: thêm hướng chờ xanh lâu nhất >= 300s (trên cologne1) hoặc đổi độ mịn queue
.\.venv\Scripts\python.exe src/q_learning.py cologne1 --episodes 15 --overdue-state --output .\experiments\train_overdue
.\.venv\Scripts\python.exe src/q_learning.py cologne1 --episodes 15 --queue-bins 0 4 14 --output .\experiments\train_bins

# Trục 2 — Reward: thêm trọng số phạt hướng chờ quá 300s (--starvation-lambda)
.\.venv\Scripts\python.exe src/q_learning.py cologne1 --episodes 15 --overdue-state --starvation-lambda 5 --output .\experiments\train_starv

# Trục 3 — Exploration & Init: ưu tiên pha chưa thử hoặc đặt Q khởi đầu âm
.\.venv\Scripts\python.exe src/q_learning.py cologne1 --episodes 15 --exploration-strategy untried-first --initial-q -50 --output .\experiments\train_exp

# Trục 4 — Hybrid Guard khi đánh giá (ràng buộc phục vụ edge chờ >= 300s, có thể kèm --gui)
.\.venv\Scripts\python.exe src/evaluate.py --algorithm QL --map cologne1 --seed 42 --model .\experiments\train_orig\cologne1_q_table.json --guard-seconds 300 --output .\experiments\ql_guard
```

> Lưu ý: Nếu train với `--queue-bins 0 4 14`, khi evaluate phải truyền đúng `--queue-bins 0 4 14`.

Vẽ biểu đồ quá trình học hoặc so sánh các `result.json`:

```powershell
.\.venv\Scripts\python.exe tools/plot_comparison.py train .\experiments\train_orig\training.csv --output .\experiments\train_curve.png
.\.venv\Scripts\python.exe tools/plot_comparison.py compare .\experiments\ft_c1\result.json .\experiments\mp_c1\result.json .\experiments\ql_orig\result.json --output .\experiments\compare.png
```

---

## 4. Cách đọc metric trong `result.json`

| Chỉ số | Ý nghĩa và phạm vi tính |
|---|---|
| `completion_rate`, `throughput` | Tỷ lệ và tốc độ (xe/giờ) xe **hoàn thành hợp lệ** (đến đích trong giờ mô phỏng, không bị xóa, chưa từng teleport). |
| `average_waiting_time`, `average_travel_time`, `average_time_loss` | Giây/xe tính **chỉ trên nhóm xe hoàn thành hợp lệ** (không gán `0` cho xe chưa xong; bằng `null` nếu không có xe nào xong). |
| `average_queue_length` | Số xe dừng trung bình theo từng giây trên toàn bộ các làn vào được đo (tính cả lúc vàng và đỏ). |
| `teleports`, `collisions` | Số lần SUMO kích hoạt teleport / va chạm ghi nhận qua TraCI và `statistics.xml`. |
| `unfinished`, `undeparted` | Số xe đã vào mạng nhưng chưa đến đích, và số xe chưa kịp xuất phát. |

Xem tiếp [LEARNING_GUIDE.md](LEARNING_GUIDE.md) để đọc code theo luồng thuyết trình. Toàn bộ lịch sử và dữ liệu thô Stage 1–8 cũ vẫn được giữ tại Git tag `archive/full-history`.
