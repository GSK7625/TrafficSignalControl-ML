# TrafficSignalControl-ML

Dự án học Python, SUMO và TraCI qua bài toán điều khiển đèn giao thông một nút giao trên `cologne1` (8 pha xanh) và `ingolstadt1` (3 pha xanh).

Các thuật toán đối chứng và học tăng cường:
- **Fixed-Time (`FT`)**: Xoay vòng tuần tự các pha xanh hợp lệ, mỗi pha 30 giây.
- **Max-Pressure (`MP`)**: Chọn pha có tổng chênh lệch hàng đợi `(vào - ra)` lớn nhất.
- **Tabular Q-Learning (`QL`)**: Học bảng Q qua tương tác với SUMO.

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
# Train Q-Learning (15 episode, seed mặc định 23423, exploration_seed 7)
.\.venv\Scripts\python.exe src/q_learning.py cologne1 --episodes 15 --output .\experiments\train_ql

# Đánh giá model vừa train (tự lưu vào results/cologne1/QL-orig_seed42 và cập nhật results/summary.csv)
.\.venv\Scripts\python.exe src/evaluate.py --algorithm QL --map cologne1 --seed 42 --name QL-orig --model .\experiments\train_ql\cologne1_q_table.json
```

So sánh tất cả các lần đã lưu trong `results/summary.csv` (in bảng ra terminal và vẽ biểu đồ nếu truyền `--output`):

```powershell
# Vẽ đường cong học từ training.csv
.\.venv\Scripts\python.exe tools/plot_comparison.py train .\experiments\train_ql\training.csv --output .\experiments\train_curve.png

# So sánh mọi thuật toán/biến thể đã lưu trên cologne1 (seed 42)
.\.venv\Scripts\python.exe tools/plot_comparison.py compare --map cologne1 --seed 42 --output .\results\cologne1_compare_seed42.png

# Hoặc chỉ in bảng và lọc một số tên cụ thể
.\.venv\Scripts\python.exe tools/plot_comparison.py compare --map cologne1 --seed 42 --names FT MP QL-orig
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

Xem tiếp [LEARNING_GUIDE.md](LEARNING_GUIDE.md) để đọc code theo luồng thuyết trình. Toàn bộ lịch sử và dữ liệu thô Stage 1–8 cũ vẫn được giữ tại Git tag `archive/full-history`.
