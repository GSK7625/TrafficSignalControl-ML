"""Giao dien desktop Tkinter de chay danh gia, huan luyen va xem ket qua TrafficSignalControl-ML."""

import csv
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
RESULTS_DIR = ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "summary.csv"
EXPERIMENTS_DIR = ROOT / "experiments"

MAPS = ("cologne1", "ingolstadt1")
EVAL_ALGORITHMS = ("FT", "MP", "QL", "SARSA")
TRAIN_ALGORITHMS = ("Q-Learning", "SARSA")
REWARD_TYPES = ("queue_wait", "mean_queue", "delta_queue")
STATE_SCHEMES = ("phase_demand", "phase_demand_wait")

_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _parse_int(value, label, *, positive=False, non_negative=False):
    text = str(value).strip()
    try:
        number = int(text)
    except ValueError as exc:
        raise ValueError(f"{label} phai la so nguyen hop le.") from exc
    if positive and number <= 0:
        raise ValueError(f"{label} phai lon hon 0.")
    if non_negative and number < 0:
        raise ValueError(f"{label} khong duoc am.")
    return number


def _parse_float(value, label, *, non_negative=False):
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError as exc:
        raise ValueError(f"{label} phai la so thuc hop le.") from exc
    if non_negative and number < 0:
        raise ValueError(f"{label} khong duoc am.")
    return number


def build_evaluate_command(python_exe, *, map_name, algorithm, seed, name="", model="", gui=False):
    """Tao danh sach tham so CLI goi src/evaluate.py."""
    if map_name not in MAPS:
        raise ValueError(f"Ban do khong hop le: {map_name}")
    if algorithm not in EVAL_ALGORITHMS:
        raise ValueError(f"Thuat toan khong hop le: {algorithm}")
    seed_int = _parse_int(seed, "Seed", non_negative=True)
    if seed_int >= 2**31:
        raise ValueError("Seed phai nho hon 2^31.")

    cmd = [
        str(python_exe),
        str(SRC_DIR / "evaluate.py"),
        "--algorithm", algorithm,
        "--map", map_name,
        "--seed", str(seed_int),
    ]

    clean_name = str(name).strip()
    if clean_name:
        if not _RUN_NAME_RE.fullmatch(clean_name):
            raise ValueError("Ten luot chay chi gom chu, so, '.', '_' hoac '-' va bat dau bang chu/so.")
        cmd.extend(["--name", clean_name])

    clean_model = str(model).strip()
    if algorithm in ("QL", "SARSA"):
        if not clean_model:
            raise ValueError(f"Thuat toan {algorithm} bat buoc phai chon file model Q-table (.json).")
        cmd.extend(["--model", clean_model])

    if gui:
        cmd.append("--gui")
    return cmd


def build_train_command(
    python_exe,
    *,
    algorithm,
    map_name,
    output_dir,
    episodes,
    decay_episodes,
    reward,
    wait_weight,
    state,
    overdue_seconds,
    alpha,
    alpha_min="",
    gamma,
    epsilon_start,
    epsilon_min,
    seed,
    exploration_seed,
):
    """Tao danh sach tham so CLI goi src/q_learning.py hoac src/sarsa.py."""
    if algorithm not in TRAIN_ALGORITHMS:
        raise ValueError(f"Thuat toan huan luyen khong hop le: {algorithm}")
    if map_name not in MAPS:
        raise ValueError(f"Ban do khong hop le: {map_name}")
    if reward not in REWARD_TYPES:
        raise ValueError(f"Reward khong hop le: {reward}")
    if state not in STATE_SCHEMES:
        raise ValueError(f"State scheme khong hop le: {state}")

    clean_output = str(output_dir).strip()
    if not clean_output:
        raise ValueError("Vui long nhap hoac chon thu muc luu ket qua huan luyen.")

    episodes_int = _parse_int(episodes, "Episodes", positive=True)
    decay_int = _parse_int(decay_episodes, "Decay episodes", positive=True)
    seed_int = _parse_int(seed, "SUMO seed", non_negative=True)
    if seed_int >= 2**31:
        raise ValueError("SUMO seed phai nho hon 2^31.")
    exp_seed_int = _parse_int(exploration_seed, "Exploration seed")

    wait_w = _parse_float(wait_weight, "Wait weight", non_negative=True)
    overdue_s = _parse_float(overdue_seconds, "Overdue seconds", non_negative=True)
    alpha_val = _parse_float(alpha, "Alpha")
    gamma_val = _parse_float(gamma, "Gamma")
    eps_start = _parse_float(epsilon_start, "Epsilon start")
    eps_min = _parse_float(epsilon_min, "Epsilon min")

    if not 0 < alpha_val <= 1:
        raise ValueError("Alpha phai nam trong khoang (0, 1].")
    if not 0 <= gamma_val <= 1:
        raise ValueError("Gamma phai nam trong khoang [0, 1].")
    if not 0 <= eps_min <= eps_start <= 1:
        raise ValueError("Can thoa man 0 <= epsilon_min <= epsilon_start <= 1.")

    script = SRC_DIR / ("q_learning.py" if algorithm == "Q-Learning" else "sarsa.py")
    cmd = [
        str(python_exe),
        str(script),
        map_name,
        "--episodes", str(episodes_int),
        "--output", clean_output,
        "--seed", str(seed_int),
        "--exploration-seed", str(exp_seed_int),
        "--alpha", str(alpha_val),
        "--gamma", str(gamma_val),
        "--epsilon-start", str(eps_start),
        "--epsilon-min", str(eps_min),
        "--decay-episodes", str(decay_int),
        "--reward", reward,
        "--wait-weight", str(wait_w),
        "--state", state,
        "--overdue-seconds", str(overdue_s),
    ]

    # Chi q_learning.py ho tro --alpha-min; sarsa.py giu co dinh alpha.
    clean_alpha_min = str(alpha_min).strip()
    if algorithm == "Q-Learning" and clean_alpha_min:
        alpha_min_val = _parse_float(clean_alpha_min, "Alpha min")
        if not 0 < alpha_min_val <= alpha_val:
            raise ValueError("Alpha min phai nam trong khoang (0, alpha].")
        cmd.extend(["--alpha-min", str(alpha_min_val)])

    return cmd


def build_compare_command(python_exe, *, map_name, output_path, seed=None, names=None):
    """Tao danh sach tham so CLI goi tools/plot_comparison.py compare."""
    if map_name not in MAPS:
        raise ValueError(f"Ban do khong hop le: {map_name}")
    cmd = [
        str(python_exe),
        str(ROOT / "tools" / "plot_comparison.py"),
        "compare",
        "--map", map_name,
        "--output", str(output_path),
    ]
    if seed is not None and str(seed).strip():
        cmd.extend(["--seed", str(_parse_int(seed, "Seed"))])
    if names:
        clean_names = [str(n).strip() for n in names if str(n).strip()]
        if clean_names:
            cmd.extend(["--names", *clean_names])
    return cmd


def parse_training_progress(line):
    """Doc tien trinh mot episode tu dong JSON stdout cua q_learning.py / sarsa.py."""
    text = line.strip()
    if not text.startswith("{"):
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    required = ("episode", "total_reward", "queue_seconds", "simulation_seconds")
    if not all(key in data for key in required):
        return None
    sim_seconds = float(data["simulation_seconds"])
    if sim_seconds <= 0:
        return None
    return {
        "episode": int(data["episode"]),
        "total_reward": float(data["total_reward"]),
        "avg_queue": float(data["queue_seconds"]) / sim_seconds,
        "epsilon": float(data.get("epsilon", 0.0)),
    }


def _fmt_float(value, digits=2, scale=1.0):
    if value in (None, ""):
        return "-"
    try:
        return f"{float(value) * scale:.{digits}f}"
    except ValueError:
        return str(value)


class ImageViewerWindow(tk.Toplevel):
    """Cua so xem mot hoac nhieu anh PNG co nut Truoc / Sau."""

    def __init__(self, master, image_paths, title="Xem biểu đồ"):
        super().__init__(master)
        self.image_paths = [Path(p) for p in image_paths if Path(p).exists()]
        self.index = 0
        self._photo = None
        self._last_size = None
        self.title(title)
        self.geometry("960x680")
        self.minsize(640, 460)

        top = ttk.Frame(self, padding=(10, 8))
        top.pack(fill="x")
        self.info_var = tk.StringVar()
        ttk.Label(top, textvariable=self.info_var, font=("Segoe UI", 10, "bold")).pack(side="left")

        btn_bar = ttk.Frame(top)
        btn_bar.pack(side="right")
        self.prev_btn = ttk.Button(btn_bar, text="← Trước", command=self._show_prev)
        self.prev_btn.pack(side="left", padx=4)
        self.next_btn = ttk.Button(btn_bar, text="Sau →", command=self._show_next)
        self.next_btn.pack(side="left", padx=4)
        ttk.Button(btn_bar, text="Mở bằng ứng dụng mặc định", command=self._open_external).pack(side="left", padx=4)

        self.canvas_label = ttk.Label(self, anchor="center")
        self.canvas_label.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.canvas_label.bind("<Configure>", self._on_resize)

        self._render_current()

    def _on_resize(self, _event):
        size = (self.canvas_label.winfo_width(), self.canvas_label.winfo_height())
        if size != self._last_size:
            self._render_current()

    def _show_prev(self):
        if self.index > 0:
            self.index -= 1
            self._render_current()

    def _show_next(self):
        if self.index < len(self.image_paths) - 1:
            self.index += 1
            self._render_current()

    def _open_external(self):
        if self.image_paths:
            os.startfile(str(self.image_paths[self.index]))

    def _render_current(self):
        if not self.image_paths:
            self.info_var.set("Không có ảnh để hiển thị.")
            self.prev_btn.state(["disabled"])
            self.next_btn.state(["disabled"])
            return

        path = self.image_paths[self.index]
        self.info_var.set(f"{self.index + 1} / {len(self.image_paths)} — {path.name}")
        self.prev_btn.state(["disabled"] if self.index == 0 else ["!disabled"])
        self.next_btn.state(["disabled"] if self.index >= len(self.image_paths) - 1 else ["!disabled"])

        width = max(self.canvas_label.winfo_width(), 600)
        height = max(self.canvas_label.winfo_height(), 420)
        self._last_size = (self.canvas_label.winfo_width(), self.canvas_label.winfo_height())
        with Image.open(path) as img:
            img_copy = img.copy()
        img_copy.thumbnail((width - 16, height - 16), Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(img_copy)
        self.canvas_label.configure(image=self._photo)


class TrafficControlApp:
    """Ung dung chinh gom 3 tab: Danh gia, Huan luyen RL, Ket qua & Bieu do."""

    def __init__(self, root):
        self.root = root
        self.root.title("TrafficSignalControl-ML — Giao diện tương tác")
        self.root.geometry("1060x750")
        self.root.minsize(920, 640)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.process = None
        self.log_queue = queue.Queue()
        self._active_total_episodes = 0
        self._after_success = None
        self._poll_job = None
        self._stopped_by_user = False
        self._action_buttons = []

        self._build_layout()
        self._on_eval_algo_change()
        self._on_train_algo_change()
        self.load_summary()
        self._poll_queue()

    def _build_layout(self):
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill="both", expand=True)

        header = ttk.Frame(main)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(
            header,
            text="TrafficSignalControl-ML",
            font=("Segoe UI", 14, "bold"),
        ).pack(side="left")
        ttk.Label(
            header,
            text="  |  SUMO / TraCI — Fixed-Time · Max-Pressure · Q-Learning · SARSA",
            foreground="#555555",
        ).pack(side="left")

        self.notebook = ttk.Notebook(main)
        self.notebook.pack(fill="both", expand=True)

        self.eval_tab = ttk.Frame(self.notebook, padding=12)
        self.train_tab = ttk.Frame(self.notebook, padding=12)
        self.results_tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(self.eval_tab, text="Đánh giá (Evaluate)")
        self.notebook.add(self.train_tab, text="Huấn luyện (Train RL)")
        self.notebook.add(self.results_tab, text="Kết quả & Biểu đồ")

        self._build_eval_tab()
        self._build_train_tab()
        self._build_results_tab()
        self._build_log_panel(main)

    def _build_eval_tab(self):
        frame = ttk.LabelFrame(self.eval_tab, text="Cấu hình lượt đánh giá (src/evaluate.py)", padding=14)
        frame.pack(fill="x")
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(3, weight=1)

        self.eval_map_var = tk.StringVar(value="cologne1")
        self.eval_algo_var = tk.StringVar(value="FT")
        self.eval_name_var = tk.StringVar()
        self.eval_seed_var = tk.StringVar(value="42")
        self.eval_model_var = tk.StringVar()
        self.eval_gui_var = tk.BooleanVar(value=False)

        ttk.Label(frame, text="Bản đồ:").grid(row=0, column=0, sticky="w", pady=6, padx=(0, 8))
        ttk.Combobox(frame, textvariable=self.eval_map_var, values=MAPS, state="readonly", width=18).grid(
            row=0, column=1, sticky="w", pady=6
        )

        ttk.Label(frame, text="Thuật toán:").grid(row=0, column=2, sticky="w", pady=6, padx=(20, 8))
        algo_cb = ttk.Combobox(frame, textvariable=self.eval_algo_var, values=EVAL_ALGORITHMS, state="readonly", width=18)
        algo_cb.grid(row=0, column=3, sticky="w", pady=6)
        algo_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_eval_algo_change())

        ttk.Label(frame, text="Tên lượt chạy (--name):").grid(row=1, column=0, sticky="w", pady=6, padx=(0, 8))
        ttk.Entry(frame, textvariable=self.eval_name_var, width=28).grid(row=1, column=1, sticky="we", pady=6)

        ttk.Label(frame, text="Seed:").grid(row=1, column=2, sticky="w", pady=6, padx=(20, 8))
        ttk.Entry(frame, textvariable=self.eval_seed_var, width=18).grid(row=1, column=3, sticky="w", pady=6)

        ttk.Label(frame, text="Model Q-table (.json):").grid(row=2, column=0, sticky="w", pady=6, padx=(0, 8))
        model_row = ttk.Frame(frame)
        model_row.grid(row=2, column=1, columnspan=3, sticky="we", pady=6)
        model_row.columnconfigure(0, weight=1)
        self.eval_model_entry = ttk.Entry(model_row, textvariable=self.eval_model_var)
        self.eval_model_entry.grid(row=0, column=0, sticky="we", padx=(0, 8))
        self.eval_model_btn = ttk.Button(model_row, text="Chọn model...", command=self._browse_model)
        self.eval_model_btn.grid(row=0, column=1)

        ttk.Checkbutton(
            frame,
            text="Mở sumo-gui xem trực quan xe và đèn tín hiệu (--gui)",
            variable=self.eval_gui_var,
        ).grid(row=3, column=0, columnspan=4, sticky="w", pady=(8, 4))

        ttk.Label(
            frame,
            text="Lưu ý: để trống tên lượt chạy sẽ dùng mặc định theo tên thuật toán. Kết quả lưu tại results/<map>/<name>_seed<seed>/ và cập nhật summary.csv.",
            foreground="#555555",
            wraplength=880,
        ).grid(row=4, column=0, columnspan=4, sticky="w", pady=(6, 0))

        actions = ttk.Frame(self.eval_tab)
        actions.pack(fill="x", pady=12)
        run_btn = ttk.Button(actions, text="Chạy đánh giá", command=self._start_evaluate)
        run_btn.pack(side="left")
        self._action_buttons.append(run_btn)

    def _build_train_tab(self):
        frame = ttk.LabelFrame(self.train_tab, text="Cấu hình huấn luyện (src/q_learning.py / src/sarsa.py)", padding=12)
        frame.pack(fill="x")
        for col in (1, 3):
            frame.columnconfigure(col, weight=1)

        self.train_algo_var = tk.StringVar(value="Q-Learning")
        self.train_map_var = tk.StringVar(value="ingolstadt1")
        self.train_output_var = tk.StringVar(value="experiments/train_ql_ingolstadt1_gui")
        self.train_episodes_var = tk.StringVar(value="100")
        self.train_decay_var = tk.StringVar(value="80")
        self.train_reward_var = tk.StringVar(value="queue_wait")
        self.train_wait_weight_var = tk.StringVar(value="0.1")
        self.train_state_var = tk.StringVar(value="phase_demand")
        self.train_overdue_var = tk.StringVar(value="120.0")
        self.train_alpha_var = tk.StringVar(value="0.1")
        self.train_alpha_min_var = tk.StringVar()
        self.train_gamma_var = tk.StringVar(value="0.95")
        self.train_eps_start_var = tk.StringVar(value="1.0")
        self.train_eps_min_var = tk.StringVar(value="0.05")
        self.train_seed_var = tk.StringVar(value="23423")
        self.train_exp_seed_var = tk.StringVar(value="7")

        ttk.Label(frame, text="Thuật toán:").grid(row=0, column=0, sticky="w", pady=4, padx=(0, 8))
        algo_cb = ttk.Combobox(frame, textvariable=self.train_algo_var, values=TRAIN_ALGORITHMS, state="readonly")
        algo_cb.grid(row=0, column=1, sticky="we", pady=4)
        algo_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_train_algo_change())

        ttk.Label(frame, text="Bản đồ:").grid(row=0, column=2, sticky="w", pady=4, padx=(20, 8))
        ttk.Combobox(frame, textvariable=self.train_map_var, values=MAPS, state="readonly").grid(
            row=0, column=3, sticky="we", pady=4
        )

        ttk.Label(frame, text="Thư mục lưu (--output):").grid(row=1, column=0, sticky="w", pady=4, padx=(0, 8))
        out_row = ttk.Frame(frame)
        out_row.grid(row=1, column=1, columnspan=3, sticky="we", pady=4)
        out_row.columnconfigure(0, weight=1)
        ttk.Entry(out_row, textvariable=self.train_output_var).grid(row=0, column=0, sticky="we", padx=(0, 8))
        ttk.Button(out_row, text="Chọn thư mục...", command=self._browse_train_output).grid(row=0, column=1)

        fields = [
            (2, 0, "Episodes:", ttk.Entry(frame, textvariable=self.train_episodes_var)),
            (2, 2, "Decay episodes:", ttk.Entry(frame, textvariable=self.train_decay_var)),
            (3, 0, "Reward:", ttk.Combobox(frame, textvariable=self.train_reward_var, values=REWARD_TYPES, state="readonly")),
            (3, 2, "Wait weight:", ttk.Entry(frame, textvariable=self.train_wait_weight_var)),
            (4, 0, "State scheme:", ttk.Combobox(frame, textvariable=self.train_state_var, values=STATE_SCHEMES, state="readonly")),
            (4, 2, "Overdue seconds:", ttk.Entry(frame, textvariable=self.train_overdue_var)),
            (5, 0, "Alpha:", ttk.Entry(frame, textvariable=self.train_alpha_var)),
            (5, 2, "Alpha min (QL):", ttk.Entry(frame, textvariable=self.train_alpha_min_var)),
            (6, 0, "Gamma:", ttk.Entry(frame, textvariable=self.train_gamma_var)),
            (6, 2, "Epsilon start:", ttk.Entry(frame, textvariable=self.train_eps_start_var)),
            (7, 0, "Epsilon min:", ttk.Entry(frame, textvariable=self.train_eps_min_var)),
            (7, 2, "SUMO seed:", ttk.Entry(frame, textvariable=self.train_seed_var)),
            (8, 0, "Exploration seed:", ttk.Entry(frame, textvariable=self.train_exp_seed_var)),
        ]
        self.train_alpha_min_entry = None
        for row, col, label, widget in fields:
            pad_left = 0 if col == 0 else 20
            ttk.Label(frame, text=label).grid(row=row, column=col, sticky="w", pady=4, padx=(pad_left, 8))
            widget.grid(row=row, column=col + 1, sticky="we", pady=4)
            if label == "Alpha min (QL):":
                self.train_alpha_min_entry = widget

        ttk.Label(
            frame,
            text="Lưu ý: thư mục lưu kết quả phải chưa tồn tại (code gốc yêu cầu thư mục mới). Alpha min chỉ áp dụng cho Q-Learning.",
            foreground="#555555",
        ).grid(row=9, column=0, columnspan=4, sticky="w", pady=(6, 0))

        actions = ttk.Frame(self.train_tab)
        actions.pack(fill="x", pady=10)
        train_btn = ttk.Button(actions, text="Bắt đầu huấn luyện", command=self._start_train)
        train_btn.pack(side="left")
        self._action_buttons.append(train_btn)

    def _build_results_tab(self):
        filter_bar = ttk.Frame(self.results_tab)
        filter_bar.pack(fill="x", pady=(0, 8))

        self.filter_map_var = tk.StringVar(value="Tất cả")
        self.filter_seed_var = tk.StringVar()

        ttk.Label(filter_bar, text="Bản đồ:").pack(side="left", padx=(0, 4))
        map_cb = ttk.Combobox(
            filter_bar,
            textvariable=self.filter_map_var,
            values=("Tất cả", *MAPS),
            state="readonly",
            width=14,
        )
        map_cb.pack(side="left", padx=(0, 12))
        map_cb.bind("<<ComboboxSelected>>", lambda _e: self.load_summary())

        ttk.Label(filter_bar, text="Seed:").pack(side="left", padx=(0, 4))
        seed_entry = ttk.Entry(filter_bar, textvariable=self.filter_seed_var, width=10)
        seed_entry.pack(side="left", padx=(0, 10))
        seed_entry.bind("<Return>", lambda _e: self.load_summary())

        ttk.Button(filter_bar, text="Tải lại bảng", command=self.load_summary).pack(side="left", padx=4)
        ttk.Button(filter_bar, text="Mở thư mục results", command=self._open_results_dir).pack(side="left", padx=4)

        table_frame = ttk.Frame(self.results_tab)
        table_frame.pack(fill="both", expand=True)

        columns = (
            ("map", "Map", 90, "w"),
            ("name", "Name", 150, "w"),
            ("algo", "Algo", 65, "center"),
            ("seed", "Seed", 55, "e"),
            ("compl", "Compl%", 68, "e"),
            ("thru", "Thru(v/h)", 80, "e"),
            ("wait", "Wait(s)", 70, "e"),
            ("travel", "Travel(s)", 76, "e"),
            ("loss", "Loss(s)", 70, "e"),
            ("queue", "Queue", 66, "e"),
            ("tele", "Tele", 48, "e"),
            ("coll", "Coll", 48, "e"),
        )
        self.summary_tree = ttk.Treeview(
            table_frame,
            columns=[c[0] for c in columns],
            show="headings",
            selectmode="extended",
            height=9,
        )
        for key, title, width, anchor in columns:
            self.summary_tree.heading(key, text=title)
            self.summary_tree.column(key, width=width, anchor=anchor, minwidth=44)

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.summary_tree.yview)
        hsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self.summary_tree.xview)
        self.summary_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.summary_tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        chart_bar = ttk.LabelFrame(self.results_tab, text="Biểu đồ", padding=8)
        chart_bar.pack(fill="x", pady=(8, 0))

        cmp_btn = ttk.Button(chart_bar, text="Vẽ biểu đồ so sánh (6 chỉ số)", command=self._start_compare_plot)
        cmp_btn.pack(side="left", padx=(0, 8))
        curve_btn = ttk.Button(chart_bar, text="Vẽ đường cong học (training.csv)", command=self._start_training_curve_plot)
        curve_btn.pack(side="left", padx=(0, 8))
        learn_btn = ttk.Button(chart_bar, text="Vẽ 8 biểu đồ phân tích học", command=self._start_learning_plots)
        learn_btn.pack(side="left")
        self._action_buttons.extend((cmp_btn, curve_btn, learn_btn))

    def _build_log_panel(self, parent):
        log_frame = ttk.LabelFrame(parent, text="Trạng thái & Log tiến trình", padding=8)
        log_frame.pack(fill="both", expand=False, pady=(10, 0))

        status_row = ttk.Frame(log_frame)
        status_row.pack(fill="x", pady=(0, 6))

        self.status_var = tk.StringVar(value="Sẵn sàng")
        ttk.Label(status_row, textvariable=self.status_var, font=("Segoe UI", 9, "bold")).pack(side="left")

        self.stop_btn = ttk.Button(status_row, text="Dừng tiến trình", command=self._stop_process, state="disabled")
        self.stop_btn.pack(side="right", padx=(6, 0))
        ttk.Button(status_row, text="Xóa log", command=self._clear_log).pack(side="right")

        self.progress_bar = ttk.Progressbar(log_frame, mode="determinate", maximum=100)
        self.progress_bar.pack(fill="x", pady=(0, 6))

        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            height=9,
            wrap="word",
            font=("Consolas", 9),
            state="disabled",
        )
        self.log_text.pack(fill="both", expand=True)

    def _on_eval_algo_change(self):
        needs_model = self.eval_algo_var.get() in ("QL", "SARSA")
        state = "normal" if needs_model else "disabled"
        self.eval_model_entry.configure(state=state)
        self.eval_model_btn.configure(state=state)

    def _on_train_algo_change(self):
        if self.train_alpha_min_entry is None:
            return
        if self.train_algo_var.get() == "Q-Learning":
            self.train_alpha_min_entry.configure(state="normal")
        else:
            self.train_alpha_min_entry.configure(state="disabled")

    def _browse_model(self):
        initial_dir = EXPERIMENTS_DIR if EXPERIMENTS_DIR.exists() else ROOT
        path = filedialog.askopenfilename(
            title="Chọn file model Q-table (.json)",
            initialdir=str(initial_dir),
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if path:
            self.eval_model_var.set(path)

    def _browse_train_output(self):
        initial_dir = EXPERIMENTS_DIR if EXPERIMENTS_DIR.exists() else ROOT
        path = filedialog.askdirectory(
            title="Chọn thư mục cha để lưu kết quả huấn luyện",
            initialdir=str(initial_dir),
        )
        if path:
            self.train_output_var.set(path)

    def _open_results_dir(self):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        os.startfile(str(RESULTS_DIR))

    def _append_log(self, text):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _set_running_ui(self, running, label=None):
        btn_state = "disabled" if running else "normal"
        for btn in self._action_buttons:
            btn.configure(state=btn_state)
        self.stop_btn.configure(state="normal" if running else "disabled")
        if label is not None:
            self.status_var.set(label)

    def _start_command(self, cmd, *, label, total_episodes=0, on_success=None):
        if self.process is not None and self.process.poll() is None:
            messagebox.showwarning("Đang chạy", "Một tiến trình khác đang chạy. Vui lòng đợi hoặc bấm Dừng tiến trình.")
            return

        self._active_total_episodes = total_episodes
        self._after_success = on_success
        self._stopped_by_user = False
        self.progress_bar.stop()
        if total_episodes > 0:
            self.progress_bar.configure(mode="determinate", maximum=total_episodes, value=0)
        else:
            self.progress_bar.configure(mode="indeterminate", maximum=100, value=0)
            self.progress_bar.start(12)

        self._append_log(f"\n>>> {' '.join(cmd)}\n")
        self._set_running_ui(True, label)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        try:
            self.process = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
        except OSError as exc:
            self.progress_bar.stop()
            self.progress_bar.configure(mode="determinate", value=0)
            self._set_running_ui(False, "Lỗi khởi chạy")
            messagebox.showerror("Không chạy được lệnh", str(exc))
            return

        threading.Thread(target=self._read_process_output, args=(self.process,), daemon=True).start()

    def _read_process_output(self, proc):
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    self.log_queue.put(("line", line))
        finally:
            code = proc.wait()
            self.log_queue.put(("done", code))

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.log_queue.get_nowait()
                if kind == "line":
                    self._append_log(payload)
                    if self._active_total_episodes > 0:
                        progress = parse_training_progress(payload)
                        if progress is not None:
                            ep = progress["episode"]
                            self.progress_bar.configure(value=ep)
                            self.status_var.set(
                                f"Episode {ep}/{self._active_total_episodes} | "
                                f"Queue TB: {progress['avg_queue']:.2f} | "
                                f"Reward: {progress['total_reward']:.2f} | "
                                f"eps: {progress['epsilon']:.3f}"
                            )
                elif kind == "done":
                    self._handle_process_done(payload)
        except queue.Empty:
            pass
        self._poll_job = self.root.after(100, self._poll_queue)

    def _handle_process_done(self, returncode):
        self.progress_bar.stop()
        callback = self._after_success
        stopped_by_user = self._stopped_by_user
        self._after_success = None
        self._stopped_by_user = False
        self.process = None

        if stopped_by_user:
            self.progress_bar.configure(mode="determinate", value=0)
            self._set_running_ui(False, "Đã dừng")
            self._append_log("[Đã dừng] Tiến trình đã được người dùng dừng.\n")
        elif returncode == 0:
            if self._active_total_episodes > 0:
                self.progress_bar.configure(value=self._active_total_episodes)
            else:
                self.progress_bar.configure(mode="determinate", value=100)
            self._set_running_ui(False, "Hoàn tất")
            self._append_log("[Xong] Tiến trình kết thúc với mã 0.\n")
            if callback is not None:
                callback()
        else:
            self.progress_bar.configure(mode="determinate", value=0)
            self._set_running_ui(False, f"Thất bại (mã thoát {returncode})")
            self._append_log(f"[Lỗi] Tiến trình kết thúc với mã {returncode}.\n")

        self._active_total_episodes = 0

    def _terminate_process_tree(self):
        if self.process is None or self.process.poll() is not None:
            return
        if os.name == "nt":
            result = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(self.process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if result.returncode != 0 and self.process.poll() is None:
                self.process.terminate()
        else:
            self.process.terminate()

    def _stop_process(self):
        if self.process is not None and self.process.poll() is None:
            self._stopped_by_user = True
            self._append_log("[Đang dừng] Đang gửi lệnh dừng tiến trình...\n")
            self._terminate_process_tree()

    def _start_evaluate(self):
        try:
            cmd = build_evaluate_command(
                sys.executable,
                map_name=self.eval_map_var.get(),
                algorithm=self.eval_algo_var.get(),
                seed=self.eval_seed_var.get(),
                name=self.eval_name_var.get(),
                model=self.eval_model_var.get(),
                gui=self.eval_gui_var.get(),
            )
        except ValueError as exc:
            messagebox.showwarning("Thiếu hoặc sai tham số", str(exc))
            return

        label = f"Đang đánh giá {self.eval_algo_var.get()} trên {self.eval_map_var.get()}..."
        self._start_command(cmd, label=label, on_success=self.load_summary)

    def _start_train(self):
        output_text = self.train_output_var.get().strip()
        if not output_text:
            messagebox.showwarning("Thiếu tham số", "Vui lòng nhập hoặc chọn thư mục lưu kết quả huấn luyện.")
            return
        output_path = Path(output_text)
        if not output_path.is_absolute():
            output_path = ROOT / output_path
        if output_path.exists():
            messagebox.showwarning(
                "Thư mục đã tồn tại",
                f"Thư mục lưu kết quả đã tồn tại:\n{output_path}\n\nVui lòng đổi sang tên thư mục mới trước khi huấn luyện.",
            )
            return

        try:
            cmd = build_train_command(
                sys.executable,
                algorithm=self.train_algo_var.get(),
                map_name=self.train_map_var.get(),
                output_dir=output_text,
                episodes=self.train_episodes_var.get(),
                decay_episodes=self.train_decay_var.get(),
                reward=self.train_reward_var.get(),
                wait_weight=self.train_wait_weight_var.get(),
                state=self.train_state_var.get(),
                overdue_seconds=self.train_overdue_var.get(),
                alpha=self.train_alpha_var.get(),
                alpha_min=self.train_alpha_min_var.get(),
                gamma=self.train_gamma_var.get(),
                epsilon_start=self.train_eps_start_var.get(),
                epsilon_min=self.train_eps_min_var.get(),
                seed=self.train_seed_var.get(),
                exploration_seed=self.train_exp_seed_var.get(),
            )
        except ValueError as exc:
            messagebox.showwarning("Thiếu hoặc sai tham số", str(exc))
            return

        total_ep = int(self.train_episodes_var.get().strip())
        label = f"Đang huấn luyện {self.train_algo_var.get()} ({total_ep} episodes) trên {self.train_map_var.get()}..."
        self._start_command(cmd, label=label, total_episodes=total_ep)

    def load_summary(self):
        for item in self.summary_tree.get_children():
            self.summary_tree.delete(item)
        if not SUMMARY_PATH.exists():
            return

        selected_map = self.filter_map_var.get()
        seed_filter = self.filter_seed_var.get().strip()
        with SUMMARY_PATH.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if selected_map != "Tất cả" and row.get("map") != selected_map:
                    continue
                if seed_filter and str(row.get("seed")) != seed_filter:
                    continue
                self.summary_tree.insert(
                    "",
                    "end",
                    values=(
                        row.get("map", ""),
                        row.get("name", ""),
                        row.get("algorithm", ""),
                        row.get("seed", ""),
                        _fmt_float(row.get("completion_rate"), digits=1, scale=100.0),
                        _fmt_float(row.get("throughput"), digits=1),
                        _fmt_float(row.get("average_waiting_time"), digits=2),
                        _fmt_float(row.get("average_travel_time"), digits=2),
                        _fmt_float(row.get("average_time_loss"), digits=2),
                        _fmt_float(row.get("average_queue_length"), digits=2),
                        row.get("teleports", ""),
                        row.get("collisions", ""),
                    ),
                )

    def _start_compare_plot(self):
        selection = self.summary_tree.selection()
        selected_rows = [self.summary_tree.item(item, "values") for item in selection]
        names = None
        seed = self.filter_seed_var.get().strip() or None

        if selected_rows:
            maps = {row[0] for row in selected_rows}
            if len(maps) > 1:
                messagebox.showwarning(
                    "Khác bản đồ",
                    f"Không thể so sánh các dòng thuộc nhiều bản đồ khác nhau: {sorted(maps)}.\nVui lòng chọn các dòng cùng một bản đồ.",
                )
                return
            map_name = next(iter(maps))
            names = [row[1] for row in selected_rows]
            if seed is None:
                seeds = {row[3] for row in selected_rows}
                if len(seeds) == 1:
                    seed = next(iter(seeds))
        else:
            chosen = self.filter_map_var.get()
            if chosen == "Tất cả":
                messagebox.showwarning(
                    "Chưa chọn bản đồ",
                    "Vui lòng lọc một bản đồ cụ thể (cologne1 / ingolstadt1) hoặc chọn các dòng cùng bản đồ trong bảng.",
                )
                return
            map_name = chosen

        output_path = RESULTS_DIR / f"{map_name}_compare_gui.png"
        try:
            cmd = build_compare_command(
                sys.executable,
                map_name=map_name,
                output_path=output_path,
                seed=seed,
                names=names,
            )
        except ValueError as exc:
            messagebox.showwarning("Sai tham số", str(exc))
            return

        self._start_command(
            cmd,
            label=f"Đang vẽ biểu đồ so sánh ({map_name})...",
            on_success=lambda: ImageViewerWindow(self.root, [output_path], f"So sánh 6 chỉ số — {map_name}"),
        )

    def _start_training_curve_plot(self):
        initial_dir = EXPERIMENTS_DIR if EXPERIMENTS_DIR.exists() else ROOT
        csv_path = filedialog.askopenfilename(
            title="Chọn file training.csv",
            initialdir=str(initial_dir),
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not csv_path:
            return
        csv_file = Path(csv_path)
        output_path = csv_file.parent / "train_curve_gui.png"
        cmd = [
            sys.executable,
            str(ROOT / "tools" / "plot_comparison.py"),
            "train",
            str(csv_file),
            "--output",
            str(output_path),
        ]
        self._start_command(
            cmd,
            label="Đang vẽ đường cong huấn luyện...",
            on_success=lambda: ImageViewerWindow(self.root, [output_path], f"Đường cong học — {csv_file.parent.name}"),
        )

    def _start_learning_plots(self):
        initial_train = EXPERIMENTS_DIR if EXPERIMENTS_DIR.exists() else ROOT
        train_dir = filedialog.askdirectory(
            title="Chọn thư mục huấn luyện (chứa training.csv và *_q_table.json)",
            initialdir=str(initial_train),
        )
        if not train_dir:
            return
        initial_eval = RESULTS_DIR if RESULTS_DIR.exists() else ROOT
        eval_dir = filedialog.askdirectory(
            title="Chọn thư mục đánh giá (chứa metadata.json và actions.csv)",
            initialdir=str(initial_eval),
        )
        if not eval_dir:
            return

        out_dir = Path(train_dir) / "plots_gui"
        cmd = [
            sys.executable,
            str(ROOT / "tools" / "plot_learning.py"),
            "--train-dir", train_dir,
            "--eval-dir", eval_dir,
            "--output-dir", str(out_dir),
        ]

        def open_gallery():
            images = sorted(out_dir.glob("*.png"))
            if images:
                ImageViewerWindow(self.root, images, f"8 biểu đồ phân tích học — {Path(train_dir).name}")

        self._start_command(
            cmd,
            label="Đang vẽ 8 biểu đồ phân tích học...",
            on_success=open_gallery,
        )

    def _on_close(self):
        if self.process is not None and self.process.poll() is None:
            confirm = messagebox.askyesno(
                "Tiến trình đang chạy",
                "Vẫn còn một tiến trình đang chạy. Bạn có muốn dừng nó và đóng giao diện không?",
            )
            if not confirm:
                return
            self._stopped_by_user = True
            self._terminate_process_tree()
        if self._poll_job is not None:
            self.root.after_cancel(self._poll_job)
        self.root.destroy()


def main():
    root = tk.Tk()
    TrafficControlApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
