import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ==========================================
# 0. 核心修复：解决中文显示为小白框的问题
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

# ==========================================
# 1. 物理计算核心
# ==========================================
def calculate_B(x, I, R, N, L):
    """ 计算理论磁场 B (Tesla) """
    mu0 = 4 * np.pi * 1e-7
    A = (mu0 * N * I * (R**2)) / 2
    # 左右线圈叠加
    B_total = A / ((R**2 + (x + L/2)**2)**1.5) + \
              A / ((R**2 + (x - L/2)**2)**1.5)
    return B_total

# ==========================================
# 2. 图形界面
# ==========================================
class UniversalSimulator:
    def __init__(self, root):
        self.root = root
        self.root.title("霍尔效应仿真对比系统")
        self.root.geometry("1100x850")
        
        self.df = None
        
        # --- 左侧参数区 ---
        left_panel = ttk.Frame(root, padding=10)
        left_panel.pack(side=tk.LEFT, fill=tk.Y)
        
        # 1. 参数设置
        p_frame = ttk.LabelFrame(left_panel, text="1. 仿真参数", padding=10)
        p_frame.pack(fill=tk.X, pady=5)
        self.entries = {}
        self.create_input(p_frame, "电流 I (A):", "0.5")
        self.create_input(p_frame, "半径 R (m):", "0.1")
        self.create_input(p_frame, "匝数 N (匝):", "1000")
        self.create_input(p_frame, "间距 L (m):", "0.1")

        # 2. 数据导入与选择
        d_frame = ttk.LabelFrame(left_panel, text="2. 实验数据", padding=10)
        d_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(d_frame, text="导入 CSV 文件", command=self.load_csv).pack(fill=tk.X, pady=5)
        self.lbl_file = ttk.Label(d_frame, text="未加载文件", foreground="gray")
        self.lbl_file.pack()

        ttk.Separator(d_frame, orient='horizontal').pack(fill=tk.X, pady=10)

        # 列名选择下拉框
        ttk.Label(d_frame, text="选择 X轴 (位置):").pack(anchor="w")
        self.combo_x = ttk.Combobox(d_frame, state="readonly")
        self.combo_x.pack(fill=tk.X, pady=2)
        
        ttk.Label(d_frame, text="选择 Y轴 (电压):").pack(anchor="w")
        self.combo_y = ttk.Combobox(d_frame, state="readonly")
        self.combo_y.pack(fill=tk.X, pady=2)

        # 3. 运行按钮
        ttk.Button(left_panel, text="生成对比图", command=self.plot).pack(fill=tk.X, pady=20, ipady=10)
        
        # --- 右侧绘图区 ---
        self.figure, self.ax = plt.subplots(figsize=(8, 6))
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

    def create_input(self, parent, label, default):
        f = ttk.Frame(parent)
        f.pack(fill=tk.X, pady=2)
        ttk.Label(f, text=label, width=12).pack(side=tk.LEFT)
        e = ttk.Entry(f, width=10)
        e.insert(0, default)
        e.pack(side=tk.RIGHT, expand=True, fill=tk.X)
        self.entries[label] = e

    def load_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if not path: return
        try:
            self.df = pd.read_csv(path)
            self.lbl_file.config(text=path.split("/")[-1], foreground="green")
            
            # 更新下拉菜单
            cols = list(self.df.columns)
            self.combo_x['values'] = cols
            self.combo_y['values'] = cols
            
            # 智能预选
            for c in cols:
                if "位置" in c and "11" in c: self.combo_x.set(c)
                if "电压" in c and "11" in c: self.combo_y.set(c)
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def plot(self):
        try:
            # 1. 获取参数
            I = float(self.entries["电流 I (A):"].get())
            R = float(self.entries["半径 R (m):"].get())
            N = float(self.entries["匝数 N (匝):"].get())
            L = float(self.entries["间距 L (m):"].get())
            
            self.ax.clear()
            
            # 2. 处理实验数据
            exp_x_vals = None
            x_col = self.combo_x.get()
            y_col = self.combo_y.get()
            
            if x_col and y_col and self.df is not None:
                data = self.df[[x_col, y_col]].dropna()
                raw_x = data[x_col].values
                raw_y = data[y_col].values
                
                # 对齐中心
                if L > 0.15: center = (raw_x.min() + raw_x.max()) / 2
                else: center = raw_x[np.argmax(raw_y)]
                
                exp_x_vals = raw_x - center
                exp_y_vals = raw_y
                
                # === 修改这里：只显示“实际” ===
                self.ax.scatter(exp_x_vals, exp_y_vals, c='blue', alpha=0.5, s=20, label='实际')
            
            # 3. 计算仿真数据
            limit = max(abs(exp_x_vals.min()), abs(exp_x_vals.max())) * 1.1 if exp_x_vals is not None else L*2
            x_sim = np.linspace(-limit, limit, 500)
            B_sim = calculate_B(x_sim, I, R, N, L)
            
            # 4. 归一化并绘图
            if exp_x_vals is not None:
                scale = np.max(exp_y_vals) / np.max(B_sim)
                B_sim_scaled = B_sim * scale
                
                # === 修改这里：只显示“仿真” ===
                self.ax.plot(x_sim, B_sim_scaled, 'r-', linewidth=2.5, label='仿真')
            else:
                self.ax.plot(x_sim, B_sim * 1000, 'r-', label='仿真')

            # 5. 装饰
            self.ax.set_title(f"理论与实验对比 (L={L}m)", fontsize=14)
            self.ax.set_xlabel("位置 (m)", fontsize=12)
            self.ax.set_ylabel("强度 (归一化)", fontsize=12)
            
            # 这里设置图例位置
            self.ax.legend(fontsize=12)
            self.ax.grid(True, linestyle='--', alpha=0.6)
            self.canvas.draw()
            
        except ValueError:
            messagebox.showerror("错误", "参数必须是数字！")

if __name__ == "__main__":
    root = tk.Tk()
    app = UniversalSimulator(root)
    root.mainloop()