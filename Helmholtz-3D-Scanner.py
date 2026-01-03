import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from scipy.special import ellipk, ellipe
import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ================= 0. 全局设置 =================
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文支持
plt.rcParams['axes.unicode_minus'] = False    # 负号支持

# ================= 1. 物理引擎 (X轴为轴线) =================
def calc_ring_field_vec(r, x_dist, R, I):
    """ 计算单匝线圈磁场：x_dist 是轴向距离 """
    mu0 = 4 * np.pi * 1e-7
    r = np.maximum(r, 1e-10) 
    alpha = np.sqrt((R + r)**2 + x_dist**2)
    beta = np.sqrt((R - r)**2 + x_dist**2)
    k2 = 4 * R * r / (alpha**2)
    K = ellipk(k2)
    E = ellipe(k2)
    
    # Bx: 轴向分量
    Bx = (mu0 * I / (2 * np.pi * alpha)) * (K + E * (R**2 - r**2 - x_dist**2) / (beta**2))
    # Br: 径向分量
    Br_val = (mu0 * I * x_dist / (2 * np.pi * r * alpha)) * (-K + E * (R**2 + r**2 + x_dist**2) / (beta**2))
    return Bx, Br_val

def calc_point_field(x, y, z, I, R, N, L):
    """ 计算空间点 (x, y, z) 的磁场，X为轴线 """
    # 这一点到 X 轴的垂直距离 rho
    rho = np.sqrt(y**2 + z**2)
    
    # 左线圈 (x = -L/2)
    Bx1, Br1 = calc_ring_field_vec(rho, x - (-L/2), R, I*N)
    # 右线圈 (x = +L/2)
    Bx2, Br2 = calc_ring_field_vec(rho, x - (L/2), R, I*N)
    
    # 矢量叠加
    Bx_total = Bx1 + Bx2
    Br_total_mag = Br1 + Br2
    
    # 总模量 |B|
    B_mag = np.sqrt(Bx_total**2 + Br_total_mag**2)
    
    # 为了画2D流线，需要径向分量 (Br) 和 轴向分量 (Bx)
    # 注意: 如果 rho=0 (在轴线上), 径向场为0
    # 如果 y<0 (在切面下半部分), 径向场投影需要反号，但这里我们只做模量和流线示意
    # 简单起见，返回 Bx 和 Br_total_mag 用于画图
    
    # 修正流线方向：当我们在YZ平面看时，径向场是从中心向外的
    # 如果是侧视图(X-Y)，y<0时 Br应为负
    if isinstance(y, np.ndarray):
        By_val = np.where(y < 0, -Br_total_mag, Br_total_mag)
    elif y < 0:
        By_val = -Br_total_mag
    else:
        By_val = Br_total_mag

    return B_mag, Bx_total, By_val

# ================= 2. 交互界面 =================
class FinalSwapSimulator:
    def __init__(self, root):
        self.root = root
        self.root.title("双线圈全空间3维仿真")
        self.root.geometry("1250x850")

        # --- 左侧控制面板 ---
        panel = ttk.Frame(root, padding=10)
        panel.pack(side=tk.LEFT, fill=tk.Y)

        # 1. 基础参数
        p_frame = ttk.LabelFrame(panel, text="1. 装置参数", padding=10)
        p_frame.pack(fill=tk.X, pady=5)
        self.entries = {}
        self.create_entry(p_frame, "电流 I (A):", "1.0")
        self.create_entry(p_frame, "半径 R (m):", "0.1")
        self.create_entry(p_frame, "匝数 N (匝):", "1000")
        self.create_entry(p_frame, "间距 L (m):", "0.2")

        # 2. 单点查询
        q_frame = ttk.LabelFrame(panel, text="2. 单点查询 (X为轴线)", padding=10)
        q_frame.pack(fill=tk.X, pady=5)
        self.q_entries = {}
        f1 = ttk.Frame(q_frame); f1.pack(fill=tk.X)
        ttk.Label(f1, text="X:").pack(side=tk.LEFT); self.qx = ttk.Entry(f1, width=5); self.qx.pack(side=tk.LEFT); self.qx.insert(0,"0")
        ttk.Label(f1, text="Y:").pack(side=tk.LEFT); self.qy = ttk.Entry(f1, width=5); self.qy.pack(side=tk.LEFT); self.qy.insert(0,"0")
        ttk.Label(f1, text="Z:").pack(side=tk.LEFT); self.qz = ttk.Entry(f1, width=5); self.qz.pack(side=tk.LEFT); self.qz.insert(0,"0")
        ttk.Button(q_frame, text="计算 B", command=self.query_point).pack(side=tk.LEFT, padx=5)
        self.lbl_result = ttk.Label(q_frame, text="...", foreground="blue")
        self.lbl_result.pack(side=tk.LEFT)

        # 3. 2D 视图
        v2d_frame = ttk.LabelFrame(panel, text="3. 侧面视图 (X-Y)", padding=10)
        v2d_frame.pack(fill=tk.X, pady=10)
        ttk.Button(v2d_frame, text="🔴 生成2D Z=0热力流线图", command=self.plot_2d_side_view).pack(fill=tk.X, ipady=5)

        # 4. 3D 扫描控制 (这里的滑块控制 X)
        s_frame = ttk.LabelFrame(panel, text="4. 3D 切片扫描 (拖动 X 轴)", padding=10)
        s_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(s_frame, text="拖动滑块改变 X 轴切片位置:").pack()
        # 滑块范围：从 -0.2 到 0.2 (覆盖两个线圈)
        self.slider_x = tk.Scale(s_frame, from_=-0.2, to=0.2, resolution=0.005, orient=tk.HORIZONTAL, length=200, command=self.update_plot_event)
        self.slider_x.set(0) # 默认为0 (中心)
        self.slider_x.pack(pady=5)
        ttk.Button(s_frame, text="重绘 3D 视图", command=self.init_plot).pack(fill=tk.X)
        
        ttk.Label(s_frame, text="* 显示的是 Y-Z 平面的磁场分布。\n* 拖动 X 滑块可观察不同位置的截面。", foreground="gray", justify=tk.LEFT).pack(pady=5)

        # --- 右侧绘图区 ---
        self.fig = plt.figure(figsize=(8, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.init_plot()

    def create_entry(self, parent, label, default):
        f = ttk.Frame(parent)
        f.pack(fill=tk.X, pady=2)
        ttk.Label(f, text=label, width=12).pack(side=tk.LEFT)
        e = ttk.Entry(f, width=10)
        e.insert(0, default)
        e.pack(side=tk.RIGHT, expand=True, fill=tk.X)
        self.entries[label] = e

    def get_params(self):
        try:
            return (float(self.entries["电流 I (A):"].get()),
                    float(self.entries["半径 R (m):"].get()),
                    float(self.entries["匝数 N (匝):"].get()),
                    float(self.entries["间距 L (m):"].get()))
        except: return None

    def query_point(self):
        params = self.get_params()
        if not params: return
        try:
            x, y, z = float(self.qx.get()), float(self.qy.get()), float(self.qz.get())
            B_mag, _, _ = calc_point_field(x, y, z, *params)
            self.lbl_result.config(text=f"{B_mag*1000:.2f} mT")
        except: pass

    # ================= 2D 侧面热力图 (X轴为横轴) =================
    def plot_2d_side_view(self):
        params = self.get_params()
        if not params: return
        I, R, N, L = params

        # 这里的网格对应 X-Y 平面 (侧视图)
        # 横轴是 X (轴线), 纵轴是 Y (径向)
        x_range = max(L, R) * 1.5
        y_range = R * 1.5
        x = np.linspace(-x_range, x_range, 100)
        y = np.linspace(-y_range, y_range, 80)
        X, Y = np.meshgrid(x, y)
        
        # 计算 Z=0 处的场
        B_mag, Bx, By = calc_point_field(X, Y, 0, I, R, N, L)
        B_mag = B_mag * 1000 

        plt.figure(figsize=(10, 6))
        limit_val = np.percentile(B_mag, 95) # 稍微自动适应一下颜色，但不硬切
        plt.pcolormesh(X, Y, B_mag, cmap='jet', shading='auto', vmax=limit_val)
        plt.colorbar(label='|B| (mT)')
        
        plt.streamplot(x, y, Bx, By, color='white', linewidth=1, density=1.5)
        
        # 侧视图里，线圈是上下两个点
        plt.plot([-L/2, -L/2], [R, -R], 'wo', markersize=6, markeredgecolor='k')
        plt.plot([L/2, L/2], [R, -R], 'wo', markersize=6, markeredgecolor='k')
        
        plt.title(f'2D 侧面热力流线图 (X轴为轴线)', fontsize=14)
        plt.xlabel('轴向位置 X (m)', fontsize=12)
        plt.ylabel('径向位置 Y (m)', fontsize=12)
        plt.axis('equal')
        plt.tight_layout()
        plt.show()

    # ================= 3D 扫描绘图 (Y-Z平面) =================
    def update_plot_event(self, val):
        self.plot_3d_slice(float(val))

    def init_plot(self):
        self.plot_3d_slice(self.slider_x.get())

    def plot_3d_slice(self, x_pos):
        # x_pos: 当前滑块的 X 坐标 (切片位置)
        params = self.get_params()
        if not params: return
        I, R, N, L = params

        self.ax.clear()
        
        # 3D 网格: 绘制 Y-Z 平面
        # Y 和 Z 的范围
        r_range = R * 1.5
        y = np.linspace(-r_range, r_range, 60)
        z = np.linspace(-r_range, r_range, 60)
        Y, Z = np.meshgrid(y, z)
        
        # 计算磁场: 传入当前的 x_pos, 以及 Y, Z 网格
        B_mag, _, _ = calc_point_field(x_pos, Y, Z, I, R, N, L)
        B_mag = B_mag * 1000 # mT
        
        # 直接绘制
        surf = self.ax.plot_surface(Y, Z, B_mag, cmap=cm.viridis, linewidth=0, antialiased=False)
        
        self.ax.set_title(f'3D 磁场地形 (切面 X={x_pos:.3f} m)', fontsize=12)
        self.ax.set_xlabel('Y (m)')
        self.ax.set_ylabel('Z (m)')
        self.ax.set_zlabel('|B| (mT)')
        
        # 视角调整
        self.ax.view_init(elev=30, azim=-60)
        self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = FinalSwapSimulator(root)
    root.mainloop()