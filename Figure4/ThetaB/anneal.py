import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.ticker as ticker  # 副目盛り用に追加

# --- 論文用フォント設定 ---
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 16
})

# ==========================================
# 1. パラメータ設定
# ==========================================
delta = 0.01
C = 1.0
k = 4.0
theta_C = 0.0 

resolution = 800 
B_values = np.linspace(1, 5, resolution)
theta_B_values = np.linspace(0.0, 10, resolution) 
B_grid, theta_B_grid = np.meshgrid(B_values, theta_B_values)

# ==========================================
# 2. alpha, beta, p* の計算
# ==========================================
diff = B_grid - k * C

beta_coeff = (delta**2 * (k-2)**2 * (k+1)) / (k**2 * (k-1))
beta = beta_coeff * (-(diff**2) + (k-1) * theta_B_grid**2)

term_num_brackets = ((k-2)*(k+1)/(k-1)) * (diff**2) + (k+2)*(theta_B_grid**2) + (k**3)*(theta_C**2)
num_p_star = k**2 * (k-1) * diff + (delta * (k-1)*(k-2)/2) * term_num_brackets
den_p_star = delta * (k-2)**2 * (k+1) * (diff**2 - (k-1)*theta_B_grid**2)

# ゼロ除算回避
den_p_star_safe = den_p_star.copy()
den_p_star_safe[np.abs(den_p_star_safe) < 1e-12] = np.nan
p_star = num_p_star / den_p_star_safe

alpha = -beta * p_star
g0 = alpha
g1 = alpha + beta

# ==========================================
# 3. ゲーム分類
# ==========================================
phase_map = np.zeros_like(B_grid, dtype=int)
phase_map[(g0 >= 0) & (g1 >= 0)] = 0 # Harmony
phase_map[(g0 > 0) & (g1 < 0)] = 1  # Snowdrift
phase_map[(g0 < 0) & (g1 > 0)] = 2  # Coordination
phase_map[(g0 <= 0) & (g1 <= 0)] = 3 # PD

# ==========================================
# 4. プロット描画
# ==========================================
fig, ax = plt.subplots(figsize=(8, 7))

colors = ["#a2d2ff", "#82E0AA", "#F7DC6F", "#e5989b"]
cmap = ListedColormap(colors)

mesh = ax.pcolormesh(B_grid, theta_B_grid, phase_map, cmap=cmap, shading='auto', vmin=0, vmax=3, rasterized=True)

# 境界線
ax.contour(B_grid, theta_B_grid, g0, levels=[0], colors='black', linestyles='--', linewidths=2.5)
ax.contour(B_grid, theta_B_grid, g1, levels=[0], colors='black', linestyles='--', linewidths=2)

# p* = 1/2
f_contour = num_p_star - 0.5 * den_p_star
cp = ax.contour(B_grid, theta_B_grid, f_contour, levels=[0], colors='red', linestyles='-', linewidths=3.0)

# --- 副目盛り（Minor Ticks）の設定 ---
# 主目盛りを整数や大きな単位（1.0刻みなど）に固定
ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
ax.yaxis.set_major_locator(ticker.MultipleLocator(2.0))

# 主目盛りの間を何分割するか設定（例：1.0の間を5分割＝0.2刻み）
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))

# 目盛りのデザイン設定
ax.tick_params(axis='both', which='major', direction='in', top=True, right=True, 
               labelsize=40, pad=15, width=1.5, length=12)
ax.tick_params(axis='both', which='minor', direction='in', top=True, right=True, 
               width=1.2, length=6) # 副目盛りは少し短く細く

# # 軸ラベル（必要に応じて）
# ax.set_xlabel('$B$', fontsize=45)
# ax.set_ylabel(r'$\theta_B$', fontsize=45)

plt.tight_layout()
plt.savefig("PhaseDiagram_Comparison.pdf", dpi=600, bbox_inches='tight')
plt.show()