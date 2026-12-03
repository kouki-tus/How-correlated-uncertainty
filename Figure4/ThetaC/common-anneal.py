import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker  # 副目盛り用に追加


# ==========================================
# 0. 論文用グローバル設定
# ==========================================
# 1. 論文用グローバル設定を統一
plt.rcParams.update({
    "text.usetex": False,            
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"], # ここを合わせる
    "mathtext.fontset": "stix",
    "font.size": 16,                                   # ここを合わせる
    "axes.linewidth": 1.2,            
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
})

# ==========================================
# 1. パラメータ設定
# ==========================================
delta = 0.01
C = 1.0
k = 4.0
theta_B = 0.0 

resolution = 800  # 論文用には解像度を上げる
B_values = np.linspace(1, 5, resolution)
theta_C_values = np.linspace(0.0, 12, resolution) # 描画範囲に合わせる

B_grid, theta_C_grid = np.meshgrid(B_values, theta_C_values)

# ==========================================
# 2. p* の計算
# ==========================================
numerator = k**2 * (k-1) * (B_grid - C*k)
denominator = delta * (k+1) * ((k-2)**2) * ((B_grid - C*k)**2 + theta_B**2 + k**2 * theta_C_grid**2)

with np.errstate(divide='ignore', invalid='ignore'):
    p_star = 0.5 + numerator / denominator

# ==========================================
# 3. 領域の分類
# ==========================================
phase_map = np.zeros_like(p_star, dtype=int)
phase_map[p_star < 0] = 0        # Defection
phase_map[(p_star >= 0) & (p_star <= 1)] = 1  # Coexistence
phase_map[p_star > 1] = 2        # Cooperation

# ==========================================
# 4. プロット描画
# ==========================================
fig, ax = plt.subplots(figsize=(8, 7)) # ジャーナルサイズに最適化

# カラーパレットの選定（少し彩度を落としたアカデミックな配色）
# 赤: Defection, 緑: Coexistence, 青: Cooperation
colors = ["#e5989b", "#b7e4c7", "#a2d2ff"] 
cmap = ListedColormap(colors)

# ヒートマップ
mesh = ax.pcolormesh(B_grid, theta_C_grid, phase_map, cmap=cmap, 
                     shading='auto', vmin=0, vmax=2, rasterized=True)

# 境界線（白と黒で明確に分離）
ax.contour(B_grid, theta_C_grid, p_star, levels=[0], colors='black', 
           linestyles='--', linewidths=2.0)
ax.contour(B_grid, theta_C_grid, p_star, levels=[1], colors='black', 
           linestyles='--', linewidths=2.0)

# --- 【追加】 p* = 0.5 の赤線を引く ---
# 今回は numerator が B - 4 に比例するため、B=4 に垂直な線が引かれます
ax.contour(B_grid, theta_C_grid, numerator, levels=[0], colors='red', 
           linestyles='-', linewidths=3.0)

# 主目盛りを整数や大きな単位（1.0刻みなど）に固定
ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
ax.yaxis.set_major_locator(ticker.MultipleLocator(1.0))

# 主目盛りの間を5分割（例：1.0の間を5分割＝0.2刻み）
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))
# 目盛りのデザイン設定 (前回の tick_params を適用)
ax.tick_params(axis='both', which='major', direction='in', top=True, right=True, 
               labelsize=40, pad=15, width=1.5, length=12)
ax.tick_params(axis='both', which='minor', direction='in', top=True, right=True, 
               width=1.2, length=6) # 副目盛りは少し短く細く

ax.set_axisbelow(False) # 目盛りを最前面に

# 表示範囲の微調整
ax.set_xlim(1, 5)
ax.set_ylim(0, 6)

plt.tight_layout()

# 論文提出用：PDFで保存（ベクター形式）
plt.savefig("phase_diagram_B_thetaC.pdf", format='pdf', bbox_inches='tight', dpi=300)
plt.show()