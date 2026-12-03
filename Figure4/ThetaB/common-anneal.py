import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker  # 副目盛り用に追加

# ==========================================
# 0. 論文用グローバル設定 (前回の設定と統一)
# ==========================================
plt.rcParams.update({
    "text.usetex": False,            
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"], # 前回の指定に合わせる    
    "mathtext.fontset": "stix",
    "font.size": 16,                  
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
theta_C = 0.0  # 今回は theta_C が固定

resolution = 800
# 描画範囲 (xlim, ylim) に合わせてグリッドを生成
B_values = np.linspace(1, 5, resolution)
theta_B_values = np.linspace(0.0, 16, resolution)

B_grid, theta_B_grid = np.meshgrid(B_values, theta_B_values)

# ==========================================
# 2. p* の計算
# ==========================================
numerator = k**2 * (k-1) * (B_grid - C*k)
denominator = delta * (k+1) * ((k-2)**2) * ((B_grid - C*k)**2 + theta_B_grid**2 + k**2 * theta_C**2)

# ゼロ除算回避（denominatorが0になることは実数範囲ではほぼない構造ですが念のため）
with np.errstate(divide='ignore', invalid='ignore'):
    p_star = 0.5 + numerator / denominator

# ==========================================
# 3. 領域の分類
# ==========================================
phase_map = np.zeros_like(p_star, dtype=int)
phase_map[p_star < 0] = 0        # Defection Dominance
phase_map[(p_star >= 0) & (p_star <= 1)] = 1  # Coexistence / Bistable
phase_map[p_star > 1] = 2        # Cooperation Dominance

# ==========================================
# 4. プロット描画
# ==========================================
fig, ax = plt.subplots(figsize=(8, 7)) # ジャーナルサイズに最適化

# 配色の統一 (前回と同じアカデミック・パレット)
colors = ["#e5989b", "#b7e4c7", "#a2d2ff"] 
cmap = ListedColormap(colors)

# ヒートマップ
mesh = ax.pcolormesh(B_grid, theta_B_grid, phase_map, cmap=cmap, 
                     shading='auto', vmin=0, vmax=2, rasterized=True)

# 境界線 (p*=0 は白の破線、p*=1 は黒の実線)
ax.contour(B_grid, theta_B_grid, p_star, levels=[0], colors='black', 
           linestyles='--', linewidths=2.0)
ax.contour(B_grid, theta_B_grid, p_star, levels=[1], colors='black', 
           linestyles='--', linewidths=2.0)

# --- 【追加】 p* = 0.5 の赤線を引く ---
# p_star = 0.5 + num/den なので、p*=0.5 となるのは num = 0 のとき
ax.contour(B_grid, theta_B_grid, numerator, levels=[0], colors='red', 
           linestyles='-', linewidths=3.0)

# ==========================================
# 5. 軸と目盛りの設定 (前回と完全統一)
# ==========================================
ax.set_xlim(1, 5)
ax.set_ylim(0, 10) # 指定されていた y の範囲

# 主目盛りを整数や大きな単位（1.0刻みなど）に固定
ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
ax.yaxis.set_major_locator(ticker.MultipleLocator(2.0))

# 主目盛りの間を5分割（例：1.0の間を5分割＝0.2刻み）
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))

# 目盛りのデザイン設定 (前回の tick_params を適用)
ax.tick_params(axis='both', which='major', direction='in', top=True, right=True, 
               labelsize=40, pad=15, width=1.5, length=12)
ax.tick_params(axis='both', which='minor', direction='in', top=True, right=True, 
               width=1.2, length=6) # 副目盛りは少し短く細く

ax.set_axisbelow(False) # 目盛りを最前面に

# ==========================================
# 6. 保存と表示
# ==========================================
plt.tight_layout()
plt.savefig("B-thetaB_phase_diagram.pdf", format='pdf', bbox_inches='tight', dpi=300)
plt.show()