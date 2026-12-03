import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker  # 副目盛り用に追加

# --- 論文用設定 ---
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 16
})

# --- 1. パラメータ設定 ---
delta = 0.01
C = 1.0
k = 4.0
rho = 0.0  # 相関パラメータ

resolution = 800
B_vals = np.linspace(1, 5, resolution)
ThC_vals = np.linspace(0, 20, resolution)
B, ThC = np.meshgrid(B_vals, ThC_vals)

# --- 2. 係数 alpha, beta の計算 ---
diff = B - k * C
ThB = 0.01 # 計算安定化のため微小値を設定

# 補助係数 A0, B0, C0
A0 = (k-2)*(k+1) / (k-1)**2
B0 = (k**2 + k*(1 - 2*rho) - 2) / (k-1)**2
C0 = k**2 * (k**2 - k - 2*rho) / (k-1)**2

# beta の計算
beta = (delta**2 * (k-2)**2 * (k+1) / (k**2 * (k-1))) * (
    -(diff**2) + (k*(1-rho) - 1)*ThB**2 - rho*k**2 * ThC**2
)

# alpha の計算
term_alpha_delta2 = (delta**2 * (k-1)*(k-2) / (2*k**2)) * (
    A0 * diff**2 + B0 * ThB**2 + C0 * ThC**2
)
alpha = delta * diff + term_alpha_delta2

# 平衡点 p*
with np.errstate(divide='ignore', invalid='ignore'):
    p_star = -alpha / beta

# --- 3. 厳密な相分類ロジック ---
# 0: D-dom, 1: Coexistence, 2: Bi-stability, 3: C-dom
phase_map = np.zeros_like(B, dtype=int)

# 定義に従った分類
c_dom = ((beta < 0) & (p_star >= 1)) | ((beta > 0) & (p_star <= 0))
d_dom = ((beta < 0) & (p_star <= 0)) | ((beta > 0) & (p_star >= 1))
coex  = (beta < 0) & (p_star > 0) & (p_star < 1)
bi    = (beta > 0) & (p_star > 0) & (p_star < 1)

phase_map[d_dom] = 3
phase_map[c_dom] = 0
phase_map[coex] = 1
phase_map[bi]   = 2

# --- 4. プロット ---
fig, ax = plt.subplots(figsize=(8, 7))
colors = ["#a2d2ff", "#92EE88", "#DDCC77", "#e5989b"] # 論文用カラー
cmap = ListedColormap(colors)

mesh = ax.pcolormesh(B, ThC, phase_map, cmap=cmap, shading='auto', rasterized=True)

# 目盛り・レイアウト設定
ax.tick_params(axis='both', which='major', 
               direction='in', 
               top=True, right=True, 
               labelsize=40,
               pad=10,
               width=2, length=12)

ax.set_axisbelow(False) # 目盛りを最前面に

# --- 【追加】 p* = 0.5 の等高線 (赤い点線) ---
# 割り算を避けるため alpha + 0.5 * beta = 0 のラインを引く
f_contour = alpha + 0.5 * beta
ax.contour(B, ThC, f_contour, levels=[0], colors='red', linestyles='-', linewidths=3.5)

# --- 副目盛り（Minor Ticks）の設定 ---
# 主目盛りを整数や大きな単位（1.0刻みなど）に固定
ax.xaxis.set_major_locator(ticker.MultipleLocator(1.0))
ax.yaxis.set_major_locator(ticker.MultipleLocator(1.0))

# 主目盛りの間を何分割するか設定（例：1.0の間を5分割＝0.2刻み）
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))

# 目盛りのデザイン設定
ax.tick_params(axis='both', which='major', direction='in', top=True, right=True, 
               labelsize=40, pad=15, width=1.5, length=12)
ax.tick_params(axis='both', which='minor', direction='in', top=True, right=True, 
               width=1.2, length=6) # 副目盛りは少し短く細く

plt.xlim(1, 5)
plt.ylim(0, 6)

plt.tight_layout()
plt.savefig("thetaC1.pdf", dpi=300)
plt.show()