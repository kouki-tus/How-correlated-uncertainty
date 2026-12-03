import glob
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# ==========================================
# 論文用プロットスタイル設定
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['xtick.major.width'] = 1.0
plt.rcParams['ytick.major.width'] = 1.0
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True
plt.rcParams['font.size'] = 18

# ===== パラメータ =====
thetaB = 4.0
thetaC = 4.0
target_B = "3.00"  # 特定のBの値を指定
mode = "rhoC"
min_count = 50
shade_std = True

# 探査対象のディレクトリ
directories = ["anneal", "quench"]
# カラーマップ（2色なので手動指定が見やすいです）
dir_colors = {"anneal": "royalblue", "quench": "firebrick"}

# ====== データ格納用 ======
# { "anneal": [df1, df2, ...], "quench": [df1, df2, ...] }
data_by_dir = {d: [] for d in directories}

for d in directories:
    pattern = os.path.join(d, f"bins_thetaB_{thetaB:.2f}_thetaC_{thetaC:.2f}_B_{target_B}_{mode}_*.txt")
    files = sorted(glob.glob(pattern))
    
    for path in files:
        try:
            df = pd.read_csv(
                path, comment="#", sep=r"\s+", engine="python", header=None,
                names=["p", "CovB", "CovC", "ppDeltaB", "ppDeltaC", "count", "meanXiB", "meanXiC"]
            )
            if not df.empty:
                df = df[df["count"] >= min_count].copy()
                if not df.empty:
                    data_by_dir[d].append(df.sort_values("p"))
        except Exception as e:
            print(f"Error reading {path}: {e}")

# ====== 統計処理関数 ======
def weighted_mean_std(group, value_col):
    w = group["count"].astype(float)
    x = group[value_col].astype(float)
    W = w.sum()
    if W <= 0: return pd.Series({"mean": np.nan, "std": np.nan})
    mean = (x * w).sum() / W
    std = np.sqrt((w * (x - mean) ** 2).sum() / W) if len(group) > 1 else 0.0
    return pd.Series({"mean": mean, "std": std})

# ====== プロット作成 ======
fig, ax = plt.subplots(figsize=(7, 5))

for d in directories:
    df_list = data_by_dir[d]
    if not df_list:
        print(f"Warning: No data for {d}")
        continue

    # 複数ファイルを1つに結合して統計計算
    for i, df in enumerate(df_list):
        df["__file_id__"] = i
    all_df = pd.concat(df_list, ignore_index=True)
    
    # 共分散の列を選択
    cov_col = "CovB" if mode == "rhoC" else "CovB"
    
    # グルーピングして集計
    agg = all_df.groupby("p").apply(lambda g: weighted_mean_std(g, cov_col)).reset_index()

    # 描画
    color = dir_colors[d]
    ax.plot(agg["p"], agg["mean"], label=d.capitalize(), color=color, linewidth=2.5)
    
    if shade_std:
        ax.fill_between(agg["p"], agg["mean"] - agg["std"], agg["mean"] + agg["std"], 
                        color=color, alpha=0.15, edgecolor='none')

# ====== レイアウト調整 ======
ax.set_xlabel(r"$p_C$ (cooperator fraction)", fontsize=22)
ylabel = r"$\mathrm{Cov}(\xi_{i,B}, s_i)$" if mode == "rhoC" else r"$\mathrm{Cov}(p_D, B)$"
ax.set_ylabel(ylabel, fontsize=22)

ax.axhline(0, color='black', linewidth=0.8, linestyle='-', alpha=0.3)
ax.set_xlim(0, 1)
ax.legend(loc="best", frameon=False, fontsize=20)

plt.tight_layout()

# 保存
outname = f"Comparison_Anl_Qnc_B{target_B}_{mode}.pdf"
plt.savefig(outname, dpi=300, bbox_inches='tight')
print(f"Saved: {outname}")
plt.show()