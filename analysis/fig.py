import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GRID, TXT, TXT2 = "#257de0", "#f47230", "#e6e6e6", "#191919", "#666666"
P = pd.read_csv("prediksi_per_subjek.csv"); d = P[P.set == "testB"]
y, p = d.BRI.values, d["CNN mobilenet_v3_large"].values
# Figure 1
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
lim = [1, max(y.max(), p.max()) + 0.5]
ax[0].plot(lim, lim, color="#999999", lw=1, ls="--", zorder=1)
ax[0].scatter(y, p, s=14, color=BLUE, alpha=0.7, edgecolor="white", linewidth=0.5, zorder=2)
ax[0].set(xlim=lim, ylim=lim, xlabel="BRI reference (tape measure)", ylabel="BRI predicted (MobileNetV3)")
ax[0].set_title("(a) Predicted vs reference", loc="left", fontsize=9, color=TXT)
r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
ax[0].text(0.04, 0.95, f"MAE = {np.abs(y-p).mean():.3f}\nR² = {r2:.3f}\nn = {len(y)}", transform=ax[0].transAxes, va="top", color=TXT2, fontsize=8)
m, df = (y + p) / 2, p - y; b, sd = df.mean(), df.std(ddof=1)
ax[1].scatter(m, df, s=14, color=BLUE, alpha=0.7, edgecolor="white", linewidth=0.5, zorder=2)
for v, lab in [(b, f"Bias {b:+.2f}"), (b + 1.96 * sd, f"+1.96 SD {b+1.96*sd:.2f}"), (b - 1.96 * sd, f"−1.96 SD {b-1.96*sd:.2f}")]:
    ax[1].axhline(v, color="#666666" if "Bias" in lab else "#999999", lw=1, ls="-" if "Bias" in lab else "--", zorder=1)
    ax[1].text(m.max(), v + 0.05, lab.replace("-0", "−0"), ha="right", va="bottom", fontsize=7.5, color=TXT2, bbox=dict(facecolor="white", edgecolor="none", pad=1, alpha=0.85), zorder=3)
ax[1].axhline(0, color=GRID, lw=1, zorder=0)
ax[1].set(xlabel="Mean of reference and predicted BRI", ylabel="Predicted − reference BRI")
ax[1].set_title("(b) Bland–Altman", loc="left", fontsize=9, color=TXT)
fig.tight_layout(); fig.savefig("fig/Gambar1_MobileNetV3_scatter_BlandAltman.png", dpi=300); plt.close()

# Figure 2: MAE per BMI category
S = pd.read_csv("l8_subgrup.csv"); S = S[S.Faktor == "Kategori BMI"]
labels = ["<18.5", "18.5–24.9", "25–29.9", "≥30"]
x = np.arange(len(S)); w = 0.36
fig, ax = plt.subplots(figsize=(5.2, 3.2))
b1 = ax.bar(x - w/2 - 0.01, S["MAE LinReg tinggi+berat"], w, color=ORANGE, label="Linear regression (height + weight)")
b2 = ax.bar(x + w/2 + 0.01, S["MAE MobileNetV3"], w, color=BLUE, label="MobileNetV3 (silhouette + height)")
ax.set_xticks(x, [f"{l}\n(n={n})" for l, n in zip(labels, S.n)])
ax.set(xlabel="BMI category (kg/m²)", ylabel="MAE (BRI units)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig("fig/Gambar2_MAE_per_BMI.png", dpi=300); plt.close()

# Figure 3: confusion matrix MobileNetV3 testB
cm = np.array(json.load(open("analisis_out.json"))["confusion_testB"]["MobileNetV3"]["cm"])
fig, ax = plt.subplots(figsize=(3.6, 3.2))
ax.imshow(cm / cm.sum(1, keepdims=True), cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#257de0", "#0e3d7e"]), vmin=0, vmax=1)
names = ["Low", "Medium", "High"]
for i in range(3):
    for j in range(3):
        frac = cm[i, j] / cm[i].sum()
        ax.text(j, i, f"{cm[i,j]}\n({frac*100:.0f}%)", ha="center", va="center", fontsize=8, color="white" if frac > 0.5 else TXT)
ax.set_xticks(range(3), names); ax.set_yticks(range(3), names)
ax.set(xlabel="Predicted class", ylabel="Reference class")
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig("fig/Gambar3_ConfusionMatrix_MobileNetV3.png", dpi=300); plt.close()
print("ok")
