import json, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, f1_score, balanced_accuracy_score, cohen_kappa_score
from sklearn.model_selection import KFold

P = pd.read_csv("prediksi_per_subjek.csv")
rng = np.random.default_rng(42)
CNN = {"MobileNetV3": "CNN mobilenet_v3_large", "EfficientNet-B0": "CNN efficientnet_b0", "ResNet50": "CNN resnet50"}
ALL = {"LinReg tinggi+berat": "LinReg tinggi+berat", **CNN}
to_cls = lambda b: np.where(b < 3.41, 0, np.where(b < 5.46, 1, 2))
out = {}

# 1. Setara cm lingkar pinggang: balik rumus BRI dengan tinggi asli
def wc_from_bri(bri, h):
    e = np.clip((364.2 - bri) / 365.5, 0, 1)
    return np.pi * h * np.sqrt(1 - e ** 2)
chk = np.abs(wc_from_bri(P.BRI.values, P.height.values) - P.waist.values).max()
out["cek_inversi_cm"] = float(chk)
wc_rows = []
for s, d in [("testB", P[P.set == "testB"]), ("testA+B", P)]:
    for m, c in ALL.items():
        w = wc_from_bri(d[c].values, d.height.values); diff = w - d.waist.values
        sd = diff.std(ddof=1)
        wc_rows.append(dict(Set=s, Model=m, MAE_cm=np.abs(diff).mean(), Bias_cm=diff.mean(), LoA_bawah_cm=diff.mean() - 1.96 * sd,
                            LoA_atas_cm=diff.mean() + 1.96 * sd, Pct_dalam_3cm=np.mean(np.abs(diff) <= 3) * 100,
                            Pct_dalam_5cm=np.mean(np.abs(diff) <= 5) * 100))
WC = pd.DataFrame(wc_rows); WC.to_csv("r1_setara_cm.csv", index=False)

# 2. TOST ekuivalensi antar CNN (bootstrap CI 90% selisih MAE di dalam margin)
MARGIN = 0.05
d = P[P.set == "testB"].reset_index(drop=True)
# margin dalam cm (median): turunan numerik BRI terhadap WC pada data testB
dBRI_dWC = np.median([(364.2 - 365.5 * np.sqrt(1 - ((w + 0.5) / (np.pi * h)) ** 2)) - (364.2 - 365.5 * np.sqrt(1 - ((w - 0.5) / (np.pi * h)) ** 2)) for w, h in zip(d.waist, d.height)])
out["BRI_per_cm_pinggang_median_testB"] = float(dBRI_dWC)
out["margin_TOST_BRI"] = MARGIN; out["margin_TOST_cm"] = float(MARGIN / dBRI_dWC)
tost = []
for a, b in [("MobileNetV3", "ResNet50"), ("MobileNetV3", "EfficientNet-B0"), ("EfficientNet-B0", "ResNet50")]:
    for s, dd in [("testB", P[P.set == "testB"]), ("testA+B", P)]:
        dd = dd.reset_index(drop=True)
        ea = np.abs(dd.BRI - dd[CNN[a]]).values; eb = np.abs(dd.BRI - dd[CNN[b]]).values
        bs = [ (ea[i] - eb[i]).mean() for i in (rng.integers(0, len(ea), len(ea)) for _ in range(2000)) ]
        lo, hi = np.percentile(bs, [5, 95])
        # TOST t-test berpasangan
        diff = ea - eb; se = diff.std(ddof=1) / np.sqrt(len(diff))
        p1 = 1 - stats.t.cdf((diff.mean() + MARGIN) / se, len(diff) - 1)
        p2 = stats.t.cdf((diff.mean() - MARGIN) / se, len(diff) - 1)
        tost.append(dict(Set=s, A=a, B=b, Selisih=diff.mean(), CI90_bawah=lo, CI90_atas=hi, p_TOST=max(p1, p2),
                         Setara=("Ya" if (lo > -MARGIN and hi < MARGIN) else "Tidak")))
TOST = pd.DataFrame(tost); TOST.to_csv("r2_tost.csv", index=False)

# 3. LoA berbasis regresi (Bland & Altman 1999) + 4. kalibrasi linear (validasi silang 5-fold di data uji)
reg_rows, cal_rows = [], []
for s, dd in [("testB", P[P.set == "testB"]), ("testA+B", P)]:
    dd = dd.reset_index(drop=True)
    for m, c in ALL.items():
        y, p = dd.BRI.values, dd[c].values
        M, D = (y + p) / 2, p - y
        b1 = stats.linregress(M, D)
        res = D - (b1.intercept + b1.slope * M)
        b2 = stats.linregress(M, np.abs(res))
        for lvl in [2.5, 4.0, 6.0, 8.0]:
            bias = b1.intercept + b1.slope * lvl; half = 2.46 * (b2.intercept + b2.slope * lvl)
            reg_rows.append(dict(Set=s, Model=m, BRI=lvl, Bias=bias, LoA_bawah=bias - half, LoA_atas=bias + half))
        # kalibrasi: y ~ a + b*p, dilatih di 4/5, diuji di 1/5
        pc = np.zeros_like(p)
        for tr, te in KFold(5, shuffle=True, random_state=42).split(p):
            lr = stats.linregress(p[tr], y[tr]); pc[te] = lr.intercept + lr.slope * p[te]
        dc = pc - y
        cal_rows.append(dict(Set=s, Model=m, MAE_sebelum=np.abs(D).mean(), MAE_sesudah=np.abs(dc).mean(),
                             Bias_sebelum=D.mean(), Bias_sesudah=dc.mean(),
                             Slope_prop_sesudah=stats.linregress((y + pc) / 2, dc).slope,
                             p_prop_sesudah=stats.linregress((y + pc) / 2, dc).pvalue,
                             LoA_lebar_sebelum=3.92 * D.std(ddof=1), LoA_lebar_sesudah=3.92 * dc.std(ddof=1)))
REG = pd.DataFrame(reg_rows); REG.to_csv("r3_loa_regresi.csv", index=False)
CAL = pd.DataFrame(cal_rows); CAL.to_csv("r4_kalibrasi.csv", index=False)

# 5. Konsistensi kepala klasifikasi vs BRI terprediksi yang dipotong cut-off
cons = []
for s, dd in [("testB", P[P.set == "testB"]), ("testA+B", P)]:
    for m, c in CNN.items():
        head = dd[c + " kelas"].astype(int).values; thr = to_cls(dd[c].values); yc = dd.kelas.values
        cons.append(dict(Set=s, Model=m, Kesepakatan_pct=np.mean(head == thr) * 100, Kappa=cohen_kappa_score(head, thr),
                         MacroF1_kepala=f1_score(yc, head, average="macro"), MacroF1_cutoff=f1_score(yc, thr, average="macro"),
                         BalAcc_kepala=balanced_accuracy_score(yc, head), BalAcc_cutoff=balanced_accuracy_score(yc, thr),
                         Rendah_jadi_tinggi=int(((yc == 0) & (thr == 2)).sum() + ((yc == 0) & (head == 2)).sum()),
                         Tinggi_jadi_rendah=int(((yc == 2) & (thr == 0)).sum() + ((yc == 2) & (head == 0)).sum())))
CONS = pd.DataFrame(cons); CONS.to_csv("r5_konsistensi.csv", index=False)

# 6. testA vs testB: sebaran
out["sebaran"] = {s: dict(n=int(len(g)), BRI_sd=float(g.BRI.std()), BRI_mean=float(g.BRI.mean())) for s, g in P.groupby("set")}
json.dump(out, open("revisi_out.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(json.dumps(out, indent=1)); print(WC.round(2)); print(TOST.round(4)); print(REG[REG.Set == "testB"].round(3)); print(CAL.round(3)); print(CONS.round(3))
