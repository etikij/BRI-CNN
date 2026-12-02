import json, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, f1_score,
                             balanced_accuracy_score, accuracy_score, confusion_matrix)

P = pd.read_csv("prediksi_per_subjek.csv")
rng = np.random.default_rng(42)
B = 2000
MODELS = {"LinReg tinggi+berat": "LinReg tinggi+berat", "RandomForest siluet": "RandomForest siluet",
          "MobileNetV3": "CNN mobilenet_v3_large", "EfficientNet-B0": "CNN efficientnet_b0", "ResNet50": "CNN resnet50"}
CNN = ["MobileNetV3", "EfficientNet-B0", "ResNet50"]
to_cls = lambda b: np.where(b < 3.41, 0, np.where(b < 5.46, 1, 2))
SETS = {"testA": P[P.set == "testA"], "testB": P[P.set == "testB"], "testA+B": P}
out = {}

# ---- Cek reproduksi metrik dari ringkasan Colab
chk = {}
for s in ["testA", "testB"]:
    d = SETS[s]
    for m, c in MODELS.items():
        chk[f"{m}|{s}"] = round(mean_absolute_error(d.BRI, d[c]), 3)
out["cek_MAE"] = chk

# ---- Langkah 6: bootstrap CI dan uji berpasangan
def boot_ci(d, fn):
    n = len(d); vals = []
    idx_all = np.arange(n)
    for _ in range(B):
        i = rng.choice(idx_all, n, replace=True)
        vals.append(fn(d.iloc[i]))
    return np.percentile(vals, [2.5, 97.5])

ci_rows = []
for s in ["testA", "testB", "testA+B"]:
    d = SETS[s].reset_index(drop=True)
    for m, c in MODELS.items():
        mae = mean_absolute_error(d.BRI, d[c])
        lo, hi = boot_ci(d, lambda x: mean_absolute_error(x.BRI, x[c]))
        r2 = r2_score(d.BRI, d[c]); r2lo, r2hi = boot_ci(d, lambda x: r2_score(x.BRI, x[c]))
        if m in CNN:
            kc = c + " kelas"
            f1 = f1_score(d.kelas, d[kc], average="macro")
            f1lo, f1hi = boot_ci(d, lambda x: f1_score(x.kelas, x[kc], average="macro"))
        else:
            pc = to_cls(d[c].values)
            f1 = f1_score(d.kelas, pc, average="macro")
            f1lo, f1hi = boot_ci(d, lambda x: f1_score(x.kelas, to_cls(x[c].values), average="macro"))
        ci_rows.append(dict(Set=s, Model=m, n=len(d), MAE=mae, MAE_lo=lo, MAE_hi=hi, R2=r2, R2_lo=r2lo, R2_hi=r2hi,
                            MacroF1=f1, F1_lo=f1lo, F1_hi=f1hi))
CI = pd.DataFrame(ci_rows); CI.to_csv("l6_ci.csv", index=False)

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m)
    run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m - k) * p[i])); adj[i] = run
    return adj

cmp_rows = []
pairs = [(c, "LinReg tinggi+berat") for c in CNN] + [(c, "RandomForest siluet") for c in CNN] + \
        [("MobileNetV3", "ResNet50"), ("MobileNetV3", "EfficientNet-B0"), ("EfficientNet-B0", "ResNet50")]
for s in ["testB", "testA+B"]:
    d = SETS[s].reset_index(drop=True)
    rows = []
    for a, b in pairs:
        ea = np.abs(d.BRI - d[MODELS[a]]); eb = np.abs(d.BRI - d[MODELS[b]])
        diff = ea.mean() - eb.mean()
        lo, hi = boot_ci(pd.DataFrame({"a": ea, "b": eb}), lambda x: x.a.mean() - x.b.mean())
        p = stats.wilcoxon(ea, eb).pvalue
        rows.append(dict(Set=s, A=a, B=b, MAE_A=ea.mean(), MAE_B=eb.mean(), Selisih=diff, Sel_lo=lo, Sel_hi=hi, p=p))
    adj = holm([r["p"] for r in rows])
    for r, pa in zip(rows, adj):
        r["p_Holm"] = pa; r["Signifikan"] = "Ya" if pa < 0.05 else "Tidak"
    cmp_rows += rows
CMP = pd.DataFrame(cmp_rows); CMP.to_csv("l6_uji.csv", index=False)

# ---- Langkah 7: Bland-Altman, ICC(A,1), CCC, confusion matrix
def icc_a1(y, p):
    X = np.column_stack([y, p]); n, k = X.shape
    gm = X.mean(); ms_r = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)
    ms_c = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum()
    ms_e = sse / ((n - 1) * (k - 1))
    return (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n)

def ccc(y, p):
    return 2 * np.cov(y, p, bias=True)[0, 1] / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)

ba_rows, cm_out = [], {}
for s in ["testB", "testA+B"]:
    d = SETS[s].reset_index(drop=True)
    for m, c in MODELS.items():
        y, p = d.BRI.values, d[c].values
        diff, mean = p - y, (p + y) / 2
        bias, sd = diff.mean(), diff.std(ddof=1)
        sl = stats.linregress(mean, diff)
        icc = icc_a1(y, p)
        ilo, ihi = boot_ci(pd.DataFrame({"y": y, "p": p}), lambda x: icc_a1(x.y.values, x.p.values))
        ba_rows.append(dict(Set=s, Model=m, Bias=bias, SD=sd, LoA_bawah=bias - 1.96 * sd, LoA_atas=bias + 1.96 * sd,
                            Lebar_LoA=3.92 * sd, PropBias_slope=sl.slope, PropBias_p=sl.pvalue,
                            ICC=icc, ICC_lo=ilo, ICC_hi=ihi, CCC=ccc(y, p),
                            Pct_dalam_05=float(np.mean(np.abs(diff) <= 0.5) * 100)))
        if m in CNN and s == "testB":
            pc = d[c + " kelas"].values
            cm = confusion_matrix(d.kelas, pc, labels=[0, 1, 2])
            rec = cm.diagonal() / cm.sum(1); prec = cm.diagonal() / np.maximum(cm.sum(0), 1)
            cm_out[m] = dict(cm=cm.tolist(), recall=rec.tolist(), precision=prec.tolist())
BA = pd.DataFrame(ba_rows); BA.to_csv("l7_ba.csv", index=False)
out["confusion_testB"] = cm_out

# ---- Langkah 8: subgrup (testA+B, n=486)
d = P.copy()
d["BMI"] = d.weight / (d.height / 100) ** 2
d["Jenis kelamin"] = d.gender.map({"female": "Perempuan", "male": "Laki-laki"})
d["Kategori BMI"] = pd.cut(d.BMI, [0, 18.5, 25, 30, 100], right=False,
                           labels=["< 18,5 (kurus)", "18,5-24,9 (normal)", "25-29,9 (gemuk)", ">= 30 (obesitas)"])
t1, t2 = np.percentile(d.height, [33.33, 66.67])
d["Tinggi (tertil)"] = pd.cut(d.height, [0, t1, t2, 300], labels=[f"< {t1:.0f} cm", f"{t1:.0f}-{t2:.0f} cm", f">= {t2:.0f} cm"])
d["Kelas BRI asli"] = d.kelas.map({0: "Rendah (< 3,41)", 1: "Sedang (3,41-5,46)", 2: "Tinggi (>= 5,46)"})
SUB = ["Jenis kelamin", "Kategori BMI", "Tinggi (tertil)", "Kelas BRI asli"]
SM = ["LinReg tinggi+berat", "MobileNetV3", "EfficientNet-B0", "ResNet50"]
sub_rows, sub_tests = [], []
for g in SUB:
    for lv, dd in d.groupby(g, observed=True):
        r = dict(Faktor=g, Grup=str(lv), n=len(dd))
        for m in SM:
            e = dd[MODELS[m]] - dd.BRI
            r[f"MAE {m}"] = np.abs(e).mean(); r[f"Bias {m}"] = e.mean()
        sub_rows.append(r)
    groups = [np.abs(dd[MODELS["MobileNetV3"]] - dd.BRI).values for _, dd in d.groupby(g, observed=True)]
    test = stats.mannwhitneyu(*groups) if len(groups) == 2 else stats.kruskal(*groups)
    sub_tests.append(dict(Faktor=g, Uji="Mann-Whitney" if len(groups) == 2 else "Kruskal-Wallis", p=test.pvalue))
SUBDF = pd.DataFrame(sub_rows); SUBDF.to_csv("l8_subgrup.csv", index=False)
out["uji_subgrup_mobilenet"] = sub_tests
out["tertil_tinggi"] = [t1, t2]
# korelasi error MobileNet dengan BRI asli (regresi ke rata-rata)
e = d[MODELS["MobileNetV3"]] - d.BRI
out["korelasi_error_vs_BRI_mobilenet"] = stats.spearmanr(d.BRI, e)._asdict()
json.dump(out, open("analisis_out.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(CI.round(3)); print(CMP.round(4)); print(BA.round(3)); print(SUBDF.round(3))
