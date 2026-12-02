"""Screening metrics (Table 7) from per-subject predictions.
Usage: python analysis_screening.py ablation_prediksi_per_subjek.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

COL = "Lengkap (depan+samping+tinggi) s42"
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "ablation_prediksi_per_subjek.csv")
rows = []
for t in ["testB", "testA"]:
    s = d[d.set == t]
    men = s.gender.str.lower().str.startswith("m")
    targets = {"High BRI (>= 5.46)": np.full(len(s), 5.46),
               "At least medium (>= 3.41)": np.full(len(s), 3.41),
               "Asian MetS (men 3.86, women 3.60)": np.where(men, 3.86, 3.60)}
    for name, cut in targets.items():
        y, p = s.BRI.values >= cut, s[COL].values >= cut
        tp, fn, fp, tn = (y & p).sum(), (y & ~p).sum(), (~y & p).sum(), (~y & ~p).sum()
        rows.append(dict(set=t, target=name, positives=int(y.sum()), n=len(s), sensitivity=tp / (tp + fn),
                         specificity=tn / (tn + fp), PPV=tp / max(tp + fp, 1), NPV=tn / max(tn + fn, 1),
                         AUC=roc_auc_score(y, s[COL].values - cut)))
print(pd.DataFrame(rows).round(3).to_string(index=False))
