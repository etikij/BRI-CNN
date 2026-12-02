import pandas as pd, numpy as np
from scipy.stats import wilcoxon
def holm(p):
    p=np.asarray(p); o=np.argsort(p); m=len(p); out=np.empty(m); run=0
    for i,k in enumerate(o):
        run=max(run,min(1,(m-i)*p[k])); out[k]=run
    return out
d=pd.read_csv("ablation_prediksi_per_subjek.csv")
F="Lengkap (depan+samping+tinggi) s42"
V={"Frontal + height":"Depan saja + tinggi s42","Lateral + height":"Samping saja + tinggi s42","No height":"Depan+samping tanpa tinggi s42","+ weight":"Depan+samping+tinggi+berat s42"}
rng=np.random.default_rng(42); rows=[]
for t in ["testB","testA"]:
    s=d[d.set==t]; ef=(s[F]-s.BRI).abs().values
    # seed spread for full
    for name,c in V.items():
        ev=(s[c]-s.BRI).abs().values; diff=ev-ef
        bs=[diff[rng.integers(0,len(diff),len(diff))].mean() for _ in range(2000)]
        p=wilcoxon(ev,ef).pvalue
        rows.append(dict(set=t,variant=name,n=len(s),MAE_full_s42=ef.mean(),MAE_var=ev.mean(),diff=diff.mean(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),p=p))
r=pd.DataFrame(rows)
r["p_holm"]=np.concatenate([holm(g.p.values) for _,g in r.groupby("set",sort=False)])
pd.set_option("display.width",200); print(r.round(4))
r.to_csv("uji_ablation.csv",index=False)
# full seeds MAE
for t in ["testA","testB"]:
    s=d[d.set==t]; print(t,[round((s[f"Lengkap (depan+samping+tinggi) s{k}"]-s.BRI).abs().mean(),3) for k in (42,1,2)])
