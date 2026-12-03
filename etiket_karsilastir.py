import pandas as pd
from scipy.stats import spearmanr

t = pd.read_csv("data/tum_ozellikler.csv")
e = pd.read_csv("data/etiketler.csv")
t["gorsel"] = t["gorsel"].str.replace("images/", "", regex=False)
m = t.merge(e, on="gorsel").dropna(subset=["beklenen"])
print("gorsel sayisi:", len(m))

sonuc = []
for c in [x for x in t.columns if x != "gorsel"]:
    r, p = spearmanr(m[c], m["beklenen"])
    sonuc.append({"ozellik": c, "r": round(r, 2), "p": round(p, 3)})

print(pd.DataFrame(sonuc).sort_values("r", key=abs, ascending=False).to_string(index=False))