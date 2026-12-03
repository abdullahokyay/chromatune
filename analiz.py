import pandas as pd
from scipy.stats import spearmanr

d = pd.read_csv("data/geri_bildirim.csv")
print("toplam kayit:", len(d), "| kisi:", d["kullanici"].nunique())
print(d.groupby("kullanici").size().to_string())

if len(d) >= 5:
    for hedef, algi in [("hedef_energy", "algi_enerji"), ("hedef_valence", "algi_nese")]:
        r, p = spearmanr(d[hedef], d[algi])
        print(hedef, "ile", algi, "korelasyon:", round(r, 2), "p:", round(p, 3))

print("uyum ortalamasi:", round(d["uyum"].mean(), 2))
print("uyum 4 ve uzeri orani:", round((d["uyum"] >= 4).mean(), 2))
print(d["uyum"].value_counts().sort_index().to_string())