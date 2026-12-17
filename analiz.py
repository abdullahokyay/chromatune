import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

d = pd.read_csv("data/geri_bildirim_v3.csv")
d["kisi_var"] = (d["oz_kisi_sayisi"] > 0).astype(int)

print("kayit:", len(d), "| oturum:", d["kullanici"].nunique())
print(d["kaynak"].value_counts().to_string())
print(d["formul_surumu"].value_counts().to_string())

print()
print("uyum puani, formul surumune gore:")
print(d.groupby("formul_surumu")["uyum"].agg(["count", "mean", "std"]).round(2).to_string())
if d["formul_surumu"].nunique() == 2:
    a = d[d["formul_surumu"] == "v1"]["uyum"]
    b = d[d["formul_surumu"] == "v2"]["uyum"]
    print("v1 ile v2 farki, mannwhitney p:", round(mannwhitneyu(a, b).pvalue, 3))

print()
print("insan var/yok, ortalama algilanan enerji:")
print(d.groupby("kisi_var")["algi_enerji"].agg(["count", "mean"]).round(2).to_string())
if d["kisi_var"].nunique() == 2:
    x = d[d["kisi_var"] == 1]["algi_enerji"]
    y = d[d["kisi_var"] == 0]["algi_enerji"]
    print("insanli gorseller daha enerjik mi, mannwhitney p:", round(mannwhitneyu(x, y, alternative="greater").pvalue, 3))

o = d[d["kaynak"] == "ornek"]
gor = o.groupby("dosya").agg(
    degerlendiren=("kullanici", "nunique"),
    enerji=("algi_enerji", "mean"),
    nese=("algi_nese", "mean"),
    v1=("hedef_energy_v1", "first"),
    v2=("hedef_energy_v2", "first"),
    valence=("hedef_valence", "first"),
    insan=("kisi_var", "first"),
).round(2)

print()
print(gor.to_string())

if len(gor) >= 6:
    for ad in ["v1", "v2"]:
        r, p = spearmanr(gor["enerji"], gor[ad])
        print("ortalama algilanan enerji ile formul", ad, "korelasyonu:", round(r, 2), "p:", round(p, 3))
    r, p = spearmanr(gor["nese"], gor["valence"])
    print("ortalama algilanan nese ile formul valence korelasyonu:", round(r, 2), "p:", round(p, 3))