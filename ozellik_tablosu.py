import os
import pandas as pd
from ozellikler import oku
from ozellik_seti import tum_ozellikler

satirlar = []
for klasor in ["images", "anket"]:
    for ad in sorted(os.listdir(klasor)):
        if not ad.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = oku(os.path.join(klasor, ad))
        ozel = tum_ozellikler(img)
        ozel["gorsel"] = klasor + "/" + ad
        satirlar.append(ozel)

t = pd.DataFrame(satirlar)
t = t[["gorsel"] + [c for c in t.columns if c != "gorsel"]].round(3)
t.to_csv("data/tum_ozellikler.csv", index=False)
print(t.to_string(index=False))