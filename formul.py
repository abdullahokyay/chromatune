import numpy as np
from eslestir import gorselden_muzige

def enerji_v2(kisi_sayisi, kontrast_degeri):
    kisi_var = 1.0 if kisi_sayisi > 0 else 0.0
    tahmin = 0.387 + 1.556 * kisi_var + 3.065 * kontrast_degeri
    return float(np.clip((tahmin - 1) / 3, 0, 1))