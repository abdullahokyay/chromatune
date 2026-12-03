from ozellikler import parlaklik_doygunluk, renk_sicakligi, kontrast, canli_oran, kenar_yogunlugu
from gorsel_adimlari import cizgi_yonleri, esikleme, baskin_renkler, isik_lekeleri, nesne_tani

def tum_ozellikler(img, nesneler=None):
    if nesneler is None:
        nesneler, _ = nesne_tani(img)
    doygunluk, parlaklik = parlaklik_doygunluk(img)
    yonler, _, cizgi_adedi = cizgi_yonleri(img)
    guven = min(1.0, cizgi_adedi / 20)
    _, _, _, _, beyaz_oran, _ = esikleme(img)
    renkler, oranlar = baskin_renkler(img)
    isik_oran, isik_sayi, _ = isik_lekeleri(img)
    return {
        "parlaklik": parlaklik,
        "doygunluk": doygunluk,
        "sicaklik": renk_sicakligi(img),
        "kontrast": kontrast(img),
        "canli_oran": canli_oran(img),
        "kenar": kenar_yogunlugu(img),
        "yatay": yonler["yatay"] * guven,
        "dikey": yonler["dikey"] * guven,
        "capraz": yonler["çapraz"] * guven,
        "cizgi_adedi": cizgi_adedi,
        "beyaz_oran": beyaz_oran,
        "isik_oran": isik_oran,
        "isik_sayi": isik_sayi,
        "renk_cesitliligi": int((oranlar >= 0.1).sum()),
        "kisi_sayisi": nesneler.count("person"),
        "nesne_sayisi": len(nesneler),
    }