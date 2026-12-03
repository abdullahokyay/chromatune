import cv2
import numpy as np
from sklearn.cluster import KMeans

def baskin_renkler(img, k=5):
    oran = 80 / img.shape[1]
    kucuk = cv2.resize(img, (80, max(1, int(img.shape[0] * oran))))
    pikseller = cv2.cvtColor(kucuk, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(float)
    km = KMeans(n_clusters=k, n_init=3, random_state=0).fit(pikseller)
    sayilar = np.bincount(km.labels_, minlength=k)
    sira = np.argsort(sayilar)[::-1]
    return km.cluster_centers_[sira].astype(int), sayilar[sira] / sayilar.sum()

def palet_resmi(renkler, oranlar, genislik=600, yukseklik=60):
    palet = np.zeros((yukseklik, genislik, 3), dtype=np.uint8)
    x = 0
    for renk, oran in zip(renkler, oranlar):
        bitis = min(genislik, x + max(1, int(round(oran * genislik))))
        palet[:, x:bitis] = renk
        x = bitis
    if x < genislik:
        palet[:, x:] = renkler[-1]
    return palet

def kenar_haritasi(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gri = cv2.GaussianBlur(gri, (5, 5), 0)
    return cv2.Canny(gri, 100, 200)

def hsv_kanallari(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return (h.astype(np.float32) * 255 / 179).astype(np.uint8), s, v

def cizgi_yonleri(img):
    kenar = kenar_haritasi(img)
    cizgiler = cv2.HoughLinesP(kenar, 1, np.pi / 180, threshold=80, minLineLength=40, maxLineGap=10)
    ciz = img.copy()
    toplam = {"yatay": 0.0, "dikey": 0.0, "çapraz": 0.0}
    if cizgiler is None or len(cizgiler) == 0:
        return toplam, ciz, 0
    cizgiler = np.asarray(cizgiler).reshape(-1, 4)
    for x1, y1, x2, y2 in cizgiler:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        uzunluk = float(np.hypot(x2 - x1, y2 - y1))
        aci = np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))
        if aci < 20:
            toplam["yatay"] += uzunluk
        elif aci > 70:
            toplam["dikey"] += uzunluk
        else:
            toplam["çapraz"] += uzunluk
        cv2.line(ciz, (x1, y1), (x2, y2), (0, 255, 0), 2)
    genel = sum(toplam.values())
    oranlar = {k: v / genel for k, v in toplam.items()}
    return oranlar, ciz, len(cizgiler)

def esikleme(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gri = cv2.GaussianBlur(gri, (5, 5), 0)
    esik, otsu = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptif = cv2.adaptiveThreshold(gri, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
    parlak = cv2.threshold(gri, 220, 255, cv2.THRESH_BINARY)[1]
    parlak = cv2.morphologyEx(parlak, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    sayi, _ = cv2.connectedComponents(parlak)
    oran = float((parlak > 0).mean())
    return int(esik), otsu, adaptif, parlak, oran, sayi - 1

def isik_lekeleri(img):
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    ust = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cekirdek)
    maske = (ust > 60).astype(np.uint8) * 255
    sayi, _ = cv2.connectedComponents(maske)
    return float((maske > 0).mean()), sayi - 1, maske

_yolo_model = None

def nesne_tani(img, guven=0.25):
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO("yolo26n.pt")
    sonuc = _yolo_model(img, conf=guven, verbose=False)[0]
    adlar = [sonuc.names[int(k.cls)] for k in sonuc.boxes]
    return adlar, sonuc.plot()