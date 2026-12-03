import io
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from gorsel_adimlari import baskin_renkler, palet_resmi, kenar_haritasi, hsv_kanallari, cizgi_yonleri

def goruntu_coz(dosya, genislik=800):
    ham = dosya.getvalue()
    img = cv2.imdecode(np.frombuffer(ham, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        try:
            pil = Image.open(io.BytesIO(ham)).convert("RGB")
        except Exception:
            return None
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    oran = genislik / img.shape[1]
    return cv2.resize(img, (genislik, int(img.shape[0] * oran)))

st.title("chromatune: işlem adımları")
dosya = st.file_uploader("Görsel seç", type=["jpg", "jpeg", "png", "webp", "avif"])

if dosya is not None:
    img = goruntu_coz(dosya)
    if img is None:
        st.error("Bu görsel okunamadı.")
        st.stop()

    st.subheader("1. Orijinal ve kenar haritası (Canny)")
    s1, s2 = st.columns(2)
    s1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Orijinal", width="stretch")
    s2.image(kenar_haritasi(img), caption="Kenarlar", width="stretch")

    st.subheader("2. HSV kanalları")
    h, s, v = hsv_kanallari(img)
    k1, k2, k3 = st.columns(3)
    k1.image(h, caption="Ton (H)", width="stretch")
    k2.image(s, caption="Doygunluk (S)", width="stretch")
    k3.image(v, caption="Parlaklık (V)", width="stretch")

    st.subheader("3. Baskın renkler (k-means)")
    renkler, oranlar = baskin_renkler(img)
    st.image(palet_resmi(renkler, oranlar), width="stretch")
    st.write(", ".join(f"#{r:02x}{g:02x}{b:02x} (%{o * 100:.0f})" for (r, g, b), o in zip(renkler, oranlar)))

    st.subheader("4. Çizgi yönleri (Hough)")
    yonler, cizili, adet = cizgi_yonleri(img)
    c1, c2 = st.columns(2)
    c1.image(cv2.cvtColor(cizili, cv2.COLOR_BGR2RGB), caption=f"{adet} çizgi bulundu", width="stretch")
    c2.bar_chart(pd.DataFrame({"oran": list(yonler.values())}, index=list(yonler.keys())))