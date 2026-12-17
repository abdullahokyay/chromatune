import io
import os
import random
import uuid
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from eslestir import gorselden_muzige, sinirla
from ozellikler import oku, parlaklik_doygunluk, renk_sicakligi, kontrast, canli_oran
from gorsel_adimlari import baskin_renkler, palet_resmi, kenar_haritasi, hsv_kanallari, cizgi_yonleri, esikleme, nesne_tani
from ozellik_seti import tum_ozellikler
from formul import enerji_v2
from urllib.parse import quote_plus

st.set_page_config(page_title="chromatune", page_icon="🎨", layout="wide")

GERI_BILDIRIM = "data/geri_bildirim_v3.csv"

st.markdown(
    """
    <style>
    .baslik {
        font-size: 3.2rem;
        font-weight: 800;
        line-height: 1.1;
        background: linear-gradient(90deg, #ff6b6b, #feca57, #1dd1a1, #54a0ff, #a55eea);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .alt-baslik {
        opacity: 0.75;
        margin-bottom: 1.4rem;
    }
    .renk-seridi {
        height: 16px;
        border-radius: 8px;
        margin: 0.6rem 0 1rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def sarkilari_yukle():
    return pd.read_csv("data/turkce_sarkilar.csv")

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

def aciklama_parcalari(doygunluk, parlaklik, sicaklik, kon):
    parcalar = []
    parcalar.append("parlak" if parlaklik > 0.5 else "karanlık")
    parcalar.append("canlı renkli" if doygunluk > 0.45 else "soluk renkli")
    if sicaklik > 0.2:
        parcalar.append("sıcak tonlu")
    elif sicaklik < -0.2:
        parcalar.append("soğuk tonlu")
    else:
        parcalar.append("nötr tonlu")
    parcalar.append("yüksek kontrastlı" if kon > 0.5 else "düşük kontrastlı")
    return parcalar

def seritle(renkler, oranlar):
    durak = []
    toplam = 0.0
    for (r, g, b), o in zip(renkler, oranlar):
        durak.append(f"rgb({int(r)},{int(g)},{int(b)}) {toplam * 100:.0f}% {(toplam + o) * 100:.0f}%")
        toplam += float(o)
    return "linear-gradient(90deg, " + ", ".join(durak) + ")"

def kaydet(satir):
    var = os.path.exists(GERI_BILDIRIM)
    pd.DataFrame([satir]).to_csv(GERI_BILDIRIM, mode="a", header=not var, index=False, encoding="utf-8")

@st.fragment
def oynatici(oneriler):
    adlar = [f"{s['track_name']} — {s['artists']}" for _, s in oneriler.iterrows()]
    secim = st.radio("Dinlemek için bir şarkı seç", range(len(adlar)), format_func=lambda i: adlar[i])
    st.iframe("https://open.spotify.com/embed/track/" + oneriler.iloc[secim]["track_id"], height=152)

if "kullanici" not in st.session_state:
    st.session_state["kullanici"] = uuid.uuid4().hex[:8]

with st.sidebar:
    test_modu = st.checkbox("Test modu (önce soruları sor, cevapları kaydet)", value=True)
    st.markdown("**Nasıl çalışır?**")
    st.markdown(
        "1. Görselden OpenCV ile parlaklık, renk, kenar ve çizgi özellikleri çıkarılır\n"
        "2. YOLO ile görseldeki kişi ve nesneler bulunur\n"
        "3. Bunlardan neşe ve enerji değeri hesaplanır\n"
        "4. 974 Türkçe şarkı arasından en yakın 5'i önerilir"
    )

st.markdown('<div class="baslik">chromatune</div>', unsafe_allow_html=True)
st.markdown('<div class="alt-baslik">Görselden ruh halini çıkar, ona uyan Türkçe şarkıları bul.</div>', unsafe_allow_html=True)

sarkilar = sarkilari_yukle()
model = NearestNeighbors().fit(sarkilar[["valence", "energy"]].values)
ornekler = sorted(a for a in os.listdir("anket") if a.lower().endswith(".jpg"))

kaynak = st.radio("Görsel kaynağı", ["Hazır örneklerden seç", "Kendi görselimi yükle"], horizontal=True)

img = None
ad = None
fid = None

if kaynak == "Kendi görselimi yükle":
    dosya = st.file_uploader("Görsel seç", type=["jpg", "jpeg", "png", "webp", "avif"])
    if dosya is not None:
        img = goruntu_coz(dosya)
        if img is None:
            st.error("Bu görsel okunamadı, başka bir dosya dene.")
            st.stop()
        ad = dosya.name
        fid = "yukle_" + str(dosya.file_id)
else:
    secim = st.selectbox("Örnek görsel", ornekler, index=None, placeholder="Bir görsel seç")
    if secim is not None:
        img = oku(os.path.join("anket", secim))
        ad = secim
        fid = "ornek_" + secim

if img is not None:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if test_modu:
        algi_anahtar = "algi_" + fid
        if algi_anahtar not in st.session_state:
            sol0, sag0 = st.columns([1, 1], gap="large")
            sol0.image(rgb, width="stretch")
            with sag0:
                with st.form("algi_formu_" + fid):
                    st.subheader("Önce sen söyle")
                    st.write("Bu görsel sana ne hissettiriyor?")
                    e_algi = st.radio("Sakin (1) ↔ Enerjik (5)", [1, 2, 3, 4, 5], index=None, horizontal=True)
                    n_algi = st.radio("Hüzünlü (1) ↔ Neşeli (5)", [1, 2, 3, 4, 5], index=None, horizontal=True)
                    devam = st.form_submit_button("Önerileri göster")
                if devam:
                    if e_algi is None or n_algi is None:
                        st.warning("İki soruyu da cevapla.")
                    else:
                        st.session_state[algi_anahtar] = (e_algi, n_algi)
                        st.rerun()
            st.stop()
        e_algi, n_algi = st.session_state[algi_anahtar]

    surum_anahtar = "surum_" + fid
    if surum_anahtar not in st.session_state:
        st.session_state[surum_anahtar] = random.choice(["v1", "v2"])
    surum = st.session_state[surum_anahtar]

    nesne_anahtar = "nesne_" + fid
    if nesne_anahtar not in st.session_state:
        with st.spinner("Görsel inceleniyor..."):
            st.session_state[nesne_anahtar] = nesne_tani(img)
    nesneler, kutulu = st.session_state[nesne_anahtar]
    kisi = nesneler.count("person")

    renk_anahtar = "renk_" + fid
    if renk_anahtar not in st.session_state:
        st.session_state[renk_anahtar] = baskin_renkler(img)
    renkler, oranlar = st.session_state[renk_anahtar]

    doygunluk, parlaklik = parlaklik_doygunluk(img)
    sicaklik = renk_sicakligi(img)
    kon = kontrast(img)
    canli = canli_oran(img)
    v1_nese, v1_enerji = gorselden_muzige(img)
    v2_enerji = enerji_v2(kisi, kon)
    if surum == "v1":
        v, e = v1_nese, v1_enerji
    else:
        v, e = v1_nese, v2_enerji

    parcalar = aciklama_parcalari(doygunluk, parlaklik, sicaklik, kon)

    sol, sag = st.columns([1, 1.1], gap="large")
    with sol:
        st.image(rgb, width="stretch")
        st.markdown(f'<div class="renk-seridi" style="background:{seritle(renkler, oranlar)}"></div>', unsafe_allow_html=True)
    with sag:
        st.subheader("Görselin ruh hali")
        st.markdown(" ".join(f":blue-badge[{p}]" for p in parcalar))
        m1, m2 = st.columns(2)
        m1.metric("Neşe (valence)", f"{v:.2f}")
        m2.metric("Enerji", f"{e:.2f}")
        st.progress(float(np.clip(v, 0, 1)), text="neşe")
        st.progress(float(np.clip(e, 0, 1)), text="enerji")

    idx = model.kneighbors([[v, e]], n_neighbors=5, return_distance=False)[0]
    oneriler = sarkilar.iloc[idx]

    sekme_sarki, sekme_analiz, sekme_adim = st.tabs(["🎵 Şarkılar", "🔍 Görselden ne çıkardık", "🧪 İşlem adımları"])

    with sekme_sarki:
        for _, s in oneriler.iterrows():
            link = "https://open.spotify.com/track/" + s["track_id"]
            arama = quote_plus(f"{s['track_name']} {str(s['artists']).replace(';', ' ')}")
            yt_link = "https://music.youtube.com/search?q=" + arama
            with st.container(border=True):
                a, b, c, d, g = st.columns([3, 1, 1, 1.4, 1.8])
                a.markdown(f"**{s['track_name']}**  \n{s['artists']}")
                b.metric("Neşe", f"{s['valence']:.2f}")
                c.metric("Enerji", f"{s['energy']:.2f}")
                d.link_button("Spotify'da aç", link)
                g.link_button("YouTube Music'te ara", yt_link)
        oynatici(oneriler)

    with sekme_analiz:
        ozellikler = pd.DataFrame(
            {
                "değer": [
                    sinirla((parlaklik - 0.2) / 0.6),
                    sinirla(doygunluk),
                    sinirla((sicaklik + 1) / 2),
                    sinirla((kon - 0.3) / 0.3),
                    sinirla(canli / 0.5),
                ]
            },
            index=["parlaklık", "doygunluk", "sıcaklık", "kontrast", "canlı renk oranı"],
        )
        st.bar_chart(ozellikler)
        st.write(f"Görselde {kisi} kişi, toplam {len(nesneler)} nesne bulundu.")
        st.write(f"Bu yüzden hedef neşe **{v:.2f}**, hedef enerji **{e:.2f}**.")

    with sekme_adim:
        st.markdown("**1. Orijinal ve kenar haritası (Canny)**")
        s1, s2 = st.columns(2)
        s1.image(rgb, caption="Orijinal", width="stretch")
        s2.image(kenar_haritasi(img), caption="Kenarlar", width="stretch")
        st.markdown("**2. HSV kanalları**")
        h_k, s_k, v_k = hsv_kanallari(img)
        k1, k2, k3 = st.columns(3)
        k1.image(h_k, caption="Ton (H)", width="stretch")
        k2.image(s_k, caption="Doygunluk (S)", width="stretch")
        k3.image(v_k, caption="Parlaklık (V)", width="stretch")
        st.markdown("**3. Baskın renkler (k-means)**")
        st.image(palet_resmi(renkler, oranlar), width="stretch")
        st.markdown("**4. Çizgi yönleri (Hough)**")
        yonler, cizili, adet = cizgi_yonleri(img)
        c1, c2 = st.columns(2)
        c1.image(cv2.cvtColor(cizili, cv2.COLOR_BGR2RGB), caption=f"{adet} çizgi bulundu", width="stretch")
        c2.bar_chart(pd.DataFrame({"oran": list(yonler.values())}, index=list(yonler.keys())))
        st.markdown("**5. Eşikleme (Otsu, uyarlanabilir, parlak bölgeler)**")
        esik, otsu, adaptif, parlak_b, parlak_oran, parlak_sayi = esikleme(img)
        e1, e2, e3 = st.columns(3)
        e1.image(otsu, caption=f"Otsu (eşik {esik})", width="stretch")
        e2.image(adaptif, caption="Uyarlanabilir", width="stretch")
        e3.image(parlak_b, caption=f"Parlak bölgeler: {parlak_sayi} adet, %{parlak_oran * 100:.1f}", width="stretch")
        st.markdown("**6. Nesne tanıma (YOLO)**")
        n1, n2 = st.columns(2)
        n1.image(cv2.cvtColor(kutulu, cv2.COLOR_BGR2RGB), caption=f"{len(nesneler)} nesne bulundu", width="stretch")
        if nesneler:
            n2.bar_chart(pd.Series(nesneler).value_counts())
        else:
            n2.write("Hiçbir nesne bulunamadı.")

    if test_modu:
        st.divider()
        kayit_anahtar = "kayit_" + fid
        if st.session_state.get(kayit_anahtar):
            st.success("Cevapların kaydedildi, teşekkürler! Başka bir görsel deneyebilirsin.")
        else:
            with st.form("uyum_formu_" + fid):
                uyum = st.radio("Bu şarkılar görsele uydu mu? (1 = hiç, 5 = çok)", [1, 2, 3, 4, 5], index=None, horizontal=True)
                gonder = st.form_submit_button("Gönder")
            if gonder:
                if uyum is None:
                    st.warning("Bir puan seç.")
                else:
                    satir = {
                        "zaman": pd.Timestamp.now().isoformat(timespec="seconds"),
                        "kullanici": st.session_state["kullanici"],
                        "kaynak": "ornek" if fid.startswith("ornek_") else "yukleme",
                        "dosya": ad,
                        "formul_surumu": surum,
                        "hedef_valence": round(v, 3),
                        "hedef_energy": round(e, 3),
                        "hedef_energy_v1": round(v1_enerji, 3),
                        "hedef_energy_v2": round(v2_enerji, 3),
                        "algi_enerji": e_algi,
                        "algi_nese": n_algi,
                        "uyum": uyum,
                        "oneriler": ";".join(oneriler["track_id"]),
                    }
                    for ozellik_adi, deger in tum_ozellikler(img, nesneler).items():
                        satir["oz_" + ozellik_adi] = round(float(deger), 4)
                    kaydet(satir)
                    st.session_state[kayit_anahtar] = True
                    st.rerun()