from __future__ import annotations

import time
from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image

from backend.ppe_detector import PPEDetector, PPEConfig


st.set_page_config(page_title="PPE Kontrol (Baret & Yelek)", layout="wide")

@st.cache_resource
def load_detector() -> PPEDetector:
    cfg = PPEConfig(
        present_threshold=0.30,
        suspect_threshold=0.05,
        infer_conf=0.05,
        infer_iou=0.45,
        infer_imgsz=1280,
    )
    return PPEDetector(cfg)


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = bgr[:, :, ::-1]
    return Image.fromarray(rgb)

st.title("🦺 PPE Kontrol Sistemi (Baret & Yelek)")
st.caption("Görsel yükle → model tespit etsin → VAR/YOK uyarısı verelim. Geçmiş sol panelde tutulur.")

detector = load_detector()

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.subheader("📌 Kontrol Geçmişi")

    if st.button("🧹 Geçmişi temizle"):
        st.session_state.history = []
        st.rerun()

    if not st.session_state.history:
        st.info("Henüz görsel kontrol edilmedi.")
    else:
        for item in reversed(st.session_state.history):
            st.markdown(f"**{item['time']}**")
            st.image(item["thumb"], use_container_width=True)
            st.write(item["summary"])
            st.divider()

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("1) Görsel Yükle")
    uploaded = st.file_uploader("PNG / JPG yükle", type=["png", "jpg", "jpeg"])


with col2:
    st.subheader("Sonuç")

if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Yüklenen Görsel", use_container_width=True)


    img_np = np.array(img)

    with st.spinner("Analiz ediliyor..."):
        out = detector.analyze(img_np)

    helmet_conf = out["helmet_conf"]
    vest_conf = out["vest_conf"]
    helmet_status = out["helmet_status"]
    vest_status = out["vest_status"]
    warning = out["warning"]
    annotated_bgr = out["annotated_bgr"]

    st.markdown("### Durum")

    # Baret
    if helmet_status == "VAR":
        st.success(f"🪖 Baret: VAR (conf={helmet_conf:.2f})")
    elif helmet_status == "ŞÜPHELİ":
        st.warning(f"🪖 Baret: ŞÜPHELİ (conf={helmet_conf:.2f})")
    else:
        st.error(f"🪖 Baret: YOK (conf={helmet_conf:.2f})")

    # Yelek
    if vest_status == "VAR":
        st.success(f"🦺 Yelek: VAR (conf={vest_conf:.2f})")
    elif vest_status == "ŞÜPHELİ":
        st.warning(f"🦺 Yelek: ŞÜPHELİ (conf={vest_conf:.2f})")
    else:
        st.error(f"🦺 Yelek: YOK (conf={vest_conf:.2f})")

    st.markdown("### Uyarı Mesajı")
    if warning.startswith("✅"):
        st.success(warning)
    else:
        st.error(warning)

    st.markdown("### İşaretlenmiş Görsel (Kutular)")
    if annotated_bgr is not None:
        annotated_pil = bgr_to_pil(annotated_bgr)
        st.image(annotated_pil, use_container_width=True)
    else:
        st.info("Bu görselde model kutu üretmedi (no detections).")

    # Geçmişe ekle
    thumb = img.copy()
    thumb.thumbnail((320, 320))
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    summary = f"🪖 {helmet_status} (conf={helmet_conf:.2f}) | 🦺 {vest_status} (conf={vest_conf:.2f})\n\n{warning}"

    st.session_state.history.append({
        "time": now,
        "thumb": pil_to_png_bytes(thumb),
        "summary": summary
    })
