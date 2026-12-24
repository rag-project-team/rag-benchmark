"""Streamlit giriş noktası.  Çalıştırma (repo kökünden):  streamlit run ui/app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "ui"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))  # rag_core ve style modülünü bulabilmek için

import streamlit as st  # noqa: E402

import style  # noqa: E402

st.set_page_config(page_title="RAG Karşılaştırma", page_icon=":material/hub:", layout="wide")
style.apply()

BASE = {"llm": "qwen3:4b-instruct", "embedding": "intfloat/multilingual-e5-small",
        "top_k": 3, "temperature": 0.0}
ss = st.session_state
for k, v in BASE.items():
    if "w_" + k not in ss:  # kenar çubuğu widget'larının ilk değeri
        ss["w_" + k] = ss.get(k, v)

# --- Kenar çubuğu: tüm sayfalarda geçerli ayarlar ---
with st.sidebar:
    st.markdown("### :material/hub: RAG Benchmark")
    st.caption("Türkçe ve İngilizce belgelerde RAG'li ve RAG'siz yanıtları karşılaştırma aracı.")
    st.divider()
    st.markdown("**Model ayarları**")
    st.text_input("Dil modeli (Ollama adı)", key="w_llm")
    st.selectbox(
        "Embedding modeli",
        ["intfloat/multilingual-e5-small", "intfloat/multilingual-e5-large", "BAAI/bge-m3"],
        key="w_embedding",
        help="İlk kullanımda model indirilir; e5-large ve bge-m3 birkaç dakika sürebilir.")
    st.slider("Getirilecek parça (k)", 1, 10, key="w_top_k")
    st.slider("Temperature", 0.0, 1.0, step=0.1, key="w_temperature")
    def reset():
        for k, v in BASE.items():
            ss["w_" + k] = v

    st.button("Deney ayarlarına dön", icon=":material/restart_alt:", on_click=reset, width="stretch")
    st.caption("Deneylerdeki temel ayar: qwen3:4b-instruct, e5-small, k=3, temperature 0.")

# Sayfalar ayarları bu anahtarlardan okur.
for k in BASE:
    ss[k] = ss["w_" + k]

pages = st.navigation([
    st.Page("pages/compare.py", title="Soru sor ve karşılaştır", icon=":material/compare_arrows:", default=True),
    st.Page("pages/results.py", title="Deney sonuçları", icon=":material/insights:"),
])
pages.run()
