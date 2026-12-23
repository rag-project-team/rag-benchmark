"""Streamlit giriş noktası.  Çalıştırma (repo kökünden):  streamlit run ui/app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # rag_core'u bulabilmek için

import streamlit as st  # noqa: E402

st.set_page_config(page_title="RAG Karşılaştırma", layout="wide")

# --- Kenar çubuğu: tüm sayfalarda geçerli ayarlar ---
with st.sidebar:
    st.header("Ayarlar")
    st.session_state["llm"] = st.text_input(
        "Dil modeli (Ollama adı)", value=st.session_state.get("llm", "qwen3:4b-instruct"))
    st.session_state["embedding"] = st.selectbox(
        "Embedding modeli",
        ["intfloat/multilingual-e5-small", "intfloat/multilingual-e5-large", "BAAI/bge-m3"],
        help="İlk kullanımda model indirilir; e5-large ve bge-m3 birkaç dakika sürebilir.")
    st.session_state["top_k"] = st.slider("Getirilecek parça (k)", 1, 10, 3)
    st.session_state["temperature"] = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
    st.caption("Deneylerdeki temel ayar: qwen3:4b-instruct, e5-small, k=3, temperature 0.")

pages = st.navigation([
    st.Page("pages/compare.py", title="Soru sor ve karşılaştır", default=True),
    st.Page("pages/results.py", title="Deney sonuçları"),
])
pages.run()
