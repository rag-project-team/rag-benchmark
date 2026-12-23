"""Repodaki deney sonuçlarını (CSV) gösterir. Model çalıştırmaz."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig")


st.title("Deney sonuçları")
tab1, tab2, tab3 = st.tabs(["Voyager: RAG vs RAG'siz", "Amazon: TR vs EN", "Embedding karşılaştırması"])

with tab1:
    s = read(R / "rag_vs_no_rag" / "summary_v1.csv")
    counts = pd.DataFrame({
        "RAG'li": s["correctness_rag"].value_counts(),
        "RAG'siz": s["correctness_no_rag"].value_counts(),
    }).reindex(["correct", "partial", "incorrect", "abstain"]).fillna(0).astype(int)
    st.markdown("**İnsan etiketi: doğruluk (15 soru)**")
    st.bar_chart(counts, stack=False)
    c1, c2, c3 = st.columns(3)
    c1.metric("Halüsinasyon (RAG'li)", int((s["hallucination_rag"] == "yes").sum()))
    c2.metric("Halüsinasyon (RAG'siz)", int((s["hallucination_no_rag"] == "yes").sum()))
    c3.metric("Ort. faithfulness (RAG'li)",
              f"{pd.to_numeric(s['faithfulness_rag'], errors='coerce').mean():.2f}")
    rk = read(R / "retrieval_k.csv")
    st.markdown("**Retrieval: k'ya göre kanıt bulma oranı (13 soru)**")
    st.dataframe(pd.DataFrame({k: [rk[f"hit@{k}"].mean(), rk[f"full@{k}"].mean()] for k in [1, 3, 5]},
                              index=["hit@k", "full@k"]).style.format("{:.0%}"))
    with st.expander("Soru bazında tablo"):
        st.dataframe(s, hide_index=True)

with tab2:
    A = R / "amazon_tr_vs_en"
    s = read(A / "summary_labels.csv")
    counts = pd.DataFrame({
        "EN": s["correctness_en"].value_counts(),
        "TR": s["correctness_tr"].value_counts(),
    }).reindex(["correct", "partial", "incorrect", "abstain"]).fillna(0).astype(int)
    st.markdown("**İnsan etiketi: doğruluk (25 soru çifti)**")
    st.bar_chart(counts, stack=False)
    rows = []
    for lang in ["en", "tr"]:
        rk = read(A / f"retrieval_k_{lang}.csv")
        rows.append({"dil": lang.upper(), **{f"full@{k}": rk[f"full@{k}"].mean() for k in [1, 3, 10]}})
    st.markdown("**Retrieval (22 soru, 240 parça)**")
    st.dataframe(pd.DataFrame(rows).set_index("dil").style.format("{:.0%}"))
    st.markdown("**Maliyet: ortalama token ve süre**")
    st.dataframe(read(A / "token_summary.csv"), hide_index=True)

with tab3:
    p = R / "embedding_comparison" / "summary.csv"
    if p.exists():
        st.dataframe(read(p), hide_index=True)
    else:
        st.info("results/embedding_comparison/summary.csv bulunamadı. "
                "experiment/embedding-comparison dalı main'e birleştirilince burada görünür.")
