"""Repodaki deney sonuçlarını (CSV) gösterir. Model çalıştırmaz."""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import style

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
LABELS = {"correct": "doğru", "partial": "kısmen", "incorrect": "yanlış", "abstain": "cevapsız"}


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def correctness_chart(s, columns):
    """columns: {"RAG'li": "correctness_rag", ...} -> gruplu çubuk grafik."""
    rows = []
    for name, c in columns.items():
        vc = s[c].value_counts()
        for k, tr in LABELS.items():
            rows.append({"sistem": name, "etiket": tr, "soru": int(vc.get(k, 0))})
    df = pd.DataFrame(rows)
    names = list(columns)
    color = alt.Color("sistem:N", scale=alt.Scale(domain=names, range=[style.COLORS[n] for n in names]),
                      legend=alt.Legend(orient="top", title=None))
    base = alt.Chart(df).encode(
        x=alt.X("etiket:N", sort=list(LABELS.values()), title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("sistem:N", sort=names),
        y=alt.Y("soru:Q", title="soru sayısı", axis=alt.Axis(grid=True, gridOpacity=0.35, tickMinStep=1)),
        tooltip=[alt.Tooltip("sistem:N"), alt.Tooltip("etiket:N"), alt.Tooltip("soru:Q", title="soru")],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=26, stroke="#ffffff",
                         strokeWidth=2).encode(color=color)
    text = base.mark_text(dy=-8, fontSize=12, color="#3b3f52").encode(text="soru:Q")
    st.altair_chart((bars + text).properties(height=280).configure_view(stroke=None), width="stretch")


style.hero("Deney sonuçları",
           "Repodaki CSV dosyalarından okunur; bu sayfa model çalıştırmaz.",
           chips=["qwen3:4b-instruct", "multilingual-e5-small", "k = 3", "temperature 0"])

tab1, tab2, tab3 = st.tabs([":material/rocket_launch: Voyager: RAG vs RAG'siz",
                            ":material/translate: Amazon: TR vs EN",
                            ":material/scatter_plot: Embedding karşılaştırması"])

with tab1:
    s = read(R / "rag_vs_no_rag" / "summary_v1.csv")
    rk = read(R / "retrieval_k.csv")
    n = len(s)
    c = st.columns(4)
    style.kpi(c[0], "Doğru (RAG'li)", f"{(s['correctness_rag'] == 'correct').sum()}/{n}",
              f"RAG'siz: {(s['correctness_no_rag'] == 'correct').sum()}/{n}")
    style.kpi(c[1], "Halüsinasyon (RAG'li)", int((s["hallucination_rag"] == "yes").sum()),
              f"RAG'siz: {int((s['hallucination_no_rag'] == 'yes').sum())}")
    style.kpi(c[2], "Ort. faithfulness (RAG'li)",
              f"{pd.to_numeric(s['faithfulness_rag'], errors='coerce').mean():.2f}", "RAGAS, 0–1")
    style.kpi(c[3], "Kanıt bulma (hit@3)", f"{rk['hit@3'].mean():.0%}", f"{len(rk)} soru")
    st.write("")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f"**İnsan etiketi: doğruluk ({n} soru)**")
        correctness_chart(s, {"RAG'li": "correctness_rag", "RAG'siz": "correctness_no_rag"})
    with right:
        st.markdown(f"**Retrieval: k'ya göre kanıt bulma ({len(rk)} soru)**")
        st.dataframe(pd.DataFrame({f"k={k}": [rk[f"hit@{k}"].mean(), rk[f"full@{k}"].mean()] for k in [1, 3, 5]},
                                  index=["hit@k", "full@k"]).style.format("{:.0%}"), width="stretch")
        st.caption("hit@k: kanıt bölümlerinden en az biri ilk k parçada. full@k: hepsi ilk k parçada.")
    with st.expander("Soru bazında tablo"):
        st.dataframe(s, hide_index=True)

with tab2:
    A = R / "amazon_tr_vs_en"
    s = read(A / "summary_labels.csv")
    n = len(s)
    rks = {lang: read(A / f"retrieval_k_{lang}.csv") for lang in ["en", "tr"]}
    c = st.columns(4)
    style.kpi(c[0], "Doğru (TR)", f"{(s['correctness_tr'] == 'correct').sum()}/{n}",
              f"EN: {(s['correctness_en'] == 'correct').sum()}/{n}")
    style.kpi(c[1], "full@1 (TR)", f"{rks['tr']['full@1'].mean():.0%}", f"EN: {rks['en']['full@1'].mean():.0%}")
    style.kpi(c[2], "full@3 (TR)", f"{rks['tr']['full@3'].mean():.0%}", f"EN: {rks['en']['full@3'].mean():.0%}")
    style.kpi(c[3], "Belge", "240 parça", "5 ilgili + 235 dikkat dağıtıcı")
    st.write("")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f"**İnsan etiketi: doğruluk ({n} soru çifti)**")
        correctness_chart(s, {"TR": "correctness_tr", "EN": "correctness_en"})
    with right:
        rows = [{"dil": lang.upper(), **{f"full@{k}": rk[f"full@{k}"].mean() for k in [1, 3, 10]}}
                for lang, rk in rks.items()]
        st.markdown(f"**Retrieval ({len(rks['tr'])} soru, 240 parça)**")
        st.dataframe(pd.DataFrame(rows).set_index("dil").style.format("{:.0%}"), width="stretch")
        st.markdown("**Maliyet: ortalama token ve süre**")
        st.dataframe(read(A / "token_summary.csv"), hide_index=True, width="stretch")

with tab3:
    p = R / "embedding_comparison" / "summary.csv"
    if p.exists():
        st.dataframe(read(p), hide_index=True, width="stretch")
    else:
        st.info("results/embedding_comparison/summary.csv bulunamadı. "
                "experiment/embedding-comparison dalı main'e birleştirilince burada görünür.",
                icon=":material/info:")
