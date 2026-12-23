"""Aynı soruyu RAG'li ve RAG'siz (ya da farklı ayarlarla) sorup yan yana gösterir."""
from dataclasses import replace

import pandas as pd
import streamlit as st

from rag_core import DOCUMENTS, RagConfig, answer_question, get_index, register_text_document

st.title("Soru sor ve karşılaştır")

# --- 1) Belge seçimi (ve isteğe bağlı .txt yükleme) ---
with st.expander("Kendi belgeni yükle (.txt)"):
    up = st.file_uploader("Metin dosyası", type=["txt"])
    if up is not None and st.button("Belgeyi ekle"):
        try:
            doc_id = register_text_document(up.name, up.getvalue().decode("utf-8", errors="replace"))
            st.session_state["document_id"] = doc_id
            st.success(f"Eklendi: {up.name}")
        except ValueError as e:
            st.error(str(e))

doc_ids = list(DOCUMENTS)
document_id = st.selectbox(
    "Belge", doc_ids, format_func=lambda d: DOCUMENTS[d]["title"],
    index=doc_ids.index(st.session_state.get("document_id", doc_ids[0])))
st.session_state["document_id"] = document_id
doc = DOCUMENTS[document_id]

# --- 2) Soru: setten seç ya da yaz ---
reference = None
if doc["questions"] is not None:
    qs = pd.read_csv(doc["questions"])
    labels = ["(kendim yazacağım)"] + [f"{r.id} [{r.type}] {r.question}" for r in qs.itertuples()]
    choice = st.selectbox("Soru setinden seç", labels)
    if choice != labels[0]:
        row = qs.iloc[labels.index(choice) - 1]
        question = row["question"]
        reference = row
    else:
        question = st.text_input("Sorunuz")
else:
    question = st.text_input("Sorunuz")

if reference is not None:
    st.caption(f"Soru tipi: **{reference['type']}** · Referans yanıt: {reference['reference_answer']}"
               f" · Kanıt bölümü: {reference.get('evidence_section', '-')}")

# --- 3) Hangi sistemler karşılaştırılacak ---
systems = st.multiselect("Karşılaştırılacaklar", ["RAG'li", "RAG'siz"], default=["RAG'li", "RAG'siz"])


def make_config(use_rag: bool) -> RagConfig:
    ss = st.session_state
    prompt = doc["prompt"] if use_rag else doc["no_rag_prompt"]
    return replace(RagConfig(), name=("rag" if use_rag else "no_rag"), use_rag=use_rag,
                   llm=ss["llm"], embedding=ss["embedding"], top_k=ss["top_k"],
                   temperature=ss["temperature"], prompt_version=prompt)


if st.button("Sor", type="primary", disabled=not (question and systems)):
    results = []
    for name in systems:
        cfg = make_config(name == "RAG'li")
        if cfg.use_rag:
            with st.spinner("İndeks hazırlanıyor (ilk seferde model yüklenir)..."):
                get_index(document_id, cfg)
        with st.spinner(f"{name} yanıt üretiliyor..."):
            results.append((name, answer_question(question, document_id, cfg)))
    evidence = str(reference["evidence_section"]) if reference is not None else ""
    st.session_state["last"] = {"question": question, "results": results,
                                "evidence": {e.strip() for e in evidence.split("|") if e.strip()}}

# --- 4) Sonuçlar yan yana ---
last = st.session_state.get("last")
if last:
    st.subheader(f"Soru: {last['question']}")
    cols = st.columns(len(last["results"]))
    for col, (name, r) in zip(cols, last["results"]):
        with col:
            st.markdown(f"### {name}")
            if r["status"] != "ok":
                st.error(r["error"])
                continue
            st.info(r["answer"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Retrieval", f"{r['retrieval_ms']:.0f} ms" if r["hits"] else "—")
            m2.metric("Üretim", f"{r['generation_ms'] / 1000:.2f} sn")
            m3.metric("Prompt token", r["prompt_tokens"])
            if r["done_reason"] == "length":
                st.warning("Yanıt token sınırına takıldı (num_predict).")
            if r["load_ms"] and r["load_ms"] > 1000:
                st.caption(f"Model belleğe yüklendi: {r['load_ms'] / 1000:.1f} sn (üretim süresine dahil değil)")
            st.caption(f"Model: {r['config']['llm']} · istem: {r['prompt_version']}")
            for h in r["hits"]:
                mark = " ✅ kanıt bölümü" if h["section"] in last["evidence"] else ""
                with st.expander(f"#{h['rank']} {h['section']} · benzerlik {h['score']:.3f} · {h['chunk_id']}{mark}"):
                    st.write(h["text"])
