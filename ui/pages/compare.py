"""Aynı soruyu RAG'li ve RAG'siz (ya da farklı ayarlarla) sorup yan yana gösterir."""
from dataclasses import replace

import pandas as pd
import streamlit as st

import style
from rag_core import DOCUMENTS, RagConfig, answer_question, get_index, register_text_document

ss = st.session_state
style.hero("Soru sor ve karşılaştır",
           "Aynı soruyu belgeyle (RAG) ve belgesiz sor, cevapları, süreleri ve bulunan parçaları yan yana gör.",
           chips=[ss["llm"], ss["embedding"].split("/")[-1], f"k = {ss['top_k']}",
                  f"temperature = {ss['temperature']:.1f}"])

TYPE_NAMES = {"A": "A · tek bilgi", "B": "B · birden çok parça", "C": "C · belgede yok", "D": "D · çelişkili"}

# --- 1) Belge ve soru ---
left, right = st.columns([1, 2], gap="large")
with left:
    st.markdown("##### :material/description: Belge")
    doc_ids = list(DOCUMENTS)
    document_id = st.selectbox(
        "Belge", doc_ids, format_func=lambda d: DOCUMENTS[d]["title"], label_visibility="collapsed",
        index=doc_ids.index(ss.get("document_id", doc_ids[0])))
    ss["document_id"] = document_id
    doc = DOCUMENTS[document_id]
    with st.popover("Kendi belgeni yükle (.txt)", icon=":material/upload_file:", width="stretch"):
        up = st.file_uploader("Metin dosyası", type=["txt"])
        if up is not None and st.button("Belgeyi ekle", type="primary"):
            try:
                ss["document_id"] = register_text_document(
                    up.name, up.getvalue().decode("utf-8", errors="replace"))
                st.rerun()
            except ValueError as e:
                st.error(str(e))
    systems = st.segmented_control("Karşılaştırılacaklar", ["RAG'li", "RAG'siz"],
                                   selection_mode="multi", default=["RAG'li", "RAG'siz"])

with right:
    st.markdown("##### :material/help: Soru")
    reference = None
    question = ""
    if doc["questions"] is not None:
        qs = pd.read_csv(doc["questions"])
        mode = st.radio("Soru kaynağı", ["Soru setinden seç", "Kendim yazacağım"], horizontal=True,
                        label_visibility="collapsed")
        if mode == "Soru setinden seç":
            types = sorted(qs["type"].unique())
            picked = st.pills("Soru tipi", types, selection_mode="multi", default=types,
                              format_func=lambda t: TYPE_NAMES.get(t, t))
            sub = qs[qs["type"].isin(picked or types)]
            i = st.selectbox("Soru", range(len(sub)), label_visibility="collapsed",
                             format_func=lambda j: f"{sub.iloc[j]['id']} · {sub.iloc[j]['question']}")
            reference = sub.iloc[i]
            question = reference["question"]
        else:
            question = st.text_input("Sorunuz", placeholder="Belgeyle ilgili bir soru yaz...")
    else:
        question = st.text_input("Sorunuz", placeholder="Belgeyle ilgili bir soru yaz...")

    if reference is not None:
        st.markdown(
            f'<div class="ref"><span class="badge">{style.esc(TYPE_NAMES.get(reference["type"], reference["type"]))}</span>'
            f'<span class="badge ok">kanıt: {style.esc(reference.get("evidence_section", "-"))}</span><br>'
            f'<b>Referans yanıt:</b> {style.esc(reference["reference_answer"])}</div>',
            unsafe_allow_html=True)

    ask = st.button("Sor", type="primary", icon=":material/send:", width="stretch",
                    disabled=not (question and systems))


def make_config(use_rag: bool) -> RagConfig:
    prompt = doc["prompt"] if use_rag else doc["no_rag_prompt"]
    return replace(RagConfig(), name=("rag" if use_rag else "no_rag"), use_rag=use_rag,
                   llm=ss["llm"], embedding=ss["embedding"], top_k=ss["top_k"],
                   temperature=ss["temperature"], prompt_version=prompt)


if ask:
    results = []
    with st.status("Yanıtlar hazırlanıyor...", expanded=True) as status:
        for name in systems:
            cfg = make_config(name == "RAG'li")
            if cfg.use_rag:
                st.write("İndeks hazırlanıyor (ilk seferde embedding modeli yüklenir)")
                get_index(document_id, cfg)
            st.write(f"{name} yanıt üretiliyor")
            results.append((name, answer_question(question, document_id, cfg)))
        status.update(label="Yanıtlar hazır", state="complete", expanded=False)
    evidence = str(reference["evidence_section"]) if reference is not None else ""
    ss["last"] = {"question": question, "results": results,
                  "evidence": {e.strip() for e in evidence.split("|") if e.strip()}}

# --- 2) Sonuçlar yan yana ---
last = ss.get("last")
if last:
    st.divider()
    st.markdown(f"#### {style.esc(last['question'])}")
    cols = st.columns(len(last["results"]), gap="large")
    for col, (name, r) in zip(cols, last["results"]):
        with col:
            color = style.COLORS.get(name, "#4f46e5")
            if r["status"] != "ok":
                st.error(f"{name}: {r['error']}")
                continue
            st.markdown(f'<div class="answer-card" style="--c:{color}"><div class="name">{style.esc(name)}</div>'
                        f'<div class="text">{style.esc(r["answer"])}</div></div>', unsafe_allow_html=True)
            style.stats([
                ("Retrieval", f"{r['retrieval_ms']:.0f} ms" if r["hits"] else "—"),
                ("Üretim", f"{r['generation_ms'] / 1000:.2f} sn"),
                ("Prompt token", r["prompt_tokens"]),
                ("Cevap token", r["answer_tokens"]),
            ])
            if r["done_reason"] == "length":
                st.warning("Yanıt token sınırına takıldı (num_predict).", icon=":material/warning:")
            if r["load_ms"] and r["load_ms"] > 1000:
                st.caption(f"Model belleğe yüklendi: {r['load_ms'] / 1000:.1f} sn (üretim süresine dahil değil)")
            st.caption(f"Model: {r['config']['llm']} · istem: {r['prompt_version']}")
            if r["hits"]:
                found = sum(h["section"] in last["evidence"] for h in r["hits"])
                head = f"Bulunan parçalar ({len(r['hits'])})"
                if last["evidence"]:
                    head += f" · {found} tanesi kanıt bölümünden"
                st.markdown(f"**{head}**")
                for h in r["hits"]:
                    ev = h["section"] in last["evidence"]
                    pct = max(0, min(100, h["score"] * 100))
                    ok = '<span class="badge ok">✓ kanıt</span>' if ev else ""
                    st.markdown(
                        f'<div class="hit{" evidence" if ev else ""}"><div class="top">'
                        f'<span><span class="badge">#{h["rank"]}</span><b>{style.esc(h["section"])}</b>'
                        f' <span style="color:#6b7080">· {style.esc(h["chunk_id"])}</span></span>'
                        f'<span>{ok}'
                        f'benzerlik <b>{h["score"]:.3f}</b></span></div>'
                        f'<div class="bar"><div style="width:{pct:.0f}%"></div></div></div>',
                        unsafe_allow_html=True)
                    with st.expander("Parça metnini göster"):
                        st.write(h["text"])
            else:
                st.caption("Bu sistem belgeden parça kullanmıyor; yanıt yalnızca modelin kendi bilgisinden.")
else:
    st.info("Bir belge ve soru seçip **Sor**'a bas. Sonuçlar burada yan yana görünecek.",
            icon=":material/arrow_upward:")
