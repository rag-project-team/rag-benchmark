"""Belgeler. Hazır belgeler deneylerdekiyle aynı şekilde parçalanır;
kullanıcının yüklediği .txt dosyaları da buraya kaydedilir."""
from __future__ import annotations

from pathlib import Path

from rag_core.chunking import Chunk, chunk_by_paragraph, chunk_document, chunk_text

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _amazon(lang: str) -> list[Chunk]:
    """src/amazon_tr_vs_en/retrieval_eval.py build_index ile aynı: 5 + 235 = 240 parça."""
    amazon = chunk_by_paragraph(DATA / "amazon" / f"amazon_{lang}.txt")
    distractors = chunk_by_paragraph(DATA / "xquad" / f"distractors_{lang}.txt")
    for c in distractors:
        c.section_title = "D" + c.section_title[1:]
    return amazon + distractors


# document_id -> bilgiler. "prompt" = RAG'li, "no_rag_prompt" = RAG'siz istem sürümü.
DOCUMENTS: dict[str, dict] = {
    "voyager": {
        "title": "Voyager Golden Record (EN)",
        "load": lambda cfg: chunk_document(DATA / "voyager_clean.txt", cfg.chunk_size, cfg.chunk_overlap),
        "questions": DATA / "sorular.csv",
        "prompt": "rag_v1", "no_rag_prompt": "no_rag_v1",
    },
    "amazon_en": {
        "title": "Amazon Rainforest (EN, 240 parça)",
        "load": lambda cfg: _amazon("en"),
        "questions": DATA / "amazon" / "sorular_en.csv",
        "prompt": "rag_tren_v1", "no_rag_prompt": "no_rag_tren_v1",
    },
    "amazon_tr": {
        "title": "Amazon Rainforest (TR, 240 parça)",
        "load": lambda cfg: _amazon("tr"),
        "questions": DATA / "amazon" / "sorular_tr.csv",
        "prompt": "rag_tren_v1", "no_rag_prompt": "no_rag_tren_v1",
    },
}


def register_text_document(filename: str, text: str) -> str:
    """Yüklenen .txt dosyasını kaydeder ve document_id döner.
    Başlık tanıma kurallarına güvenmiyoruz: düz kelime bazlı parçalama."""
    if not text.strip():
        raise ValueError("Dosya boş.")
    doc_id = "upload_" + Path(filename).stem.replace(" ", "_")[:40]
    text = text.replace("\r\n", "\n")
    DOCUMENTS[doc_id] = {
        "title": f"Yüklenen: {filename}",
        "load": lambda cfg: chunk_text(text, doc_id, cfg.chunk_size, cfg.chunk_overlap,
                                       detect_sections=False),
        "questions": None,
        "prompt": "rag_tren_v1", "no_rag_prompt": "no_rag_tren_v1",
    }
    return doc_id
