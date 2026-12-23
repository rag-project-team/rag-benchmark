"""RAG çekirdeği: deney betikleri ve Streamlit aynı kodu kullanır."""
from rag_core.config import RagConfig, PRESETS
from rag_core.documents import DOCUMENTS, register_text_document
from rag_core.pipeline import answer_question, get_index

__all__ = ["RagConfig", "PRESETS", "DOCUMENTS", "register_text_document",
           "answer_question", "get_index"]
