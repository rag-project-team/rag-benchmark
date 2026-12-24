"""Tüm ayarlar tek yerde. Mevcut deneylerin ayarları hazır ayar (preset) olarak durur."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

# --- Sistem promptları: src/ altındaki betiklerle birebir aynı metin ---
SYSTEM_PROMPTS = {
    "rag_v1": """
You are answering questions for an evaluation experiment.

Rules:
- Answer only using the context provided with the question.
- If the answer is not in the context, reply exactly: I don't know.
- Do not guess.
- Do not invent information.
- Keep the answer concise.
""",
    "rag_tren_v1": """
You are answering questions for an evaluation experiment.

Rules:
- Answer only using the context provided with the question.
- Answer in the same language as the question.
- If the answer is not in the context, reply exactly: I don't know.
- Do not guess.
- Do not invent information.
- Keep the answer concise.
""",
    # Yeni: Amazon TR/EN için RAG'siz karşılaştırma (deneylerde kullanılmadı)
    "no_rag_tren_v1": """
Rules:
- Answer in the same language as the question.
- If you do not know the answer, reply exactly: I don't know.
- Do not guess.
- Do not invent information.
- Keep the answer concise.
""",
    "no_rag_v1": """
Rules:
- If you do not know the answer, reply exactly: I don't know.
- Do not guess.
- Do not invent information.
- Keep the answer concise.
""",
}


@dataclass
class RagConfig:
    name: str = "rag_v1"
    use_rag: bool = True
    llm: str = "qwen3:4b-instruct"
    embedding: str = "intfloat/multilingual-e5-small"
    top_k: int = 3
    chunk_size: int = 200          # kelime
    chunk_overlap: int = 40        # kelime
    prompt_version: str = "rag_v1"
    temperature: float = 0.0
    num_predict: int = 256
    num_ctx: int = 4096
    extra: dict = field(default_factory=dict)

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPTS[self.prompt_version]

    @property
    def llm_options(self) -> dict:
        return {"temperature": self.temperature,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx}

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, RagConfig] = {
    "rag_v1": RagConfig(),
    "no_rag_v1": RagConfig(name="no_rag_v1", use_rag=False, prompt_version="no_rag_v1"),
    "rag_tren_v1": RagConfig(name="rag_tren_v1", prompt_version="rag_tren_v1"),
    "no_rag_tren_v1": RagConfig(name="no_rag_tren_v1", use_rag=False, prompt_version="no_rag_tren_v1"),
}
