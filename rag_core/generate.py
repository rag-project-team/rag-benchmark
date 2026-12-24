"""Ollama ile yanıt üretimi. İstem biçimi src/rag_pipeline.py ile aynı."""
from __future__ import annotations

import ollama

from rag_core.config import RagConfig


def build_user_message(question: str, hits) -> str:
    context = "\n\n".join(
        f"[{n}] (Section: {h.chunk.section_title})\n{h.chunk.text}"
        for n, h in enumerate(hits, 1)
    )
    return f"Context:\n{context}\n\nQuestion: {question}"


def generate(question: str, hits, config: RagConfig) -> dict:
    user = build_user_message(question, hits) if config.use_rag else question
    r = ollama.chat(
        model=config.llm,
        messages=[{"role": "system", "content": config.system_prompt},
                  {"role": "user", "content": user}],
        options=config.llm_options,
    )
    load_ns = r["load_duration"] or 0
    prompt_tokens = r["prompt_eval_count"]
    return {
        "answer": r["message"]["content"],
        "generation_ms": round((r["total_duration"] - load_ns) / 1e6, 1),
        "load_ms": round(load_ns / 1e6, 1),
        "prompt_tokens": prompt_tokens,
        "answer_tokens": r["eval_count"],
        "done_reason": r.get("done_reason"),
    }
