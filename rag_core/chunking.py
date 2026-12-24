"""Parçalama. src/chunking.py ile aynı kurallar; tek fark metni dosya yerine
string olarak da alabilmesi (yüklenen belgeler için)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

INTRO_TITLE = "Introduction"
MAX_HEADING_WORDS = 6
NON_HEADING_ENDINGS = tuple('.!?:;,"\'”’)')


@dataclass
class Chunk:
    id: str
    document_id: str
    section_title: str
    chunk_index: int
    text: str


def is_heading(line: str, prev_line: str | None) -> bool:
    s = line.strip()
    if not s:
        return False
    if prev_line is not None and prev_line.strip():
        return False
    if len(s.split()) > MAX_HEADING_WORDS:
        return False
    if s.endswith(NON_HEADING_ENDINGS):
        return False
    if s.startswith(("—", "-", "–")):
        return False
    return s[0].isupper()


def split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [(INTRO_TITLE, [])]
    prev = None
    for line in text.splitlines():
        if is_heading(line, prev):
            sections.append((line.strip(), []))
        else:
            sections[-1][1].append(line)
        prev = line
    result = []
    for title, body in sections:
        body_text = "\n".join(body).strip()
        if body_text:
            result.append((title, body_text))
    return result


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def chunk_text(text: str, document_id: str, size: int = 200, overlap: int = 40,
               detect_sections: bool = True) -> list[Chunk]:
    """Bölüm başlıklarına göre ayırıp kelime bazlı, örtüşmeli parçalar üretir.
    detect_sections=False: tüm metin tek bölüm sayılır (PDF gibi başlığı belirsiz metinler)."""
    sections = split_sections(text) if detect_sections else [("Document", text.strip())]
    chunks: list[Chunk] = []
    for title, body in sections:
        for i, piece in enumerate(chunk_words(body, size, overlap)):
            chunks.append(Chunk(f"{document_id}-{len(chunks):03d}", document_id, title, i, piece))
    return chunks


def chunk_document(path: str | Path, size: int = 200, overlap: int = 40) -> list[Chunk]:
    path = Path(path)
    return chunk_text(path.read_text(encoding="utf-8"), path.stem, size, overlap)


def chunk_by_paragraph(path: str | Path) -> list[Chunk]:
    path = Path(path)
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return [Chunk(f"{path.stem}-{i:03d}", path.stem, f"P{i + 1}", 0, p)
            for i, p in enumerate(paragraphs)]
