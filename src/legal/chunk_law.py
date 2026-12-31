"""
Kanun metnini (data/legal/kanun_6502.txt) maddelere göre parçalama.

Kurallar:
  - 200 kelimeye kadar olan her madde tek parçadır (diğer deneylerdeki parça boyu).
  - Daha uzun maddeler fıkralarından bölünür; art arda gelen kısa fıkralar
    200 kelimeyi aşmadıkça aynı parçada kalır.
  - Tek başına 200 kelimeyi aşan fıkra bentlerinden, yetmezse cümle sonlarından bölünür.
  - Parçalar iki maddeyi karıştırmaz ve örtüşmez; kanunun sözleri değişmez.

Parça başlığı (header):
  "full"    : Taksitle Satış - Madde 18 - Cayma hakkı   (varsayılan)
  "article" : Madde 18 - Cayma hakkı                    (bölüm adı yok)
  "none"    : başlık yok, yalnızca kanun metni
Parça sınırları üçünde de aynıdır; böylece yalnızca başlığın etkisi ölçülür.

section_title alanı "Madde 18" biçimindedir. Doğru parça aranırken hem alıntıya hem
maddeye bakılmalı: aynı cümle birden çok maddede geçebiliyor (ör. cayma hakkı).

Kontrol (repo kök klasöründen):
  python src/legal/chunk_law.py
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chunking import CHUNK_SIZE, Chunk  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data" / "legal"
LAW = DATA / "kanun_6502.txt"
QUESTIONS = DATA / "sorular_tr.csv"
HEADERS = ("full", "article", "none")

ITEM_START = re.compile(r"(?<=[,;:.]) (?=(?:[a-zçğıöşü]|\d+)\) )")  # a) b) c) ... 1) 2)
SENTENCE_START = re.compile(r"(?<=[a-zçğıöşü]\.) (?=[A-ZÇĞİÖŞÜ])")


def n_words(text):
    return len(text.split())


def read_articles(path=LAW):
    """[(bölüm, "Madde 18", "Cayma hakkı", [fıkralar])]"""
    articles, section = [], ""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            name, _, title = line[3:].partition(" - ")
            articles.append((section, name, title, []))
        elif line.startswith("# "):
            section = line[2:]
        elif line.strip():
            articles[-1][3].append(line)
    return articles


def pack(units, size, sep):
    """Art arda gelen birimleri, boyu aşmadıkça aynı parçada toplar."""
    pieces = []
    for unit in units:
        if pieces and n_words(pieces[-1]) + n_words(unit) <= size:
            pieces[-1] += sep + unit
        else:
            pieces.append(unit)
    return pieces


def split_clause(clause, size):
    """Uzun fıkrayı bentlerinden, uzun bendi cümlelerinden böler."""
    if n_words(clause) <= size:
        return [clause]
    units = []
    for item in ITEM_START.split(clause):
        units += [item] if n_words(item) <= size else SENTENCE_START.split(item)
    return pack(units, size, " ")


def split_article(clauses, size):
    if sum(map(n_words, clauses)) <= size:
        return ["\n".join(clauses)]
    pieces, short = [], []
    for clause in clauses:
        if n_words(clause) <= size:
            short.append(clause)
            continue
        pieces += pack(short, size, "\n") + split_clause(clause, size)
        short = []
    return pieces + pack(short, size, "\n")


def chunk_law(path=LAW, header="full", size=CHUNK_SIZE) -> list[Chunk]:
    if header not in HEADERS:
        raise ValueError(f"header şunlardan biri olmalı: {HEADERS}")
    document_id = Path(path).stem
    chunks = []
    for section, name, title, clauses in read_articles(path):
        parts = {"full": [section, name, title], "article": [name, title], "none": []}[header]
        prefix = " - ".join(p for p in parts if p)
        for i, piece in enumerate(split_article(clauses, size)):
            chunks.append(Chunk(
                id=f"{document_id}-{len(chunks):03d}",
                document_id=document_id,
                section_title=name,
                chunk_index=i,
                text=f"{prefix}\n{piece}" if prefix else piece,
            ))
    return chunks


def check():
    errors = []
    articles = read_articles()
    plain = chunk_law(header="none")

    # 1. Kelime kaybı ya da değişikliği yok
    for _, name, _, clauses in articles:
        joined = " ".join(c.text for c in plain if c.section_title == name)
        if joined.split() != " ".join(clauses).split():
            errors.append(f"{name}: parçalar kanun metniyle aynı değil")
    # 2. Boy sınırı
    errors += [f"{c.id} ({c.section_title}): {n_words(c.text)} kelime"
               for c in plain if n_words(c.text) > CHUNK_SIZE]
    # 3. Parça sınırları başlıktan etkilenmiyor
    for header in ("full", "article"):
        if [c.text.split("\n", 1)[1] for c in chunk_law(header=header)] != [c.text for c in plain]:
            errors.append(f"header={header}: parça sınırları farklı")
    # 4. Her kanıt alıntısı kendi maddesinin tek bir parçasında bütün olarak geçiyor
    n, elsewhere = 0, []
    with open(QUESTIONS, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            places = [x.strip() for x in row["evidence_section"].split("|") if x.strip()]
            texts = [x.strip() for x in row["evidence_snippet"].split("|") if x.strip()]
            for place, text in zip(places, texts, strict=True):
                n += 1
                name = place.split(",")[0]
                found = [c.section_title for c in plain if text in c.text]
                if name not in found:
                    errors.append(f"{row['id']}: '{text}' {name} parçalarında bütün değil")
                others = [s for s in found if s != name]
                if others:
                    elsewhere.append(f"{row['id']} ({name}): {', '.join(others)}")

    lengths = [n_words(c.text) for c in plain]
    print(f"{len(articles)} madde, {len(plain)} parça "
          f"(en kısa {min(lengths)}, ortalama {sum(lengths) / len(lengths):.0f}, "
          f"en uzun {max(lengths)} kelime; başlık hariç)")
    print("Kontrol edilen kanıt alıntısı:", n)
    if elsewhere:
        print("Başka maddelerde de geçen alıntılar:", *elsewhere, sep="\n  ")
    print("Hatalar:", *errors, sep="\n  ") if errors else print("Bütün kontroller geçti.")
    return not errors


if __name__ == "__main__":
    raise SystemExit(0 if check() else 1)
