"""
6502 sayılı Kanun: PDF'ten temiz metin çıkarma.

Silinenler:
  1. Dipnotlar ve metindeki dipnot numaraları (PDF'te ana metin 12 punto, bunlar daha küçük)
  2. "(Değişik: ...)", "(Ek: ...)", "(Mülga: ...)" gibi notlar ve çıkarılan ibarenin yerindeki "(…)"
  3. En baştaki kanun numarası bilgileri
  4. 88. maddeden sonraki tablolar ve listeler
Kanunun sözlerine dokunulmaz.

Biçim:
  # Taksitle Satış              (bölüm; bölüm yoksa kısım adı)
  ## Madde 18 - Cayma hakkı
  (1) ...                       (her fıkra tek satır, bentler aynı satırda)

Çalıştırma (repo kök klasöründen):
  pip install pymupdf==2.3
  python src/legal/clean_law.py
"""
import csv
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "legal"
PDF = DATA / "kanun_6502.pdf"
OUT = DATA / "kanun_6502.txt"
QUESTIONS = DATA / "sorular_tr.csv"

BODY_SIZE = 11.5  # ana metin 12 punto; dipnotlar 11, dipnot numaraları 6,5-8 punto
LAST_ARTICLE = "Madde 88"
EXPECTED = ([f"Madde {i}" for i in range(1, 89)]
            + ["Madde 47/A", "Madde 57/A", "Madde 73/A", "Madde 77/A"]
            + [f"Geçici Madde {i}" for i in range(1, 4)])
REPEALED = {("Madde 77/A", 2)}  # 7529 sayılı Kanunla kaldırıldı, metni yok

NOTE = re.compile(r"\((?:Değişik|Ek|Mülga|Başlığı ile)\b[^()]*\)|\(…\)")
PART = re.compile(r"^\S+ (KISIM|BÖLÜM)$")
ARTICLE = re.compile(r"^(GEÇİCİ )?MADDE (\d+(?:/[A-Z])?)\s*-\s*(.*)$")
CLAUSE = re.compile(r"^\((\d+)\)")


def squeeze(text):
    return re.sub(r"\s+", " ", text).strip()


def read_lines():
    """PDF'in ana metin satırları: (metin, satırın tamamı kalın mı)."""
    lines = []
    with pymupdf.open(PDF) as doc:
        for page in doc:
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"]
                             if s["size"] > BODY_SIZE and s["text"].strip()]
                    text = squeeze("".join(s["text"] for s in line["spans"]
                                           if s["size"] > BODY_SIZE))
                    if text:
                        lines.append((text, all("Bold" in s["font"] for s in spans)))
    return lines


def parse(lines):
    """Satırları maddelere ayırır: [{section, name, title, clauses}]"""
    articles = []
    section, pending = "", []   # pending: maddeden önce gelen kalın başlık satırları
    in_section = False          # KISIM/BÖLÜM satırından sonra gelen satır onun adıdır
    article = None
    for text, bold in lines:
        match = ARTICLE.match(text)
        if match:
            temporary, number, rest = match.groups()
            article = {"section": section,
                       "name": ("Geçici Madde " if temporary else "Madde ") + number,
                       "title": " ".join(pending), "clauses": []}
            articles.append(article)
            pending, in_section = [], False
            text = rest
        elif PART.match(text):
            in_section = True
            continue
        elif bold and in_section:
            section, in_section = text, False
            continue
        elif not section:
            continue  # en baştaki kanun numarası bilgileri
        elif bold and not text.startswith("("):
            if article and article["name"] == LAST_ARTICLE:
                break  # 88. maddeden sonrası tablo
            pending.append(text)
            continue

        if not text:
            continue
        number = CLAUSE.match(text)
        if number and int(number[1]) == len(article["clauses"]) + 1:
            article["clauses"].append(text)
        elif article["clauses"]:
            article["clauses"][-1] += " " + text
        else:
            article["clauses"].append(text)  # fıkradan önceki not; aşağıda silinir
    return articles


def clean(articles):
    for a in articles:
        body = "\n".join(a["clauses"])
        body = NOTE.sub(" ", body)
        clauses = [squeeze(c) for c in body.split("\n")]
        a["clauses"] = [c for c in clauses if c and not re.fullmatch(r"\(\d+\)", c)]
    return articles


def render(articles):
    out, section = [], None
    for a in articles:
        if a["section"] != section:
            section = a["section"]
            out.append(f"# {section}\n")
        heading = f"## {a['name']}" + (f" - {a['title']}" if a["title"] else "")
        out.append("\n".join([heading, *a["clauses"]]) + "\n")
    return "\n".join(out)


def read_clean():
    """Kaydedilen metni geri okur: {"Madde 18": {1: "(1) ...", ...}}"""
    articles, current = {}, None
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            current = articles.setdefault(line[3:].split(" - ")[0], {})
        elif line and not line.startswith("# "):
            current[int(CLAUSE.match(line)[1])] = line
    return articles


def check():
    articles = read_clean()
    errors = []
    if set(articles) != set(EXPECTED):
        errors.append(f"Madde farkı: {sorted(set(articles) ^ set(EXPECTED))}")
    for name, clauses in articles.items():
        repealed = {n for a, n in REPEALED if a == name}
        expected = set(range(1, max(clauses, default=0) + 1)) - repealed
        if not clauses or set(clauses) != expected:
            errors.append(f"{name}: fıkralar {sorted(clauses)}")

    leftover = re.search(r"\bmd\.|…|\((?:Değişik|Ek|Mülga)\b", OUT.read_text(encoding="utf-8"))
    if leftover:
        errors.append(f"Silinmemiş not kalmış: {leftover[0]}")

    snippets = 0
    with open(QUESTIONS, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            places = [x.strip() for x in row["evidence_section"].split("|") if x.strip()]
            texts = [x.strip() for x in row["evidence_snippet"].split("|") if x.strip()]
            if len(places) != len(texts):
                errors.append(f"{row['id']}: madde ve alıntı sayısı farklı")
            for place, text in zip(places, texts):
                snippets += 1
                name, clause = place.split(", fıkra ")
                if text not in articles.get(name, {}).get(int(clause), ""):
                    errors.append(f"{row['id']}: '{text}' {place} içinde yok")

    print("Madde sayısı:", len(articles))
    print("Fıkra sayısı:", sum(len(c) for c in articles.values()))
    print("Kontrol edilen kanıt alıntısı:", snippets)
    print("Hatalar:", *errors, sep="\n  ") if errors else print("Bütün kontroller geçti.")
    return not errors


def main():
    text = render(clean(parse(read_lines())))
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print("Yazıldı:", OUT.relative_to(ROOT).as_posix(), f"({len(text.split())} kelime)")
    raise SystemExit(0 if check() else 1)


if __name__ == "__main__":
    main()
