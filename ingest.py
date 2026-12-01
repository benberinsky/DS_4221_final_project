"""Turn FAA handbook PDFs into `documents` and `chunks` tables.

Stages:
  1. extract_lines   PDF -> list of lines with font size, bold flag, page
  2. classify        each line -> 'chapter' | 'heading' | 'body' | 'caption' | drop
  3. build_sections  lines -> sections (one `documents` row each)
  4. chunk_section   section text -> fixed-size word windows (`chunks` rows)
  5. write_db        rows -> SQLite
"""

import re
import sqlite3
import sys
from datetime import datetime, timezone
import pymupdf

BODY_SIZE = (9.5, 10.5)  # running text is 10 pt in all three handbooks
HEADING_SIZE = (10.5, 13.5)  # section headings are bold 11-13 pt
CHAPTER_RE = re.compile(r"^Chapter\s+(\d+)\b", re.I)
PAGE_NO_RE = re.compile(r"^\d{1,2}-\d{1,3}$|^[ivxlc]+$|^\d+$")  # "5-12", "iv", "3"
CAPTION_RE = re.compile(r"^Figure\s+\d+-\d+\.")
BACK_MATTER_PAGE_RE = re.compile(
    r"^[A-Z]-\d{1,3}$"
)  # back-matter page numbers carry a letter


def extract_lines(path):
    """Yield (page_no, size, bold, text) for each text line, in reading order."""
    doc = pymupdf.open(path)
    for page_no, page in enumerate(doc, start=1):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = " ".join(s["text"].strip() for s in spans)
                first = spans[0]
                bold = bool(first["flags"] & 16) or "Bold" in first["font"]
                yield page_no, first["size"], bold, text


def classify(size, bold, text):
    if PAGE_NO_RE.match(text) or "Handbook (FAA-H" in text:
        return None  # page numbers, running headers
    if CAPTION_RE.match(text):
        return "caption"  # keep: captions describe figures in words
    if BACK_MATTER_PAGE_RE.match(text):
        if BODY_SIZE[0] <= size < BODY_SIZE[1] and not bold:
            return "back_matter"  # real page number: "A-1", "G-3", "I-12"
        return None  # same pattern in a figure label (e.g. "U-500"): drop it
    if size >= 13.5 and CHAPTER_RE.match(text):  # display font, not always bold
        return "chapter"
    if (
        bold
        and HEADING_SIZE[0] <= size < HEADING_SIZE[1]
        and len(text) > 3
        and len(text.split()) <= 10
        and not text.isupper()
    ):
        return "heading"
    if BODY_SIZE[0] <= size < BODY_SIZE[1]:
        return "body"
    return None  # figure labels, table cells, tiny print


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:50]


def build_sections(path, handbook):
    """Group body lines under the most recent heading. One section = one document."""
    sections, chapter, current = [], "0", None
    seen = {}

    def start(title, page):
        nonlocal current
        if current and len(" ".join(current["lines"]).split()) >= 40:
            sections.append(current)  # drop near-empty sections (TOC, title pages)
        base = f"{handbook}-ch{int(chapter):02d}-{slug(title)}"
        seen[base] = seen.get(base, 0) + 1  # same title twice in a chapter -> suffix
        doc_id = base if seen[base] == 1 else f"{base}-{seen[base]}"
        current = {
            "doc_id": doc_id,
            "handbook": handbook,
            "chapter": chapter,
            "title": title,
            "page_start": page,
            "lines": [],
        }

    for page, size, bold, text in extract_lines(path):
        kind = classify(size, bold, text)
        if kind == "back_matter" and chapter != "0":
            break  # first appendix/glossary page: stop
        if kind == "chapter":
            chapter = CHAPTER_RE.match(text).group(1)
            start(text, page)
        elif kind == "heading":
            # A heading that wraps onto two lines arrives as two heading lines.
            if (
                current
                and not current["lines"]
                and current["page_start"] == page
                and current["title"] != text
                and not CHAPTER_RE.match(current["title"])
            ):
                current["title"] += " " + text
            else:
                start(text, page)
        elif kind in ("body", "caption") and current:
            current["lines"].append(text)
    start("end", 0)  # flush the last section
    return sections


def clean_text(lines):
    text = " ".join(lines)
    text = re.sub(r"(\w)- (\w)", r"\1\2", text)  # re-join words hyphenated at line ends
    return re.sub(r"\s+", " ", text).strip()


def chunk_section(doc_id, text, size=200, overlap=40):
    """Fixed word windows. chunk_id names the config, so re-chunking never collides."""
    words, step, out = text.split(), size - overlap, []
    for ordinal, start in enumerate(range(0, max(len(words) - overlap, 1), step)):
        piece = words[start : start + size]
        out.append(
            {
                "chunk_id": f"{doc_id}:w{size}o{overlap}:{ordinal:03d}",
                "doc_id": doc_id,
                "ordinal": ordinal,
                "text": " ".join(piece),
                "n_tokens": len(piece),
            }
        )  # words, not model tokens
    return out


def write_db(db_path, sections, chunks):
    con = sqlite3.connect(db_path)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS documents(
            doc_id TEXT PRIMARY KEY, source TEXT, title TEXT, ingested_at TEXT,
            handbook TEXT, chapter TEXT, page_start INTEGER);
        CREATE TABLE IF NOT EXISTS chunks(
            chunk_id TEXT PRIMARY KEY, doc_id TEXT REFERENCES documents(doc_id),
            ordinal INTEGER, text TEXT, n_tokens INTEGER);
    """)
    now = datetime.now(timezone.utc).isoformat()
    con.executemany(
        "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?)",
        [
            (
                s["doc_id"],
                s["source"],
                s["title"],
                now,
                s["handbook"],
                s["chapter"],
                s["page_start"],
            )
            for s in sections
        ],
    )
    con.executemany(
        "INSERT OR REPLACE INTO chunks VALUES (:chunk_id,:doc_id,:ordinal,:text,:n_tokens)",
        chunks,
    )
    con.commit()
    con.close()


if __name__ == "__main__":
    # usage: python ingest.py out.db phak=path.pdf afh=path.pdf rmh=path.pdf
    db, sources = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    all_sections, all_chunks = [], []
    for handbook, path in sources.items():
        secs = build_sections(path, handbook)
        for s in secs:
            s["source"] = path.rsplit("/", 1)[-1]
            all_chunks += chunk_section(s["doc_id"], clean_text(s["lines"]))
        all_sections += secs
        print(f"{handbook}: {len(secs)} sections")
    write_db(db, all_sections, all_chunks)
    print(f"total: {len(all_sections)} documents, {len(all_chunks)} chunks -> {db}")
