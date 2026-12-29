"""Document text extraction, Arabic cleaning, and overlapping chunking."""

from __future__ import annotations

from io import BytesIO
import re
from typing import List

from docx import Document as DocxDocument
from pypdf import PdfReader

ARABIC_INDIC_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
TATWEEL_RE = re.compile(r"\u0640+")
CONTROL_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\x00-\x08\x0b\x0c\x0e-\x1f]")
MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def clean_arabic_text(text: str) -> str:
    """Clean Arabic legal text while preserving orthography and legal punctuation."""
    if not text:
        return ""
    cleaned = text.translate(ARABIC_INDIC_TRANS)
    cleaned = TATWEEL_RE.sub("", cleaned)
    cleaned = CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    lines = [MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    # Remove stray spaces before Arabic/Latin punctuation ("مادة 10 :" -> "مادة 10:")
    cleaned = re.sub(r"\s+([:؛،.])", r"\1", cleaned)
    # Collapse leftover Wiki edit/reference markers and site skip-nav boilerplate
    cleaned = re.sub(r"\[(?:\d{1,3}|عدل|بحاجة لمصدر)\]", "", cleaned)
    cleaned = re.sub(r"تجاوز إلى المحتوى الرئيسي", "", cleaned)
    cleaned = MULTI_SPACE_RE.sub(" ", cleaned) if "\n" not in cleaned else "\n".join(
        MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")
    )
    return cleaned.strip()


def normalize_for_dedup(text: str) -> str:
    """Aggressively normalize Arabic text strictly for MD5 deduplication keys."""
    base = clean_arabic_text(text).lower()
    base = re.sub(r"[إأآا]", "ا", base)
    base = re.sub(r"ى", "ي", base)
    base = re.sub(r"ة", "ه", base)
    base = re.sub(r"[\u064b-\u065f]", "", base)  # diacritics (tashkeel)
    base = re.sub(r"\s+", " ", base)
    return base.strip()


def chunk_text_with_overlap(
    text: str,
    chunk_size: int = 750,
    overlap: int = 120,
) -> List[str]:
    """Split text into boundary-aware overlapping chunks."""
    cleaned = clean_arabic_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    if overlap >= chunk_size:
        raise ValueError("overlap must be strictly smaller than chunk_size")

    chunks: List[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        end = min(start + chunk_size, total_len)
        if end < total_len:
            # Prefer splitting on paragraph, sentence, or whitespace boundary
            window = cleaned[start:end]
            split_idx = max(
                window.rfind("\n\n"),
                window.rfind("\n"),
                window.rfind("."),
                window.rfind("؟"),
                window.rfind("؛"),
                window.rfind(" "),
            )
            if split_idx > chunk_size // 3:
                end = start + split_idx + 1

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= total_len:
            break
        # Advance start cleanly to a word boundary so chunks never begin mid-word
        candidate = max(end - overlap, start + 1)
        if candidate > 0 and candidate < total_len and not cleaned[candidate - 1].isspace():
            next_ws = re.search(r"\s+", cleaned[candidate:end])
            if next_ws:
                candidate = candidate + next_ws.end()
        start = candidate

    return chunks


class DocumentParserService:
    """Extracts and chunks text from private company PDF, DOCX, and TXT files."""

    def __init__(self, chunk_size: int = 750, overlap: int = 120) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    @staticmethod
    def get_extension(filename: str) -> str:
        lower = (filename or "").lower().strip()
        dot_idx = lower.rfind(".")
        return lower[dot_idx:] if dot_idx != -1 else ""

    def extract_text(self, filename: str, content: bytes) -> str:
        """Extract raw text from supported file formats."""
        ext = self.get_extension(filename)
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format '{ext}'. Supported formats: PDF, DOCX, TXT."
            )
        if not content:
            raise ValueError("Uploaded file is empty.")

        if ext == ".txt":
            try:
                raw = content.decode("utf-8")
            except UnicodeDecodeError:
                raw = content.decode("cp1256", errors="replace")
            return clean_arabic_text(raw)

        if ext == ".pdf":
            reader = PdfReader(BytesIO(content))
            pages = [(page.extract_text() or "") for page in reader.pages]
            extracted = clean_arabic_text("\n\n".join(pages))
            if extracted:
                return extracted
            return self._ocr_scanned_pdf(content)

        # .docx
        doc = DocxDocument(BytesIO(content))
        parts: List[str] = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return clean_arabic_text("\n".join(parts))

    @staticmethod
    def _ocr_scanned_pdf(content: bytes) -> str:
        """Optional OCR fallback for scanned Arabic/English PDFs when pytesseract & pdf2image exist."""
        try:
            from pdf2image import convert_from_bytes  # type: ignore[import-not-found]
            import pytesseract  # type: ignore[import-not-found]
        except ImportError:
            return ""
        try:
            images = convert_from_bytes(content, dpi=220)
            texts = [pytesseract.image_to_string(img, lang="ara+eng") for img in images]
            return clean_arabic_text("\n\n".join(texts))
        except Exception:
            return ""

    def parse_and_chunk(self, filename: str, content: bytes) -> List[str]:
        """Extract text from file bytes and split into overlapping chunks."""
        extracted = self.extract_text(filename, content)
        if not extracted:
            raise ValueError("No readable text could be extracted from the document.")
        return chunk_text_with_overlap(
            extracted,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )
