"""
file_reader.py
---------------
Extracts raw text from an uploaded PDF, DOCX or TXT file (or accepts a
pasted paragraph directly).
"""

import io
import pdfplumber
import docx  # python-docx


def read_pdf(file_bytes: bytes) -> str:
    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def read_docx(file_bytes: bytes) -> str:
    document = docx.Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in document.paragraphs if p.text.strip())


def read_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore")


def extract_text(filename: str, file_bytes: bytes) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return read_pdf(file_bytes)
    if lower.endswith(".docx"):
        return read_docx(file_bytes)
    if lower.endswith(".txt"):
        return read_txt(file_bytes)
    raise ValueError(f"Unsupported file type: {filename}")
