from pathlib import Path
import re
import pymupdf

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR


def load_pdfs(folder: str | Path) -> list[dict]:
    """Read all PDFs in folder page by page using PyMuPDF."""
    folder_path = Path(folder)
    if not folder_path.exists():
        return []

    pages: list[dict] = []
    for pdf_path in sorted(folder_path.glob("*.pdf")):
        doc = pymupdf.open(pdf_path)
        pdf_has_text = False

        # Extract text page by page (1-indexed page numbers)
        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if text and text.strip():
                pdf_has_text = True
                pages.append(
                    {
                        "source": pdf_path.name,
                        "page": page_idx,
                        "text": text,
                    }
                )

        if not pdf_has_text:
            print(f"Warning: '{pdf_path.name}' has no extractable text (may be a scanned PDF).")

        doc.close()

    return pages


def _clean_whitespace(text: str) -> str:
    """Collapse runs of whitespace into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of at most `size` chars with `overlap`, preferring sentence ends."""
    if len(text) <= size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    step_min = max(1, size - overlap)

    while start < len(text):
        end = min(start + size, len(text))

        # If not at the end of the text, try to cut just after a full stop
        if end < len(text):
            window = text[start:end]
            dot_idx = window.rfind(". ")
            if dot_idx == -1 and window.endswith("."):
                dot_idx = len(window) - 1
            # Only use the full stop if it's in the second half of the chunk
            if dot_idx != -1 and dot_idx >= size // 2:
                end = start + dot_idx + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        # Advance start by at least 1 character to guarantee progress
        next_start = max(end - overlap, start + 1)
        if next_start <= start:
            next_start = start + step_min
        start = next_start

    return chunks


def chunk_pages(
    pages: list[dict],
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Clean and chunk each page independently, assigning sequential chunk IDs."""
    chunks: list[dict] = []
    chunk_id = 0

    for page in pages:
        cleaned = _clean_whitespace(page["text"])
        if not cleaned:
            continue

        for chunk_text in _split_text(cleaned, size=size, overlap=overlap):
            chunks.append(
                {
                    "id": chunk_id,
                    "source": page["source"],
                    "page": page["page"],
                    "text": chunk_text,
                }
            )
            chunk_id += 1

    return chunks


if __name__ == "__main__":
    loaded_pages = load_pdfs(DOCS_DIR)
    all_chunks = chunk_pages(loaded_pages)
    print(f"{len(loaded_pages)} pages -> {len(all_chunks)} chunks")
    if all_chunks:
        print("First chunk:", all_chunks[0])
