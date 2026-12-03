from functools import lru_cache
import json
from pathlib import Path
import time

import faiss
from fastembed import TextEmbedding
import numpy as np

from rag.config import DOCS_DIR, EMBED_MODEL, INDEX_DIR
from rag.ingest import chunk_pages, load_pdfs


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    """Load and cache the FastEmbed TextEmbedding model once."""
    return TextEmbedding(model_name=EMBED_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    """Embed texts and return a float32 numpy array of L2-normalised vectors."""
    embedder = get_embedder()
    vectors = np.array(list(embedder.embed(texts)), dtype=np.float32)

    # Normalising vectors to unit length (L2 norm = 1) makes the inner product
    # mathematically identical to cosine similarity, so IndexFlatIP ranks by cosine similarity.
    faiss.normalize_L2(vectors)
    return vectors


def build_index(docs_dir: str | Path = DOCS_DIR, index_dir: str | Path = INDEX_DIR) -> tuple[int, int]:
    """Load PDFs, chunk them, build a FAISS IndexFlatIP, and save index + chunks.json."""
    pages = load_pdfs(docs_dir)
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError(f"No extractable text found in '{docs_dir}'.")

    texts = [chunk["text"] for chunk in chunks]
    vectors = embed(texts)

    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(out_dir / "faiss.index"))
    with open(out_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    return len(chunks), dimension


if __name__ == "__main__":
    start = time.perf_counter()
    num_chunks, dim = build_index(DOCS_DIR, INDEX_DIR)
    elapsed = time.perf_counter() - start
    print(f"Indexed {num_chunks} chunks, dimension {dim}, in {elapsed:.2f}s")
