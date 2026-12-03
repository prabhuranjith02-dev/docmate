import argparse
import json
from pathlib import Path
import re

import faiss
from rank_bm25 import BM25Okapi

from rag.config import INDEX_DIR, TOP_K
from rag.indexer import embed


def _tokenize(text: str) -> list[str]:
    """Lowercase and extract word tokens for BM25."""
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(
    vec_results: list[tuple[int, float]],
    kw_results: list[tuple[int, float]],
    rrf_k: int = 60,
) -> list[tuple[int, float]]:
    """Combine vector and keyword rankings using Reciprocal Rank Fusion."""
    rrf_scores: dict[int, float] = {}
    for rank, (chunk_id, _) in enumerate(vec_results, start=1):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    for rank, (chunk_id, _) in enumerate(kw_results, start=1):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    """Combines FAISS vector search and BM25 keyword search using Reciprocal Rank Fusion."""

    def __init__(self, index_dir: str | Path = INDEX_DIR) -> None:
        idx_path = Path(index_dir)
        self.index = faiss.read_index(str(idx_path / "faiss.index"))
        with open(idx_path / "chunks.json", "r", encoding="utf-8") as f:
            self.chunks: list[dict] = json.load(f)

        tokenized_corpus = [_tokenize(chunk["text"]) for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def vector_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return top-k (chunk_id, cosine_similarity) pairs from FAISS."""
        if not self.chunks or k <= 0:
            return []
        k = min(k, len(self.chunks))
        query_vec = embed([query])
        scores, indices = self.index.search(query_vec, k)
        return [
            (int(idx), float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx != -1
        ]

    def keyword_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return top-k (chunk_id, bm25_score) pairs from BM25."""
        if not self.chunks or k <= 0:
            return []
        k = min(k, len(self.chunks))
        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def search(self, query: str, k: int = TOP_K, source: str | None = None) -> list[dict]:
        """Combine vector and keyword search with Reciprocal Rank Fusion (k=60)."""
        if not self.chunks or k <= 0:
            return []

        candidate_k = len(self.chunks) if source else min(3 * k, len(self.chunks))
        vec_results = self.vector_search(query, candidate_k)
        kw_results = self.keyword_search(query, candidate_k)

        if source:
            allowed = {i for i, c in enumerate(self.chunks) if c["source"] == source}
            vec_results = [(cid, s) for cid, s in vec_results if cid in allowed][: 3 * k]
            kw_results = [(cid, s) for cid, s in kw_results if cid in allowed][: 3 * k]

        vec_sim_map = {chunk_id: sim for chunk_id, sim in vec_results}
        fused = reciprocal_rank_fusion(vec_results, kw_results, rrf_k=60)[:k]

        results: list[dict] = []
        for cid, rrf_score in fused:
            chunk = self.chunks[cid]
            results.append(
                {
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "rrf_score": rrf_score,
                    "similarity": vec_sim_map.get(cid, 0.0),
                }
            )
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query DocMate with hybrid search.")
    parser.add_argument("question", type=str, help="Question to search for")
    parser.add_argument("--compare", action="store_true", help="Also show vector-only and keyword-only top 3")
    args = parser.parse_args()

    retriever = HybridRetriever()
    hybrid_results = retriever.search(args.question)

    print("=== Hybrid Results ===")
    for i, res in enumerate(hybrid_results, start=1):
        snippet = res["text"][:80].replace("\n", " ")
        print(f"{i}. {res['source']} (p.{res['page']}) | sim={res['similarity']:.4f} | {snippet}")

    if args.compare:
        print("\n=== Vector-Only Top 3 ===")
        for i, (cid, sim) in enumerate(retriever.vector_search(args.question, 3), start=1):
            c = retriever.chunks[cid]
            snippet = c["text"][:80].replace("\n", " ")
            print(f"{i}. {c['source']} (p.{c['page']}) | sim={sim:.4f} | {snippet}")

        print("\n=== Keyword-Only Top 3 ===")
        for i, (cid, score) in enumerate(retriever.keyword_search(args.question, 3), start=1):
            c = retriever.chunks[cid]
            snippet = c["text"][:80].replace("\n", " ")
            print(f"{i}. {c['source']} (p.{c['page']}) | bm25={score:.4f} | {snippet}")
