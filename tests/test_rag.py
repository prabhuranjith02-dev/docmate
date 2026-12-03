from rank_bm25 import BM25Okapi

from rag.generator import build_messages
from rag.ingest import chunk_pages
from rag.retriever import HybridRetriever, _tokenize, reciprocal_rank_fusion


def test_chunk_size_and_overlap():
    text = ("Sentence one is here. " * 40).strip()
    pages = [{"source": "sample.pdf", "page": 1, "text": text}]
    chunks = chunk_pages(pages, size=200, overlap=40)

    assert len(chunks) > 1
    for c in chunks:
        assert len(c["text"]) <= 200

    # Consecutive chunks from the same page should overlap
    assert chunks[0]["text"][-20:] in chunks[1]["text"]


def test_chunk_metadata_and_page_isolation():
    pages = [
        {"source": "a.pdf", "page": 1, "text": "Alpha " * 30},
        {"source": "a.pdf", "page": 2, "text": "Beta " * 30},
    ]
    chunks = chunk_pages(pages, size=100, overlap=20)

    assert [c["id"] for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert c["source"] == "a.pdf"
        if "Alpha" in c["text"]:
            assert c["page"] == 1
            assert "Beta" not in c["text"]
        else:
            assert c["page"] == 2
            assert "Alpha" not in c["text"]


def test_tokenizer():
    tokens = _tokenize("Hello, World! 75% attendance-rule.")
    assert tokens == ["hello", "world", "75", "attendance", "rule"]


def test_reciprocal_rank_fusion_ordering():
    # Chunk 2 appears in both lists, so it should rank first
    vec = [(1, 0.9), (2, 0.8), (3, 0.7)]
    kw = [(2, 5.0), (4, 4.0), (1, 3.0)]
    fused = reciprocal_rank_fusion(vec, kw, rrf_k=60)

    ranked_ids = [cid for cid, _ in fused]
    assert ranked_ids[0] == 2
    assert set(ranked_ids) == {1, 2, 3, 4}


def test_build_messages_numbers_sources():
    hits = [
        {"source": "reg.pdf", "page": 3, "text": "Minimum attendance is 75%."},
        {"source": "reg.pdf", "page": 14, "text": "Revaluation fee applies."},
    ]
    msgs = build_messages("What is the attendance?", hits)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "[1]" in msgs[0]["content"]
    user_msg = msgs[1]["content"]
    assert "[1] (reg.pdf, page 3)" in user_msg
    assert "[2] (reg.pdf, page 14)" in user_msg
    assert "Question: What is the attendance?" in user_msg


def test_source_filtering():
    chunks = [
        {"id": 0, "source": "a.pdf", "page": 1, "text": "attendance policy"},
        {"id": 1, "source": "b.pdf", "page": 1, "text": "attendance policy"},
    ]
    retriever = object.__new__(HybridRetriever)
    retriever.chunks = chunks
    retriever.bm25 = BM25Okapi([_tokenize(c["text"]) for c in chunks])
    retriever.vector_search = lambda query, k: [(1, 0.9), (0, 0.8)][:k]

    filtered = retriever.search("attendance", k=2, source="a.pdf")
    assert len(filtered) == 1
    assert filtered[0]["source"] == "a.pdf"
