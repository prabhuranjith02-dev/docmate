import json
from pathlib import Path

from rag.config import MIN_SIMILARITY, TOP_K
from rag.generator import answer
from rag.retriever import HybridRetriever


def main() -> None:
    questions_path = Path("eval/questions.json")
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    retriever = HybridRetriever()

    answerable_total = 0
    retrieval_hits = 0
    passed_total = 0

    answerable_sims: list[float] = []
    unanswerable_sims: list[float] = []

    for item in questions:
        q = item["question"]
        exp_page = item["expected_page"]
        keyword = item["keyword"]

        hits = retriever.search(q, k=TOP_K)
        top_sim = max((h["similarity"] for h in hits), default=0.0)
        retrieved_pages = [h["page"] for h in hits]

        if exp_page is not None:
            answerable_total += 1
            page_hit = exp_page in retrieved_pages
            if page_hit:
                retrieval_hits += 1
            answerable_sims.append(top_sim)
        else:
            page_hit = False
            unanswerable_sims.append(top_sim)

        try:
            reply, _ = answer(q, k=TOP_K)
            ok = keyword.lower() in reply.lower()
        except Exception as exc:
            reply = f"ERROR: {exc}"
            ok = False

        if ok:
            passed_total += 1

        status = "PASS" if ok else "FAIL"
        page_info = f"page_hit={page_hit}" if exp_page is not None else "page_hit=N/A"
        print(f"[{status}] {page_info} | top_sim={top_sim:.4f} | {q}")

    hit_rate = (retrieval_hits / answerable_total * 100) if answerable_total else 0.0
    accuracy = (passed_total / len(questions) * 100) if questions else 0.0

    print("\n=== Summary ===")
    print(f"Retrieval hit rate: {retrieval_hits}/{answerable_total} ({hit_rate:.1f}%)")
    print(f"Answer accuracy:    {passed_total}/{len(questions)} ({accuracy:.1f}%)")

    low_ans = min(answerable_sims) if answerable_sims else 0.0
    high_unans = max(unanswerable_sims) if unanswerable_sims else 0.0
    suggested = (low_ans + high_unans) / 2.0

    print(f"Lowest similarity (answerable):     {low_ans:.4f}")
    print(f"Highest similarity (not-in-docs):   {high_unans:.4f}")
    print(f"Current MIN_SIMILARITY:             {MIN_SIMILARITY:.4f}")
    print(f"Suggested MIN_SIMILARITY:           {suggested:.4f}")


if __name__ == "__main__":
    main()
