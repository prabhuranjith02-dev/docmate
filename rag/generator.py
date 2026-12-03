import argparse
import os

import groq
import ollama

from rag.config import GROQ_MODEL, LLM_PROVIDER, MIN_SIMILARITY, OLLAMA_MODEL, TOP_K
from rag.retriever import HybridRetriever

NOT_FOUND_MSG = "I could not find this in the documents."


def build_messages(question: str, hits: list[dict], language: str = "English") -> list[dict]:
    """Build system and user messages with numbered sources for grounded QA."""
    system_prompt = (
        "You are a helpful academic assistant. Answer ONLY from the numbered sources provided. "
        "Write the source number like [1] after each fact. "
        f'If the sources do not contain the answer, reply exactly: "{NOT_FOUND_MSG}"'
    )
    if language == "Tamil":
        system_prompt += (
            " Write the answer in simple Tamil using only the English sources, "
            "keeping the [1] source markers."
        )

    source_blocks = []
    for i, hit in enumerate(hits, start=1):
        source_blocks.append(f"[{i}] ({hit['source']}, page {hit['page']})\n{hit['text']}")

    user_prompt = "\n\n".join(source_blocks) + f"\n\nQuestion: {question}"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def ask_llm(messages: list[dict], provider: str = LLM_PROVIDER) -> str:
    """Call Groq or Ollama and return the assistant's response text."""
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key == "your_key_here":
            raise RuntimeError("Groq API key missing or invalid.")
        try:
            client = groq.Groq(api_key=api_key)
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=0,
            )
            return resp.choices[0].message.content or ""
        except groq.AuthenticationError as exc:
            raise RuntimeError("Groq API key missing or invalid.") from exc
        except groq.APIConnectionError as exc:
            raise RuntimeError("Could not connect to Groq API.") from exc

    try:
        resp = ollama.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={"temperature": 0},
        )
        return resp["message"]["content"]
    except Exception as exc:
        msg = str(exc).lower()
        if "connect" in msg or "refused" in msg or "connection" in msg:
            raise RuntimeError("Ollama is not running. Start Ollama and try again.") from exc
        raise RuntimeError(f"Ollama error: {exc}") from exc


def answer(
    question: str,
    k: int = TOP_K,
    provider: str = LLM_PROVIDER,
    language: str = "English",
) -> tuple[str, list[dict]]:
    """Retrieve relevant chunks and generate a grounded answer with sources."""
    retriever = HybridRetriever()
    hits = retriever.search(question, k=k)

    best_sim = max((h["similarity"] for h in hits), default=0.0)
    if not hits or best_sim < MIN_SIMILARITY:
        return NOT_FOUND_MSG, []

    messages = build_messages(question, hits, language=language)
    reply = ask_llm(messages, provider=provider)
    sources = [{"source": h["source"], "page": h["page"]} for h in hits]
    return reply, sources


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask DocMate a question.")
    parser.add_argument("question", type=str, help="Question to answer")
    args = parser.parse_args()

    ans, srcs = answer(args.question)
    print(ans)
    if srcs:
        print("\nSources:")
        for i, s in enumerate(srcs, start=1):
            print(f"[{i}] {s['source']}, page {s['page']}")
