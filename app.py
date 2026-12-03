import json
from pathlib import Path
import re
import streamlit as st

from rag.config import DOCS_DIR, INDEX_DIR, LLM_PROVIDER, MIN_SIMILARITY, TOP_K
from rag.generator import NOT_FOUND_MSG, ask_llm, build_messages
from rag.indexer import build_index
from rag.retriever import HybridRetriever


@st.cache_resource
def get_retriever() -> HybridRetriever:
    """Cache HybridRetriever across reruns."""
    return HybridRetriever(INDEX_DIR)


def index_exists() -> bool:
    """Check whether both faiss.index and chunks.json exist."""
    idx_dir = Path(INDEX_DIR)
    return (idx_dir / "faiss.index").exists() and (idx_dir / "chunks.json").exists()


def parse_quiz_json(raw: str) -> list[dict]:
    """Extract and validate a 3-question MCQ JSON list from LLM output."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE | re.MULTILINE)
    data = json.loads(cleaned)
    if not isinstance(data, list) or len(data) != 3:
        raise ValueError("Expected a JSON list of 3 questions.")
    validated = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Each quiz item must be a JSON object.")
        q = item.get("question")
        opts = item.get("options")
        ans = item.get("answer")
        page = item.get("page")
        if (
            not isinstance(q, str)
            or not isinstance(opts, list)
            or len(opts) != 4
            or not all(isinstance(o, str) for o in opts)
            or ans not in opts
            or not isinstance(page, int)
        ):
            raise ValueError("Invalid quiz item schema.")
        validated.append({"question": q, "options": opts, "answer": ans, "page": page})
    return validated


def main() -> None:
    st.set_page_config(page_title="DocMate", page_icon="📚", layout="wide")
    st.title("DocMate — Course PDF Q&A")

    docs_path = Path(DOCS_DIR)
    docs_path.mkdir(parents=True, exist_ok=True)

    # Sidebar controls
    with st.sidebar:
        st.header("Documents & Settings")
        uploaded_files = st.file_uploader(
            "Upload course PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if st.button("Build index", type="primary"):
            if uploaded_files:
                for uf in uploaded_files:
                    safe_name = Path(uf.name).name
                    (docs_path / safe_name).write_bytes(uf.getbuffer())
            try:
                with st.spinner("Indexing PDFs..."):
                    num_chunks, _ = build_index(DOCS_DIR, INDEX_DIR)
                get_retriever.clear()
                st.success(f"Indexed {num_chunks} chunks.")
            except Exception as exc:
                st.error(f"Could not build index: {exc}")

        st.subheader("PDFs in docs/")
        pdf_files = sorted(p.name for p in docs_path.glob("*.pdf"))
        if pdf_files:
            for name in pdf_files:
                st.write(f"- {name}")
        else:
            st.caption("No PDFs in docs/ yet.")

        top_k = st.slider("Number of chunks", min_value=2, max_value=8, value=TOP_K)
        selected_pdf = st.selectbox("Filter by PDF", options=["All documents"] + pdf_files)

        providers = ["ollama", "groq"]
        default_idx = 1 if LLM_PROVIDER.lower() == "groq" else 0
        provider = st.radio("LLM Provider", options=providers, index=default_idx)
        language = st.radio("Answer in", options=["English", "Tamil"], index=0)

    # Main chat area
    if not index_exists():
        st.info("No index found yet. Please upload PDFs and click **Build index** in the sidebar.")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for i, src in enumerate(msg["sources"], start=1):
                        st.markdown(f"**[{i}] {src['source']} (page {src['page']})**")
                        st.caption(src["text"][:300])

    if prompt := st.chat_input("Ask a question about your course PDFs..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                retriever = get_retriever()
                source_filter = None if selected_pdf == "All documents" else selected_pdf
                hits = retriever.search(prompt, k=top_k, source=source_filter)
                best_sim = max((h["similarity"] for h in hits), default=0.0)

                if not hits or best_sim < MIN_SIMILARITY:
                    reply = NOT_FOUND_MSG
                    sources = []
                else:
                    messages = build_messages(prompt, hits, language=language)
                    with st.spinner("Thinking..."):
                        reply = ask_llm(messages, provider=provider)
                    sources = [
                        {"source": h["source"], "page": h["page"], "text": h["text"]}
                        for h in hits
                    ]

                st.markdown(reply)
                if sources:
                    with st.expander("Sources"):
                        for i, src in enumerate(sources, start=1):
                            st.markdown(f"**[{i}] {src['source']} (page {src['page']})**")
                            st.caption(src["text"][:300])

                st.session_state.last_hits = hits
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "sources": sources}
                )
            except Exception as exc:
                st.error(f"Error: {exc}")

    if st.session_state.messages:
        md_lines = ["# DocMate Chat\n"]
        for msg in st.session_state.messages:
            role = "User" if msg["role"] == "user" else "Assistant"
            md_lines.append(f"## {role}\n\n{msg['content']}\n")
            if msg.get("sources"):
                md_lines.append("### Sources\n")
                for i, src in enumerate(msg["sources"], start=1):
                    md_lines.append(f"- [{i}] {src['source']} (page {src['page']})")
                md_lines.append("")
        st.download_button(
            label="Download chat",
            data="\n".join(md_lines),
            file_name="docmate_chat.md",
            mime="text/markdown",
        )

    # Quiz me section under the chat
    if st.session_state.get("last_hits"):
        if st.button("Quiz me"):
            context_text = "\n\n".join(
                f"(page {h['page']}) {h['text']}" for h in st.session_state.last_hits
            )
            quiz_messages = [
                {
                    "role": "system",
                    "content": (
                        "Generate 3 multiple-choice questions strictly from the provided text. "
                        "Return ONLY a valid JSON array of 3 objects, each with keys: "
                        '"question" (string), "options" (array of 4 strings), '
                        '"answer" (exact string matching one of the options), and "page" (integer).'
                    ),
                },
                {"role": "user", "content": context_text},
            ]
            try:
                with st.spinner("Generating quiz..."):
                    raw_quiz = ask_llm(quiz_messages, provider=provider)
                st.session_state.quiz = parse_quiz_json(raw_quiz)
                st.session_state.quiz_submitted = False
            except Exception as exc:
                st.error(f"Could not generate quiz: {exc}")

    if st.session_state.get("quiz"):
        st.divider()
        st.subheader("Quick Quiz")
        user_answers = []
        for idx, q_item in enumerate(st.session_state.quiz):
            choice = st.radio(
                f"Q{idx + 1}. {q_item['question']}",
                options=q_item["options"],
                key=f"quiz_q_{idx}",
            )
            user_answers.append(choice)

        if st.button("Submit quiz"):
            st.session_state.quiz_submitted = True

        if st.session_state.get("quiz_submitted"):
            score = sum(
                1 for ua, q_item in zip(user_answers, st.session_state.quiz) if ua == q_item["answer"]
            )
            st.success(f"Score: {score} / {len(st.session_state.quiz)}")
            for idx, (ua, q_item) in enumerate(zip(user_answers, st.session_state.quiz), start=1):
                if ua == q_item["answer"]:
                    st.write(f"Q{idx}: Correct (page {q_item['page']})")
                else:
                    st.write(f"Q{idx}: Incorrect — Answer: {q_item['answer']} (page {q_item['page']})")


if __name__ == "__main__":
    main()
