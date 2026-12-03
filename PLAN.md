# DocMate Implementation Plan

DocMate is a small Retrieval-Augmented Generation (RAG) web app for students to upload course PDFs and ask questions, receiving answers grounded strictly in the uploaded PDFs with file name and page number citations.

## Technical Choices
- **Environment**: Python 3.13 in `.venv` inside this folder
- **PDF Parsing**: PyMuPDF (`import pymupdf`) reading page by page
- **Chunking**: Custom function (~800 characters per chunk, 120 characters overlap, cutting at a sentence end where possible)
- **Embeddings**: FastEmbed (`BAAI/bge-small-en-v1.5`)
- **Vector Store**: FAISS (`faiss-cpu`) `IndexFlatIP` with L2-normalised vectors, persisted in `index/`
- **Keyword Search**: `rank-bm25` (`BM25Okapi`)
- **Hybrid Search**: Reciprocal Rank Fusion (`k = 60`) combining FAISS and BM25 rankings
- **LLM**: Ollama (`ollama`, model `llama3.2:3b`) or Groq (`groq`, model `llama-3.1-8b-instant`), selected via `LLM_PROVIDER` in `.env`
- **UI & Tooling**: Streamlit (`app.py`), `pytest` (`tests/`), `python-dotenv`

---

## Build Order (One File Per Step)

### Step 1: `requirements.txt`
- **Job**: Lists all Python dependencies (`pymupdf`, `fastembed`, `faiss-cpu`, `rank-bm25`, `ollama`, `groq`, `streamlit`, `python-dotenv`, `pytest`, `numpy`).
- **Main contents**: Pinned or minimum-compatible package names.

### Step 2: `.env.example`
- **Job**: Template for environment variables so users know what to configure in `.env`.
- **Main contents**: `LLM_PROVIDER` (`ollama` or `groq`), `OLLAMA_MODEL`, `GROQ_API_KEY`, `GROQ_MODEL`.

### Step 3: `.gitignore`
- **Job**: Keeps local environment, secrets, and generated artifacts out of version control.
- **Main contents**: `.venv/`, `.env`, `index/`, `__pycache__/`, `.pytest_cache/`, uploaded PDFs in `docs/` (if desired).

### Step 4: `rag/__init__.py`
- **Job**: Marks `rag/` as a Python package and optionally exposes key package-level symbols.

### Step 5: `rag/config.py`
- **Job**: Loads `.env` via `python-dotenv` and centralizes all configuration constants and paths.
- **Main contents**:
  - Directory paths (`DOCS_DIR`, `INDEX_DIR`)
  - Chunking parameters (`CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 120`)
  - Model names (`EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"`, `OLLAMA_MODEL = "llama3.2:3b"`, `GROQ_MODEL = "llama-3.1-8b-instant"`)
  - Retrieval parameters (`RRF_K = 60`, `TOP_K`)
  - `get_settings()` / validated `LLM_PROVIDER` & `GROQ_API_KEY` helpers.

### Step 6: `rag/ingest.py`
- **Job**: Reads PDFs page by page using PyMuPDF and splits text into overlapping chunks with metadata.
- **Main functions**:
  - `extract_pages(pdf_path: Path) -> list[dict]`: Extracts text per page (`file_name`, `page_number`, `text`).
  - `chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]`: Splits text into ~800-char chunks with 120-char overlap, cutting at a sentence boundary where possible.
  - `ingest_pdfs(docs_dir: Path) -> list[dict]`: Processes all PDFs in `docs_dir` and returns chunk records (`chunk_id`, `file_name`, `page_number`, `text`).

### Step 7: `rag/indexer.py`
- **Job**: Generates FastEmbed embeddings, builds/saves/loads the FAISS `IndexFlatIP` index (with L2-normalised vectors), and builds/saves/loads chunk metadata and the BM25 index in `index/`.
- **Main functions**:
  - `get_embedder() -> TextEmbedding`: Initializes `BAAI/bge-small-en-v1.5`.
  - `embed_texts(texts: list[str]) -> np.ndarray`: Computes L2-normalised embeddings.
  - `build_index(chunks: list[dict], index_dir: Path) -> None`: Builds FAISS `IndexFlatIP` + `BM25Okapi` and saves index + metadata to `index/`.
  - `load_index(index_dir: Path) -> tuple[faiss.Index, BM25Okapi, list[dict]]`: Loads persisted FAISS index, BM25 index, and chunk metadata.

### Step 8: `rag/retriever.py`
- **Job**: Performs hybrid search (FAISS + BM25) and merges rankings with Reciprocal Rank Fusion (`k = 60`).
- **Main functions**:
  - `search_faiss(query: str, index: faiss.Index, top_k: int) -> list[int]`: Returns ranked chunk indices from FAISS.
  - `search_bm25(query: str, bm25: BM25Okapi, top_k: int) -> list[int]`: Returns ranked chunk indices from BM25.
  - `reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]`: Combines multiple ranked lists using RRF.
  - `retrieve(query: str, index, bm25, chunks: list[dict], top_k: int = 5) -> list[dict]`: Returns the top-k chunk dicts with scores.

### Step 9: `rag/generator.py`
- **Job**: Formats retrieved chunks into a strict grounded prompt and calls either Ollama or Groq based on `LLM_PROVIDER`.
- **Main functions**:
  - `build_prompt(query: str, contexts: list[dict]) -> str`: Instructs the LLM to answer *only* from the provided chunks and cite `[file_name, p. page_number]`.
  - `generate_answer(query: str, contexts: list[dict]) -> str`: Dispatches to `_call_ollama(...)` or `_call_groq(...)` and returns the response.

### Step 10: `app.py`
- **Job**: Streamlit web interface for uploading PDFs to `docs/`, triggering indexing, asking questions, and viewing answers with source file names and page numbers.
- **Main functions**:
  - `main()`: Sets up Streamlit page, sidebar (PDF upload + "Build / Rebuild Index" button), and chat/Q&A area displaying answers and expandable source citations.

### Step 11: `tests/`
- **Job**: Unit and integration tests using `pytest` (e.g., `tests/test_ingest.py`, `tests/test_retriever.py`).
- **Main contents**: Tests for sentence-boundary chunking, RRF scoring, and index build/load round-trips.

### Step 12: `eval/`
- **Job**: Lightweight evaluation scripts/datasets to check retrieval quality and citation accuracy on sample course PDFs.

### Step 13: `README.md`
- **Job**: Setup and usage instructions (creating `.venv` with Python 3.13, installing `requirements.txt`, configuring `.env`, running `streamlit run app.py`, and running `pytest`).
