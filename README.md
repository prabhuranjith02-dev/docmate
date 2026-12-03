# DocMate

DocMate is a lightweight Retrieval-Augmented Generation (RAG) web app built for college courses. Students upload course PDFs and ask questions; DocMate answers **strictly** from the uploaded PDFs and cites the source file name and page number for every fact.

## Tools Used
- **PDF Parsing**: PyMuPDF (`pymupdf`)
- **Embeddings**: FastEmbed (`BAAI/bge-small-en-v1.5`)
- **Vector Search**: FAISS (`faiss-cpu`, `IndexFlatIP` with L2-normalised vectors)
- **Keyword Search**: `rank-bm25` (`BM25Okapi`)
- **Hybrid Ranking**: Reciprocal Rank Fusion (`k = 60`)
- **LLM Providers**: Ollama (`llama3.2:3b`) or Groq (`llama-3.1-8b-instant`)
- **Web UI & Testing**: Streamlit, `pytest`, `python-dotenv`

## Setup

### Windows
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env
```

### macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` to choose `LLM_PROVIDER=ollama` (with Ollama running locally and `llama3.2:3b` pulled) or `LLM_PROVIDER=groq` (with your `GROQ_API_KEY`).

## Running the App
```powershell
streamlit run app.py
```
1. Upload one or more PDFs in the sidebar and click **Build index**.
2. Ask questions in the chat. Use **Filter by PDF** to search a single document, **Answer in** to switch between English and Tamil, **Quiz me** to generate 3 practice MCQs, and **Download chat** to save the conversation as Markdown.

## Running Tests & Evaluation
```powershell
python -m pytest -q
python -m eval.run_eval
```

## Known Limitations
- **Scanned PDFs**: PyMuPDF only extracts embedded text; image-only/scanned PDFs without OCR will trigger a warning and produce no chunks.
- **Small local models (3B)**: `llama3.2:3b` may struggle with complex reasoning or fluent Tamil translation compared to larger models like Groq's `llama-3.1-8b-instant`.
- **Single-page chunking**: Chunks never cross page boundaries, so a sentence split across two pages is indexed separately.
