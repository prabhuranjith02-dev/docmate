import os
from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
EMBED_MODEL: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
DOCS_DIR: str = os.getenv("DOCS_DIR", "docs")
INDEX_DIR: str = os.getenv("INDEX_DIR", "index")
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K: int = int(os.getenv("TOP_K", "4"))
MIN_SIMILARITY: float = float(os.getenv("MIN_SIMILARITY", "0.0"))
