import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(variable: str, default: str) -> Path:
    value = Path(os.getenv(variable, default))
    return value if value.is_absolute() else PROJECT_ROOT / value


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or None
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
AGENT_API_KEY = os.getenv("AGENT_API_KEY", "")
RAG_EMBEDDING_MODEL = os.getenv(
    "RAG_EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.32"))
RAG_DB_PATH = project_path("RAG_DB_PATH", "data/rag.sqlite3")
MCP_DB_PATH = project_path("MCP_DB_PATH", "data/services.sqlite3")
CORPUS_PATH = PROJECT_ROOT / "data" / "corpus"
