import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class SearchResult:
    source: str
    chunk_id: int
    text: str
    score: float


MAX_RAG_QUERY_LENGTH = 1000


def chunk_text(text: str, max_chars: int = 500, overlap: int = 80) -> list[str]:
    if max_chars <= 0 or overlap < 0 or overlap >= max_chars:
        raise ValueError("Il faut respecter max_chars > overlap >= 0.")

    text = " ".join(text.split())
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + max_chars // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("Les vecteurs doivent avoir la même longueur non nulle.")
    dot = math.fsum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(math.fsum(value * value for value in left))
    right_norm = math.sqrt(math.fsum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


class RagIndex:
    def __init__(
        self,
        database_path: Path,
        embedding_model: str,
        minimum_score: float = 0.32,
    ) -> None:
        self.database_path = database_path
        self.embedding_model = embedding_model
        self.minimum_score = minimum_score
        self._model = None

    def _connect(self) -> sqlite3.Connection:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path)
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                source TEXT NOT NULL,
                chunk_id INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding TEXT NOT NULL,
                PRIMARY KEY (source, chunk_id)
            )
            """
        )
        return connection

    def _connect_read_only(self) -> sqlite3.Connection:
        if not self.database_path.is_file():
            raise FileNotFoundError(
                f"Index RAG introuvable : {self.database_path}. Exécutez `python -m app.ingest`."
            )
        uri = f"{self.database_path.resolve().as_uri()}?mode=ro"
        return sqlite3.connect(uri, uri=True)

    @staticmethod
    def _load_model(model_name: str):
        try:
            from fastembed import TextEmbedding
        except ImportError as error:
            raise RuntimeError(
                "FastEmbed est requis. Installez d'abord les dépendances du projet."
            ) from error
        return TextEmbedding(model_name=model_name)

    def _get_model(self):
        if self._model is None:
            self._model = self._load_model(self.embedding_model)
        return self._model

    def stats(self) -> dict[str, int | bool]:
        if not self.database_path.is_file():
            return {"available": False, "chunks": 0, "sources": 0}

        with closing(self._connect_read_only()) as connection:
            chunks, sources = connection.execute(
                "SELECT COUNT(*), COUNT(DISTINCT source) FROM chunks"
            ).fetchone()
        return {"available": True, "chunks": chunks, "sources": sources}

    def ingest(self, corpus_path: Path) -> int:
        files = sorted(
            path
            for path in corpus_path.rglob("*")
            if path.is_file() and path.suffix.lower() in {".md", ".txt"}
        )
        if not files:
            raise FileNotFoundError(
                f"Aucun document Markdown ou texte trouvé dans {corpus_path}."
            )

        records: list[tuple[str, int, str]] = []
        for path in files:
            source = path.relative_to(corpus_path).as_posix()
            content = path.read_text(encoding="utf-8")
            records.extend(
                (source, index, chunk)
                for index, chunk in enumerate(chunk_text(content))
            )

        model = self._get_model()
        texts = [record[2] for record in records]
        embeddings = [vector.tolist() for vector in model.embed(texts)]
        if len(embeddings) != len(records):
            raise RuntimeError(
                "Le modèle d'embeddings a retourné un nombre inattendu de vecteurs."
            )

        with closing(self._connect()) as connection:
            with connection:
                connection.execute("DELETE FROM chunks")
                connection.executemany(
                    "INSERT INTO chunks (source, chunk_id, text, embedding) VALUES (?, ?, ?, ?)",
                    [
                        (source, chunk_id, text, json.dumps(embedding))
                        for (source, chunk_id, text), embedding in zip(
                            records,
                            embeddings,
                            strict=True,
                        )
                    ],
                )
        return len(records)

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        if type(top_k) is not int or not 1 <= top_k <= 5:
            raise ValueError("top_k doit être compris entre 1 et 5.")
        if not isinstance(query, str):
            raise ValueError("La requête RAG doit être du texte.")
        if not query.strip():
            return []
        if len(query) > MAX_RAG_QUERY_LENGTH:
            raise ValueError(
                f"La requête RAG ne peut pas dépasser {MAX_RAG_QUERY_LENGTH} caractères."
            )

        with closing(self._connect_read_only()) as connection:
            rows = connection.execute(
                "SELECT source, chunk_id, text, embedding FROM chunks"
            ).fetchall()
        if not rows:
            raise RuntimeError(
                "L'index RAG est vide. Exécutez `python -m app.ingest` avant de démarrer l'agent."
            )

        model = self._get_model()
        query_vector = next(model.embed([query])).tolist()
        results = [
            SearchResult(
                source=source,
                chunk_id=chunk_id,
                text=text,
                score=cosine_similarity(query_vector, json.loads(embedding)),
            )
            for source, chunk_id, text, embedding in rows
        ]
        return [
            result
            for result in sorted(results, key=lambda item: item.score, reverse=True)[:top_k]
            if result.score >= self.minimum_score
        ]


def format_search_results(results: Iterable[SearchResult]) -> list[dict[str, object]]:
    return [
        {
            "citation": f"{result.source}#chunk-{result.chunk_id}",
            "score": round(result.score, 4),
            "text": result.text,
        }
        for result in results
    ]
