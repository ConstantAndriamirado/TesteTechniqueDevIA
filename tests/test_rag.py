import sqlite3
from contextlib import closing

import pytest

from app.rag import RagIndex, chunk_text, cosine_similarity


def test_chunk_text_respects_size_and_overlap():
    text = " ".join(f"mot{i}" for i in range(120))

    chunks = chunk_text(text, max_chars=80, overlap=20)

    assert len(chunks) > 1
    assert all(len(chunk) <= 80 for chunk in chunks)
    assert chunks[0].split()[-1] in chunks[1].split()


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("texte", max_chars=10, overlap=10)


def test_cosine_similarity_handles_direction_and_zero_vectors():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_cosine_similarity_rejects_mismatched_vectors():
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 0.0])


def test_rag_search_caps_requested_results(tmp_path):
    index = RagIndex(tmp_path / "index.sqlite3", "unused-model")
    with pytest.raises(ValueError):
        index.search("question", top_k=6)


def test_rag_search_connection_is_read_only(tmp_path):
    index = RagIndex(tmp_path / "index.sqlite3", "unused-model")
    with closing(index._connect()):
        pass

    with closing(index._connect_read_only()) as connection:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DELETE FROM chunks")


def test_rag_stats_report_missing_index(tmp_path):
    index = RagIndex(tmp_path / "missing.sqlite3", "unused-model")

    assert index.stats() == {"available": False, "chunks": 0, "sources": 0}


def test_rag_stats_count_passages_and_distinct_sources(tmp_path):
    index = RagIndex(tmp_path / "index.sqlite3", "unused-model")
    with closing(index._connect()) as connection:
        with connection:
            connection.executemany(
                """
                INSERT INTO chunks (source, chunk_id, text, embedding)
                VALUES (?, ?, ?, ?)
                """,
                [
                    ("guide.md", 0, "Passage un", "[]"),
                    ("guide.md", 1, "Passage deux", "[]"),
                    ("faq.md", 0, "Passage trois", "[]"),
                ],
            )

    assert index.stats() == {"available": True, "chunks": 3, "sources": 2}
