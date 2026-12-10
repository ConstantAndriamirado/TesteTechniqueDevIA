import pytest

from app.rag import chunk_text, cosine_similarity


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
