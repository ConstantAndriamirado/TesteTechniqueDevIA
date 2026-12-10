from app.rag import RagIndex
from app.settings import CORPUS_PATH, RAG_DB_PATH, RAG_EMBEDDING_MODEL, RAG_MIN_SCORE


def main() -> None:
    index = RagIndex(
        database_path=RAG_DB_PATH,
        embedding_model=RAG_EMBEDDING_MODEL,
        minimum_score=RAG_MIN_SCORE,
    )
    count = index.ingest(CORPUS_PATH)
    print(f"Indexation terminée : {count} passages créés depuis {CORPUS_PATH}.")


if __name__ == "__main__":
    main()
