from app.ingestion.models import DocumentChunk
from app.retrieval.bm25_retriever import BM25Retriever

def main() -> None:
    texts = [
        "AUTH_401 occurs when an access token is invalid.",
        "JWT authentication secures API requests.",
        "Docker Compose manages application deployment.",
        "PostgreSQL stores database configuration."
    ]
    chunks = [
        DocumentChunk(
            chunk_id=f"chunk-{index}",
            document_id="demo-document",
            filename="technical_documentation.pdf",
            page_number=index + 1,
            chunk_index=0,
            text=text
        )
        for index, text in enumerate(texts)
    ]

    retriever = BM25Retriever()
    retriever.index(chunks)

    queries = [
        "What causes AUTH_401?",
        "Where is PostgreSQL used?",
        "How is the application deployed?"
    ]

    for query in queries:
        print(f"\nQuestion: {query}")
        results= retriever.retrieve(
            query = query,
            top_k=3
        )

        for rank, result in enumerate(results, start = 1):
            print(f"\nRank: {rank}")
            print(f"Score: {result.score:.4f}")
            print(f"Page: {result.chunk.page_number}")
            print(f"Text: {result.chunk.text}")

if __name__ == "__main__":
    main()