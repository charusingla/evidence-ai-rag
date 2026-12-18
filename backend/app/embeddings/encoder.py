from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

class EmbeddingService:
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        dimension = self.model.get_sentence_embedding_dimension()

        if dimension is None:
            raise ValueError("Embedding model dimension is Unavailable")
        return dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embeds a list of documents into vector representations."""
        if not texts:
            return []
        embeddings = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return embeddings.tolist()

    def embed_query(self, query: str) -> list:
        """Embeds a single query string into a vector representation."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        embedding = self.model.encode(query, normalize_embeddings=True, convert_to_numpy=True)
        return embedding.tolist()