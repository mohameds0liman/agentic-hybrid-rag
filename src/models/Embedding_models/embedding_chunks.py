from langchain_huggingface.embeddings import HuggingFaceEmbeddings
import os
from dotenv import load_dotenv
from typing import List

load_dotenv()


class Embedding_Chunks:
    """
    Embeds chunks and prepares vectors for Qdrant.
    """

    def __init__(self, embedding_model: str = None, device: str = "cuda", normalize_embeddings: bool = True):
        self.embedding_model =os.environ["EMBEDDING_BGE_M3"]
        self.embedder = HuggingFaceEmbeddings(
            model_name=self.embedding_model,
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': normalize_embeddings}
        )

    def embed_chunks(self, chunks: List[str]) -> list[list[float]]:
        embeddings = self.embedder.embed_documents(chunks)
        return embeddings

    def embedding_query(self, query: str):
        """Embed user query for search."""
        query_vector=self.embedder.embed_query(query)
        return query_vector
