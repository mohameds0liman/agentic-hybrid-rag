from langchain_huggingface.embeddings import HuggingFaceEmbeddings
import os
from dotenv import load_dotenv
from typing import List

from graphiti_core.embedder.client import EmbedderClient

load_dotenv()


class Embedding_Chunks(EmbedderClient):
    """
    Embeds chunks and prepares vectors for Qdrant and Graphiti.
    """

    def __init__(self, embedding_model: str = None, device: str = "cuda", normalize_embeddings: bool = True):
        self.embedding_model = embedding_model or os.environ["EMBEDDING_BGE_M3"]
        self.embedder = HuggingFaceEmbeddings(
            model_name=self.embedding_model,
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': normalize_embeddings}
        )

    def embed_chunks(self, chunks: List[str]) -> list[list[float]]:
        embeddings = self.embedder.embed_documents(chunks)
        return embeddings

    def embedding_query(self, query: str):
        query_vector = self.embedder.embed_query(query)
        return query_vector

    async def create(self, input_data):
        """Graphiti-compatible single embedding method."""
        if isinstance(input_data, str):
            return self.embedding_query(input_data)

        if isinstance(input_data, list) and input_data and isinstance(input_data[0], str):
            return self.embed_chunks([input_data[0]])[0]

        raise ValueError("Unsupported input_data format for Embedding_Chunks.create")

    async def create_batch(self, input_data_list: List[str]) -> list[list[float]]:
        """Graphiti-compatible batch embedding method."""
        return self.embed_chunks(input_data_list)
