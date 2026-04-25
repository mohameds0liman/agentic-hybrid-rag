import os

from dotenv import load_dotenv
from fastapi import HTTPException
from langchain_core.documents import Document
from qdrant_client import QdrantClient

from src.Data_store.neo4j import Neo4j_Store
from src.models.Embedding_models.embedding_chunks import Embedding_Chunks
from src.models.Reranking_models.hf_reranker import HFClassificationReranker

load_dotenv()


class retrieval:
    def __init__(self):
        qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        self.embedder = Embedding_Chunks().embedder
        self.reranker = HFClassificationReranker()
        self.qdrant_client = QdrantClient(url=qdrant_url, prefer_grpc=False)

    def retrieve_chunks(self, query: str, top_k: int = 5, collection_name: str = "base"):
        # Vector retrieval path (Qdrant) stays unchanged.
        if not self.qdrant_client.collection_exists(collection_name):
            raise HTTPException(
                status_code=404,
                detail=f"Collection '{collection_name}' does not exist in Qdrant",
            )

        query_vector = self.embedder.embed_query(query)
        return self.qdrant_client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

    def reranked_chunks(self, query: str, retrieved_chunks, top_rank: int = 3):
        # Vector rerank path (Qdrant hits -> HF reranker) stays unchanged.
        points = getattr(retrieved_chunks, "points", [])

        docs: list[Document] = []
        for point in points:
            payload = getattr(point, "payload", None) or {}
            text = payload.get("page_content") if isinstance(payload, dict) else None
            if text:
                docs.append(Document(page_content=text, metadata=payload))

        ranked_docs = self.reranker.rerank(query=query, docs=docs, top_n=top_rank)
        return "\n\n\n".join(doc.page_content for doc in ranked_docs)

    async def search_graphiti(self, query: str, graph_name: str = "base", top_k: int = 10):
        # Single graph retrieval path: API -> router -> Neo4j_Store.search_graphiti.
        graph_store = Neo4j_Store()
        return await graph_store.search_graphiti(query=query, top_k=top_k, graph_name=graph_name)
