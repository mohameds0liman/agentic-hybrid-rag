from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException

from src.Data_store.qdrant_db import Qdrant_Store
from src.models.Embedding_models.embedding_chunks import Embedding_Chunks
from src.routes.retriever_router import retrieval

load_dotenv()


retriver_router = APIRouter(prefix="/retrieval", tags=["Search_Query"])


@retriver_router.post(path="/Base_retriever")
def Base_retriever(query: str, top_k: int = 10, collection_name: str = "base"):
    # Vector-only retrieval endpoint (Qdrant search).
    try:
        embed = Embedding_Chunks()
        vector = embed.embedding_query(query=query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding Query failed : {e}")

    try:
        qdrant_db = Qdrant_Store()
        results = qdrant_db.search_points(
            query_vector=vector,
            top_k=top_k,
            collection_name=collection_name,
        )
        return results
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Searching Points failed : {e}")


@retriver_router.post(path="/Ranked_Chunks")
def ranked_retrieval(query: str, collection_name: str = "base", top_k: int = 10, top_rank: int = 3):
    # Vector retrieval + reranking endpoint.
    try:
        retriever = retrieval()
        retrieved_chunks = retriever.retrieve_chunks(query, top_k, collection_name=collection_name)
        context = retriever.reranked_chunks(query, retrieved_chunks, top_rank)
        return context
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ranked retrieval failed : {e}")


@retriver_router.post(path="/Graph/Search")
async def graph_search(query: str, graph_name: str = "base", top_k: int = 10):
    # Single graph endpoint: Graphiti graph search only.
    try:
        retriever = retrieval()
        return await retriever.search_graphiti(query=query, graph_name=graph_name, top_k=top_k)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph search failed : {e}")
