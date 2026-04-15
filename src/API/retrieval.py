from fastapi import APIRouter , HTTPException
from dotenv import load_dotenv
load_dotenv()

from src.Data_store.qdrant_db import Qdrant_Store
from src.models.Embedding_models.embedding_chunks import Embedding_Chunks
from src.routes.retriever_router import retrieval
# from src.configuration.app_config import App_Config


retriver_router=APIRouter(prefix="/retrieval" , tags=["Search_Query"])




@retriver_router.post(path="/Base_retriever")
def Base_retriever(query:str ,top_k:int=10 ,collection_name: str ="base"):

    try:
        embed=Embedding_Chunks()
        vector=embed.embedding_query(query=query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding Query failed : {e}")
    
    try:
        qdrant_db=Qdrant_Store()
        # search for related chunks and return ids
        results=qdrant_db.search_points(
            query_vector=vector ,
            top_k= top_k ,
            collection_name=collection_name
            )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Searching Points failed : {e}")
    

    
@retriver_router.post(path="/Ranked_Chunks")
async def ranked_retrieval(query:str,collection_name:str="base",top_k:int=10,top_rank:int=3):
    try:
        retriever=retrieval()
        retrieved_chunks=retriever.retrieve_chunks(query,top_k , collection_name=collection_name)
        context=retriever.reranked_chunks(query,retrieved_chunks,top_rank)
        return context
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ranked retrieval failed : {e}")
