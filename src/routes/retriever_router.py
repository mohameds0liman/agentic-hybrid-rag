from langchain_qdrant import QdrantVectorStore
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from src.models.Reranking_models.hf_reranker import HFClassificationReranker


import os
from dotenv import load_dotenv
load_dotenv()

class retrieval:

    def __init__(self):
        self.embedder = HuggingFaceEmbeddings(model_name=os.environ["EMBEDDING_BGE_M3"])

        self.reranker = HuggingFaceCrossEncoder(
            model_name=os.environ["BGE_RERANKER_V2_M3"],
            model_kwargs={"device": "cuda"}  
        )
        self.qdrant_vs = QdrantVectorStore.from_existing_collection(
            collection_name="base",
            embedding=self.embedder,
            url="http://localhost:6333",                 
            prefer_grpc=False,
        )



    def retrieve_chunks(self,query:str ,top_k:int=5 , collection_name:str="base"):
        query_vector=self.embedder.embed_query(query)
        results = self.qdrant_vs.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        return results


    def reranked_chunks(self,query:str,retrieved_chunks:list[dict] , top_rank:int=3):
        reranker=HFClassificationReranker()
        chunks=[r["page_content"] for r in retrieved_chunks.payload ]
        result=reranker.rerank(query=query ,docs=chunks)

        final_result="\n\n\n".join([r["text"] for r in result[:top_rank]])

        return final_result























#         # --- 3) Wrap with CrossEncoderReranker + ContextualCompressionRetriever
#         compressor = CrossEncoderReranker(model=self.rerank_model, top_n=top_rank)  # keep top 5 after reranking
#         retriever_chain = ContextualCompressionRetriever(
#             base_retriever=base_retriever,    # initial candidates from Qdrant
#             base_compressor=compressor        # rerank + filter locally
#         )
#         return retriever_chain

# ## Example of Using
# # --- 4) Use it
# query = "How to configure LangChain with Qdrant and a local reranker?"
# docs = retriever.invoke(query)        # returns the best reranked chunks
# for d in docs:
#     print(d.metadata.get("source"), "->", d.page_content[:120], "...")
