from fastapi import HTTPException
from qdrant_client import QdrantClient , models
from qdrant_client.models import (
    Distance  , PointStruct, VectorParams,
    FilterSelector , Filter ,FieldCondition ,MatchValue , Range , PointIdsList)
from typing import List, Dict, Any
from src.configuration.app_config import App_Config


class Qdrant_Store:
    ## Initialize the Client
    def __init__(self):
        config = App_Config()
        default_url = config.get("qdrant", "url", default="http://localhost:6333")
        distance_name = str(config.get("qdrant", "distance", default="cosine")).lower()
        self.distance = Distance.COSINE if distance_name == "cosine" else Distance.DOT
        self.client=QdrantClient(default_url, prefer_grpc=True)#timeout= 50



    ## Creat Collection if not exist  i will use the PDF name as Collection name 
    def Creat_Collection(self , collection: str , dim:int =1024 ):
        if dim < 1:
            raise HTTPException(status_code=400, detail=f"Invalid vector dimension: {dim}. It must be >= 1.")

        self.collection=collection
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim , distance=self.distance),
            )


    ## [ids]    -> of doc chunks
    ## vector   -> of doc chunks
    ## payload  -> of doc chunk metadata
    def upsert_points(self,ids:list[int],vectors,payloads=None , collection_name: str=None):
        try:
            if not collection_name:
                raise HTTPException(status_code=400, detail="Missing collection_name")
            points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
            self.client.upsert(
                collection_name=collection_name,
                points=points,
                wait=True,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to upsert points: {e}")
    


    ## Delete Collection By its Name
    def Delete_Collection(self, collection_name : str):
        try:
            if not self.client.collection_exists(collection_name):
                raise HTTPException(status_code=404 ,detail=f"The Collection With The name<{collection_name}> Not Found! ")
            else:
                self.client.delete_collection(collection_name=collection_name)
        except Exception as e:
            raise HTTPException(status_code=500)

    def Delete_source(self,collection_name:str,source_name:str):
        try:
            if not self.client.collection_exists(collection_name):
                raise HTTPException(status_code=404 ,detail=f"The Collection With The name<{collection_name}> Not Found! ")
            else:
                try:
                    self.client.delete(
                        collection_name=collection_name,
                        points_selector=FilterSelector(
                            filter=Filter(
                                must=[
                                    FieldCondition(
                                        key="source_basename",                            # Field in payload
                                        match=MatchValue(value=source_name)  # Value to delete
                                    )
                                ]
                            )
                        ),
                        wait=True                                                # Ensure deletion is committed
                    )
                except Exception as e:
                    raise HTTPException(status_code=500 ,detail=f"{e}")
        except Exception as e:
            raise HTTPException(status_code=500 ,detail=f"{e}")
        

    def scroll_collection(self, collection_name: str , source_basename: str="", limit: int = 0, with_vectors: bool = False):
        try:
            if not self.client.collection_exists(collection_name):
                raise HTTPException(status_code=404 ,detail=f"The Collection With The name<{collection_name}> Not Found! ")
            if source_basename:
                points = []
                if limit and limit > 0:
                    batch, _ = self.client.scroll(
                        collection_name=collection_name,
                        limit=limit,
                        with_payload=True,
                        with_vectors=with_vectors,
                        scroll_filter=models.Filter(must=[models.FieldCondition(key="source_basename",match=models.MatchValue(value=source_basename),),])
                    )
                    points = batch
                else:
                    next_offset = None
                    while True:
                        batch, next_offset = self.client.scroll(
                            collection_name=collection_name,
                            limit=200,
                            offset=next_offset, 
                            with_payload=True,
                            with_vectors=with_vectors,
                            scroll_filter=models.Filter(must=[models.FieldCondition(key="source_basename",match=models.MatchValue(value=source_basename),),])
                        )
                        points.extend(batch)
                        if next_offset is None or len(batch) == 0:
                            break

                rows = []
                for p in points:
                    row = {
                        "id": p.id,
                        "payload": p.payload
                    }
                    if with_vectors:
                        row["vector"] = p.vector
                    rows.append(row)
                return rows
            else:
                points = []
                if limit and limit > 0:
                    batch, _ = self.client.scroll(
                        collection_name=collection_name,
                        limit=limit,
                        with_payload=True,
                        with_vectors=with_vectors
                    )
                    points = batch
                else:
                    next_offset = None
                    while True:
                        batch, next_offset = self.client.scroll(
                            collection_name=collection_name,
                            limit=200,
                            offset=next_offset,
                            with_payload=True,
                            with_vectors=with_vectors
                        )
                        points.extend(batch)
                        if next_offset is None or len(batch) == 0:
                            break

                rows = []
                for p in points:
                    row = {
                        "id": p.id,
                        "payload": p.payload
                    }
                    if with_vectors:
                        row["vector"] = p.vector
                    rows.append(row)
                return rows
        except Exception as e:
            raise HTTPException(status_code=500 ,detail=f"{e}")





    ## Search for the Related Chunks by Cosin Similarity return top_k
    ## use the Collection we retrieval From 
    ## Using the Embedded User Question
    def search_points(self, query_vector: List[float], top_k: int = 10 ,
                      collection_name:str="base") -> Dict[str, Any]:
        results =self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True
            )

        return [{"id":r.id ,"payload":r.payload} for r in results.points]
    

    
    def preview_collection(self, collection_name: str, limit: int = 0):
        rows = self.scroll_collection(collection_name=collection_name, limit=limit, with_vectors=False)

        return [
            {
                "chunk_id": row["id"],
                "text": row["payload"].get("page_content"),
                "source": row["payload"].get("source"),
                "source_basename": row["payload"].get("source_basename"),
                "heading": row["payload"].get("heading"),
                "start_page": row["payload"].get("start_page"),
                "end_page": row["payload"].get("end_page"),
            }
            for row in rows
        ]
            
    def preview_source(self, collection_name: str , source_basename:str, limit: int = 0 , ):
            rows = self.scroll_collection(collection_name=collection_name ,source_basename=source_basename , limit=limit, with_vectors=False)

            return [
                {
                    "chunk_id": row["id"],
                    "text": row["payload"].get("page_content"),
                    "source": row["payload"].get("source"),
                    "source_basename": row["payload"].get("source_basename"),
                    "heading": row["payload"].get("heading"),
                    "start_page": row["payload"].get("start_page"),
                    "end_page": row["payload"].get("end_page"),
                }
                for row in rows
            ]