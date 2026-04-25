from fastapi import APIRouter, UploadFile, File, HTTPException ,Request
import tempfile
import json
from pathlib import Path
import shutil
from dotenv import load_dotenv

load_dotenv()

from src.Data_store.neo4j import Neo4j_Store
from src.Data_store.qdrant_db import Qdrant_Store
from src.models.Embedding_models.embedding_chunks import Embedding_Chunks
from src.pipelines.doc_processor import Loading_document

doc_router = APIRouter(tags=["PDF"])


ROOT = Path(tempfile.gettempdir()) / "Data/extracted_data"
ROOT.mkdir(parents=True, exist_ok=True)


def extract_data(file:File, batch_size: int = 4):
    file_name=file.filename
    file_dir = ROOT / file_name
    file_dir.mkdir(parents=True, exist_ok=True)
    pdf_path=Path(f"{file_dir}/{file_name}.pdf")
    jsonl_path = Path(f"{file_dir}/{file_name}.jsonl")
    if jsonl_path.exists():
        # read incrementally line by line
        try:
            saved_chunks = {
                "file_name": file.filename,
                "ingest_pdf": False,
                "ingest_graph": False,
                "cleaned_chunks": [],
            }

            with open(jsonl_path, "r", encoding="utf-8") as f:
                first = True
                for line in f:
                    obj = json.loads(line)
                    if first and "ingest_pdf" in obj and "ingest_graph" in obj:
                        saved_chunks["file_name"] = obj.get("file_name", saved_chunks["file_name"])
                        saved_chunks["ingest_pdf"] = obj.get("ingest_pdf", False)
                        saved_chunks["ingest_graph"] = obj.get("ingest_graph", False)
                    else:
                        saved_chunks["cleaned_chunks"].append(obj)
                    first = False

            return saved_chunks    
        except Exception as e:
            raise HTTPException(detail=f" Error -> : {e}")
        finally:
            try:        
                file.file.close()
            except Exception as e:
                raise HTTPException(detail=f" Error -> : {e}")      
    else:
        try:
            with open(pdf_path, "wb") as out:
                shutil.copyfileobj(file.file, out)

            file.file.close()
            try:
                loader = Loading_document()
                docs_chunks = loader.Exctract_Data(
                    file_path=str(pdf_path),
                    file_name=file.filename,
                    batch_size=batch_size,
                )
                cleaned_chunks = loader.to_clean_chunks(docs_chunks)

                # write incrementally line by line
                state = {"file_name": file.filename, "ingest_pdf": False, "ingest_graph": False}
                with open(jsonl_path, "w", encoding="utf-8") as f:
                    f.write(json.dumps(state, ensure_ascii=False) + "\n")
                    for row in cleaned_chunks:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")

                saved_chunks = {
                    "file_name": state["file_name"],
                    "ingest_pdf": state["ingest_pdf"],
                    "ingest_graph": state["ingest_graph"],
                    "cleaned_chunks": cleaned_chunks,
                }


            finally:
                    try:
                        pdf_path.unlink(missing_ok=True)
                    except Exception as e:
                        raise HTTPException(detail=f" Error -> : {e}") 
            return saved_chunks
        except Exception as e:
            raise HTTPException(detail=f" Error -> : {e}")

def mark_done_and_cleanup(doc_id: str, flag: str):
    file_dir = ROOT / doc_id
    jsonl_path=Path(f"{file_dir}/{doc_id}.jsonl")
    state = {"file_name": doc_id, "ingest_pdf": False, "ingest_graph": False}
    chunks = []

    with open(jsonl_path, "r", encoding="utf-8") as sf:
        first = True
        for line in sf:
            obj = json.loads(line)
            if first and "ingest_pdf" in obj and "ingest_graph" in obj:
                state = obj
            else:
                chunks.append(obj)
            first = False

    state[flag] = True

    with open(jsonl_path, "w", encoding="utf-8") as sf:
        sf.write(json.dumps(state, ensure_ascii=False) + "\n")
        for row in chunks:
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")

    # if state["ingest_pdf"] and state["ingest_graph"]:
    #     shutil.rmtree(doc_dir, ignore_errors=True)








@doc_router.post(
    "/Upload_PDF",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "file": {
                                "type": "array",
                                "items": {"type": "string", "format": "binary"}
                            }
                        },
                        "required": ["file"]
                    }
                }
            }
        }
    },
)
# @doc_router.post("/Upload_PDF")
# async def ingest_pdf(file: list[UploadFile] = File(..., description="UpLoad You PDF"),batch_size: int = 4,collection_name: str = "base",):
async def ingest_pdf(request: Request, batch_size: int = 4, collection_name: str = "base"):
    file = request.form()
    files = (await file).getlist("file")   # list[UploadFile]
    ###########################################################
    from src.pipelines.doc_processor import Loading_document

    uploaded_files = []

    try:
        for f in files:
            file_name=f.filename
            # file_path = temp_dir / f.filename
            
            try:
            #     with open(file_path, "wb") as out:
            #         shutil.copyfileobj(f.file, out)

            #     try:
            #         loader = Loading_document()
            #         docs_chunks = loader.Exctract_Data(
            #             file_path=str(file_path),
            #             file_name=f.filename,
            #             batch_size=batch_size,
            #         )
            #         cleaned_chunks = loader.to_clean_chunks(docs_chunks)
                try:
                    saved_chunks=extract_data(file=f ,batch_size=batch_size)
                    cleaned_chunks=saved_chunks["cleaned_chunks"]
                    chunk_page_content = [c["page_content"] for c in cleaned_chunks]
                except Exception as e:
                    raise HTTPException(status_code=500, detail=f"Preparing Search Chunks failed: {e}")

                try:
                    embed = Embedding_Chunks()
                    chunk_vectors = embed.embed_chunks(chunk_page_content)
                except Exception as e:
                    raise HTTPException(status_code=500, detail=f"Embedding Chunks Step failed: {e}")

                chunk_ids = [row["id"] for row in cleaned_chunks]
                chunk_payloads = [row["payload"] for row in cleaned_chunks]

                try:
                    qdrant_db = Qdrant_Store()
                    qdrant_db.Creat_Collection(collection=collection_name)
                    qdrant_db.upsert_points(
                        ids=chunk_ids,
                        vectors=chunk_vectors,
                        payloads=chunk_payloads,
                        collection_name=collection_name,
                    )
                except Exception as e:
                    raise HTTPException(status_code=500, detail=f"Qdrant Chunks Upsertion failed: {e}")
                
                mark_done_and_cleanup(doc_id=file_name, flag="ingest_pdf")
                uploaded_files.append(
                    {
                        "file_name": file_name,
                        "chunks_upserted": len(chunk_ids),
                    }
                )
            except Exception as e:
                raise HTTPException(detail=f"Error -> : {e}")
            finally:
                try:
                    f.file.close()
                except Exception:
                    pass

        return {
            "status": "success",
            "collection_name": collection_name,
            "files": uploaded_files,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingesting PDF process failed: {e}")
    # finally:
    #     shutil.rmtree(temp_dir, ignore_errors=True)

@doc_router.post(
    "/Graph/Ingest_PDF",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "file": {
                                "type": "array",
                                "items": {"type": "string", "format": "binary"}
                            }
                        },
                        "required": ["file"]
                    }
                }
            }
        }
    },
)
async def ingest_graph(request: Request, batch_size: int = 4, group_id: str = "base"):
    file = request.form()
    files = (await file).getlist("file")   # list[UploadFile]
    ##########################################################
# @doc_router.post(path="/Graph/Ingest_PDF")
# async def ingest_graph(
#     file: list[UploadFile] = File(..., description="UpLoad You PDF"),
#     batch_size: int = 4,
#     group_id: str = "base",
# ):
    uploaded_files = []
    loader = Loading_document()
    try:
        for f in files:
            file_name=f.filename

            try:
                     
                saved_chunks=extract_data(file=f ,batch_size=batch_size)
                cleaned_chunks=saved_chunks["cleaned_chunks"]           
                graph_records = loader.graph_ingestion_upsert_payload(cleaned_chunks=cleaned_chunks)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Preparing Graph Chunks failed: {e}")

            try:
                neo4j_db = Neo4j_Store()
                await neo4j_db.init_graphiti()
                graph_stats = await neo4j_db.upsert_graph_records(
                    graph_records=graph_records,
                    saga=group_id,
                )
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Graph upsertion failed: {e}")
            
            mark_done_and_cleanup(doc_id=file_name, flag="ingest_graph")
            uploaded_files.append(
                {
                    "file_name": file_name,
                    "graph_records_prepared": len(graph_records),
                    "graph_stats": graph_stats,
                }
            )

            try:
                f.file.close()
            except Exception as e:
                raise HTTPException(detail=f"Error -> : {e}")

        return {
            "status": "success",
            "group_id": group_id,
            "files": uploaded_files,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph ingestion process failed: {e}")



@doc_router.post(path="/Graph/Init")
async def init_graphiti_indices():
    try:
        graph_db = Neo4j_Store()
        await graph_db.init_graphiti()
        return {"status": "success", "message": "Graphiti initialized and indices ensured."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph init failed: {e}")


@doc_router.delete(path="/Delete_Collection")
def Delete_Collection(collection_name: str):
    try:
        qdrant_del = Qdrant_Store()
        return qdrant_del.Delete_Collection(collection_name=collection_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Collection Deletion Faild {e}")


@doc_router.delete(path="/Delete_Source")
def Delete_Source(collection_name: str, source_name: str):
    try:
        qdrant_del = Qdrant_Store()
        return qdrant_del.Delete_source(
            collection_name=collection_name,
            source_name=source_name,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Source Deletion Faild {e}")


@doc_router.get(path="/preview/collection")
def preview_collection(collection_name: str, limit: int = 20):
    qdrant_db = Qdrant_Store()
    try:
        preview = qdrant_db.preview_collection(collection_name=collection_name, limit=limit)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"preview Collection Faild {e}")
    return preview


@doc_router.get(path="/preview/Source")
def preview_source(collection_name: str, source_name: str, limit: int = 20):
    qdrant_db = Qdrant_Store()
    try:
        preview = qdrant_db.preview_source(collection_name=collection_name, source_basename=source_name, limit=limit)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"preview Source Faild {e}")
    return preview


@doc_router.delete(path="/Graph/Delete_Group")
async def delete_graph_group(group_id: str):
    try:
        graph_db = Neo4j_Store()
        return await graph_db.delete_group(group_id=group_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph group deletion failed: {e}")







#####################################################################################

# Flags Flow : 

# 1. First time file is extracted, state is written as False/False in first JSONL line

# 2. ingest_pdf finishes and calls mark_done_and_cleanup(..., "ingest_pdf")

# 3. mark_done_and_cleanup reads first line state, sets only one flag true, then rewrites state + chunks

# 4. Later ingest_graph does same with "ingest_graph"

# So sequentially, it should become  True/False  then   True/True.