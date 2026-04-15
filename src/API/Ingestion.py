from fastapi import APIRouter , UploadFile , File , HTTPException
import tempfile
from pathlib import Path
import shutil
from dotenv import load_dotenv
load_dotenv()

from src.pipelines.doc_processor import Loading_document
from src.Data_store.qdrant_db import Qdrant_Store
from src.models.Embedding_models.embedding_chunks import Embedding_Chunks
from src.configuration.app_config import App_Config

doc_router=APIRouter(tags=["PDF"])





@doc_router.post(path="/Upload_PDF" )
def ingest_pdf(
    file:UploadFile=File(...,description="UpLoad You PDF") ,
    batch_size:int=4 ,
    collection_name:str="",
    # intensity:str="",
    # selected_models:list[str] | None=None
):
    
    file=[file]
    temp_dir=Path(tempfile.mkdtemp(prefix="ingest_file"))
    for f in file:
        file_path=temp_dir / f.filename

        try:            ## wb write as Binary 
            with open(file_path ,"wb") as out:  ## We store the pdf as binary in the Disk to be processed and Closed later 
                shutil.copyfileobj(f.file , out)
            try:
                ## Initialize doc_processor -> Loading_document
                loader=Loading_document()
                ##Load The PDF Get --> self.docs   list[Document]
                docs_chunks=loader.Exctract_Data(
                    file_path=str(file_path),
                    file_name=f.filename,
                    batch_size=batch_size,
                )
                cleaned_chunks=loader.to_clean_chunks(docs_chunks)
                chunk_page_content=[c["page_content"] for c in cleaned_chunks ]
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Preparing Search Chunks failed: {e}")
            try:
                embed=Embedding_Chunks()
                chunk_vectors=embed.embed_chunks(chunk_page_content)  #list[text] --> list[vectors]
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Embedding Chunks Step failed: {e}")
            
            
            chunk_ids = [row["id"] for row in cleaned_chunks]                      # <-- list of ids
            chunk_payloads = [row["payload"] for row in cleaned_chunks]            # <-- list of payload dicts

            try:
                collection_name = collection_name
                qdrant_db=Qdrant_Store()
                vector_dim = len(chunk_vectors[0]) if len(chunk_vectors) > 0 else 0
                if vector_dim == 0:
                    raise HTTPException(status_code=500, detail="No vectors generated for chunks")
                qdrant_db.Creat_Collection(collection=collection_name, dim=vector_dim)
                qdrant_db.Creat_Collection(collection="preview_"+collection_name, dim=vector_dim)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Qdrant Create Collections failed: {e}")
            

            try:
                qdrant_db.upsert_points(
                    ids=chunk_ids,
                    vectors=chunk_vectors,
                    payloads=chunk_payloads,
                    collection_name="preview_"+collection_name
                )
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Qdrant Chunks Upsertion failed: {e}")
            
            try:
                preview=qdrant_db.Preview_Collection(collection_name="preview_"+collection_name)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Closing The File failed: {e}")
            
            try:
                f.file.close()
                return preview
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Closing The File failed: {e}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Ingesting PDF Process And Qdrant Process failed: {e}")
        
        
    shutil.rmtree(temp_dir , ignore_errors=True)


@doc_router.delete(path="/Delete_Collection")
def Delete_Collection(collection_name:str):

    try:
        qdrant_del= Qdrant_Store()
        qdrant_del.Delete_Collection(collection_name=collection_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Collection Deletion Faild {e}")
    
@doc_router.delete(path="/Delete_Source")
def Delete_Source(collection_name:str,source_name:str):
    try:
        qdrant_del= Qdrant_Store()
        qdrant_del.Delete_source(collection_name=collection_name,
                                 source_name=source_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Source Deletion Faild {e}")
############################################################################################    
@doc_router.delete(path="/preview/delete_by_page")
def Delete_Page(collection_name:str,source_name:str):
    pass





@doc_router.get(path="/preview/collection")
def preview_collection(collection_name:str):
    pass

@doc_router.get(path="/preview/Source")
def preview_source(collection_name:str,source_name:str):
    pass

@doc_router.post(path="/preview/Aprove_Source")
def Preview_Approve_Source(collection_name:str,source_name:str):
    pass

@doc_router.post(path="/preview/Aprove_page")
def Preview_Approve_page(collection_name:str,source_name:str):
    pass