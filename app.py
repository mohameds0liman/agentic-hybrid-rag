from fastapi import FastAPI , UploadFile,File,HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel ,Field 
import os
from src.API.Ingestion import doc_router
from src.API.retrieval import retriver_router






# query_vector = embedder.embed_query(" What is the Main indicators of Industry Production Index?")
# results = db.search_points(query_vector, top_k=20)

def creat_app() ->FastAPI:

    app = FastAPI(
        title="SSA",
        version="1.0.0",
        swagger_js_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js",
        swagger_css_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css",
    )


    app.include_router(router=doc_router , prefix="/Data_Store")
    app.include_router(router=retriver_router , prefix="/Querying")
    # app.include_router(router=data_source_router)

    # frontend_dir = os.path.join(os.getcwd(), "Frontend")
    # if os.path.isdir(frontend_dir):
    #     app.mount("/ui", StaticFiles(directory=frontend_dir), name="ui")

    #     @app.get("/")
    #     def serve_frontend():
    #         return FileResponse(os.path.join(frontend_dir, "index.html"))

    return app







app=creat_app()
