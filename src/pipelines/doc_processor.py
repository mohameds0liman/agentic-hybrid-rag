from langchain_core.documents import Document

from PyPDF2 import PdfReader, PdfWriter
import uuid
import os
import shutil
import tempfile
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("doc_processor")

from src.fallback.extraction_model import Extraction_Model


class Loading_document:

    ## Initialize The Variables And Models

    def __init__(self):
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s - %(message)s")

        self.extraction_model = Extraction_Model()


    ## Ingesting The PDF in batches To Not Out Of Memory
    ## Get the PDF Page Number (length) by using ligh PyPDF2 PdfReader to Get The PDF length and Set The Loop Range
    ## DoclingLoader Support The Start , end For page_range to Process by batch_size for The PDF
    def Exctract_Data(self, file_path: str,file_name:str ,batch_size: int = 4 , pages_per_part:int =10):
        temp_dir, pdf_parts = self.slice_pdf(file_path=file_path, pages_per_part=pages_per_part)
        self.docs = []
        try:
            for part in pdf_parts:
                part_docs = self.extraction_model.pick_first_available(
                    file_path=part["path"],
                    batch_size=batch_size
                )

                for d in part_docs:
                    d.metadata["source"] = file_path
                    d.metadata["source_basename"] = file_name
                    for item in d.metadata.get("dl_meta")["doc_items"]:
                        for prov in item["prov"]:
                            if isinstance(prov.get("page_no"), int):
                                prov["page_no"] = prov["page_no"] + part["start_page"] - 1

                self.docs.extend(part_docs)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        return self.docs

    def slice_pdf(self, file_path: str, pages_per_part: int):
        temp_dir = tempfile.mkdtemp(prefix="pdf_parts_")
        pdf_parts = []

        reader = PdfReader(file_path)
        total_pages = len(reader.pages)

        for start_idx in range(0, total_pages, pages_per_part):
            end_idx = min(start_idx + pages_per_part, total_pages)
            writer = PdfWriter()

            for page_idx in range(start_idx, end_idx):
                writer.add_page(reader.pages[page_idx])

            start_page = start_idx + 1
            end_page = end_idx
            part_path = os.path.join(temp_dir, f"part_{start_page}_{end_page}.pdf")

            with open(part_path, "wb") as part_file:
                writer.write(part_file)

            pdf_parts.append(
                {
                    "path": str(part_path),
                    "start_page": start_page,
                    "end_page": end_page,
                }
            )

        return temp_dir, pdf_parts


    def to_clean_chunks(self,doc_chunks: list[Document]) :

        self.doc_chunks = []
        for d in doc_chunks:

            chunk_id = uuid.uuid4().int >> 100

            source=d.metadata.get("source")
            source_basename=d.metadata.get("source_basename")
            heading=d.metadata.get("dl_meta")["headings"]

            page_range=len(d.metadata.get("dl_meta")["doc_items"])   # Get Last page representing the Chunk
            start_page_no=d.metadata.get("dl_meta")["doc_items"][0]["prov"][0]["page_no"]  # get the start page
            end_page_no=d.metadata.get("dl_meta")["doc_items"][page_range-1]["prov"][0]["page_no"] #Get the last page number

            clean_payload = {
            "chunk_id": chunk_id,
            "source": source,
            "source_basename":source_basename,
            "heading": heading,
            "start_page": start_page_no,
            "end_page":end_page_no,
            "page_content":d.page_content
            }
            self.doc_chunks.append({"id":chunk_id , "page_content":d.page_content, "payload":clean_payload})
        return self.doc_chunks

    def prepare_graph_upsert_payload(self, cleaned_chunks: list[dict], max_chars: int = 4000):
        graph_records = []
        for row in cleaned_chunks:
            payload = row.get("payload", {})
            page_content = row.get("page_content")
            if page_content is None:
                page_content = payload.get("page_content")
            if page_content is None:
                continue

            graph_records.append(
                {
                    "chunk_id": row.get("id") or payload.get("chunk_id"),
                    "page_content": page_content,
                    "payload": {
                        "chunk_id": row.get("id") or payload.get("chunk_id"),
                        "source": payload.get("source"),
                        "source_basename": payload.get("source_basename"),
                        "page_content": page_content,
                    },
                }
            )
        return graph_records


    # Alias to match naming requests around ingestion/upsertion flow.
    def graph_ingestion_upsert_payload(self, cleaned_chunks: list[dict], max_chars: int = 4000):
        return self.prepare_graph_upsert_payload(cleaned_chunks=cleaned_chunks, max_chars=max_chars)
