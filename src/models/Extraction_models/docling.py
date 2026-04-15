from __future__ import annotations

import logging
import os

from PyPDF2 import PdfReader
from transformers import AutoTokenizer
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from docling.chunking import HybridChunker
from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption, InputFormat
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.accelerator_options import AcceleratorOptions, AcceleratorDevice

logger = logging.getLogger("docling_model")


class Docling:
    def __init__(
        self,
        tokenizer=None,
        embedding_model: str | None = None,
        max_tokens: int = 800,
        overlap_tokens: int = 200,
        chunker=None,
        pipeline_options=None,
        converter=None,
        ocr_languages: list[str] | None = None,
        use_gpu: bool = True,
        force_full_page_ocr: bool = False,
        images_scale: float = 0.3,
        generate_page_images: bool = False,
        generate_picture_images: bool = False,
        allow_external_plugins: bool = True,
        do_ocr: bool = True,
        accelerator_device: AcceleratorDevice = AcceleratorDevice.CUDA,
        num_threads: int = 4,
    ):
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s - %(message)s")

        if tokenizer is None:
            model_name = embedding_model or os.environ["EMBEDDING_BGE_M3"]
            self.embedding_model = model_name
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        else:
            self.tokenizer = tokenizer
            self.embedding_model = embedding_model

        if ocr_languages is None:
            ocr_languages = ["ar", "en"]

        self.chunker = chunker or HybridChunker(
            tokenizer=self.tokenizer,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

        if pipeline_options is None:
            pipeline_options = PdfPipelineOptions(
                allow_external_plugins=allow_external_plugins,
                do_ocr=do_ocr,
                ocr_options=EasyOcrOptions(
                    lang=ocr_languages,
                    use_gpu=use_gpu,
                    force_full_page_ocr=force_full_page_ocr,
                ),
                images_scale=images_scale,
                generate_page_images=generate_page_images,
                generate_picture_images=generate_picture_images,
                accelerator_options=AcceleratorOptions(
                    device=accelerator_device,
                    num_threads=num_threads,
                ),
            )
        self.pipeline_options = pipeline_options

        if converter is None:
            converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(
                        pipeline_options=self.pipeline_options,
                        backend=PyPdfiumDocumentBackend,
                    )
                }
            )
        self.converter = converter

        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

    def docling(self, file_path: str, batch_size: int = 4):
        total = len(PdfReader(file_path).pages)
        all_docs = []
        for start in range(1, total + 1, batch_size):
            end = min(start + batch_size - 1, total)
            loader = DoclingLoader(
                file_path=[file_path],
                chunker=self.chunker,
                converter=self.converter,
                convert_kwargs={"page_range": (start, end)},
                export_type=ExportType.DOC_CHUNKS,
            )
            all_docs.extend(loader.load())
        return all_docs
