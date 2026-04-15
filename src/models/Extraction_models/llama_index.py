from __future__ import annotations

import logging
import os

from langchain_core.documents import Document
from transformers import AutoTokenizer

logger = logging.getLogger("llama_index_model")


class Llama_Index:
    def __init__(
        self,
        tokenizer=None,
        embedding_model: str | None = None,
        max_tokens: int = 800,
        overlap_tokens: int = 200,
        api_key: str | None = None,
        result_type: str = "markdown",
        parser=None,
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

        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.api_key = api_key
        self.result_type = result_type
        self.parser = parser

    def llama_index(self, file_path: str, batch_size: int = 4):
        api_key = self.api_key or os.getenv("LLAMAINDEX_PARSER") or os.getenv("LLAMA_CLOUD_API_KEY")
        if not api_key:
            return None

        if self.parser is None:
            from llama_parse import LlamaParse

            parser = LlamaParse(result_type=self.result_type, api_key=api_key)
        else:
            parser = self.parser

        result = parser.load_data(file_path)

        docs = []
        for page_no, page in enumerate(result, start=1):
            page_content = page.text or ""
            for chunk in self.chunker_chunks(page_content):
                docs.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": file_path or "",
                            "dl_meta": {
                                "headings": self.extract_headings(page_content),
                                "doc_items": [{"prov": [{"page_no": page_no if isinstance(page_no, int) else None}]}],
                            },
                        },
                    )
                )
        return docs if len(docs) > 0 else None

    def chunker_chunks(self, page_content: str):
        page_content = str(page_content or "")
        token_ids = self.tokenizer.encode(page_content, add_special_tokens=False)
        if len(token_ids) == 0:
            return []
        if len(token_ids) <= self.max_tokens:
            return [page_content]

        chunks = []
        step = self.max_tokens - self.overlap_tokens
        start = 0
        while start < len(token_ids):
            end = min(start + self.max_tokens, len(token_ids))
            chunk_ids = token_ids[start:end]
            chunk_text = self.tokenizer.decode(chunk_ids, skip_special_tokens=True).strip()
            if chunk_text:
                chunks.append(chunk_text)
            if end >= len(token_ids):
                break
            start += step
        return chunks

    def extract_headings(self, page_content: str):
        for line in str(page_content or "").splitlines():
            line = line.strip()
            if line:
                return [line]
        return []
