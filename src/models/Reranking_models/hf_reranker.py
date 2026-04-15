import os
from typing import Sequence

import torch
from dotenv import load_dotenv
from pydantic import Field, PrivateAttr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor

load_dotenv()


class HFClassificationReranker(BaseDocumentCompressor):
    model_path: str = Field(
        default_factory=lambda: os.environ.get(
            "BGE_RERANKER_V2_M3", "BAAI/bge-reranker-v2-m3"
        )
    )
    top_n: int = 5
    _tokenizer: AutoTokenizer = PrivateAttr()
    _model: AutoModelForSequenceClassification = PrivateAttr()

    def model_post_init(self, __context) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_path)

    def _score(self, query: str, text: str) -> float:
        inputs = self._tokenizer(query, text, return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = self._model(**inputs).logits
        return float(logits.squeeze().item())

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks=None,
    ) -> Sequence[Document]:
        if not documents:
            return []
        scored_docs = [(self._score(query, doc.page_content), doc) for doc in documents]
        scored_docs.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored_docs[: self.top_n]]

    def rerank(
        self, query: str, docs: Sequence[Document], top_n: int | None = None
    ) -> Sequence[Document]:
        if top_n is not None:
            self.top_n = top_n
        return self.compress_documents(documents=docs, query=query)
