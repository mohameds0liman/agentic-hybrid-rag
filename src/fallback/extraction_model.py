from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from transformers import AutoTokenizer

from src.configuration.app_config import App_Config
from src.models.Extraction_models.docling import Docling
from src.models.Extraction_models.llama_index import Llama_Index
from src.models.Extraction_models.mistral_ocr import Mistral_Ocr
from src.models.Extraction_models.pypdf import PyPDF

load_dotenv()
logger = logging.getLogger("extraction_model")


class Extraction_Model:
    def __init__(
        self,
        max_tokens: int | None = None,
        overlap_tokens: int | None = None,
        embedding_model: str | None = None,
        tokenizer=None,
        docling_model=None,
        pypdf_model=None,
        mistral_ocr_model=None,
        llama_index_model=None,
    ):
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s - %(message)s")

        self.config = App_Config()
        chunking_config = self.config.get("extraction", "chunking", default={}) or {}

        self.max_tokens = max_tokens or chunking_config.get("max_tokens", 800)
        self.overlap_tokens = overlap_tokens or chunking_config.get("overlap_tokens", 200)
        self.default_intensity = self.config.get("extraction", "intensity", "default", default="medium")
        self.intensity_levels = self.config.get("extraction", "intensity", "levels", default={}) or {}
        self.model_settings = self.config.get("extraction", "models", default={}) or {}

        if tokenizer is None:
            model_name = os.environ["EMBEDDING_BGE_M3"]
            self.embedding_model = model_name
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        else:
            self.tokenizer = tokenizer
            self.embedding_model = embedding_model

        self.docling_model = docling_model or Docling(
            tokenizer=self.tokenizer,
            embedding_model=self.embedding_model,
            max_tokens=self.max_tokens,
            overlap_tokens=self.overlap_tokens,
        )
        self.pypdf_model = pypdf_model or PyPDF(
            tokenizer=self.tokenizer,
            embedding_model=self.embedding_model,
            max_tokens=self.max_tokens,
            overlap_tokens=self.overlap_tokens,
        )
        self.mistral_ocr_model = mistral_ocr_model or Mistral_Ocr(
            tokenizer=self.tokenizer,
            embedding_model=self.embedding_model,
            max_tokens=self.max_tokens,
            overlap_tokens=self.overlap_tokens,
        )
        self.llama_index_model = llama_index_model or Llama_Index(
            tokenizer=self.tokenizer,
            embedding_model=self.embedding_model,
            max_tokens=self.max_tokens,
            overlap_tokens=self.overlap_tokens,
        )
        self.model_registry = {
            "pypdf": self.pypdf,
            "docling": self.docling,
            "llama_index": self.llama_index,
            "mistral_ocr": self.mistral_ocr,
        }

    def docling(self, file_path: str, batch_size: int = 4):
        return self.docling_model.docling(file_path=file_path, batch_size=batch_size)

    def pypdf(self, file_path: str, batch_size: int = 4):
        return self.pypdf_model.pypdf(file_path=file_path, batch_size=batch_size)

    def mistral_ocr(self, file_path: str, batch_size: int = 4):
        return self.mistral_ocr_model.mistral_ocr(file_path=file_path, batch_size=batch_size)

    def llama_index(self, file_path: str, batch_size: int = 4):
        return self.llama_index_model.llama_index(file_path=file_path, batch_size=batch_size)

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

    def normalize_docs(self, docs, source: str = ""):
        if docs is None:
            return None

        for d in docs:
            if not isinstance(getattr(d, "metadata", None), dict):
                continue

            if source and not d.metadata.get("source"):
                d.metadata["source"] = source

            dl_meta = d.metadata.get("dl_meta")
            if not isinstance(dl_meta, dict):
                continue

            headings = dl_meta.get("headings")
            if isinstance(headings, str):
                headings = [headings] if headings.strip() else []
            elif not isinstance(headings, list):
                headings = []

            if len(headings) == 0:
                inferred = self.extract_headings(getattr(d, "page_content", ""))
                if isinstance(inferred, str):
                    inferred = [inferred] if inferred.strip() else []
                headings = inferred if isinstance(inferred, list) else []

            dl_meta["headings"] = headings

        return docs

    def pick_first_available(self, file_path: str, batch_size: int = 4):
        """
        Try each factory (callable). Return the first that constructs a working extraction.
        If a factory raises or returns None, continue to the next.
        """
        Models = [
            ("docling", self.docling),
            ("pypdf", self.pypdf),
            ("mistral_ocr", self.mistral_ocr),
            ("llama_index", self.llama_index),
        ]
        for model_name, model in Models:
            try:
                logger.info(f"Trying extraction backend: {model_name}")
                m = model(file_path=file_path, batch_size=batch_size)
                m = self.normalize_docs(m, source=file_path)
                if self.valid_doc_schema(m):
                    logger.info(f"Using extraction backend: {model_name}")
                    return m
                logger.warning(f"Extraction backend returned invalid schema: {model_name}")
            except Exception:
                logger.warning(f"Extraction backend failed: {model_name}")
                continue
        raise RuntimeError("No Extraction backend available")
## Not Used Yet
    def pick_by_intensity(
        self,
        file_path: str,
        batch_size: int = 4,
        intensity: str | None = None,
        selected_models: list[str] | str | None = None,
    ):
        intensity_key = str(intensity or self.default_intensity or "medium").strip().lower()
        allowed_models = self._get_intensity_order(intensity_key)
        if len(allowed_models) == 0:
            raise ValueError(f"Unknown or empty intensity: {intensity_key}")

        if isinstance(selected_models, str):
            selected_models = [m.strip() for m in selected_models.split(",") if m.strip()]

        if selected_models:
            selected = [str(m).strip().lower() for m in selected_models if str(m).strip()]
            invalid = [m for m in selected if m not in allowed_models]
            if invalid:
                raise ValueError(f"Selected models not allowed for intensity {intensity_key}: {invalid}")
            ordered_models = [m for m in allowed_models if m in selected]
        else:
            ordered_models = allowed_models

        for model_name in ordered_models:
            model = self.model_registry.get(model_name)
            if model is None:
                continue
            try:
                logger.info(f"Trying extraction backend: {model_name}")
                m = model(file_path=file_path, batch_size=batch_size)
                m = self.normalize_docs(m, source=file_path)
                if self.valid_doc_schema(m):
                    logger.info(f"Using extraction backend: {model_name}")
                    return m
                logger.warning(f"Extraction backend returned invalid schema: {model_name}")
            except Exception:
                logger.warning(f"Extraction backend failed: {model_name}")
                continue
        raise RuntimeError("No Extraction backend available")

    def _get_intensity_order(self, intensity_key: str):
        configured = self.intensity_levels.get(intensity_key)
        if isinstance(configured, list) and len(configured) > 0:
            ordered = [str(m).strip().lower() for m in configured if str(m).strip()]
            filtered = []
            for name in ordered:
                settings = self.model_settings.get(name, {}) or {}
                if settings.get("enabled", True):
                    filtered.append(name)
            return filtered
        return []

    def valid_doc_schema(self, docs):
        if docs is None or len(docs) == 0:
            return False

        for d in docs:
            if not isinstance(getattr(d, "metadata", None), dict):
                return False

            dl_meta = d.metadata.get("dl_meta")
            if not isinstance(dl_meta, dict):
                return False

            if "headings" not in dl_meta:
                return False

            doc_items = dl_meta.get("doc_items")
            if not isinstance(doc_items, list) or len(doc_items) == 0:
                return False

            first_item = doc_items[0]
            last_item = doc_items[-1]
            if not isinstance(first_item, dict) or not isinstance(last_item, dict):
                return False

            first_prov = first_item.get("prov")
            last_prov = last_item.get("prov")
            if not isinstance(first_prov, list) or len(first_prov) == 0:
                return False
            if not isinstance(last_prov, list) or len(last_prov) == 0:
                return False
            if not isinstance(first_prov[0], dict) or not isinstance(last_prov[0], dict):
                return False
            if "page_no" not in first_prov[0] or "page_no" not in last_prov[0]:
                return False
        return True
