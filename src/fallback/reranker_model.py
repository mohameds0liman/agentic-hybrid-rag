import logging

from src.configuration.app_config import App_Config
from src.models.Reranking_models.hf_reranker import HFClassificationReranker

logger = logging.getLogger("reranker_model")


class Reranker_Model:
    def __init__(self, model_key: str | None = None):
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s - %(message)s")

        self.config = App_Config()
        self.models_config = self.config.get("reranking", "models", default={}) or {}
        self.model_order = self.config.get("reranking", "order", default=[]) or []
        self.default_model = self.config.get("reranking", "default_model", default=None)

        if model_key:
            self.model_order = [model_key] + [m for m in self.model_order if m != model_key]
        elif self.default_model and self.default_model not in self.model_order:
            self.model_order = [self.default_model] + self.model_order

        self.model = self._pick_first_available()

    def _pick_first_available(self):
        for key in self.model_order:
            try:
                model = self._build_model(key)
                if model is not None:
                    logger.info(f"Using reranker backend: {key}")
                    return model
            except Exception:
                logger.warning(f"Reranker backend failed: {key}")
                continue
        raise RuntimeError("No Reranker backend available")

    def _build_model(self, key: str):
        if key in self.models_config:
            return HFClassificationReranker()
        return None

    def rerank(self, query: str, docs, top_n: int | None = None):
        return self.model.rerank(query=query, docs=docs, top_n=top_n)
