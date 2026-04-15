from __future__ import annotations
import os
import logging
from dotenv import load_dotenv
import yaml
load_dotenv()

logger = logging.getLogger("llm_model")


from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

from src.llm.schemas import ModelConfig





class LLM:
    def __init__(self):
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s - %(message)s")

        config_path=os.path.join(os.getcwd(),"config")
        prompts_config_path=os.path.join(config_path,"model_config.yaml")
        with open(prompts_config_path,"r",encoding="utf-8") as f:
            self.prompt_config=yaml.safe_load(f) or {}
        raw_config = self.prompt_config

        if hasattr(ModelConfig, "model_validate"):
            self.model_config = ModelConfig.model_validate(raw_config)
        else: 
            self.model_config = ModelConfig.parse_obj(raw_config)

    def ollama(self):
        config = self.model_config.ollama
        return ChatOllama(
            model=config.model,
            base_url=config.base_url,
            temperature=config.temperature,
        )

    def openai(self):
        config = self.model_config.openai
        api_key=os.getenv(config.api_key_env or "OPENAI_API_KEY")
        if not api_key:
            return None
        return ChatOpenAI(
            model=config.model,
            temperature=config.temperature,
            openai_api_key=api_key,
            openai_api_base=config.base_url,
        )

    def openrouter(self):
        config =self.model_config.openrouter
        api_key=os.getenv(config.api_key_env or "OPENROUTER_API_KEY") or os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            return None
        return ChatOpenAI(
            model=config.model,
            temperature=config.temperature,
            openai_api_key=api_key,
            openai_api_base=config.base_url,
        )

    def groq(self):
        config = self.model_config.groq
        api_key=os.getenv(config.api_key_env or "GROQ_API_KEY") or os.getenv("Groq_API_KEY")
        if not api_key:
            return None
        return ChatGroq(
            model=config.model,
            temperature=config.temperature,
            groq_api_key=api_key,
        )





    def pick_first_available(self):
        """
        Try each factory (callable). Return the first that constructs a working model.
        If a factory raises or returns None, continue to the next.
        """
        Models = [
            ("groq", self.groq),
            ("ollama", self.ollama),
            ("openrouter", self.openrouter),
        ]
        for model_name, model in Models:
            try:
                logger.info(f"Trying llm backend: {model_name}")
                m = model()
                if m is not None:
                    logger.info(f"Using llm backend: {model_name}")
                    return m
                logger.warning(f"LLM backend returned None: {model_name}")
            except Exception:
                logger.warning(f"LLM backend failed: {model_name}")
                continue
        raise RuntimeError("No LLM backend available")
