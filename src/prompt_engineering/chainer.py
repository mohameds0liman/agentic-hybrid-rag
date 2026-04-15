from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

import os
from dotenv import load_dotenv
from langchain_ollama.chat_models import ChatOllama
load_dotenv()


from src.memory.save_load_history import memory_process
from src.prompt_engineering.templates import Prompts
from src.routes.retriever_router import retrieval
from src.llm.model import LLM

class Chain:

    def __init__(self):
        model=LLM()
        self.llm= model.pick_first_available()

        self.memory=memory_process()
        self.prompt=Prompts()
        self.retriever=retrieval()

        self.memory_chain()

    def memory_chain(self):
        history=RunnableLambda(self.memory.load_memory)
        memory_prompt=self.prompt.MemoryPrompt()

        self.history_chain= history | memory_prompt

    def retrieving(self , input:dict):
        query=str(input["input"])
        ids=self.retriever.chunk_retriver(query=query , top_k=20)
        retrieved_chunks=self.retriever.chunks_retriever(ids)
        context=self.retriever.rerank_chunks(query=query , chunks=retrieved_chunks , top_rank=5)
        return context

    def llm_chain(self):

        Base_Agent_Prompt=self.prompt.Base_Agent_Prompt()

        self.Base_Prompt_Chain = (
            {
                "history": self.history_chain,            # <-- output of memory_prompt
                "context":RunnableLambda(self.retrieving),
                "input": RunnablePassthrough()
            }
            | Base_Agent_Prompt 
            |self.llm
            |StrOutputParser()            
        )
        saver=RunnableLambda(self.memory.save_memory)
        chain = (
            RunnablePassthrough.assign(answer=self.Base_Prompt_Chain)
            | saver
        )        
        return chain
## to this point we get the Base Prompt that has instructions and history and context to let llm Answer in the Graph 
