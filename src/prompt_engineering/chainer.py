from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.documents import Document
from operator import itemgetter

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
load_dotenv()


import json
import re
from pydantic import BaseModel

from src.memory.save_load_history import memory_process
from src.prompt_engineering.templates import Prompts
from src.routes.retriever_router import retrieval
from src.graph.state import (
    RouteQuery,
    RouteFlag,
)
class Chain:

    def __init__(self):
        self.memory=memory_process()
        prompt_template=Prompts()
        self.retriever=retrieval()
        ###############################
        #extra_body Config to Disable redis cache for some steps
        extra_body={
                "cache": {
                    "no-cache": True,  # bypass cache behavior
                    "no-store": True,  # don't store this response
                }
            }
        ###### Proxy Models ###########
        self.llm_primary=ChatOpenAI(model="chat-primary" , api_key="master_key_test",
                                    base_url=os.getenv("LITELLM_PROXY_BASE_URL" ,"http://127.0.0.1:4000/v1") ,
                                    temperature=0,
                                    # verbose=True,
                                    # cache=True,
                                    )
        self.llm_route=ChatOpenAI(model="chat-primary" , api_key="master_key_test",
                                    base_url=os.getenv("LITELLM_PROXY_BASE_URL" ,"http://127.0.0.1:4000/v1") ,
                                    temperature=0,
                                    cache=False,
                                    extra_body=extra_body,                                    
                                    ).with_structured_output(RouteQuery , method="function_calling")
        self.llm_flag=ChatOpenAI(model="chat-primary" , api_key="master_key_test",
                                    base_url=os.getenv("LITELLM_PROXY_BASE_URL" ,"http://127.0.0.1:4000/v1") ,
                                    temperature=0,
                                    cache=False,  # LangChain cache off
                                    extra_body=extra_body
                                    ).with_structured_output(RouteFlag ,method="function_calling")
        ###############################


        ######  Prompt Templates ######
        self.memory_prompt=prompt_template.MemoryPrompt()
        self.answer_agent_prompt=prompt_template.Answer_Agent_Prompt()
        self.general_model_prompt=prompt_template.General_Model_Prompt()
        self.multi_query_prompt=prompt_template.Multi_Query_Prompt()

        
        self.hallu_agent_prompt=prompt_template.Hallu_Agent_Prompt()
        self.init_doc_grade_prompt=prompt_template.init_Doc_Grade_Model()
        self.doc_grade_prompt=prompt_template.Doc_Grade_Prompt()
        self.route_model_prompt=prompt_template.Route_Model_Prompt()
        self.answer_grade_prompt=prompt_template.Answer_Grade_Model()

        ###############################
        #Initial Load For the Memory
        # self.load_memory_chain()


    def load_memory_chain(self):
        history=RunnableLambda(self.memory.load_memory)
        load_history= history | self.memory_prompt
        return load_history

    def save_memory_chain(self , answer:str):
        saver=RunnableLambda(self.memory.save_memory)
        save_history = (
            RunnablePassthrough.assign(answer=RunnableLambda(lambda x: answer))
            | saver
        )
        return save_history      

    def save_memory_from_state(self, question: str, answer: str):
        """For graph nodes - answer is a plain string"""
        payload = {"question": question, "answer": answer}
        return self.memory.save_memory(payload)



    def answer_model(self,llm):
        answer_model_chain = (
            {
                "question": itemgetter("question"),   # map incoming input -> prompt question
                "history":self.load_memory_chain(),
                "context": itemgetter("context"),
            }
            | self.answer_agent_prompt
            | llm
            | StrOutputParser()
        )
        return answer_model_chain
#### invoke example 
# answer_model_chain.invoke({
#     "question": "What is RAG?",
#     "history": "previous chat ...",
#     "context": "retrieved chunks ...",
# })

##  If you want history auto-built from memory each time,
##  replace itemgetter("history") with    self.load_memory_chain().

    def general_model(self,llm):
        general_conversation = (
        {
            "question": itemgetter("question"),
            "history":self.load_memory_chain(), #itemgetter("history"),
        }
        | self.general_model_prompt 
        | llm 
        | StrOutputParser() 
        )
        return general_conversation
    
    def multi_query(self,llm):

        multi_query_chain = (
        RunnablePassthrough()
        | self.multi_query_prompt 
        | llm 
        | StrOutputParser() 
        | (lambda x: x.split("\n"))
        )
        return multi_query_chain        
##############################################
    def hallu_grade(self,llm):

        hallu_grade_chain = (
        {
            "question": itemgetter("question"),  
            "answer": itemgetter("answer"),
        }
        | self.hallu_agent_prompt 
        | llm
        # | RunnableLambda(lambda x: Chain.parse_structured_text(x, RouteFlag))    # yes/no chains 
        )
        return hallu_grade_chain
    def answer_grade(self,llm):

        answer_grade_chain = (
        {
            "question": itemgetter("question"),  
            "answer": itemgetter("answer"),
        }
        | self.answer_grade_prompt 
        | llm
        )
        return answer_grade_chain


    def  init_doc_grade(self,llm):
        init_doc_grade_chain = (
        {
            "question": itemgetter("question"),
            "history":self.load_memory_chain(),
            "context": itemgetter("context"),
        }
        |  self.init_doc_grade_prompt 
        | llm 
        # | RunnableLambda(lambda x: Chain.parse_structured_text(x, RouteFlag))    # yes/no chains
        )
        return init_doc_grade_chain  

    def doc_grade(self,llm):

        doc_grade_chain = (
        {
            "question": itemgetter("question"),
            "context": itemgetter("context"),
        }
        | self.doc_grade_prompt 
        | llm
        )
        return doc_grade_chain    


    def route_model(self,llm):

        route_chain = (
        {
            "question": itemgetter("question"),
            "context": itemgetter("context"),
        }
        | self.route_model_prompt 
        | llm
        # | RunnableLambda(lambda x: Chain.parse_structured_text(x, RouteQuery))    # yes/no chains
        )
        return route_chain    


    def index_search(self , question:str , top_k:int=10 ,collection_name:str="base" , top_rank:int =3 ):
        # Vector retrieval + reranking endpoint.
        retrieved_chunks = self.retriever.retrieve_chunks(question, top_k, collection_name=collection_name)
        context = self.retriever.reranked_chunks(question, retrieved_chunks, top_rank)
        return context

    async def graph_search(self,question: str, graph_name: str = "base", top_k: int = 10):
        # Single graph endpoint: Graphiti graph search only.
        return await self.retriever.search_graphiti(query=question, graph_name=graph_name, top_k=top_k)
    
    def get_unique_chunks(self , index: list[Document] , graph:list[dict]):
        """ Unique union of retrieved docs and graph Facts """
        # Get unique documents
        page_content=[content.page_content for content in index]
        facts=[str(f'- {fact["fact"]}') for fact in graph]
        unique_docs = list(set(page_content))
        unique_facts=list(set(facts))
        # Return
        raw_context = "\n".join(
        ["[GRAPH_FACTS]"]
        + unique_facts
        + [""]
        + ["[DOC_CHUNKS]"]
        + unique_docs
        )
        return  raw_context



    def retrieve(self):
        async def build_context(inputs: dict):
            # question = inputs["question"]
            multi_question=inputs["multi_question"]
            top_k = inputs.get("top_k", 10)
            top_rank = inputs.get("top_rank", 3)
            collection_name = inputs.get("collection_name", "base")
            graph_name = inputs.get("graph_name", "base")
            graph_top_k = inputs.get("graph_top_k", top_k)

            docs=[]
            facts=[]
            for q in multi_question:
                index_docs = self.index_search(
                    question=q,
                    top_k=top_k,
                    collection_name=collection_name,
                    top_rank=top_rank,
                )
                graph_facts = await self.graph_search(
                    question=q,
                    graph_name=graph_name,
                    top_k=graph_top_k,
                )
                docs.extend(index_docs)
                facts.extend(graph_facts)

            return self.get_unique_chunks(index=docs, graph=facts)

        retrieve_chain = (
            RunnablePassthrough.assign(
                context=RunnableLambda(build_context)
            )
        )
        # Use with ainvoke(...) because graph_search is async.
        return retrieve_chain
