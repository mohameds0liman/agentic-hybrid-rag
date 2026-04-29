import os

import yaml

from langchain_core.messages import HumanMessage, SystemMessage
from src.prompt_engineering.chainer import Chain
from langchain_community.chat_models.cohere import ChatCohere
from langchain_openai import ChatOpenAI

# from .tools import 
from .state import (
    ChatState,
    RouteQuery,
    RouteFlag,
)

class ChatNodes:

    def __init__(self):
        self.chain=Chain()

        ###### Proxy Models ###########
        # self.llm_primary=ChatOpenAI(model="chat-primary" , api_key="master_key_test",
        #                             base_url=os.getenv("LITELLM_PROXY_BASE_URL" ,"http://127.0.0.1:4000/v1") ,
        #                             temperature=0
        #                             )
        ###############################
        self.tools=[]
        ###############################


# LLM with function call 
# structured_llm = llm.with_structured_output(RouteQuery)

    def init_route(state:dict):
        """
        retrieve the ranked top 5 using full retrieve chain
        invoke with Route_model chain
        use if to return the key word and print the step Condition
        pass to the state  --> intent:str
        
        """


    def init_doc_grade(state:dict):
        """ 
        model Get question history and context
        if both can answer one direct question Give the final answer
        pass to the state  --> flag :str
        wired to generate_answer node to end
        cach enabled
        """

    def multi_query_generation(self,state:dict):
        """
        the 5 chunks can not answer the question 
        so Generate 5 queries of the user question
        pass to the state  -->question: list[str]
        """


    def retrieve(state:dict):
        """
        use retrive chain to get the full context + facts 
        pass to the state  -->context: str
        """

    def doc_grade(self,state:dict):
        """
        check if the Context relevant to the question
        pass to the state  -->falg: str
        if no 
        this one still not determined 
        to regenerate 5 queries and retrive again
        or just go to the General conversation
        """

    def generate_answer(self,state:dict):
        """
        this one uses cach until the Hallu step disable it 
        use if to chech the hallu or falg (still not determined)
        if yes use the llm without cach
        if no 
        pass to the state  -->answer: str  flag : str
        """
        pass

    def hallu_grade(self,state:dict):
        """
        check if hallu set flag to yes
        go back to generate_answer
        inside it with if condition for generate_answer
        yes --> set cach to false
        and go again to hallu_grade to check
        """

    def answer_grade(self,state:dict):
        """
        check if it answers question
        if yes stream the final answer
        if no go to Generate node again to regenerate the answer (not determined yet)
        """
        pass

    def general_conversation(self,state:dict):
        """
        this one have the question and history and search tool
        stream the final answer
        """
        pass

    def tool_usage(state:dict): 
        messages = state["messages"]
        last_message = messages[-1]
        if not last_message.tool_calls: 
            return "end"
        else:
            return "continue"
    

    


    
Node=ChatNodes
