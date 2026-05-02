import os
import asyncio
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
        self.llm_primary=self.chain.llm_primary
        self.llm_route=self.chain.llm_route
        self.llm_flag=self.chain.llm_flag
        ###############################
        self.tools=[]
        ###############################


# LLM with function call 
# structured_llm = llm.with_structured_output(RouteQuery)

    def init_route(self,state:dict):
        """
        `Determine the intent of the query`

        retrieve the ranked top 5 using full retrieve chain
        invoke with Route_model chain
        use if to return the key word and print the step Condition
        pass to the state  --> intent:str
        """
        question = state.get("question")
        context=state.get("context", "")
         # Expected output: RouteQuery object
        route_result = self.chain.route_model(self.llm_route).invoke({
            "question": question,
            "context": context
        })

        # Update state with the intent/route
        state["intent"] = route_result.intent if hasattr(route_result, 'intent') else "general"
        return state
    



    def init_doc_grade(self,state:dict):
        """ 
        `Check if context + history are Enough to answer`
        model Get question history and context
        if both can answer one direct question Give the final answer
        pass to the state  --> flag :str
        wired to generate_answer node to end
        cach enabled
        """
        question = state.get("question")
        context = state.get("context", "")
        
        # Use the init_doc_grade chain
        # This chain internally calls load_memory_chain()
        grade_result = self.chain.init_doc_grade(self.llm_flag).invoke({
            "question": question,
            "context": context,
        })
        
        # Set flag: "yes" (sufficient) or "no" (insufficient)
        state["flag"] = grade_result.flag if grade_result and hasattr(grade_result, 'flag') else "no"
        return state

    def multi_query_generation(self,state:dict):
        """
        `Generate 5 alternative queries to improve retrieval`

        the 5 chunks can not answer the question 
        so Generate 5 queries of the user question
        pass to the state  -->question: list[str]
        """
        question = state.get("question")
        
        # Use multi_query chain (returns list of strings)
        queries = self.chain.multi_query(self.llm_primary).invoke({
            "question": question
        })
        
        state["multi_question"] = queries
        return state

    def retrieve(self,state:dict):
        """
        `Retrieve context and facts using the retrieve chain`

        use retrive chain to get the full context + facts 
        pass to the state  -->context: str
        """
        # The retrieve chain is async and handles multi_query
        # We use ainvoke because graph_search is async

        # Prepare inputs for the retrieve chain

        if state.get("init_retrieve"):
            state["init_retrieve"]=False
            multi_question=state.get("multi_question",[state.get("question")])
            top_k=state.get("top_k",10)
            top_rank=state.get("top_rank",3)
        else:
            multi_question=state.get("multi_question",[state.get("question")])
            top_k=state.get("top_k",15)
            top_rank=state.get("top_rank",5)

        inputs = {
            "multi_question": multi_question,
            "top_k": top_k,
            "top_rank": top_rank
        }
        
        # Execute the retrieve chain
        context = asyncio.run(self.chain.retrieve().ainvoke(inputs))
        
        state["context"] = context
        return state
    

    def doc_grade(self,state:dict):
        """
        `Check if the retrieved context is relevant to the question`

        check if the Context relevant to the question
        pass to the state  -->falg: str
        if no 
        this one still not determined 
        to regenerate 5 queries and retrive again
        or just go to the General conversation
        """

        question = state.get("question")
        context = state.get("context", "")
        
        # Use doc_grade chain
        grade_result = self.chain.doc_grade(self.llm_flag).invoke({
            "question": question,
            "context": context,
        })
        
        state["flag"] = grade_result.flag if grade_result and hasattr(grade_result, 'flag') else "no"
        return state

    def generate_answer(self,state:dict):
        """
        `Generate final answer and save to memory`
        
        this one uses cach until the Hallu step disable it 
        use if to chech the hallu or falg (still not determined)
        if yes use the llm without cach
        if no 
        pass to the state  -->answer: str  flag : str
        """
        """Graph step: generate and save answer"""

        question = state.get("question")
        context=state.get("context", "")
        # Generate answer
        answer = self.chain.answer_model(self.llm_primary).invoke({
            "question": question,
            "context":context ,
        })
        
        # Save memory - just pass strings
        # and the Chain Handle the Runnable problem
        self.chain.save_memory_from_state(
            question=question,
            answer=answer
        )
        
        # Update state
        state["answer"] = answer
        return state

    def hallu_grade(self,state:dict):
        """
        `Check for hallucinations in the generated answer`

        check if hallu set flag to yes
        go back to generate_answer
        inside it with if condition for generate_answer
        yes --> set cach to false
        and go again to hallu_grade to check
        """
        question = state.get("question")
        answer = state.get("answer", "")
        
        # Use hallu_grade chain
        hallu_result = self.chain.hallu_grade(self.llm_flag).invoke({
            "question": question,
            "answer": answer,
        })
        
        # Set flag: "yes" (hallucinated) or "no" (clean)
        state["falg"] = hallu_result.flag 
        return state
    

    def answer_grade(self,state:dict):
        """
        `Final check if the answer actually addresses the question`

        check if it answers question
        if yes stream the final answer
        if no go to Generate node again to regenerate the answer (not determined yet)
        """
        question = state.get("question")
        answer = state.get("answer", "")
        
        # Use hallu_grade chain
        answer_grade = self.chain.answer_grade(self.llm_flag).invoke({
            "question": question,
            "answer": answer,
        })
        
        # Set flag: "yes" (hallucinated) or "no" (clean)
        state["falg"] = answer_grade.flag
        return state

    def general_conversation(self,state:dict):
        """
        `Handle general chat and save to memory`

        this one have the question and history and search tool
        stream the final answer
        """
        question = state.get("question")
        
        # Use general_model chain
        answer = self.chain.general_model(self.llm_primary).invoke({
            "question": question,
        })
        
        # Save to memory
        self.chain.save_memory_from_state(question, answer)
        
        state["answer"] = answer
        return state


    def tool_usage(self,state:dict): 
        messages = state.get("messages", [])
        if not messages:
            return "end"
            
        last_message = messages[-1]
        if not last_message.tool_calls: 
            return "end"
        else:
            return "continue"
    

    


    
Node=ChatNodes
