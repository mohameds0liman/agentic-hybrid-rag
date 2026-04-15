from langchain_classic.memory import ConversationBufferWindowMemory, ConversationSummaryBufferMemory
import os
from dotenv import load_dotenv
from langchain_ollama.chat_models import ChatOllama
load_dotenv()

class short_term_memory:
    def __init__(self):
        llm_model= os.environ["MINISTRAL_CLOUD"] 
        self.llm=ChatOllama(model= llm_model ,base_url="http://localhost:11434",temperature=0)


    def window_buffer_memory(self , last_k:int=5 , memory_key:str="recent_history" ):

        window_memory = ConversationBufferWindowMemory(
            k=last_k,
            memory_key=memory_key,
            return_messages=False
        )
        return window_memory
    def summary_buffer_memory(self, max_token:int=800 , memory_key:str="summary_buffer"):

        summary_memory = ConversationSummaryBufferMemory(  # summary + buffer -> (compressed older + important context)
            llm=self.llm,
            max_token_limit=max_token,
            memory_key=memory_key,
            return_messages=False
        )
        return summary_memory