from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_classic.memory import VectorStoreRetrieverMemory


import os 
from dotenv import load_dotenv
load_dotenv()



class long_term_memory:
    def __init__(self , top_k:int=3):
        Embedder=OllamaEmbeddings(model=os.environ["EMBEDDING_NOMIC"]) 
        # os.makedirs("Chroma_Memory",exist_ok=True)
        vs = Chroma(
            collection_name="user_longterm_memory",
            embedding_function=Embedder,
            persist_directory="./chroma_memory"
        )

        self.retriever = vs.as_retriever(search_kwargs={"k": top_k})



    def Chroma_Memory(self , memory_key:str="history" , input_key:str="question") -> VectorStoreRetrieverMemory :
        vector_memory = VectorStoreRetrieverMemory(
            retriever=self.retriever,
            memory_key=memory_key,   # the key inject into prompts
            input_key=input_key,      # incoming user text field
            return_docs=False       # get a single concatenated history string
        )

        return vector_memory
