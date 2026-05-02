from .short_term import short_term_memory
from .long_term import long_term_memory



class memory_process:

    def __init__(self):

        self.stm=short_term_memory()
        self.ltm=long_term_memory()
        self.all_memories() # initialize self.memories early

    def all_memories(self):
        Chroma_Memory=self.ltm.Chroma_Memory()
        summary_memory=self.stm.summary_buffer_memory()
        window_memory=self.stm.window_buffer_memory()
        self.memories=[window_memory,summary_memory,Chroma_Memory]
    def save_memory(self ,payload:dict):
        """
        payload{"question":"user Input" , "answer":"Ai Answer"}
        save the Human input and Ai output through all memories
        """                         
        input=payload["question"]
        answer=payload["answer"]

        for m in self.memories:
            m.save_context({"input":input},{"output":answer})
        return answer


    def load_memory(self ,inputs:dict):
        history=inputs.copy()
        for m in self.memories:
            history.update(m.load_memory_variables(inputs))
        return history

