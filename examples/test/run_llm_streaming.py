from langchain_ollama import ChatOllama



llm=ChatOllama(model="phi3:mini")

for chunk in llm.stream("Tell me a story"):
    print(chunk.content, end="", flush=True)