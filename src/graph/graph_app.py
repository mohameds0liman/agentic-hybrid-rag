from langgraph.graph import END, START, StateGraph
from src.graph.node import ChatNodes
from .state import ChatState 



class ChatGraphApp:
    def __init__(self):
        self.nodes=ChatNodes()
        self.graph=self.build_graph()


    def build_graph(self):
        graph=StateGraph(ChatState)
        # graph.add_node("routing_model",self.nodes.routing_model)
        # graph.add_node("general_model",self.nodes.general_model)
        graph.add_node("retrieving_model",self.nodes.retrieving_model)
        graph.add_edge(START,"retrieving_model")
        # graph.add_conditional_edges("routing_model",self.nodes.route_selector,{"general": "general_model", "retrieving": "retrieving_model"})
        # graph.add_edge("general_model",END)
        graph.add_edge("retrieving_model",END)
        return graph.compile()

    def invoke(self,payload:str | dict):
        if isinstance(payload,str):
            state={"input": payload.strip(), "messages": []}
        else:
            state={"input": str(payload["input"]).strip(), "messages": payload["messages"]}
        return self.graph.invoke(state)
