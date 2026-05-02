from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from src.graph.node import ChatNodes
from .state import ChatState 
from .tools import tools
from .node import ChatNodes
class ChatGraphApp:
    def __init__(self):
        self.nodes=ChatNodes()
        node=ChatNodes()

        #############################################
        self.retrieve=node.retrieve
        self.init_route=node.init_route
        self.general_conversation=node.general_conversation
        self.init_doc_grade=node.init_doc_grade
        self.generate_answer=node.generate_answer
        self.multi_query_generation=node.multi_query_generation
        self.doc_grade=node.doc_grade
        self.hallu_grade=node.hallu_grade
        self.answer_grade=node.answer_grade
        self.tool_usage=node.tool_usage
        #############################################

        self.graph=self.build_graph()


    def build_graph(self):
        graph=StateGraph(ChatState)

        tool_node = ToolNode(tools=tools)
        graph.add_node("search_tools_1", tool_node)
        graph.add_node("search_tools_2", tool_node)
        graph.add_node("search_tools_3", tool_node)




        graph.add_node("init_retrieve",self.retrieve)
        graph.add_node("retrieve",self.retrieve)
        graph.add_node("init_route",self.init_route)
        ########################################################################################
        ## Unrelated to Index 
        graph.add_node("general_conversation",self.general_conversation)

        ########################################################################################
        ## related to index and enough to answer
        graph.add_node("init_doc_grade",self.init_doc_grade) # -> to the final Generate Model
        graph.add_node("init_generate_answer",self.generate_answer)
        ## related to index but not enough to answer
        graph.add_node("multi_query_generation",self.multi_query_generation)
        # graph.add_node("retrieve",retrieve)
        graph.add_node("doc_grade",self.doc_grade)
        graph.add_node("generate_answer",self.generate_answer)
        # graph.add_node("search_tool",search_tool)
        graph.add_node("hallu_grade",self.hallu_grade)
        # graph.add_node("generate_answer",generate_answer)
        # graph.add_node("search_tool",search_tool)
        graph.add_node("answer_grade",self.answer_grade)
        # graph.add_node("retrieve",retrieve) #limit +=5


        graph.add_edge(START,"init_retrieve")
        graph.add_edge("init_retrieve","init_route")
        graph.add_conditional_edges("init_route",lambda state: state["intent"],{"Knowledge_Base": "init_doc_grade", "General_Conversation": "general_conversation"})

        graph.add_conditional_edges("init_doc_grade",lambda state: state["flag"],{"yes": "init_generate_answer", "no": "multi_query_generation"})


        graph.add_edge("multi_query_generation","retrieve") # list of queries go all to retrieve loop inside the node to get the full context

        graph.add_edge("retrieve","doc_grade")
        graph.add_conditional_edges("doc_grade",lambda state: state["flag"],{"yes": "generate_answer", "no": "general_conversation"})
        graph.add_conditional_edges(
            "generate_answer",
            self.tool_usage,
            {
                "continue": "search_tools_1",
                "end": "hallu_grade",
            },
        )

        graph.add_conditional_edges("hallu_grade",lambda state: state["flag"],{"yes": "generate_answer", "no": "answer_grade"}) #cache False
        graph.add_conditional_edges("answer_grade",lambda state: state["flag"],{"yes": END, "no": "retrieve"}) #limit +=5


        graph.add_conditional_edges(
            "init_generate_answer",
            self.tool_usage,
            {
                "continue": "search_tools_2",
                "end": END,
            },
        )

        graph.add_conditional_edges(
            "general_conversation",
            self.tool_usage,
            {
                "continue": "search_tools_3",
                "end": END,
            },
        )

        return graph.compile()

    def invoke(self,payload:str | dict):
        if isinstance(payload,str):
            state={"question": payload.strip(), "messages": []}
        else:
            state={"question": str(payload["question"]).strip(), "messages": payload["messages"]}
        return self.graph.invoke(state)
