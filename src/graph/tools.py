from langchain_core.tools import tool

@tool
def search_tool():
    """test"""
    pass






tools=[search_tool]
#llm.bind_tools(tools)
