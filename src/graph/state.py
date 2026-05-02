from pydantic import BaseModel , Field
from typing import TypedDict , Annotated ,Sequence , Literal
from langgraph.graph.message import BaseMessage ,add_messages







class ChatState(TypedDict): #, total=False):
    messages:Annotated[Sequence[BaseMessage],add_messages]
    question:str
    multi_question:list[str]
    context:str
    history:str
    answer:str
    intent:str
    answer:str
    flag:str
    top_k:int=10
    top_rank:int=3
    init_retrieve:bool=True



class RouteQuery(BaseModel):
    """Routing decision output."""

    intent: Literal["Knowledge_Base", "General_Conversation"] = Field(
        ...,
        description="Select Knowledge_Base if the retrieved context helps answer the question; otherwise select General_Conversation."
    )

class RouteFlag(BaseModel):
    """
    Binary decision output.
    """

    flag: Literal["yes", "no"] = Field(
        ...,
        description=(
            "Answer with 'yes' or 'no' based on the evaluation of the input. "
            "Choose 'yes' if the condition is met, otherwise choose 'no'."
        ),
    )
