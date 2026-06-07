from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Literal
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
import operator
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver


llm = ChatOllama(model="llama3.2:latest")

#state
from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages ]
    
def chat_node(state: ChatState) -> ChatState:
    
    
    messages = state['messages']
    response =  llm.invoke(messages)
    return{'messages': [response]}

checkpointer = InMemorySaver()
graph = StateGraph(ChatState)

#add nodes
graph.add_node('chat_node', chat_node)

#edges

graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

chatbot = graph.compile(checkpointer=checkpointer)


