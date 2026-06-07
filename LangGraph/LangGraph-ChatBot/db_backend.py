from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Literal
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
import operator
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from dotenv import load_dotenv

load_dotenv()

llm = ChatOllama(model="llama3.2:latest")

#state
from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages ]
    

    
def chat_node(state: ChatState) -> ChatState:
    
    
    messages = state['messages']
    response =  llm.invoke(messages)
    return{'messages': [response]}


conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)

checkpointer = SqliteSaver(conn=conn)
graph = StateGraph(ChatState)

#add nodes
graph.add_node('chat_node', chat_node)

#edges

graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

chatbot = graph.compile(checkpointer=checkpointer)


def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])
    return (list(all_threads))

#if user_input:

    #state = chatbot.get_state(config=CONFIG)

    #if "chat_title" not in state.values:

        #title = generate_title(user_input)

        #chatbot.update_state(
          #  CONFIG,
         #   {"chat_title": title}
        #)