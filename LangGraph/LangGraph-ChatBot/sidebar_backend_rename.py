from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, NotRequired
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3


# ==========================
# LLM
# ==========================

llm = ChatOllama(model="llama3.2:latest")


# ==========================
# STATE
# ==========================

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    chat_title: NotRequired[str]


# ==========================
# TITLE GENERATOR
# ==========================

def generate_chat_title(messages):

    if not messages:
        return "New Chat"

    try:

        first_message = messages[0].content

        prompt = f"""
Generate a short conversation title.

Rules:
- Maximum 5 words
- No quotes
- No explanation
- Return title only

User Message:
{first_message}
"""

        response = llm.invoke(prompt)

        return response.content.strip()

    except Exception as e:

        print("Title generation error:", e)

        return "New Chat"


# ==========================
# CHAT NODE
# ==========================

def chat_node(state: ChatState):

    messages = state["messages"]

    response = llm.invoke(messages)

    result = {
        "messages": [response]
    }

    # Generate title only once
    if not state.get("chat_title"):

        title = generate_chat_title(messages)

        result["chat_title"] = title

        print("Generated Title:", title)

    return result


# ==========================
# SQLITE CHECKPOINTER
# ==========================

conn = sqlite3.connect(
    "chatbot.db",
    check_same_thread=False
)

checkpointer = SqliteSaver(conn=conn)


# ==========================
# GRAPH
# ==========================

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(
    checkpointer=checkpointer
)


# ==========================
# HELPER FUNCTIONS
# ==========================

def retrieve_all_threads():

    all_threads = set()

    for checkpoint in checkpointer.list(None):

        thread_id = checkpoint.config["configurable"]["thread_id"]

        all_threads.add(thread_id)

    return list(all_threads)


def get_thread_title(thread_id):

    try:

        state = chatbot.get_state(
            config={
                "configurable": {
                    "thread_id": thread_id
                }
            }
        )

        values = state.values

        print("STATE:", values)

        # New chats with title
        if "chat_title" in values:
            return values["chat_title"]

        # Old chats fallback
        if "messages" in values and len(values["messages"]) > 0:

            first_message = values["messages"][0]

            content = first_message.content.strip()

            if len(content) > 30:
                content = content[:30] + "..."

            return content

        return "New Chat"

    except Exception as e:

        print("TITLE ERROR:", e)

        return "New Chat"