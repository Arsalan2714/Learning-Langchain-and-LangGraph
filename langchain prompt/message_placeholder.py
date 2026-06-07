from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage

#chat tempate
chat_template = ChatPromptTemplate([
    ('system', "You are a helpful customer support agent."),
    MessagesPlaceholder(variable_name = "chat_history"),
    ('human',"{query}")
])

chat_history = []
#load chat history
with open ("chat_history.txt") as f:
    chat_history.extend(f.readlines())

#create prompt

chat_prompt = chat_template.invoke({"chat_history": chat_history, "query": HumanMessage(content="What is the status of my order?") })
print(chat_prompt)