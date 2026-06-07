from langchain_community.document_loaders import TextLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()

# Define the model
llm1 = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation"
)

model1 = ChatHuggingFace(llm=llm1)



prompt = PromptTemplate(
    template="Write the summary for the following poem \n {poem}",
    input_variables=['poem']
)
parser = StrOutputParser()

loader = TextLoader("cricket.txt", encoding="utf-8")
docs = loader.load()
print(docs)
print(type(docs))

print(len(docs))

print(docs[0].page_content)

print(docs[0].metadata)

chain = prompt | model1 | parser
result = chain.invoke({"poem": docs[0].page_content})
print(result)