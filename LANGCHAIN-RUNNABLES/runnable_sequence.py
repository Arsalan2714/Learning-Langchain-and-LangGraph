from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence


load_dotenv()

# Define the model
llm1 = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation"
)

model1 = ChatHuggingFace(llm=llm1)

parser = StrOutputParser()

prompt= PromptTemplate(
    template= "Write a joke about {topic}",
    input_variables=["topic"]
)

prompt1 = PromptTemplate(
    template="Explain the joke inn detail \n {text}",
    input_variables=["text"]
)

chain = RunnableSequence(prompt, model1, parser, prompt1, model1, parser)
print(chain.invoke({"topic": "AI "}))