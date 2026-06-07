from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel




load_dotenv()

# Define the model
llm1 = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation"
)

model1 = ChatHuggingFace(llm=llm1)

llm2 = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Flash",
    task="text-generation"
)

model2 = ChatHuggingFace(llm=llm2)

prompt1 = PromptTemplate(
    template="Generate a simple notes from the following text \n {text}",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template="Generate 10 short questions answers from the following text \n {text}",
    input_variables=["text"]
)

prompt3 = PromptTemplate(
    template="Merge the provided notes and quiz into a single document \n notes -> {notes} and quiz ->  {quiz}",
    input_variables=["notes", "quiz"]
)

parser = StrOutputParser()

parallel_chain = RunnableParallel(
    {
        "notes": prompt1 | model1 | parser,
        "quiz": prompt2 | model2 | parser
    }
)

merge_chain = prompt3 | model2 | parser

chain = parallel_chain | merge_chain

result = chain.invoke(
    {"text": "The Great Wall of China is a series of fortifications that were built across the historical northern borders of China to protect against invasions. The wall stretches over 13,000 miles and was constructed over several centuries, with the earliest sections dating back to the 7th century BC. The Great Wall is not a single continuous wall but rather a collection of walls and fortifications built by different dynasties. It is considered one of the greatest architectural feats in history and is a UNESCO World Heritage Site."}

)

print(result)

