from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableSequence


load_dotenv()

# Define the model
llm1 = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation"
)

model1 = ChatHuggingFace(llm=llm1)

parser = StrOutputParser()

prompt= PromptTemplate(
    template= "Generate a tweet about {topic}",
    input_variables=["topic"]
)

prompt1 = PromptTemplate(
    template="Generate a LinkedIn post about \n {topic}",
    input_variables=["topic"]
)

parallel_chain = RunnableParallel({
    "tweet": RunnableSequence(prompt, model1, parser),
    "linkedin": RunnableSequence(prompt1, model1, parser)
})

result = parallel_chain.invoke({"topic": "AI"})
print(result['tweet'])
print(result['linkedin'])

