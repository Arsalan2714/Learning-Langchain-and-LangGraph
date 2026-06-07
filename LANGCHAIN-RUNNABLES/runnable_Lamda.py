from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnablePassthrough, RunnableParallel, RunnableLambda


load_dotenv()

def word_count(text):
    return len(text.split())

# Define the model
llm1 = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation"
)

model1 = ChatHuggingFace(llm=llm1)

parser = StrOutputParser()

passthrough = RunnablePassthrough()
passthrough.invoke


prompt= PromptTemplate(
    template= "Write a joke about {topic}",
    input_variables=["topic"]
)

# prompt1 = PromptTemplate(
#     template="Explain the joke inn detail \n {text}",
#     input_variables=["text"]
# )

joke_generator_chain = RunnableSequence(prompt, model1, parser)

parallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "word_count": RunnableLambda(word_count)
})

final_chain = RunnableSequence(joke_generator_chain, parallel_chain)

result = final_chain.invoke({"topic": "AI"})

final_result = """{} \n word count: {}""".format(result['joke'], result['word_count'])
print(final_result)

