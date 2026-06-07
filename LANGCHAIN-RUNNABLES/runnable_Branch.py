from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnablePassthrough, RunnableParallel, RunnableLambda, RunnableBranch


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
    template= "Write a detailed report on  {topic}",
    input_variables=["topic"]
)

prompt1 = PromptTemplate(
     template="Summarize the following text \n {text}",
     input_variables=["text"]
 )

report_generator_chain = RunnableSequence(prompt, model1, parser)

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, RunnableSequence(prompt1, model1, parser)),
    RunnablePassthrough()
)

final_chain = RunnableSequence(report_generator_chain, branch_chain)

result = final_chain.invoke({"topic": "Russia VS Ukraine"})

final_result = """{} \n word count: {}""".format(result['joke'], result['word_count'])
print(final_result)

