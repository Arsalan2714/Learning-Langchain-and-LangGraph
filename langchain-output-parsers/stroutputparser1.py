

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


from dotenv import load_dotenv
load_dotenv()

# ✅ Use a free supported model
llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Flash",
    task="text-generation",
)

chat_model = ChatHuggingFace(llm=llm)

#first promt - detailed report
template1 = PromptTemplate(
        template = "Write a detailed report on {topic}",
        input_variables = ["topic"]
        
    )

#second prompt - summary

template2 = PromptTemplate(
    template = "Write a 5 line  summary on the following text./n {text}",
    input_variables = ["text"]
    
)

parser = StrOutputParser()

chain = template1 | chat_model | parser | template2 | chat_model | parser
chain_result = chain.invoke({'topic': "Generative AI"})

print(chain_result)

