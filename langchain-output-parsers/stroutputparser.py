

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate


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

prompt1 = template1.invoke({'topic': "Generative AI"})
result = chat_model.invoke(prompt1)

prompt2 = template2.invoke({'text': result.content})
result1 = chat_model.invoke(prompt2)

print(result1.content)