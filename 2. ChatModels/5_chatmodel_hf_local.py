#from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
#from dotenv import load_dotenv

#load_dotenv()

#llm = HuggingFacePipeline.from_model_id(
    #model_id="deepseek-ai/DeepSeek-R1-0528",  # ✅ properly registered chat model
    # pipeline_kwargs= dict(
  #       max_new_tokens = 200,
        
#))

#model = ChatHuggingFace(llm=llm)
#result = model.invoke("What is the capital of India?")
#print(result.content)
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
import os

load_dotenv()

# ✅ Small model that can actually run locally on a CPU
llm = HuggingFacePipeline.from_model_id(
    model_id="microsoft/Phi-3-mini-4k-instruct",  # only ~2.3GB
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 256,
        "do_sample": False,
        "repetition_penalty": 1.03,
    },
)

model = ChatHuggingFace(llm=llm)
result = model.invoke("What is the capital of India?")
print(result.content)