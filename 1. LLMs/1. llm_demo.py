from langchain_openai import OpenAI
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# Check if API key is set
if not os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") == "your-api-key-here":
    print("Please set your OPENAI_API_KEY in the .env file")
    print("Get an API key from: https://platform.openai.com/api-keys")
    exit(1)

# Initialize OpenAI LLM with gpt-3.5-turbo model and temperature of 0.9 (more creative)
llm = OpenAI(model="gpt-3.5-turbo", temperature=0.9)

prompt = "What is the capital of India?"
result = llm.invoke(prompt)

print("Prompt:", prompt)
print("Response:", result)