from dotenv import load_dotenv
import os

load_dotenv(dotenv_path=r"C:\Users\HP\OneDrive\Desktop\Langchain_models\.env")

from langchain_google_genai import ChatGoogleGenerativeAI

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash-lite")  # ← change this

result = model.invoke("What is the capital of India?")
print(result.content)