from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    dimensions=32
)

documents = [
    "Delhi is the capital of India ",
    "The city of joy is Kolkata",
    "Eiffel Tower is in Paris"
]

query = "What is the capital of India?"
embedding_result = embeddings.embed_documents(documents)
print(str(embedding_result))
