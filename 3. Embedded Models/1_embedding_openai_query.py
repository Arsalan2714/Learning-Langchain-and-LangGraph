from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    dimensions=32
)
query = "What is the capital of India?"
embedding_result = embeddings.embed_query(query)
print(str(embedding_result))
