from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embedding = OpenAIEmbeddings (model="text-embedding-3-large", dimensions=300)

document = [
    "Virat Kohli is an Indian Crickter Known for his aggression batting and leadership",
    "MS Dhoni is formerr indian captian famous for his calmness and finishing skill",
    "Sachin Tendulkar also known as 'God of cricket' holds many batting records"
    "Rohit sharma is konown his elegant batting and record breaking double century in ODI's"
    "Jasprit Bumrah is an Indian Fast bowler famous for his unorthodox actions and yorkers"
    
]

query = "tell me about Virat Kohli"

doc_embeddings = embedding.embed_documents(document)
query_embedding = embedding.embed_query(query)

scores = cosine_similarity([query_embedding], doc_embeddings)[0]

index, score = (sorted(list(enumerate(scores)),key= lambda x:x[1])[-1])

print(query)
print(document[index])
print("Similarity score is : ", score)
