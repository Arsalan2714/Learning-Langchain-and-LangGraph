from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# 1. Embeddings
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Documents
doc1 = Document(
    page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and fitness, he has led the Royal Challengers Bangalore in multiple seasons.",
    metadata={"team": "Royal Challengers Bangalore"}
)
doc2 = Document(
    page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm demeanor and ability to play big innings under pressure.",
    metadata={"team": "Mumbai Indians"}
)
doc3 = Document(
    page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicketkeeping, and leadership are legendary.",
    metadata={"team": "Chennai Super Kings"}
)
doc4 = Document(
    page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. Playing for Mumbai Indians, he is known for his yorkers and death-over expertise.",
    metadata={"team": "Mumbai Indians"}
)
doc5 = Document(
    page_content="Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. Representing Chennai Super Kings, his quick fielding and match-winning performances make him a key player.",
    metadata={"team": "Chennai Super Kings"}
)

docs = [doc1, doc2, doc3, doc4, doc5]
ids  = ["doc1", "doc2", "doc3", "doc4", "doc5"]  # ✅ fixed IDs

# 3. Vector store
vector_store = Chroma(
    embedding_function=embedding,
    persist_directory='chroma_vector_DB',
    collection_name='sample'
)

# 4. Add documents
vector_store.add_documents(docs, ids=ids)

# 5. View all documents
vector_store.get(include=['embeddings', 'documents', 'metadatas'])

# 6. Similarity search
vector_store.similarity_search(
    query='Who among these is a bowler?',
    k=2
)

# 7. Search with score
vector_store.similarity_search_with_score(
    query='Who among these is a bowler?',
    k=2
)

# 8. Metadata filtering ✅ non-empty query
vector_store.similarity_search_with_score(
    query="Chennai Super Kings players",
    filter={"team": "Chennai Super Kings"}
)

# 9. Update document ✅ using fixed ID
updated_doc1 = Document(
    page_content="Virat Kohli, the former captain of Royal Challengers Bangalore (RCB), is renowned for his aggressive leadership and consistent batting performances. He holds the record for the most runs in IPL history, including multiple centuries in a single season. Despite RCB not winning an IPL title under his captaincy, Kohli's passion and fitness set a benchmark for the league.",
    metadata={"team": "Royal Challengers Bangalore"}
)

vector_store.update_document(document_id="doc1", document=updated_doc1)  # ✅

# 10. View after update
vector_store.get(include=['embeddings', 'documents', 'metadatas'])

# 11. Delete document ✅ using fixed ID
vector_store.delete(ids=["doc1"])

# 12. View after delete
vector_store.get(include=['embeddings', 'documents', 'metadatas'])