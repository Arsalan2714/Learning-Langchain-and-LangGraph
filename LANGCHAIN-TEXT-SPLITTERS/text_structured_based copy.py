from langchain_text_splitters import RecursiveCharacterTextSplitter  
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("ecomm.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=0,
    separators=['\n\n', '\n', ' ', '']
)

result = splitter.split_documents(docs)
print(len(result))
print(result[0].page_content)