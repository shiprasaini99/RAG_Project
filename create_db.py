
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# STEP 1: Load PDF
file_path = Path(__file__).parent / "documentLoaders" / "deep.pdf"

loader = PyPDFLoader(str(file_path))
docs = loader.load()

print("Total pages:", len(docs))


# STEP 2: Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

print("Total chunks:", len(chunks))


# STEP 3: Create embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# STEP 4: Create vector database
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./deep_pdf_vector_db",
    collection_name="deep_pdf"
)

print("Database created successfully!")
print("Total stored chunks:", vector_store._collection.count())
