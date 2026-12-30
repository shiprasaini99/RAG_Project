from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

file_path = Path(__file__).parent / "rag_notes.pdf"

docs = PyPDFLoader(str(file_path)).load()

print(docs[0])