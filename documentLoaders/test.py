from pathlib import Path
from langchain_community.document_loaders import TextLoader

file_path = Path(__file__).parent / "notes.txt"

docs = TextLoader(str(file_path), encoding="utf-8").load()
print(docs)