import os
os.environ["USER_AGENT"] = "rag-project/1.0"

from langchain_community.document_loaders import WebBaseLoader

urls = [
    "https://www.apple.com/in/macbook-pro-14-and-16/",
    "https://www.apple.com/in/macbook-air/",
]

docs = WebBaseLoader(urls).load()

print("Pages loaded:", len(docs))

for doc in docs:
    print("\n---", doc.metadata["source"], "---")
    print(doc.page_content[:500])