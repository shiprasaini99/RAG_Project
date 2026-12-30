from dotenv import load_dotenv
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
load_dotenv()
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate


# file_path = Path(__file__).parent / "documentLoaders" / "notes.txt"
file_path = Path(__file__).parent / "documentLoaders" / "rag_notes.pdf"


# data = TextLoader(str(file_path), encoding="utf-8")
data = PyPDFLoader(str(file_path))

docs = data.load()
template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that summarizes long documents."),
    ("human", "{data}"),
])

print(docs)
chat = init_chat_model("openai/gpt-oss-120b",
    model_provider="groq", max_tokens=500, temperature=0.7)

prompt = template.format_messages(data=docs[0].page_content)

res = chat.invoke(prompt)
print(res.content)