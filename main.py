from dotenv import load_dotenv
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
load_dotenv()
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter


# file_path = Path(__file__).parent / "documentLoaders" / "notes.txt"
file_path = Path(__file__).parent / "documentLoaders" / "deep.pdf"


splitter = RecursiveCharacterTextSplitter(
    chunk_size=10000,
    chunk_overlap=200
)

# data = TextLoader(str(file_path), encoding="utf-8")
data = PyPDFLoader(str(file_path))
docs = data.load()



chunk = splitter.split_documents(docs)
template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that summarizes long documents."),
    ("human", "{data}"),
])

# print(docs)
chat = init_chat_model("openai/gpt-oss-120b",
    model_provider="groq", max_tokens=500, temperature=0.7)

prompt = template.format_messages(data=chunk[0].page_content)
print(chunk[0].page_content)
print("Total pages:", len(chunk))

res = chat.invoke(prompt)
# print(docs[0].metadata)
print(res.content)