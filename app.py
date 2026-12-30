import hashlib
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Folder of your existing ChromaDB. Change this if it is somewhere else.
DB_DIR = Path(__file__).parent / "deep_pdf_vector_db"

st.set_page_config(page_title="PDF Chat", page_icon="📄")


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource
def load_chat():
    return init_chat_model(
        "openai/gpt-oss-120b",
        model_provider="groq",
        max_tokens=1500,
        temperature=0.7,
    )


def as_retriever(vector_store):
    return vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 3})


@st.cache_resource(show_spinner="Reading your PDF...", max_entries=5)
def index_pdf(file_hash, _file_bytes):
    """Runs once per PDF. The database is kept in memory, not saved to disk."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload.pdf"
        path.write_bytes(_file_bytes)
        docs = PyPDFLoader(str(path)).load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise ValueError("No text found. Scanned (image-only) PDFs need OCR first.")

    return Chroma.from_documents(
        documents=chunks,
        embedding=load_embeddings(),
        collection_name=f"upload_{file_hash[:32]}",
    )


template = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant.
Answer the user's question using only the provided context.
If the answer is not available in the context, say you don't know."""),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
])


def show_sources(sources):
    if sources:
        with st.expander("Sources"):
            for i, source in enumerate(sources, 1):
                st.markdown(f"**Chunk {i}** ({source['label']})")
                st.text(source["text"])


st.title("📄 Chat with your PDF")

with st.sidebar:
    uploaded = st.file_uploader("Upload your PDF", type="pdf")

file_hash = hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded else None

# Start a new chat when the document changes
if "messages" not in st.session_state or st.session_state.get("file_hash") != file_hash:
    st.session_state.messages = []
    st.session_state.file_hash = file_hash

with st.sidebar:
    if st.button("Clear chat"):
        st.session_state.messages = []

if uploaded:
    try:
        vector_store = index_pdf(file_hash, uploaded.getvalue())
    except Exception as e:
        st.error(f"Could not read this PDF: {e}")
        st.stop()
    st.caption(f"Answering from: {uploaded.name}")
elif DB_DIR.exists():
    vector_store = Chroma(
        embedding_function=load_embeddings(),
        persist_directory=str(DB_DIR),
        collection_name="deep_pdf",
    )
    st.caption("Answering from your saved database. Upload a PDF to use that instead.")
else:
    st.info("Upload a PDF in the sidebar to start.")
    st.stop()

retriever = as_retriever(vector_store)
chat = load_chat()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

if query := st.chat_input("Ask your question"):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                docs = retriever.invoke(query)
                context = "\n\n".join(doc.page_content for doc in docs)
                prompt = template.format_messages(context=context, question=query)
                answer = chat.invoke(prompt).content
        except Exception as e:
            st.error(f"Something went wrong: {e}")
        else:
            sources = [
                {
                    "label": f"page {d.metadata['page'] + 1}" if "page" in d.metadata else "no page number",
                    "text": d.page_content,
                }
                for d in docs
            ]
            st.markdown(answer)
            show_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )