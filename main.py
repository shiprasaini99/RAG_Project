
from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# STEP 1: Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# STEP 2: Connect to existing ChromaDB
vector_store = Chroma(
    embedding_function=embedding_model,
    persist_directory="./deep_pdf_vector_db",
    collection_name="deep_pdf"
)


# STEP 3: Create retriever
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3}
)


# STEP 4: Configure Groq LLM
chat = init_chat_model(
    "openai/gpt-oss-120b",
    model_provider="groq",
    max_tokens=500,
    temperature=0.7
)


# STEP 5: Create prompt template
template = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant.
    Answer the user's question using only the provided context.
    If the answer is not available in the context, say you don't know."""),
    ("human", """
    Context:
    {context}

    Question:
    {question}
    """)
])


# STEP 6: Ask questions
while True:

    query = input("\nAsk your question (type exit to quit): ")

    if query.lower() == "exit":
        break

    # Retrieve relevant chunks
    docs = retriever.invoke(query)

    # Combine retrieved chunks
    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    # Create prompt
    prompt = template.format_messages(
        context=context,
        question=query
    )

    # Get answer from LLM
    response = chat.invoke(prompt)

    print("\nAnswer:", response.content)
