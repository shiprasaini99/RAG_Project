from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter, TokenTextSplitter

loader = TextLoader("notes.txt")
documents = loader.load()

# TEXT SPLITTING
text_splitter = CharacterTextSplitter(
    separator=" ",
    chunk_size=100,
    chunk_overlap=20
)

# TOKEN SPLITTING
tokenSplitter = TokenTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)






chunks = text_splitter.split_documents(documents)

tokenChunks = tokenSplitter.split_documents(documents)

# for i, chunk in enumerate(chunks):
#     print(f"\nChunk {i+1}:")
#     print(chunk.page_content)
#     print("Length:", len(chunk.page_content))

for i, chunk in enumerate(tokenChunks):
    print(f"\nToken Chunk {i+1}:")
    print(chunk.page_content)
    print("Length:", len(chunk.page_content))