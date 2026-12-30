from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

# Load an embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create semantic splitter
text_splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile"
)

text = """
I love Python programming. Python is easy to learn.
I enjoy building applications using Python.

I also enjoy travelling. I love visiting mountains
and exploring beautiful places.

Machine learning is an interesting field.
It helps computers learn patterns from data.
"""

# Split text based on meaning
chunks = text_splitter.split_text(text)

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}:")
    print(chunk)