# RAG Document Assistant

A hands-on Python project for learning and experimenting with Retrieval-Augmented Generation (RAG), LangChain runnables, document loading, embeddings, vector databases, and Groq-hosted language models.

> **Project status:** Learning prototype. The repository now contains a working RAG CLI, a Streamlit PDF chat interface, a saved Chroma database workflow, document-loader examples, and small LangChain runnable experiments.

## What the Project Does

- Builds a local Chroma vector database from a PDF.
- Retrieves relevant chunks with maximum marginal relevance (MMR).
- Sends retrieved context and a user question to a Groq chat model.
- Answers only from the supplied context and says when the answer is unavailable.
- Supports uploaded PDFs in the Streamlit UI and a saved database in both the UI and CLI.
- Demonstrates LangChain `RunnableLambda`, `RunnableParallel`, `RunnableSequence`/pipe syntax, and `RunnablePassthrough.assign`.

## Main Applications

### Streamlit PDF chat (`app.py`)

The main web interface:

- Upload a PDF from the sidebar.
- The PDF is loaded, split, embedded, and indexed in memory for that upload.
- Ask questions in the chat interface.
- Retrieved source chunks appear under the answer.
- If no PDF is uploaded, the app falls back to `deep_pdf_vector_db` when that database exists.
- A new upload clears the chat and starts a separate document context.

Run:

```bash
streamlit run app.py
```

### RAG CLI (`main.py`)

The command-line interface connects to the saved `deep_pdf_vector_db`, retrieves three relevant chunks with MMR, and asks the Groq model to answer from that context.

Run:

```bash
python main.py
```

Type `exit` to stop.

### Create the saved database (`create_db.py`)

`create_db.py` loads `documentLoaders/deep.pdf`, splits it into 1,000-character chunks with 200-character overlap, embeds the chunks with `sentence-transformers/all-MiniLM-L6-v2`, and saves them to `deep_pdf_vector_db` with collection name `deep_pdf`.

Run:

```bash
python create_db.py
```

The database is already included in this working tree, but rebuilding it is useful after changing the source PDF or chunking settings.

## LangChain Runnable Experiments

These root-level scripts are small learning examples:

| Script | Demonstrates |
| --- | --- |
| `runnableLambda.py` | `RunnableLambda`, parallel execution, and a two-step lambda chain |
| `parallelRunnable.py` | Running two lambda transformations on the same input with `RunnableParallel` |
| `sequencerunnable.py` | Pipe syntax connecting a prompt, Groq chat model, and string parser |
| `runnablePassthrough.py` | `RunnablePassthrough.assign` adding a calculated field to an input mapping |

Run examples:

```bash
python runnableLambda.py
python parallelRunnable.py
python sequencerunnable.py
python runnablePassthrough.py
```

The Groq-backed runnable examples require `GROQ_API_KEY`.

## Document Loading and Splitting Examples

The `documentLoaders/` folder contains examples for:

- `test.py`: load `notes.txt`, then demonstrate character and token splitting
- `pdf.py`: load `rag_notes.pdf` with `PyPDFLoader`
- `page.py`: load Apple web pages with `WebBaseLoader`
- `semantic.py`: split text by semantic meaning with `SemanticChunker`
- `deep.pdf`: source PDF used by `create_db.py`
- `rag_notes.pdf`: small PDF used by loader examples
- `notes.txt`: plain-text example

Run from the project root:

```bash
python documentLoaders/test.py
python documentLoaders/pdf.py
python documentLoaders/page.py
python documentLoaders/semantic.py
```

The web loader requires network access. The semantic splitter uses the Hugging Face embedding model and may download it on first use.

## Project Layout

```text
.
├── app.py                         # Streamlit PDF chat interface
├── main.py                        # RAG CLI using saved Chroma database
├── create_db.py                   # Build deep_pdf_vector_db from deep.pdf
├── runnableLambda.py              # RunnableLambda and RunnableParallel example
├── parallelRunnable.py            # Parallel lambda transformations
├── sequencerunnable.py            # Prompt -> Groq model -> parser chain
├── runnablePassthrough.py         # RunnablePassthrough.assign example
├── requirement.txt                # Python dependency manifest
├── deep_pdf_vector_db/            # Saved Chroma database used by main.py/app.py
├── documentLoaders/
│   ├── deep.pdf
│   ├── rag_notes.pdf
│   ├── notes.txt
│   ├── test.py
│   ├── pdf.py
│   ├── page.py
│   └── semantic.py
├── vectorStore/
│   ├── DB.py                      # Small Chroma similarity-search example
│   └── vector_store/              # Test vector database
└── README.md
```

## Setup

### 1. Create and activate a virtual environment

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

The dependency manifest is named `requirement.txt` (singular):

```bash
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

The current manifest includes OpenAI, LangChain, Groq integration, Chroma, PDF/web loaders, text splitters, dotenv, and Streamlit. Some learning examples also import packages that may need to be installed separately:

- `langchain-huggingface` for `HuggingFaceEmbeddings`
- `langchain-experimental` for `SemanticChunker`

Install them when running the corresponding example:

```bash
python -m pip install langchain-huggingface langchain-experimental
```

### 3. Configure Groq

Create `.env` in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

The Groq model used throughout the project is `openai/gpt-oss-120b`.

### 4. Build or use the database

For the saved database workflow:

```bash
python create_db.py
python main.py
```

To use the web interface with the saved database:

```bash
streamlit run app.py
```

If `deep_pdf_vector_db` is missing, upload a PDF in the Streamlit sidebar. `main.py` requires the saved database.

## Embeddings and First-Run Behavior

The project uses `sentence-transformers/all-MiniLM-L6-v2` through `langchain_huggingface.HuggingFaceEmbeddings`.

The embedding model is downloaded on first use if it is not already cached. The first database build or PDF chat session may therefore take longer and requires network access.

## Current RAG Flow

1. Load PDF pages with `PyPDFLoader`.
2. Split pages into chunks with `RecursiveCharacterTextSplitter`.
3. Embed chunks with `sentence-transformers/all-MiniLM-L6-v2`.
4. Store chunks in Chroma.
5. Retrieve the top three chunks using MMR.
6. Join retrieved chunk text into one context.
7. Send context and question to `openai/gpt-oss-120b` through Groq.
8. Return an answer constrained to the supplied context.

## Security

- Keep real API keys in `.env`.
- Never commit `.env`, API keys, virtual environments, or secrets.
- Revoke and replace a key immediately if it has been exposed.
- Verify Git status and ignored files before pushing.
- The repository `.gitignore` is intended to exclude environment files and virtual environments; confirm it covers your local setup.

## Possible Next Steps

- Add source citations with page numbers and document names.
- Add configurable model, embedding, chunk size, overlap, and retrieval settings.
- Add tests for chunking, retrieval, prompt behavior, and error cases.
- Add OCR for scanned PDFs.
- Add conversation memory and a true multi-turn RAG flow.
- Add a command-line option to choose a PDF or database path.
- Add a license file before distributing or reusing the project.
