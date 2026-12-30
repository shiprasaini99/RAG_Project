# 📚 RAG Document Assistant

**Load documents, explore their content, and generate AI-powered summaries.** This project is a hands-on playground for learning document loading and Retrieval-Augmented Generation (RAG) concepts with Python, LangChain, and Groq.

> **Project status:** Learning prototype. The current `main.py` loads a PDF and asks a Groq-hosted language model to summarize its first page. It does not yet retrieve relevant chunks from a vector database; the loader examples demonstrate PDF, text, and web-page ingestion.

## ✨ What’s Inside

- **PDF summarization** using LangChain's `PyPDFLoader` and Groq's `openai/gpt-oss-120b` model
- **Document loader examples** for PDF, plain text, and web pages
- **RAG learning notes** introducing retrieval-augmented generation
- **Environment-based API configuration** with `python-dotenv`

## 🧰 Built With

Python · LangChain · Groq · PyPDF · python-dotenv

## 📁 Project Layout

```text
.
├── main.py
├── requirement.txt
└── documentLoaders/
    ├── notes.txt
    ├── rag_notes.pdf
    ├── test.py
    ├── pdf.py
    └── page.py
```

## 🚀 Getting Started

### 1. Set up Python

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

The dependency manifest is currently named `requirement.txt` (singular):

```bash
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

### 3. Configure your Groq API key

Create a `.env` file in the project root and add your own key:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep `.env` private. Do not commit API keys, `.env` files, or virtual environments to GitLab. If a key has already been exposed, revoke it with its provider and create a replacement.

### 4. Run the PDF summarizer

```bash
python main.py
```

The script reads `documentLoaders/rag_notes.pdf` and prints the PDF pages it loads, followed by a model-generated summary of the first page. Set `file_path` in `main.py` to another supported PDF to summarize a different document.

## 🧪 Try the Loader Examples

Run these from the project root:

```bash
python documentLoaders/test.py  # Load notes.txt
python documentLoaders/pdf.py   # Load rag_notes.pdf
python documentLoaders/page.py  # Load example web pages
```

The web loader fetches live pages, so its output depends on network access and the target sites' current content and policies.

## 🗺️ Possible Next Steps

- Split documents into chunks and retrieve the most relevant passages for each question
- Add a vector store and a question-answering flow with source references
- Build a simple Streamlit interface
- Add tests and configurable model/document settings

## 🔐 Security

Use your own API key through a local `.env` file. Never paste real keys into source code, issues, commits, or screenshots. The project `.gitignore` is intended to keep environment files and virtual environments out of version control; verify ignored files before pushing.

## 📄 License

No license is currently specified. Add a license file before granting others permission to reuse or distribute this project.
