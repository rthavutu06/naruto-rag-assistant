# Naruto RAG AI Assistant

A local retrieval-augmented generation (RAG) application that answers questions about Naruto from PDF documents. It uses Streamlit for the chat interface, Ollama for local embeddings and answer generation, and ChromaDB for persistent vector search.

## Features

- Runs locally without a cloud AI API key
- Grounds answers in retrieved PDF passages
- Shows the source document and page for each retrieved passage
- Keeps a conversation history during the Streamlit session
- Uses deterministic generation (`temperature=0`) to improve consistency
- Treats retrieved document content as evidence rather than instructions

## How it works

1. `ingest.py` reads PDFs from `documents/`.
2. Extracted text is split into overlapping chunks.
3. Ollama's `nomic-embed-text` model converts the chunks into embeddings.
4. ChromaDB stores the embeddings and source metadata locally.
5. `app.py` embeds each question, retrieves the most relevant chunks, and asks `llama3.2:3b` to answer only from that evidence.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/) installed and running
- The following Ollama models:
  - `nomic-embed-text`
  - `llama3.2:3b`

## Setup

Clone the repository and open a terminal in its folder.

### 1. Create a virtual environment

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

### 2. Install Python packages

```powershell
pip install -r req.txt
```

### 3. Download the local AI models

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

### 4. Add your documents

Create a `documents` folder if needed and place one or more text-based PDF files inside it:

```text
documents/
  your_document.pdf
```

PDF files are intentionally excluded from Git so private or copyrighted documents are not published accidentally.

### 5. Build the local vector database

```powershell
python ingest.py
```

Re-running ingestion replaces the existing `anime_knowledge_v2` collection with a fresh index built from the current PDFs.

### 6. Start the app

```powershell
streamlit run app.py
```

Open the local URL shown by Streamlit, usually `http://localhost:8501`.

## Project structure

```text
rag_pdf_app/
|-- app.py          # Streamlit chat application and RAG query flow
|-- ingest.py       # PDF extraction, chunking, embedding, and indexing
|-- rag_test.py     # Experimental end-to-end RAG test script
|-- req.txt         # Python dependencies
|-- documents/      # Local source PDFs (not committed)
`-- chroma_db/      # Generated local vector database (not committed)
```

## Privacy and security

- Inference and embeddings run locally through Ollama.
- `.env` files, common credentials, virtual environments, PDFs, and generated databases are excluded by `.gitignore`.
- Review `git status` before every commit to confirm that only intended files are included.
- Only use documents you have permission to process and publish.

## Current limitations

- Text extraction works best with text-based PDFs; scanned PDFs require OCR first.
- The app expects Ollama to be available on the same computer.
- The database must be rebuilt after changing the PDFs.
- Retrieval quality depends on the source documents, chunk settings, and local models.

## Tech stack

- [Streamlit](https://streamlit.io/)
- [Ollama](https://ollama.com/)
- [ChromaDB](https://www.trychroma.com/)
- [pypdf](https://pypdf.readthedocs.io/)

## License

No license has been selected yet. Until a license is added, the repository's code remains all rights reserved by its author.
