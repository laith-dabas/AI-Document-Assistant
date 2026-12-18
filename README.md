# AI Document Assistant

An AI-powered document assistant that allows users to upload PDF documents and ask questions about their content using Retrieval-Augmented Generation (RAG).

## Features

- PDF upload and text extraction
- Text chunking with overlap
- Gemini vector embeddings
- Semantic search using cosine similarity
- AI-generated answers based on document context
- Page-level source citations
- Interactive Streamlit interface

## Technologies

- Python
- Streamlit
- Google Gemini API
- PyPDF
- Requests
- Python-dotenv

## RAG Architecture

PDF Upload → Text Extraction → Chunking → Embeddings → Semantic Retrieval → LLM Answer Generation

## Installation

```bash
pip install -r requirements.txt
```

Create a `.env` file and configure:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-flash-latest
EMBEDDING_MODEL=gemini-embedding-001
```

Run the application:

```bash
python -m streamlit run main.py
```

## Current Limitations

- Scanned PDFs require OCR, which is not currently supported.
- API rate limits and temporary service outages may affect performance.
- Document text is sent to the Gemini API.

## Author

Laith Aldababsa — Artificial Intelligence Graduate