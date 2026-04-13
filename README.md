# ClearPolicy (NLP Mini Project)

ClearPolicy is a Streamlit application that converts policy and legal documents into plain English.
It supports three core workflows after upload:

- Reader-friendly summary generation
- Critical clause extraction
- Retrieval-augmented chat (RAG) grounded in the uploaded document

## Project Analysis (Current Implementation)

This section reflects what is implemented in code today.

- Frontend: Streamlit UI with themed styling, document insights, export buttons, and chat interface
- Input formats: `.pdf` and `.txt`
- Text extraction: `pdfplumber` for PDFs and UTF-8 decode for text files
- Summarization: Hierarchical chunked summarization using `mistral-small-latest`
- Clause extraction: LLM-based extraction using `mistral-large-latest`
- RAG: FAISS vector store + `all-MiniLM-L6-v2` embeddings + Mistral chat model
- Safety behavior in chat: prompt explicitly asks the model to answer only from retrieved context

## Repository Structure

- `app.py` - Streamlit app entrypoint and UI flow
- `models.py` - summarization and clause extraction logic
- `rag_engine.py` - document chunking, embeddings, FAISS indexing, and query chain
- `utils.py` - PDF/TXT extraction and text cleanup helpers
- `download_models.py` - optional model pre-download utility for local caches
- `requirements.txt` - Python dependencies
- `prd.txt` - product requirements document

## Prerequisites

- Python 3.10+ (recommended)
- A valid Mistral API key

## Setup

1. Create and activate a virtual environment.
2. Install dependencies.
3. Configure environment variables.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_mistral_api_key_here
```

You can also copy from `.env.example`.

## Optional: Pre-download Local Models

This script pre-downloads:

- `Falconsai/text_summarization` pipeline assets
- `all-MiniLM-L6-v2` embedding model assets

```powershell
python download_models.py
```

Note: the main app summarization path currently uses Mistral API calls from `models.py`.

## Run the App

```powershell
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## How to Use

1. Enter your Mistral API key in the sidebar (or keep it in `.env`).
2. Upload a `.pdf` or `.txt` policy document.
3. Click `Process Document`.
4. Review:
   - Plain-English summary
   - Critical clauses and obligations
   - Policy chat responses grounded in your uploaded document
5. Export summary/report as `.md` or `.txt`.

## Known Limitations

- Scanned/image-only PDFs without selectable text may not extract correctly.
- Very large documents may increase processing latency.
- LLM outputs can still require human review for legal decisions.
- This tool is for simplification and assistance, not legal advice.

## Tech Stack

- Streamlit
- pdfplumber
- LangChain ecosystem (`langchain`, `langchain-community`, `langchain-huggingface`, `langchain-mistralai`)
- FAISS (`faiss-cpu`)
- Hugging Face embeddings (`sentence-transformers`)
- Transformers / Torch
- python-dotenv

## Future Improvements

- Add OCR for scanned PDFs
- Add per-clause source citation spans in UI
- Persist multi-document history per user session
- Add automated evaluation for summary readability and faithfulness
