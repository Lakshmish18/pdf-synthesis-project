# PDF Synthesis API

A FastAPI service that indexes a local PDF corpus, retrieves keyword-related content across documents, deduplicates overlapping chunks, groups related evidence, and generates a synthesized PDF output. The project combines PyMuPDF extraction, ChromaDB vector storage, PageIndex trees, ChatIndex grouping, OpenAI-backed synthesis, and ReportLab PDF generation.

## What This Project Demonstrates

- Retrieval-augmented document processing over a local PDF corpus
- Incremental indexing with persistent ChromaDB storage
- Hybrid keyword/tree lookup plus semantic retrieval
- Deduplication by deterministic chunk IDs
- API-driven generation and file download workflow
- Practical orchestration of local research modules that are not installed from PyPI

## Features

- Indexes PDFs from a configurable folder
- Extracts page text with PyMuPDF
- Splits pages into overlapping word chunks
- Stores embeddings/documents in ChromaDB
- Builds PageIndex trees for source PDFs
- Merges keyword and semantic hits
- Groups related chunks with ChatIndex `CTree`
- Synthesizes sections with GPT-4o through the OpenAI client
- Generates downloadable PDFs with ReportLab

## Architecture

```text
PDF_DIR
  |
  v
/index
  +-- PyMuPDF text extraction
  +-- chunking and MD5 chunk IDs
  +-- ChromaDB persistent collection
  +-- PageIndex tree JSON files
  |
  v
/generate
  +-- PageIndex keyword hits
  +-- Chroma semantic hits
  +-- dedupe and grouping
  +-- OpenAI synthesis
  +-- ReportLab PDF output
  |
  v
/download/{filename}
```

## Tech Stack

| Area | Tools |
| --- | --- |
| API | FastAPI, Uvicorn |
| PDF extraction | PyMuPDF, PyPDF2 |
| Vector store | ChromaDB |
| LLM | OpenAI SDK, LiteLLM dependency present |
| Grouping/index helpers | Local PageIndex and ChatIndex modules |
| Output | ReportLab |
| Configuration | python-dotenv |

## Repository Structure

```text
.
├── main.py
├── requirements.txt
├── .env.example
├── pdfs/              # Example/source PDFs
├── pdfs_quick/        # Smaller quick-test PDF set
├── output/            # Generated PDFs
├── test_imports.py
├── test_pageindex.py
└── test_chatindex.py
```

Runtime-generated files include `trees/`, `indexed_files.json`, `chunks.jsonl`, ChromaDB persistence, and generated PDFs under `OUTPUT_DIR`.

## Getting Started

### Prerequisites

- Python 3.10+
- OpenAI API key for synthesis
- Local PageIndex and ChatIndex modules available at the expected paths

### Installation

```bash
git clone https://github.com/Lakshmish18/pdf-synthesis-project.git
cd pdf-synthesis-project
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and set the values used by the API.

Common variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | empty | Required for synthesis generation |
| `PDF_DIR` | `./pdfs` | Directory scanned for PDFs |
| `CHROMA_DIR` | `./chroma_db` | Persistent ChromaDB path |
| `OUTPUT_DIR` | `./output` | Generated PDF destination |
| `MAX_RESULTS` | `30` | Default retrieval result cap |
| `SIMILARITY_THRESHOLD` | `0.35` | Semantic filtering threshold |

## Run the API

```bash
uvicorn main:app --reload --port 8000
```

Interactive docs: `http://localhost:8000/docs`

## API Endpoints

### `POST /index`

Indexes PDFs and skips files already recorded in `indexed_files.json`.

```json
{ "pdf_folder": "./pdfs" }
```

Example response:

```json
{ "status": "done", "total_pdfs": 20, "total_chunks": 800 }
```

### `POST /generate`

Retrieves and synthesizes content for a keyword.

```json
{ "keyword": "RAM", "max_results": 30 }
```

Example response:

```json
{ "status": "done", "filename": "RAM_output.pdf" }
```

### `GET /download/{filename}`

Downloads a generated PDF from `OUTPUT_DIR`.

## Testing

```bash
python test_imports.py
python test_pageindex.py
python test_chatindex.py
```

Use a configured environment with local modules and required credentials before running end-to-end generation.

## Production Readiness Notes

Recommended next steps:

- Move committed generated PDFs and large sample corpora out of the main branch or into a documented sample-data strategy.
- Add `.gitignore` entries for `output/`, ChromaDB persistence, `trees/`, `chunks.jsonl`, and indexed runtime state.
- Add request validation for filenames and download paths.
- Add authentication and rate limiting before exposing the API publicly.
- Add deterministic tests for chunking, deduplication, and API validation that do not call external LLMs.
- Package PageIndex/ChatIndex wiring cleanly instead of relying on local path insertion.

## Security and Data Notes

- Treat source PDFs and generated synthesis as potentially sensitive.
- Do not commit `.env` files or API keys.
- Validate all download filenames to prevent unintended file access.
- Human-review generated sections before using them as reference material.

## Contact

Lakshmish M Devadiga

- GitHub: [Lakshmish18](https://github.com/Lakshmish18)
- LinkedIn: [lakshmish-m-devadiga](https://www.linkedin.com/in/lakshmish-m-devadiga)