# Document Q&A with Citations — Hugging Face RAG

A complete RAG application for answering questions over a 50+ page PDF corpus with traceable document/page/passsage citations.

## Architecture

PDF → PyMuPDF → two chunking strategies → Sentence Transformers → FAISS → retrieval threshold → Hugging Face Llama → grounded answer + citations.

## Models

Default generator:

`meta-llama/Llama-3.2-3B-Instruct`

Default embedding model:

`sentence-transformers/all-MiniLM-L6-v2`

The generator runs locally through Hugging Face Transformers. No OpenAI API is required.

## Requirements

- Python 3.10+
- A machine capable of running the selected Hugging Face model.
- For Llama 3.2, follow the model's Hugging Face access/license requirements.
- A 50+ page PDF corpus for the assessment.

## Setup

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install:

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env`.

If the selected model is gated, authenticate with Hugging Face:

```bash
huggingface-cli login
```

or use:

```bash
hf auth login
```

## Add documents

Put at least 50 pages of public PDFs under:

```text
data/documents/
```

The loader preserves:

- document filename
- page number
- extracted passage

This metadata is used for citations.

## Build both indexes

Fixed-size:

```bash
python -m app.ingestion.build_index --strategy fixed
```

Structure-aware:

```bash
python -m app.ingestion.build_index --strategy semantic
```

Indexes are stored separately:

```text
data/indexes/
├── fixed/
│   ├── index.faiss
│   ├── metadata.json
│   └── stats.json
└── semantic/
    ├── index.faiss
    ├── metadata.json
    └── stats.json
```

## Run API

```bash
uvicorn app.main:app --reload
```

Health:

```text
GET /health
```

Query:

```text
POST /api/query?strategy=semantic
```

Body:

```json
{
  "question": "What is the main conclusion of the report?"
}
```

Example response:

```json
{
  "answer": "The report concludes that ... [1]",
  "citations": [
    {
      "id": 1,
      "document": "report.pdf",
      "page": 18,
      "text": "Relevant passage...",
      "score": 0.82
    }
  ]
}
```

## Run Streamlit

In another terminal:

```bash
streamlit run frontend/streamlit_app.py
```

## "I don't know" behavior

The system has two safeguards.

First, retrieval scores are filtered using:

```text
RELEVANCE_THRESHOLD
```

If no retrieved passage is sufficiently relevant, the system returns:

```text
I don't know based on the provided documents.
```

Second, if the LLM produces no valid citation, the application abstains instead of returning an untraceable answer.

## Citation grounding

Retrieved passages are numbered:

```text
[1]
Document: report.pdf
Page: 18
PASSAGE:
...

[2]
Document: report.pdf
Page: 22
PASSAGE:
...
```

The LLM must cite those exact numbers. The application validates that cited IDs exist before returning citations.

## Chunking experiment

The project implements two strategies:

### Strategy 1 — Fixed-size

Uses a fixed word window with overlap.

Default:

```text
500 words
100-word overlap
```

### Strategy 2 — Structure-aware

Groups paragraphs together up to a target size and does not intentionally split paragraphs.

This is called "semantic" in the project because it is structure-aware; it is not claiming to perform embedding-based semantic boundary detection.

### Evaluation

Create a real evaluation set in:

```text
data/evaluation/questions.json
```

Example:

```json
[
  {
    "question": "What method was used?",
    "document": "paper1.pdf",
    "page": 7
  }
]
```

Run:

```bash
python -m app.evaluation.evaluate --strategy fixed
python -m app.evaluation.evaluate --strategy semantic
```

The evaluation reports:

- Recall@K
- MRR

Use the same questions for both strategies.

For the final project report, also evaluate:

- answer correctness
- citation correctness
- citation completeness
- unsupported-answer rate
- abstention accuracy

Do not claim a winner until the experiment is actually run.

## Tests

```bash
pytest
```

## Important note about the model

`meta-llama/Llama-3.2-3B-Instruct` is a gated Hugging Face model. If access or hardware is a problem, change `HF_MODEL` to another instruction/chat model that your hardware supports.

## Production improvements

For a stronger production version, consider:

- reranking after FAISS retrieval
- OCR for scanned PDFs
- hybrid BM25 + vector retrieval
- better semantic boundary detection
- cross-encoder reranking
- citation-level entailment verification
- persistent embedding/model caching
- asynchronous ingestion
- document deletion/re-indexing
- evaluation with a larger gold question set
