# enterprise-doc-search-rag

Q&A over internal corporate policy and SOP documents. RAG with citations.

## what it does

- ingests PDF / DOCX / Markdown policy docs
- semantic chunking with section + page metadata
- hybrid retrieval (BM25 + dense)
- citation-aware generation: every claim points back to source page+span
- eval harness for faithfulness / answer relevance / context precision
- streamlit chat UI with inline citations

## status

skeleton. build is rough, expect breakage. see `configs/default.yaml` for knobs.

## architecture

```mermaid
flowchart LR
  A[policy docs] --> B[ingest + chunk]
  B --> C[embed]
  C --> D[(chroma)]
  B --> E[(bm25)]
  Q[user question] --> R[hybrid retrieve RRF]
  D --> R
  E --> R
  R --> G[generate w/ citations]
  G --> O[answer + citations]
```

```
docs/ -> ingest -> chunk -> embed -> store (chroma + bm25)
                                            |
                                user q -> retrieve (RRF) -> generate -> answer + cites
```

planned modules:
- src/ingest.py - PDF/DOCX/MD parsers, semantic chunking
- src/embed.py - embedding clients (openai / local)
- src/store.py - chroma + bm25 dual store
- src/retrieve.py - hybrid retrieval w/ reciprocal rank fusion
- src/generate.py - citation-aware prompting
- src/eval.py - ragas-style metrics
- src/api/main.py - FastAPI ask/ingest/eval endpoints
- streamlit_app.py - chat UI
## setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in OPENAI_API_KEY
```

## quickstart

```bash
# ingest a folder of policies
python -m src.ingest --src data/sample_policies --out data/index

# launch api
uvicorn src.api.main:app --reload --port 8000

# launch streamlit
streamlit run streamlit_app.py
```

## eval

eval datasets live in `evals/`:

- `policy_qa_basic.jsonl` - HR / finance Q&A with expected doc citations
- `policy_qa_security.jsonl` - IT / SOP Q&A
- `policy_qa_negative.jsonl` - questions outside the corpus, model should refuse

Run:

```bash
python scripts/run_eval.py --dataset evals/policy_qa_basic.jsonl --out evals/results.json
```

Metrics: faithfulness, answer relevance, context precision, citation recall.

## docker

```bash
docker-compose up --build
# api at http://localhost:8000, streamlit at http://localhost:8501
```
