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

Runs offline end to end on CPU with no API keys. The production path uses OpenAI
embeddings + gpt-4 generation; when no key is present the pipeline auto-falls back
to a deterministic local hashing embedder and a local extractive generator, so the
whole thing (ingest, hybrid retrieval, cited answers, eval) works with zero setup.
See `configs/default.yaml` for knobs.

## Quick start (runs offline)

No keys, no downloads, no GPU. Uses the bundled synthetic policy docs, ChromaDB +
BM25 on CPU, the local hashing embedder, and the local extractive generator.

```bash
pip install chromadb rank-bm25 pydantic pydantic-settings pyyaml numpy fastapi
python scripts/smoke.py     # or: make smoke
```

Real output:

```
enterprise-doc-search-rag :: offline smoke

======================================================================
1 + 2. INGEST bundled policies and BUILD hybrid index (offline)
======================================================================
  parsed 4 policy docs -> 27 chunks
    FIN-220-expense-reimbursement     6 chunks
    HR-001-remote-work                7 chunks
    IT-014-acceptable-use             7 chunks
    SOP-505-incident-response         7 chunks
  embedder: LocalHashEmbedder (dim=256)
  dense store: ChromaDB (27 vecs)  sparse store: BM25 (27 docs)

======================================================================
3. ASK a policy question -> hybrid retrieval -> cited answer
======================================================================
  generator: LocalExtractiveLLM
  question : How many days of probation before an employee can request remote work?

  answer:
    Employees may request a remote work arrangement after completing the probationary
    period of 90 days. [#8b898ee42b0711d9] Approval is at the discretion of the line manager and Head of
    Department, and may be withdrawn with thirty (30) days written notice. [#8b898ee42b0711d9] ...
  citations:
    - [8b898ee42b0711d9] HR-001-remote-work p1 section='3. Eligibility'
    - [88c9eab2f6668d71] HR-001-remote-work p1 section='6. Information security'
  retrieved 6 chunks (RRF-fused) from: ['HR-001-remote-work', 'IT-014-acceptable-use', 'SOP-505-incident-response']

======================================================================
4. RAGAS-style EVAL with the local scorer
======================================================================
  policy_qa_basic.jsonl        rows= 5  faithfulness=0.96  answer_relevance=0.44  context_precision=0.30  citation_recall=0.80
  policy_qa_security.jsonl     rows= 5  faithfulness=0.93  answer_relevance=0.62  context_precision=0.23  citation_recall=1.00
  policy_qa_negative.jsonl     rows= 4  faithfulness=0.97  answer_relevance=0.15  context_precision=0.00  citation_recall=0.00
  OVERALL                      rows=14  faithfulness=0.95  answer_relevance=0.42  context_precision=0.19  citation_recall=0.64

======================================================================
SMOKE OK - ran fully offline (no API keys, no downloads)
======================================================================
```

Tests:

```bash
pytest -q     # 33 passed
```

To use the stronger cloud path, set `OPENAI_API_KEY` (embeddings + generation switch
to OpenAI automatically). The offline backends can also be forced with
`EDSR_EMBED_BACKEND=local` and `EDSR_LLM_BACKEND=local`.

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
