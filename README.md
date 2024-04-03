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
