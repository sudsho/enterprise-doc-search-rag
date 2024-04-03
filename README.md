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

