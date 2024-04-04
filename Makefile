.PHONY: install ingest api streamlit test eval clean

install:
	pip install -r requirements.txt

ingest:
	python -m src.ingest --src data/sample_policies --out data/index

api:
	uvicorn src.api.main:app --reload --port 8000

streamlit:
	streamlit run streamlit_app.py

test:
	pytest -q

eval:
	python -m src.eval --dataset evals/policy_qa_basic.jsonl

clean:
	rm -rf data/index __pycache__ .pytest_cache
