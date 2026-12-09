.PHONY: install test eval ablation api ui docker
install:
	pip install -e ".[api,ui,dev]"
test:
	pytest -q
eval:
	python evals/run_evals.py --fail-under 0.9
ablation:
	python evals/run_evals.py --ablation
api:
	uvicorn agentforge.api:app --reload
ui:
	streamlit run app/streamlit_app.py
docker:
	docker compose up --build
