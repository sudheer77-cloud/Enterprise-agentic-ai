.PHONY: install test run mlflow

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

run:
	streamlit run src/app.py

mlflow:
	mlflow ui --port 5000
