.PHONY: install pipeline test dashboard api docker

install:
	pip install -e ".[dev]"

pipeline:
	python -m customer_intelligence.pipeline

test:
	pytest -q

dashboard:
	streamlit run app/streamlit_app.py

api:
	uvicorn customer_intelligence.api:app --reload --port 8000

docker:
	docker build -t ecommerce-customer-intelligence .
