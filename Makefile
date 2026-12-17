export PYTHONPATH := src

.PHONY: train drift test serve lint

train:
	python -m churn.train

drift:
	python -m churn.monitor

test:
	python -m pytest -q

serve:
	uvicorn churn.api:app --reload

lint:
	ruff check .
