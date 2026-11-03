.PHONY: check lint test fmt

check: lint test

lint:
	ruff check .
	ruff format --check .

test:
	pytest -q

fmt:
	ruff check --fix .
	ruff format .
