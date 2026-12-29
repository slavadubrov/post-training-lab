.DEFAULT_GOAL := help
.PHONY: help setup format lint types scan test check compare data

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-8s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked packages
	uv sync --locked

format: ## Sort the imports and format the code
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Check style and format
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Check the types
	uv run --locked pyrefly check

scan: ## Look for security problems, secrets and vulnerable packages
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . -a --gate --no-upload --no-clipboard --format concise

test: ## Run the tests; they need no model and no GPU
	uv run --locked python -m unittest discover -s tests

check: lint types scan test ## Run all four checks

RUNS = results/order_support/qwen3.5-4b
compare: ## Apply the acceptance rule to the saved final test, no model needed
	uv run --locked python -m posttrain compare --candidate $(RUNS)/test-60-rank-1 \
		--control $(RUNS)/test-control $(RUNS)/test-reasoning \
		--min-pass-rate 0.95 --min-gain 3 --no-critical

data: ## Build the training and test files of the order-support task again
	uv run --locked python -m tasks.order_support.build
