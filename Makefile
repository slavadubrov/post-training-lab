.PHONY: setup format lint types scan scan-advice scan-security test check

SKYLOS = SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . --exclude .skylos/cache --no-upload --no-clipboard

setup:
	uv sync --locked

format:
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types:
	uv run --locked pyrefly check

scan: scan-advice scan-security

scan-advice:
	$(SKYLOS) --quality --format pretty

scan-security:
	$(SKYLOS) --danger --secrets --ai-defects --sca --gate --format pretty

test:
	uv run --locked python -m unittest discover -s tests

check:
	@$(MAKE) -k lint types test scan
