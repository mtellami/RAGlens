.PHONY: install run web web-build debug clean lint lint-strict

install:
	uv sync

run:
	uv run python -m src $(ARGS)

web: web-build
	uv run python -m src serve $(ARGS)

web-build: web/frontend/node_modules/.package-lock.json
	npm --prefix web/frontend run build

web/frontend/node_modules/.package-lock.json: web/frontend/package.json web/frontend/package-lock.json
	npm --prefix web/frontend ci --include=dev --no-audit --no-fund

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find src web -type d -name __pycache__ -prune -exec rm -r {} +
	rm -rf .mypy_cache .pytest_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict --ignore-missing-imports
