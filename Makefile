.PHONY: install test format lint clean notebook help

# Default target
.DEFAULT_GOAL := help

# Variables
PYTHON := poetry run python
PYTEST := poetry run pytest
BLACK := poetry run black
ISORT := poetry run isort
FLAKE8 := poetry run flake8
MYPY := poetry run mypy

help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install dependencies with Poetry
	poetry install

install-dev: ## Install with dev dependencies
	poetry install --with dev,docs

test: ## Run tests
	$(PYTEST) -v

test-cov: ## Run tests with coverage
	$(PYTEST) --cov=lgd_modeling --cov-report=term-missing --cov-report=html

test-watch: ## Run tests in watch mode
	$(PYTEST) -f

format: ## Format code with black and isort
	$(BLACK) lgd_modeling tests
	$(ISORT) lgd_modeling tests
	@echo "✓ Code formatted"

lint: ## Run linters (flake8, mypy)
	$(FLAKE8) lgd_modeling
	$(MYPY) lgd_modeling
	@echo "✓ Linting complete"

check: format lint test ## Run format, lint, and tests

clean: ## Clean cache and build artifacts
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name "htmlcov" -exec rm -rf {} +
	find . -type f -name ".coverage" -delete
	rm -rf build dist
	@echo "✓ Cleaned"

notebook: ## Launch Jupyter notebook
	poetry run jupyter notebook notebooks/LGD_Stage3_Modeling.ipynb

lab: ## Launch JupyterLab
	poetry run jupyter lab

build: ## Build package
	poetry build

publish: ## Publish to PyPI (requires credentials)
	poetry publish --build

shell: ## Open Poetry shell
	poetry shell

update: ## Update dependencies
	poetry update

lock: ## Update lock file
	poetry lock

info: ## Show project info
	poetry show --tree

version: ## Show version
	@poetry version

bump-patch: ## Bump patch version (0.1.0 -> 0.1.1)
	poetry version patch

bump-minor: ## Bump minor version (0.1.0 -> 0.2.0)
	poetry version minor

bump-major: ## Bump major version (0.1.0 -> 1.0.0)
	poetry version major
