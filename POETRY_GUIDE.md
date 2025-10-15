# LGD Modeling - Poetry Project

## Poetry Commands Quick Reference

### Installation
```bash
poetry install              # Install dependencies
poetry install --with dev   # Include dev dependencies
poetry shell               # Activate virtual environment
```

### Dependency Management
```bash
poetry add pandas          # Add new dependency
poetry add --group dev pytest  # Add dev dependency
poetry remove packagename  # Remove dependency
poetry update             # Update all dependencies
poetry show               # List installed packages
poetry show --tree        # Show dependency tree
```

### Running Commands
```bash
poetry run python script.py    # Run Python script
poetry run jupyter notebook    # Launch Jupyter
poetry run pytest             # Run tests
```

### Building and Publishing
```bash
poetry build              # Build package
poetry publish            # Publish to PyPI
poetry version patch      # Bump version (0.1.0 -> 0.1.1)
```

### Using Make Commands

We've included a Makefile for convenience:

```bash
make help          # Show all available commands
make install       # Install dependencies
make test          # Run tests
make test-cov      # Run tests with coverage
make format        # Format code (black + isort)
make lint          # Run linters
make check         # Format + lint + test
make clean         # Clean cache files
make notebook      # Launch Jupyter notebook
make build         # Build package
```

## Virtual Environment

Poetry creates and manages a virtual environment automatically:

```bash
# Activate (method 1)
poetry shell

# Activate (method 2)
source $(poetry env info --path)/bin/activate

# Deactivate
deactivate  # or exit from poetry shell

# Show venv path
poetry env info --path

# Remove venv
poetry env remove python
```

## Project Structure with Poetry

```
lgd-modeling/
├── lgd_modeling/           # Source code (package)
├── tests/                  # Test files
├── notebooks/              # Jupyter notebooks
├── docs/                   # Documentation
├── pyproject.toml          # Poetry config & dependencies
├── poetry.lock             # Locked dependency versions
├── Makefile               # Convenience commands
├── README.md
├── LICENSE
└── .gitignore
```

## Development Workflow

1. **Setup:**
   ```bash
   poetry install --with dev
   poetry shell
   ```

2. **Make changes** to code in `lgd_modeling/`

3. **Test:**
   ```bash
   make test
   ```

4. **Format & lint:**
   ```bash
   make format
   make lint
   ```

5. **Commit changes**

6. **Bump version:**
   ```bash
   poetry version patch  # or minor/major
   ```

7. **Build & publish:**
   ```bash
   make build
   poetry publish  # requires PyPI credentials
   ```

## Configuration Files

### pyproject.toml
Contains all project metadata, dependencies, and tool configurations:
- Dependencies (main & dev groups)
- Build system configuration
- Tool settings (black, isort, pytest, mypy)

### poetry.lock
Auto-generated file tracking exact dependency versions.
**Commit this file** to ensure reproducible environments.

## Adding New Dependencies

### Runtime dependency:
```bash
poetry add pandas
```

### Development dependency:
```bash
poetry add --group dev pytest
```

### Documentation dependency:
```bash
poetry add --group docs sphinx
```

### With version constraints:
```bash
poetry add "numpy>=1.21,<2.0"
poetry add pandas@^1.3.0
```

## Testing

```bash
# Run all tests
poetry run pytest

# Run with coverage
poetry run pytest --cov=lgd_modeling

# Run specific test
poetry run pytest tests/test_modeling.py

# Run tests matching pattern
poetry run pytest -k "test_tobit"
```

## Code Quality

### Black (formatter):
```bash
poetry run black lgd_modeling tests
```

### isort (import sorting):
```bash
poetry run isort lgd_modeling tests
```

### flake8 (linter):
```bash
poetry run flake8 lgd_modeling
```

### mypy (type checker):
```bash
poetry run mypy lgd_modeling
```

Or use the Makefile:
```bash
make format  # black + isort
make lint    # flake8 + mypy
make check   # format + lint + test
```

## Benefits of Poetry

✅ **Dependency Resolution**: Smart resolver prevents conflicts
✅ **Lock File**: Reproducible environments across machines
✅ **Virtual Env Management**: Automatic creation and activation
✅ **Build & Publish**: Simple packaging and PyPI publishing
✅ **Dev Dependencies**: Separate dev tools from runtime deps
✅ **Cleaner Config**: Single pyproject.toml instead of multiple files
✅ **Modern Python**: Uses PEP 518 standards

## Troubleshooting

### Clear cache:
```bash
poetry cache clear pypi --all
```

### Reinstall everything:
```bash
poetry env remove python
poetry install
```

### Update lock file:
```bash
poetry lock --no-update
```

### Check for issues:
```bash
poetry check
```

## Resources

- [Poetry Documentation](https://python-poetry.org/docs/)
- [PyPI Publishing Guide](https://python-poetry.org/docs/repositories/)
- [Dependency Specification](https://python-poetry.org/docs/dependency-specification/)
