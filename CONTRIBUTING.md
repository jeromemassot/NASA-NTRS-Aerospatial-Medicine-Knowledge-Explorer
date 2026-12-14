# Contributing to Spatial Medicine

Thank you for your interest in contributing to Spatial Medicine!

## Development Setup

### Prerequisites
- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)**

### Install Dependencies
```powershell
uv sync --locked
```

If you plan to run the browser UI tests, also install Playwright's Chromium browser:
```powershell
uv run playwright install chromium
```

---

## Code Quality & Testing

All pull requests and pushed commits are checked by [`.github/workflows/ci.yml`](.github/workflows/ci.yml). Before submitting a PR, please run the following checks locally:

### 1. Linting (`ruff`)
```powershell
uv run ruff check Tools "Explorer UI" Tests
```

### 2. Type Checking (`mypy`)
```powershell
uv run mypy Tools "Explorer UI"
```

### 3. Unit & Server Tests (`pytest`)
```powershell
uv run pytest -m "not ui" --cov --cov-report=term-missing
```

### 4. Browser UI Tests (`playwright`)
```powershell
uv run pytest -m ui
```

---

## Contribution Guidelines

- **Keep changes focused:** Add or update tests in `Tests/` for any new behavior or bug fix.
- **Type annotations:** Add PEP 484 type hints to new or modified Python functions in `Tools/` and `Explorer UI/`.
- **Do not commit secrets or runtime artifacts:** `.env`, `*.db`, `*.part`, `*.tmp`, and `parsing-errors.log` are ignored by `.gitignore`.
- **License:** By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
