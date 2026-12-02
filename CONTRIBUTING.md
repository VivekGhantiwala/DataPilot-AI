# Contributing

Thanks for taking the time to contribute.

This project follows a [Code of Conduct](CODE_OF_CONDUCT.md). By taking part, you agree to uphold it.

## Getting started

You need Python 3.9 or newer, Git, and a GitHub account.

1. Fork the repository on GitHub.
2. Clone your fork:

   ```bash
   git clone https://github.com/<your-username>/DataPilot-AI.git
   cd DataPilot-AI
   ```

3. Add the upstream remote:

   ```bash
   git remote add upstream https://github.com/VivekGhantiwala/DataPilot-AI.git
   ```

## Ways to contribute

### Reporting a bug

Search the existing issues first. If the bug is new, open one and include:

- A title that names the problem.
- The exact steps to reproduce it.
- What you expected and what happened instead.
- Your environment: operating system, Python version, and package versions.
- A screenshot or traceback if it helps.

### Suggesting a feature

Open an issue that describes the change, why it is useful, and any alternatives you considered.

### Your first code change

Issues labeled `good first issue`, `help wanted`, or `documentation` are a good place to start.

## Development setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install -e ".[dev]"
```

Run the tests and the linters before you open a pull request:

```bash
pytest tests/ -v
flake8 src/
black src/ --check
isort src/ --check-only
```

## Style

The project follows PEP 8 with these adjustments:

- Line length is 120 characters, set in `pyproject.toml`.
- Use double quotes for strings.
- Add type hints to function arguments and return values.
- Write docstrings for public modules, functions, classes, and methods.

Formatting and lint checks:

```bash
black src/ tests/
isort src/ tests/
flake8 src/ tests/
```

### Docstrings

Use Google-style docstrings:

```python
def function_name(param1: str, param2: int = 10) -> bool:
    """Summarize the function in one line.

    Longer description if it is needed.

    Args:
        param1: What param1 is.
        param2: What param2 is. Defaults to 10.

    Returns:
        What the return value means.

    Raises:
        ValueError: When param1 is empty.
    """
    pass
```

If you change behaviour, update the README to match.

## Commit messages

Commits follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <subject>

<body>
```

Common types:

- `feat`: a new feature
- `fix`: a bug fix
- `docs`: documentation only
- `style`: formatting with no change in meaning
- `refactor`: a change that neither fixes a bug nor adds a feature
- `perf`: a performance improvement
- `test`: adding or correcting tests
- `chore`: build or tooling work

For example:

```
feat(automl): add support for CatBoost classifier

fix(preprocessing): handle an edge case in outlier detection
```

## Pull requests

1. Create a branch off `main`:

   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes and commit them.
3. Rebase on upstream before you push:

   ```bash
   git fetch upstream
   git rebase upstream/main
   git push origin feature/your-feature-name
   ```

4. Open the pull request on GitHub.

### Checklist

- [ ] The code follows the style guide.
- [ ] You have read your own diff.
- [ ] Complex areas are commented.
- [ ] Documentation is updated.
- [ ] No new warnings are introduced.
- [ ] New behaviour has tests.
- [ ] `pytest tests/ -v` passes.
- [ ] `flake8 src/` passes.

A maintainer will review the pull request, ask for changes if needed, and merge it once it is ready.
