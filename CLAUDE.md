# CLAUDE.md

Guidance for Claude Code in this repository. Read `README.md` before starting a task.

## Project

Python ML project on computer vision.

- Package: `src/computer_vision/` · tasks: `tasks/` (invoke) · tests: `tests/` (pytest).
- Python `~3.11`, Poetry 1.8, virtual environment in `.venv` (`source .venv/bin/activate`).
- Data (`data/`) and API docs (`docs/api/`) are generated and not versioned.

## Working with the user

- The user writes in Spanish: answer in Spanish.
- When the user says "solo responde", "responde sin hacer nada" or similar, answer the
  question only: do not edit files or run changes.
- Commit, push and create tags only when the user asks.

## Code conventions

- Everything in the code and the README is in **English**.
- Type hints everywhere (mypy `strict`), Google-style docstrings (`Args:`, `Returns:`,
  `Raises:`) and comments explaining the *why*. Match the style of the surrounding code.
- Models follow the **scikit-learn estimator API** (`fit`, `predict`, `predict_proba`).
- Paths come from `computer_vision.config` (never hard-coded).
- New submodules of packages with `__all__` must be added to it so pdoc documents them.

## Commands

```bash
invoke dev.all              # format, lint, mypy, pytest, API docs: run before committing
```

Tests must not need network access (mock downloads, use small synthetic data).

## Releasing

1. Bump the version in `pyproject.toml` and `src/computer_vision/__init__.py`.
2. Add a row to **Releases** in the README.
3. `invoke dev.all`, commit with a Conventional Commits message, annotated tag `vX.Y.Z`.

## Gotchas

- The shell is bash 3.2: keep commands simple.
- Poetry 1.8.3 needs `pkginfo>=1.12,<2` in its own environment to read recent packages.
