## Summary

Describe the change and why it helps RAG evaluation workflows.

## Test plan

- [ ] `ruff check src tests` and `ruff format --check src tests`
- [ ] `mypy src/ragscore`
- [ ] `pytest -v --cov=ragscore --cov-fail-under=80`
- [ ] `bash scripts/smoke_readme_quickstart.sh` (if CLI or install path changed)

## Offline mode

- [ ] CI passes without API keys or network calls to LLM endpoints