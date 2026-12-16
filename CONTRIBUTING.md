# Contributing

```bash
pip install -e ".[all]"
ruff format . && ruff check . && pytest
```

Keep changes leakage-safe: new features must use only information available at the bar close,
and new tests should show that. Cost and tax numbers need a source in the PR description.
