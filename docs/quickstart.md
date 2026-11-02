# Quickstart

```python
import fraudlab

events = fraudlab.make("cnp_card_testing", seed=0, n_events=100_000)
print(events.shape)
```

Scenario names are listed on the [Scenarios](scenarios.md) page. The same seed always returns the same data.

## Install for development

```bash
pip install -e '.[dev,ml,viz]'
pytest
```

Optional extras: `ml` (xgboost or lightgbm), `viz` (matplotlib), `dev` (pytest, ruff, mkdocs-material, notebook tools).
