# Code

`main.py` is the entry point (`train`, `route`, `serve`). The package `intent_router/` has four modules:

| Module | Job |
|---|---|
| `model.py` | cue word lists, features, the classifier, and the keyword-rules baseline |
| `evaluate.py` | scores every candidate model, measures speed and size, saves the chosen model, writes `docs/results.md` |
| `router.py` | turns a query into the index(es) to search, with the backup rule |
| `serve.py` | HTTP API: `GET /health`, `POST /route` |
