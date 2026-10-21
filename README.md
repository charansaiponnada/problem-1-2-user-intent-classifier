# Video Query Router (Problem 1.2: User Intent Classifier)

Reads a user's question about a video library and decides where to search: the **whole video**, a **clip**, or a
single **frame**. Small (0.43 MB), fast (about 2 ms per query on a CPU), no GPU.

- **Write-up (2 pages):** [docs/summary.pdf](docs/summary.pdf)
- **All numbers:** [docs/results.md](docs/results.md) (written by `python src/main.py train`)
- **Diagrams (draw.io):** [docs/diagrams/](docs/diagrams/)
- **Model on Hugging Face:** [Charansaiponnada/video-query-router](https://huggingface.co/Charansaiponnada/video-query-router) (model file, card, and the small loader package)

![How a query is routed](docs/diagrams/routing.png)

## Run

These are the same commands as [run.yaml](run.yaml). CPU only, no downloads, about 10 seconds.

```bash
pip install -r requirements.txt
python src/main.py train      # compare models on Video-MME, save the chosen one, write docs/results.md
python src/main.py route "Summarize this video" "What is written on the scoreboard at 2:15?"
python -m pytest -q           # 9 tests
```

```json
{"query": "Summarize this video", "type": "video", "confidence": 0.998, "search": ["video_index"]}
{"query": "What is written on the scoreboard at 2:15?", "type": "frame", "confidence": 0.999, "search": ["frame_index"]}
```

HTTP API:

```bash
python src/main.py serve --port 8000
curl -s localhost:8000/route -H "content-type: application/json" -d '{"queries": ["what is the man eating"]}'
# or: docker build -t router . && docker run -p 8000:8000 router
```

The size/speed comparison against a sentence-encoder model runs only if you also `pip install sentence-transformers`.

## Results (Video-MME 10% sample, 5-fold cross-validation split by video)

| Model | Accuracy [95% range] | Right index searched | Indexes / query | p50 ms | Size |
|---|---|---|---|---|---|
| Keyword rules only | 66.7% [61.1, 71.9] | 66.7% | 1.00 | 0.06 | ~0 |
| **Words + letters + cue flags (chosen)** | **70.0% [64.8, 75.6]** | **83.0%** | **1.46** | **1.9** | **0.43 MB** |
| MiniLM sentence encoder + cue flags | 72.6% [67.8, 77.8] | 84.1% | 1.42 | 13.7 | 91 MB |

The big model's +2.6 points has a range of [−2.6, +8.1], so the data cannot show it is really better, and it is
7× slower and 200× bigger. The chosen model passes every criterion in [docs/results.md](docs/results.md).

## Layout

```
data/videomme.csv              270 Video-MME questions with my labels (video / clip / frame)
data/search_queries.csv        120 hand-written search-style queries
src/main.py                    command line: train / route / serve
src/intent_router/model.py     features (words, letter chunks, cue flags) + classifier + keyword-rules baseline
src/intent_router/evaluate.py  cross-validation, metrics, speed, size, writes docs/results.md
src/intent_router/router.py    query -> index(es), with the backup rule
src/intent_router/serve.py     HTTP API (FastAPI)
tests/                         unit + end-to-end tests
docs/                          write-up (PDF + HTML source), results, draw.io diagrams, model card
```
