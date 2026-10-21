"""Query in, index(es) to search out."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "artifacts" / "model.joblib"
BACKUP_BELOW = 0.8  # if the model is less sure than this, also search the second most likely index

# Each class gets its own index. Every index covers the whole library, so "which videos are about
# cooking" is simply a video query.
INDEXES = {
    "video": "video_index",  # one entry per video: summary, title, transcript summary
    "clip": "clip_index",  # 10-30 s segments: captions + transcript, with start/end times
    "frame": "frame_index",  # key frames: image vectors + on-screen text
}


def choose(probs, classes, backup_below: float = BACKUP_BELOW) -> list[str]:
    """Most likely class, plus the runner-up when the model is unsure."""
    order = np.argsort(probs)[::-1]
    picked = [classes[order[0]]]
    if probs[order[0]] < backup_below:
        picked.append(classes[order[1]])
    return picked


class Router:
    def __init__(self, model_path: str | Path = MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} not found. Run `python src/main.py train` first.")
        self.model = joblib.load(model_path)
        self.classes = [str(c) for c in self.model.classes_]

    def route(self, queries: list[str]) -> list[dict]:
        out = []
        for q, p in zip(queries, self.model.predict_proba(queries)):
            picked = choose(p, self.classes)
            out.append({"query": q, "type": picked[0], "confidence": round(float(p.max()), 3),
                        "search": [INDEXES[c] for c in picked]})
        return out
