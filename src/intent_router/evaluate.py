"""Compare candidate models on the Video-MME 10% sample, then train the chosen one and save it.

Every model is scored the same way: 5-fold cross-validation where all questions of a video stay in the
same fold, so a model is never tested on a video it has seen.
"""
from __future__ import annotations

import csv
import pickle
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from .model import LABELS, QueryClassifier, cue_flags, rules
from .router import BACKUP_BELOW, MODEL_PATH, ROOT, choose

RESULTS_PATH = ROOT / "docs" / "results.md"
CHOSEN = "Words + letters + cue flags"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"

# Pass criteria, from what a router in front of search needs.
MIN_HIT_RATE = 0.80  # right index searched for at least 80% of questions...
MAX_INDEXES = 1.5  # ...while searching at most 1.5 of the 3 indexes per query on average
MAX_P99_MS = 5.0  # adds under 5% to a ~100 ms search
MAX_SIZE_MB = 5.0


def load_data():
    """Hand-labeled Video-MME questions + hand-written search-style queries."""
    with open(ROOT / "data" / "videomme.csv", encoding="utf-8") as f:
        vm = list(csv.DictReader(f))
    with open(ROOT / "data" / "search_queries.csv", encoding="utf-8") as f:
        sq = list(csv.DictReader(f))
    texts = [r["question"] for r in vm] + [r["query"] for r in sq]
    labels = np.array([r["label"] for r in vm + sq])
    groups = np.array([r["video_id"] for r in vm] + [f"query{i}" for i in range(len(sq))])
    is_vmme = np.arange(len(texts)) < len(vm)
    return texts, labels, groups, is_vmme


def video_bootstrap(values, groups, n: int = 2000, seed: int = 0) -> np.ndarray:
    """95% range of the mean, resampling whole videos: the 3 questions of one video are not independent."""
    rng = np.random.default_rng(seed)
    _, gi = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(gi, weights=values), np.bincount(gi)
    draws = rng.integers(0, len(counts), (n, len(counts)))
    return np.percentile(sums[draws].sum(1) / counts[draws].sum(1), [2.5, 97.5])


def latency_ms(predict, texts, n: int = 300) -> tuple[float, float]:
    """p50 and p99 time to route ONE query."""
    for t in texts[:20]:  # warm up
        predict([t])
    times = []
    for t in texts[:n]:
        start = time.perf_counter()
        predict([t])
        times.append(time.perf_counter() - start)
    return tuple(np.percentile(times, [50, 99]) * 1000)


def candidates(with_encoder: bool):
    """(name, model, size_mb or None to measure). model=None means keyword rules."""
    yield "Keyword rules (no training)", None, 0.002
    yield "Words only", QueryClassifier(letters=False, cues=False), None
    yield CHOSEN, QueryClassifier(), None
    if not with_encoder:
        return
    try:
        from sentence_transformers import SentenceTransformer

        enc = SentenceTransformer(ENCODER, device="cpu")
    except Exception as e:  # optional: needs `pip install sentence-transformers` and a download
        print(f"skipping sentence-encoder comparison ({type(e).__name__})")
        return
    encode = FunctionTransformer(lambda texts: enc.encode(list(texts), normalize_embeddings=True))
    features = FeatureUnion([("encoder", encode), ("cues", FunctionTransformer(cue_flags))])
    clf = LogisticRegression(C=10.0, max_iter=3000, class_weight="balanced")
    size = sum(p.numel() for p in enc.parameters()) * 4 / 1e6
    yield "MiniLM sentence encoder + cue flags", Pipeline([("features", features), ("clf", clf)]), size


def run(results_path=RESULTS_PATH, model_path=MODEL_PATH, with_encoder: bool = True) -> dict:
    texts, y, groups, vm = load_data()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    res = {}
    for name, model, size in candidates(with_encoder):
        print(f"scoring: {name}")
        if model is None:
            pred = np.array([rules(t) for t in texts])
            sets = [[p] for p in pred]
            p50, p99 = latency_ms(lambda q: rules(q[0]), texts)
        else:
            classes = np.unique(y)  # cross_val_predict orders columns like this
            P = cross_val_predict(model, texts, y, groups=groups, cv=cv, method="predict_proba")
            pred = classes[P.argmax(1)]
            sets = [choose(p, classes) for p in P]
            model.fit(texts, y)
            p50, p99 = latency_ms(model.predict_proba, texts)
            size = size or len(pickle.dumps(model)) / 1e6
        res[name] = {
            "model": model, "pred": pred, "P": None if model is None else P, "correct": (pred == y).astype(float),
            "hit": np.array([t in s for t, s in zip(y, sets)], dtype=float), "n_idx": np.array([len(s) for s in sets]),
            "p50": p50, "p99": p99, "size": size,
        }

    best = res[CHOSEN]
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["model"], model_path)

    start = time.perf_counter()
    batch = (texts * 30)[:10000]
    best["model"].predict_proba(batch)
    qps = len(batch) / (time.perf_counter() - start)

    md = report(res, y, groups, vm, qps)
    Path(results_path).parent.mkdir(parents=True, exist_ok=True)
    Path(results_path).write_text(md, encoding="utf-8")
    print(md)
    print(f"saved model -> {model_path}\nsaved results -> {results_path}")
    return res


def report(res, y, groups, vm, qps) -> str:
    g, yv = groups[vm], y[vm]
    best = res[CHOSEN]
    L = ["# Results", "",
         f"Data: {vm.sum()} Video-MME questions from {len(set(g))} videos (the 10% sample), labeled by hand, "
         f"plus {(~vm).sum()} hand-written search-style queries. 5-fold cross-validation, split by video.",
         "Accuracy, F1 and \"right index searched\" are on the Video-MME questions. Speed is for one query on one "
         "CPU process. 95% ranges come from resampling whole videos 2000 times.", "",
         "## Accuracy vs speed vs size", "",
         "| model | accuracy [95% range] | macro-F1 | search-style accuracy | right index searched | indexes per query "
         "| p50 ms | p99 ms | size MB |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        lo, hi = video_bootstrap(r["correct"][vm], g)
        f1 = f1_score(yv, r["pred"][vm], average="macro")
        L.append(f"| {name} | {r['correct'][vm].mean():.1%} [{lo:.1%}, {hi:.1%}] | {f1:.3f} | "
                 f"{r['correct'][~vm].mean():.1%} | {r['hit'][vm].mean():.1%} | {r['n_idx'][vm].mean():.2f} | "
                 f"{r['p50']:.2f} | {r['p99']:.2f} | {r['size']:.3f} |")

    L += ["", f"## Is the difference real? (other model minus {CHOSEN}, same questions)", "",
          "| model | accuracy difference [95% range] |", "|---|---|"]
    for name, r in res.items():
        if name != CHOSEN:
            d = r["correct"][vm] - best["correct"][vm]
            lo, hi = video_bootstrap(d, g)
            L.append(f"| {name} | {d.mean():+.1%} [{lo:+.1%}, {hi:+.1%}] |")
    L += ["", "If the range crosses 0, the data cannot tell the two models apart."]

    L += ["", f"## Backup rule for {CHOSEN}", "",
          "When the top class is below the threshold, the router also searches the second most likely index.", "",
          "| threshold | right index searched | indexes per query |", "|---|---|---|"]
    classes = np.unique(y)
    for t in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]:
        sets = [choose(p, classes, t) for p in best["P"][vm]]
        hit = np.mean([a in s for a, s in zip(yv, sets)])
        mark = " (used)" if t == BACKUP_BELOW else ""
        L.append(f"| {t:.1f}{mark} | {hit:.1%} | {np.mean([len(s) for s in sets]):.2f} |")

    cm = confusion_matrix(yv, best["pred"][vm], labels=LABELS)
    L += ["", f"## Where {CHOSEN} goes wrong (Video-MME, rows = true type)", "",
          "| true \\ predicted | " + " | ".join(LABELS) + " | correct |", "|---|---|---|---|---|"]
    for lab, row in zip(LABELS, cm):
        L.append(f"| {lab} | " + " | ".join(str(v) for v in row) + f" | {row[LABELS.index(lab)] / row.sum():.0%} |")

    acc = best["correct"][vm].mean()
    most_common = max((yv == c).mean() for c in LABELS)
    checks = [
        (f"more accurate than always guessing the most common type ({most_common:.1%})", acc > most_common),
        ("more accurate than keyword rules", acc > res["Keyword rules (no training)"]["correct"][vm].mean()),
        (f"right index searched >= {MIN_HIT_RATE:.0%}", best["hit"][vm].mean() >= MIN_HIT_RATE),
        (f"indexes per query <= {MAX_INDEXES}", best["n_idx"][vm].mean() <= MAX_INDEXES),
        (f"p99 latency <= {MAX_P99_MS} ms", best["p99"] <= MAX_P99_MS),
        (f"model size <= {MAX_SIZE_MB} MB", best["size"] <= MAX_SIZE_MB),
    ]
    big = [n for n in res if n.startswith("MiniLM")]
    if big:
        lo, hi = video_bootstrap(res[big[0]]["correct"][vm] - best["correct"][vm], g)
        checks.append(("not clearly less accurate than the sentence-encoder model (difference range includes 0)",
                       lo <= 0))
    L += ["", f"## Pass criteria for {CHOSEN}", ""]
    L += [f"- {'PASS' if ok else 'FAIL'}: {c}" for c, ok in checks]
    L += ["", f"Throughput: {qps:,.0f} queries/second in batches on one CPU process.", ""]
    return "\n".join(L)
