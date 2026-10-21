"""The classifier: word counts + letter chunks + hand-made cue flags -> logistic regression.

Everything here is plain scikit-learn. No GPU, no deep-learning framework, model file < 1 MB.
"""
from __future__ import annotations

import re

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

LABELS = ["video", "clip", "frame"]

# Cue words. Each group is a strong hint for one class. The model learns how much to trust each one.
CUES = {
    # about the video as a whole
    "whole": r"\b(main (?:topic|idea|theme|focus|message|plot|point)s?|primary (?:focus|purpose|message|topic)|"
             r"central theme|overall|summar\w*|recap|tl;?dr|theme|title|storyline|genre|mainly about|"
             r"(?:this|the) video (?:about|depict)|whole|entire|throughout|in total|at all|anywhere|"
             r"which videos|videos (?:about|with|where|filmed|that|feature))\b",
    # "which is NOT shown" means checking the whole video
    "not": r"\b(not|never|except|absent)\b|n't\b",
    # order of several events means looking across the whole video
    "order": r"\b(order|sequence|chronolog\w*|rank\w*|sorts?)\b",
    # something that happens over a few seconds or minutes
    "event": r"\b(after|before|during|while|when|moment|scene|part|segment|section|clip|happen\w*|beginning|"
             r"start\w*|end\w*|then|says?|said|explain\w*|talk\w*|discuss\w*|interview\w*|why|"
             r"how (?:do|does|did))\b",
    # something you can see in one picture
    "look": r"\b(colou?rs?|wear\w*|dress\w*|look like|shape|written|text|sign|logo|icon|brand|score\w*|screen|"
            r"displayed|caption|overlay|label|price|number on|jersey|screenshot|frame|picture|image|photo|"
            r"thumbnail|shot|slide|banner|clock|holding|printed)\b",
    # a timestamp like 2:15 points to one moment
    "time": r"\b\d{1,2}:\d{2}\b",
    "count": r"\bhow many\b",
}
_CUES = [re.compile(p, re.I) for p in CUES.values()]


def cue_flags(texts) -> np.ndarray:
    """One 0/1 column per cue group."""
    return np.array([[float(bool(rx.search(t))) for rx in _CUES] for t in texts])


def rules(text: str) -> str:
    """Baseline with no training: count cue groups per class, highest wins, 'clip' if nothing matches."""
    f = dict(zip(CUES, cue_flags([text])[0]))
    score = {"video": f["whole"] + f["not"] + f["order"], "frame": f["look"] + f["time"], "clip": f["event"]}
    return max(score, key=score.get) if max(score.values()) > 0 else "clip"


class QueryClassifier(ClassifierMixin, BaseEstimator):
    """Features side by side -> logistic regression.

    Same idea as sklearn's Pipeline + FeatureUnion, written out because FeatureUnion's per-call overhead
    (~0.8 ms) was larger than the actual work for a single query.
    """

    def __init__(self, letters: bool = True, cues: bool = True, C: float = 10.0):
        self.letters, self.cues, self.C = letters, cues, C

    def _features(self, texts):
        parts = [v.transform(texts) for v in self.vectorizers_]
        if self.cues:
            parts.append(csr_matrix(cue_flags(texts)))
        return hstack(parts, format="csr")

    def fit(self, texts, y):
        texts = list(texts)
        self.vectorizers_ = [TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)]
        if self.letters:  # letter chunks make it robust to typos and word forms ("colour", "wears")
            self.vectorizers_.append(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True))
        for v in self.vectorizers_:
            v.fit(texts)
        self.clf_ = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced")
        self.clf_.fit(self._features(texts), y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba(self, texts):
        return self.clf_.predict_proba(self._features(list(texts)))

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(1)]
