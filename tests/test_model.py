import numpy as np

from intent_router.evaluate import load_data, video_bootstrap
from intent_router.model import CUES, LABELS, cue_flags, rules
from intent_router.router import choose


def test_data_files_are_valid():
    texts, labels, groups, is_vmme = load_data()
    assert is_vmme.sum() == 270 and len(set(groups[is_vmme])) == 90  # the full 10% Video-MME sample
    assert set(labels) == set(LABELS)
    assert set(labels[is_vmme]) == set(labels[~is_vmme]) == set(LABELS)
    assert len(set(texts[i] for i in np.where(~is_vmme)[0])) == (~is_vmme).sum()  # no duplicate queries


def test_cue_flags():
    names = list(CUES)
    flags = dict(zip(names, cue_flags(["Which of these is NOT shown in the video at 2:15?"])[0]))
    assert flags["not"] == 1 and flags["time"] == 1 and flags["order"] == 0


def test_keyword_rules():
    assert rules("What is the main idea of the video?") == "video"
    assert rules("Which ingredient is not used?") == "video"
    assert rules("Put the events in chronological order") == "video"
    assert rules("What color is his coat?") == "frame"
    assert rules("What happens after the goal?") == "clip"
    assert rules("hello") == "clip"  # nothing matches -> most common type


def test_backup_rule():
    classes = ["clip", "frame", "video"]
    assert choose(np.array([0.9, 0.05, 0.05]), classes, 0.8) == ["clip"]
    assert choose(np.array([0.2, 0.5, 0.3]), classes, 0.8) == ["frame", "video"]
    assert choose(np.array([0.2, 0.5, 0.3]), classes, 0.0) == ["frame"]


def test_video_bootstrap_range():
    rng = np.random.default_rng(0)
    values = rng.random(300) < 0.7
    groups = np.repeat(np.arange(100), 3)
    lo, hi = video_bootstrap(values.astype(float), groups)
    assert lo < values.mean() < hi and hi - lo < 0.2
