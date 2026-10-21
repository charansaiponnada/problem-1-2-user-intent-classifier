# Results

Data: 270 Video-MME questions from 90 videos (the 10% sample), labeled by hand, plus 120 hand-written search-style queries. 5-fold cross-validation, split by video.
Accuracy, F1 and "right index searched" are on the Video-MME questions. Speed is for one query on one CPU process. 95% ranges come from resampling whole videos 2000 times.

## Accuracy vs speed vs size

| model | accuracy [95% range] | macro-F1 | search-style accuracy | right index searched | indexes per query | p50 ms | p99 ms | size MB |
|---|---|---|---|---|---|---|---|---|
| Keyword rules (no training) | 66.7% [61.1%, 71.9%] | 0.652 | 79.2% | 66.7% | 1.00 | 0.06 | 0.31 | 0.002 |
| Words only | 65.6% [60.0%, 70.7%] | 0.649 | 76.7% | 87.8% | 1.74 | 0.56 | 1.31 | 0.165 |
| Words + letters + cue flags | 70.0% [64.8%, 75.6%] | 0.693 | 89.2% | 83.0% | 1.46 | 1.93 | 4.04 | 0.434 |
| MiniLM sentence encoder + cue flags | 72.6% [67.8%, 77.8%] | 0.721 | 91.7% | 84.1% | 1.42 | 13.69 | 26.62 | 90.853 |

## Is the difference real? (other model minus Words + letters + cue flags, same questions)

| model | accuracy difference [95% range] |
|---|---|
| Keyword rules (no training) | -3.3% [-9.3%, +2.6%] |
| Words only | -4.4% [-9.3%, +0.7%] |
| MiniLM sentence encoder + cue flags | +2.6% [-2.6%, +8.1%] |

If the range crosses 0, the data cannot tell the two models apart.

## Backup rule for Words + letters + cue flags

When the top class is below the threshold, the router also searches the second most likely index.

| threshold | right index searched | indexes per query |
|---|---|---|
| 0.0 | 70.0% | 1.00 |
| 0.5 | 74.8% | 1.16 |
| 0.6 | 77.8% | 1.27 |
| 0.7 | 80.0% | 1.40 |
| 0.8 (used) | 83.0% | 1.46 |
| 0.9 | 84.4% | 1.53 |

## Where Words + letters + cue flags goes wrong (Video-MME, rows = true type)

| true \ predicted | video | clip | frame | correct |
|---|---|---|---|---|
| video | 75 | 12 | 6 | 81% |
| clip | 22 | 73 | 14 | 67% |
| frame | 9 | 18 | 41 | 60% |

## Pass criteria for Words + letters + cue flags

- PASS: more accurate than always guessing the most common type (40.4%)
- PASS: more accurate than keyword rules
- PASS: right index searched >= 80%
- PASS: indexes per query <= 1.5
- PASS: p99 latency <= 5.0 ms
- PASS: model size <= 5.0 MB
- PASS: not clearly less accurate than the sentence-encoder model (difference range includes 0)

Throughput: 6,522 queries/second in batches on one CPU process.
