"""Audit the held-out split and recompute all scores without downloading models."""

import csv, sys
from pathlib import Path
from collections import Counter
from statistics import mean

root = Path(sys.argv[1] if len(sys.argv) > 1 else "run")


def read(name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))


m = read("manifest.csv")
hist = read("learning.csv")
pred = read("predictions.csv")
assert len(m) == len({r["file"] for r in m}) == len({r["sha256"] for r in m}) == 3000
assert Counter(r["split"] for r in m) == dict(train=1500, val=500, test=1000)
assert (
    len({(r["speaker"], r["split"]) for r in m}) == len({r["speaker"] for r in m}) == 6
)
assert set(Counter((r["speaker"], r["label"]) for r in m).values()) == {50}
test = {r["file"]: r for r in m if r["split"] == "test"}
assert len(hist) == 36 and len(pred) == 6000


def acc(rr):
    return round(100 * mean(r["truth"] == r["prediction"] for r in rr), 3)


rows = []
for seed in ["17", "29", "41"]:
    for mode in ["frozen", "tuned"]:

        def pick(rr):
            return [r for r in rr if (r["seed"], r["mode"]) == (seed, mode)]

        h = pick(hist)
        p = pick(pred)
        assert len(h) == 6 and set(int(r["epoch"]) for r in h) == set(range(1, 7))
        best = min(h, key=lambda r: float(r["val_loss"]))["epoch"]
        assert len(p) == 1000 and {r["file"] for r in p} == set(test)
        for r in p:
            truth = test[r["file"]]
            assert (r["speaker"], r["truth"], r["epoch"]) == (
                truth["speaker"],
                truth["label"],
                best,
            )
            assert 0 <= int(r["prediction"]) < 10
        rows.append(
            [
                seed,
                mode,
                best,
                acc(p),
                *[
                    acc([r for r in p if r["speaker"] == s])
                    for s in ("theo", "yweweler")
                ],
            ]
        )
        print(*rows[-1])
with (root / "scores.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seed", "mode", "best_epoch", "test_pct", "theo_pct", "yweweler_pct"])
    w.writerows(rows)
with (root / "confusions.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mode", "truth", "prediction", "count_across_three_seeds"])
    w.writerows(
        [*k, v]
        for k, v in sorted(
            Counter((r["mode"], r["truth"], r["prediction"]) for r in pred).items()
        )
    )
