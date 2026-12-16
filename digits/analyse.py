import csv, collections, statistics
from pathlib import Path


def read(name):
    with open("run/" + name + ".csv") as f:
        return list(csv.DictReader(f))


scores = read("scores")
for m in ("frozen", "tuned"):
    print(
        m,
        [
            statistics.mean(float(x[col]) for x in scores if x["mode"] == m)
            for col in ["test_pct", "theo_pct", "yweweler_pct"]
        ],
    )
    print(
        "losses",
        [
            round(
                statistics.mean(
                    float(r["val_loss"])
                    for r in read("learning")
                    if r["mode"] == m and int(r["epoch"]) == i
                ),
                3,
            )
            for i in range(1, 7)
        ],
    )
    p = collections.Counter(
        (r["truth"], r["prediction"])
        for r in read("predictions")
        if r["mode"] == m and r["truth"] != r["prediction"]
    )
    print(p.most_common(5))
