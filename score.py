"""Recompute metrics from frozen transcripts. Python 3.12, standard library only."""

import csv, unicodedata as u, re, sys, statistics as st
from pathlib import Path


def rows(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(p, rr):
    with open(p, "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rr[0])
        w.writeheader()
        w.writerows(rr)


def tokens(s):
    s = u.normalize("NFC", s.casefold()).translate(
        str.maketrans("०१२३४५६७८९", "0123456789")
    )
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return "".join(c if u.category(c)[0] in "LMN" else " " for c in s).split()


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a):
        v = [i + 1]
        for j, y in enumerate(b):
            v.append(min(v[j] + 1, d[j + 1] + 1, d[j] + (x != y)))
        d = v
    return d[-1]


def amounts(t):
    s = " ".join(t)
    for number, variants in [
        (500, "five hundred|पाँच सौ|पांच सौ|पाचशे|पाच शे"),
        (1000, "one thousand|एक हजार|एक हज़ार"),
        (2000, "two thousand|दो हजार|दोन हजार|दो हज़ार"),
        (3000, "three thousand|तीन हजार|तीन हज़ार"),
        (5000, "five thousand|पाँच हजार|पांच हजार|पाच हजार|पाँच हज़ार"),
    ]:
        for phrase in variants.split("|"):
            s = re.sub(
                r"(?<!\S)" + u.normalize("NFC", phrase) + r"(?!\S)", str(number), s
            )
    return [int(x) for x in s.split() if x.isdecimal()]


def audit():
    scores = []
    ids = set()
    for p in sorted(Path("legacy").glob("*/*Results.csv")):
        if "Integration" in p.name:
            continue
        rr = rows(p)
        k = next(
            k
            for k in (
                "result",
                "action_result",
                "action_label_result",
                "exact_match",
                "exact_action_match",
                "verdict_match",
                "action_match",
            )
            if k in rr[0]
        )
        for r in rr:
            assert r["case_id"] not in ids
            ids.add(r["case_id"])
        scores.append(
            dict(
                study=p.parent.name,
                field=k,
                matched=sum(r[k] in ("PASS", "Yes") for r in rr),
                cases=len(rr),
            )
        )
        if "Improvement" in p.name:
            a, b, c = [
                {r["case_id"] for r in rr if r[key] == "Yes"}
                for key in (
                    "unsupported_completed_action_claim",
                    "revised_prompt_unsupported_completion",
                    "revised_prompt_unsupported_in_progress",
                )
            ]
            assert a == c and len(c) == 6 and not b
    assert len(ids) == 125
    save("legacy_summary.csv", scores)


def main(path):
    ref = rows("manifest.csv")
    assert len(ref) == 60 and len({r["id"] for r in ref}) == 60
    out = []
    stats = []
    for name in ["tiny", "base"]:
        pred = rows(path / (name + ".csv"))
        assert [r["id"] for r in ref] == [r["id"] for r in pred]
        for r, p in zip(ref, pred):
            a = tokens(r["reference"])
            b = tokens(p["transcript"])
            nums = amounts(b)
            assert amounts(a) == [int(r["budget"])]
            out.append(
                dict(
                    model=name,
                    **r,
                    transcript=p["transcript"],
                    words=len(a),
                    errors=edits(a, b),
                    numbers=str(nums),
                    hit=int(nums == [int(r["budget"])]),
                    pound_flag=int("£" in p["transcript"]),
                    ms=p["wall_ms"],
                )
            )
        for lang in ["all", "en", "hi", "mr"]:
            for cond in ["all", "clean", "noise"]:
                rr = [
                    r
                    for r in out
                    if r["model"] == name
                    and lang in ["all", r["language"]]
                    and cond in ["all", r["condition"]]
                ]
                stats.append(
                    dict(
                        model=name,
                        language=lang,
                        condition=cond,
                        n=len(rr),
                        hits=sum(r["hit"] for r in rr),
                        pound_on_hits=sum(r["hit"] * r["pound_flag"] for r in rr),
                        wer=round(
                            100
                            * sum(r["errors"] for r in rr)
                            / sum(r["words"] for r in rr),
                            1,
                        ),
                        median_ms=round(st.median(float(r["ms"]) for r in rr), 1),
                    )
                )
    save(path / "scored.csv", out)
    save(path / "summary.csv", stats)
    return out


if __name__ == "__main__":
    audit()
    files = [main(Path(p)) for p in (sys.argv[1:] or ["results", "repeat"])]
    if len(files) == 2:
        print(
            "Identical transcripts:",
            sum(a["transcript"] == b["transcript"] for a, b in zip(*files)),
            "of",
            len(files[0]),
        )
