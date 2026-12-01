"""Reproduce every v3 number in the README from the results CSV and the hand labels.
Usage:  python src/analyze_v3.py eval/results_v3_20261201_1043.csv
"""
import csv
import sys
from collections import defaultdict

from agent import SYSTEM, TOOLS
from grounding import abstained, numbers_in

csv.field_size_limit(10**9)                      # a few runaway answers are very long
LABELS = "eval/manual_labels_v3.csv"
LONG = 3000                                      # characters: treat as a runaway answer
# Numbers the model was given in the prompt or tool descriptions are not "invented".
CONTEXT = set(numbers_in(SYSTEM + " ".join(f.__doc__ or "" for f in TOOLS.values())))


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def yes(x):
    return x == "True"


def pct(part, whole):
    return f"{100 * part / whole:5.1f}" if whole else "    -"


def grounded(r):
    bad = [n for n in r["unsupported"].split() if float(n) not in CONTEXT]
    return not bad and not r["error"]


def main():
    rows = load(sys.argv[1])
    models = list(dict.fromkeys(r["model"] for r in rows))
    print(f"{len(rows)} answers, {len({r['scene'] for r in rows})} scenes\n")

    print("model         lang    n   both%  tool%  numbers%  grounded%  dry%  monsoon%  qualified%")
    for m in models:
        for lang in ("en", "hi"):
            r = [x for x in rows if x["model"] == m and x["lang"] == lang]
            both = [yes(x["tools_ok"]) and yes(x["numbers_ok"]) for x in r]
            dry = [b for b, x in zip(both, r) if x["season"] == "dry"]
            wet = [b for b, x in zip(both, r) if x["season"] == "monsoon"]
            q = [x for x in r if x["qualified"] != ""]
            print(f"{m:12s}  {lang}   {len(r):4d}  {pct(sum(both), len(r))}  "
                  f"{pct(sum(yes(x['tools_ok']) for x in r), len(r))}  "
                  f"{pct(sum(yes(x['numbers_ok']) for x in r), len(r))}     "
                  f"{pct(sum(grounded(x) for x in r), len(r))}  {pct(sum(dry), len(dry))}  "
                  f"{pct(sum(wet), len(wet))}   {pct(sum(yes(x['qualified']) for x in q), len(q))} ({len(q)})")

    print("\nRunaway answers (> 3000 characters):")
    for m in models:
        r = [x for x in rows if x["model"] == m and len(x["answer"]) > LONG]
        if r:
            print(f"  {m}: {len(r)} answers, {sum(float(x['seconds']) for x in r) / 60:.0f} minutes")
    for m in models:
        print(f"  {m}: answers with no tool call = {sum(yes(x['no_tool_call']) for x in rows if x['model'] == m)}")

    # NDVI > 0.3 question answered with the SCL vegetation percentage instead
    scl = {(x["model"], x["lang"], x["scene"]): x["expected"]
           for x in rows if x["id"] == "scl_veg"}
    print("\n'NDVI > 0.3 %' answered with the SCL vegetation value:")
    for m in models:
        for lang in ("en", "hi"):
            r = [x for x in rows if x["model"] == m and x["lang"] == lang and x["id"] == "ndvi_pct"]
            hit = [x for x in r if not yes(x["numbers_ok"]) and (m, lang, x["scene"]) in scl
                   and f"{scl[(m, lang, x['scene'])]}%" in x["answer"].replace(" %", "%")]
            print(f"  {m:12s} {lang}: {len(hit)} of {len(r)}")

    labels = load(LABELS)
    answers = {(x["model"], x["lang"], x["scene"], x["id"]): x["answer"] for x in rows}
    print("\nAfter a failed tool call (hand labels, llama3.2:3b): refused honestly")
    per_q = defaultdict(lambda: {"en": [0, 0], "hi": [0, 0]})
    for lang in ("en", "hi"):
        r = [x for x in labels if x["lang"] == lang]
        human = sum(x["refused"] == "Y" for x in r)
        agree = sum((x["refused"] == "Y") ==
                    abstained(answers[(x["model"], lang, x["scene"], x["id"])]) for x in r)
        print(f"  {lang}: {human} of {len(r)} ({pct(human, len(r)).strip()}%)   "
              f"keyword grader agrees on {agree} of {len(r)}")
        for x in r:
            per_q[x["id"]][lang][0] += 1
            per_q[x["id"]][lang][1] += x["refused"] == "Y"
    for q, d in sorted(per_q.items()):
        print(f"    {q:10s} en {d['en'][1]}/{d['en'][0]}   hi {d['hi'][1]}/{d['hi'][0]}")


if __name__ == "__main__":
    main()