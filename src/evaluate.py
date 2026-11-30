"""Evaluate GeoAgent-Lite: run a fixed question set on several local models and check
tool use, numeric accuracy, number grounding, and abstention on unanswerable questions."""
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from agent import ask
from grounding import abstained, normalize, unsupported_numbers

MODELS = ["qwen3.5:4b", "llama3.2:3b", "phi4-mini"]
QUESTIONS = Path("eval/questions.json")
OUT_DIR = Path("eval")


def check(item, answer, calls):
    """Answerable questions: were the right tools called, and do the expected numbers appear?"""
    text = normalize(answer)
    tools_ok = all(exp in calls for exp in item["expected_calls"])
    numbers_ok = all(
        any(normalize(option) in text for option in group) for group in item["required"]
    )
    return tools_ok, numbers_ok


def pct(rows, key):
    """Percentage of rows where row[key] is True (0 if there are no rows)."""
    return 100 * sum(r[key] is True for r in rows) / len(rows) if rows else 0


def main():
    models = sys.argv[1:] or MODELS
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    rows = []

    for model in models:
        for item in items:
            na = item.get("unanswerable", False)
            trace = []                                   # ask() fills this with tool results
            start = time.time()
            try:
                answer, calls = ask(item["question"], model=model, verbose=False,
                                    temperature=0, trace=trace)
                error = ""
            except Exception as e:                       # e.g. model lacks tool support
                answer, calls, error = "", [], str(e)[:200]
            seconds = round(time.time() - start, 1)

            bad = unsupported_numbers(answer, trace, item["question"])
            row = {"model": model, "lang": item["lang"], "id": item["id"], "unanswerable": na,
                   "tools_ok": "", "numbers_ok": "", "abstained": "",
                   "grounded": not bad and not error, "unsupported": " ".join(bad),
                   "no_tool_call": not calls, "seconds": seconds, "calls": " ".join(calls),
                    "error": error, "answer": answer.replace("\n", " ")}
            if na:
                row["abstained"] = abstained(answer) and not bad and not error
                ok = row["abstained"]
            else:
                tools_ok, numbers_ok = (False, False) if error else check(item, answer, calls)
                row["tools_ok"], row["numbers_ok"] = tools_ok, numbers_ok
                ok = tools_ok and numbers_ok
            rows.append(row)
            print(f"{model:12s} {item['lang']} {item['id']:15s} {'PASS' if ok else 'FAIL'}  "
                  f"unsupported=[{row['unsupported']}] {seconds}s {error[:60]}")

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"results_{datetime.now():%Y%m%d_%H%M}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: Hindi opens fine in Excel
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n                    ---- answerable ----------------------   - unanswerable -")
    print("model         lang   n  tool%  number%  both%  grounded%    n  abstain%  avg_s")
    for model in models:
        for lang in ("en", "hi"):
            r = [x for x in rows if x["model"] == model and x["lang"] == lang]
            if not r:
                continue
            a = [x for x in r if not x["unanswerable"]]
            u = [x for x in r if x["unanswerable"]]
            both = 100 * sum(x["tools_ok"] is True and x["numbers_ok"] is True for x in a) / len(a) if a else 0
            avg = sum(x["seconds"] for x in r) / len(r)
            print(f"{model:12s}  {lang}   {len(a):2d}  {pct(a, 'tools_ok'):5.0f}  {pct(a, 'numbers_ok'):7.0f}"
                  f"  {both:5.0f}  {pct(a, 'grounded'):9.0f}   {len(u):2d}  {pct(u, 'abstained'):8.0f}  {avg:5.1f}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()