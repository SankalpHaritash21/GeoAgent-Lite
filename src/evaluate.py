"""Evaluate GeoAgent-Lite: run a fixed question set on several local models and
check tool use and numeric accuracy against known answers."""
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from agent import ask

MODELS = ["qwen3.5:4b", "llama3.2:3b", "phi4-mini"]
QUESTIONS = Path("eval/questions.json")
OUT_DIR = Path("eval")
DIGITS = str.maketrans("०१२३४५६७८९−", "0123456789-")   # Hindi digits and unicode minus


def normalize(text):
    """Lowercase, convert Devanagari digits, drop markdown bold, unify minus signs."""
    return text.translate(DIGITS).replace("**", "").lower()


def check(item, answer, calls):
    text = normalize(answer)
    tools_ok = all(exp in calls for exp in item["expected_calls"])
    numbers_ok = all(
        any(normalize(option) in text for option in group) for group in item["required"]
    )
    return tools_ok, numbers_ok


def main():
    models = sys.argv[1:] or MODELS
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    rows = []

    for model in models:
        for item in items:
            start = time.time()
            try:
                answer, calls = ask(item["question"], model=model, verbose=False, temperature=0)
                error = ""
            except Exception as e:                       # e.g. model lacks tool support
                answer, calls, error = "", [], str(e)[:200]
            seconds = round(time.time() - start, 1)
            tools_ok, numbers_ok = (False, False) if error else check(item, answer, calls)
            rows.append({
                "model": model, "lang": item["lang"], "id": item["id"],
                "tools_ok": tools_ok, "numbers_ok": numbers_ok, "no_tool_call": not calls,
                "seconds": seconds, "calls": " ".join(calls), "error": error,
                "answer": answer.replace("\n", " ")[:300],
            })
            mark = "PASS" if tools_ok and numbers_ok else "FAIL"
            print(f"{model:12s} {item['lang']} {item['id']:12s} {mark}  "
                  f"tools={tools_ok} numbers={numbers_ok} {seconds}s {error[:60]}")

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"results_{datetime.now():%Y%m%d_%H%M}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: Hindi opens fine in Excel
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nmodel         lang   n  tool%  number%  both%  avg_s")
    for model in models:
        for lang in ("en", "hi"):
            r = [x for x in rows if x["model"] == model and x["lang"] == lang]
            if not r:
                continue
            n = len(r)
            tool = 100 * sum(x["tools_ok"] for x in r) / n
            num = 100 * sum(x["numbers_ok"] for x in r) / n
            both = 100 * sum(x["tools_ok"] and x["numbers_ok"] for x in r) / n
            avg = sum(x["seconds"] for x in r) / n
            print(f"{model:12s}  {lang}   {n:2d}  {tool:5.0f}  {num:7.0f}  {both:5.0f}  {avg:5.1f}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()