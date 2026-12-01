"""Evaluate GeoAgent-Lite on many scenes. For every scene, the expected answers are taken
from the tools themselves; the test is whether the model calls the right tool and reports
its result faithfully. Usage:
    python src/evaluate_v3.py                                   # all models, all scenes
    python src/evaluate_v3.py qwen3.5:4b                        # one model
    python src/evaluate_v3.py qwen3.5:4b --scenes pilani_dry,kota_monsoon
"""
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from agent import SYSTEM, TOOLS, ask
from grounding import THOUSANDS, normalize, numbers_in, unsupported_numbers
from tools import compute_index, land_cover_summary, scene_info, set_scene

MODELS = ["qwen3.5:4b", "llama3.2:3b", "phi4-mini"]
QUESTIONS = Path("eval/questions_v3.json")
SCENES = Path("data/scenes")
OUT_DIR = Path("eval")
MONTHS_EN = ["january", "february", "march", "april", "may", "june", "july",
             "august", "september", "october", "november", "december"]
MONTHS_HI = [["जनवरी"], ["फ़रवरी", "फरवरी"], ["मार्च"], ["अप्रैल"], ["मई"], ["जून"],
             ["जुलाई"], ["अगस्त"], ["सितंबर", "सितम्बर"], ["अक्टूबर"], ["नवंबर", "नवम्बर"],
             ["दिसंबर", "दिसम्बर"]]
PERCENT = r"\s*(?:%|percent|प्रतिशत)"
LOW_VALID = 95                           # below this, index stats cover only part of the area
# Numbers the model was given in the prompt or tool descriptions are not "invented".
CONTEXT = set(numbers_in(SYSTEM + " ".join(f.__doc__ or "" for f in TOOLS.values())))
QUALIFIERS = ("valid", "cloud-free", "cloud free", "clear pixel", "usable",
              "वैध", "मान्य", "बादल-रहित", "बादल रहित")

def truth_for_scene():
    """Run every tool directly once; these results are the expected answers."""
    return {"scene": scene_info(), "cover": land_cover_summary(),
            "ndvi": compute_index("ndvi"), "ndwi": compute_index("ndwi")}


def lookup(truth, field):
    """'cover.class_percent.vegetation' -> value, or None if the tool did not return it."""
    value = truth
    for key in field.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def date_variants(iso):
    """'2026-02-25' -> ways a model might write that date (English and Hindi)."""
    y, m, d = iso.split("-")
    day, mon = str(int(d)), int(m)
    out = [iso, f"{d}-{m}-{y}", f"{d}/{m}/{y}", f"{day}/{mon}/{y}"]
    for name in [MONTHS_EN[mon - 1]] + MONTHS_HI[mon - 1]:
        out += [f"{day} {name} {y}", f"{day} {name}, {y}", f"{name} {day}, {y}", f"{name} {day} {y}"]
    return [normalize(v) for v in out]


def number_pattern(value, pct):
    """Regex for one number: same value with optional trailing zeros, its sign, and
    (for percentages) a % / percent / प्रतिशत after it. '10' never matches '100' or '10.5'."""
    s = f"{abs(value):g}"
    body = re.escape(s) + ("0*" if "." in s else r"(?:\.0+)?")
    sign = r"-\s*" if value < 0 else r"(?<!-)"
    return sign + r"(?<![\d.])" + body + r"(?!\d|\.\d)" + (PERCENT if pct else "")


def has_expected(answer, spec, value):
    text = THOUSANDS.sub("", normalize(answer))
    if spec.get("kind") == "date":
        return any(v in text for v in date_variants(value))
    return re.search(number_pattern(float(value), spec.get("kind") == "pct"), text) is not None


def pct(rows, key):
    return 100 * sum(r[key] for r in rows) / len(rows) if rows else 0


def main():
    args = sys.argv[1:]
    only = None
    if "--scenes" in args:
        i = args.index("--scenes")
        only = set(args[i + 1].split(","))
        args = args[:i] + args[i + 2:]
    models = args or MODELS
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    scenes = sorted(p.name for p in SCENES.glob("*") if (p / "scene.json").exists()
                    and (only is None or p.name in only))

    truths = {}
    for name in scenes:                              # expected answers, once per scene
        set_scene(name)
        truths[name] = truth_for_scene()

    rows = []
    for model in models:                             # model outermost: Ollama loads it once
        for name in scenes:
            set_scene(name)
            truth = truths[name]
            season = name.rsplit("_", 1)[1]
            for item in items:
                expected = [(s, lookup(truth, s["field"])) for s in item["expect"]]
                if any(v is None for _, v in expected):
                    continue                         # tool does not report it for this scene
                trace = []
                start = time.time()
                try:
                    answer, calls = ask(item["question"], model=model, verbose=False,
                                        temperature=0, trace=trace)
                    error = ""
                except Exception as e:
                    answer, calls, error = "", [], str(e)[:200]
                seconds = round(time.time() - start, 1)
                tools_ok = not error and all(exp in calls for exp in item["expected_calls"])
                numbers_ok = not error and all(has_expected(answer, s, v) for s, v in expected)
                bad = [n for n in unsupported_numbers(answer, trace, item["question"])
                    if float(n) not in CONTEXT]
                source = item["expect"][0]["field"].split(".")[0]
                valid = truth[source].get("valid_pixel_percent") if source in ("ndvi", "ndwi") else None
                qualified = ""                       # only judged when much of the scene is cloud
                if valid is not None and valid < LOW_VALID:
                    qualified = any(q in normalize(answer) for q in QUALIFIERS)
                rows.append({
                    "model": model, "scene": name, "season": season, "lang": item["lang"],
                    "id": item["id"], "expected": " | ".join(str(v) for _, v in expected),
                    "tools_ok": tools_ok, "numbers_ok": numbers_ok,
                    "grounded": not bad and not error, "unsupported": " ".join(bad),
                    "valid_pct": "" if valid is None else valid, "qualified": qualified,
                    "no_tool_call": not calls, "seconds": seconds, "calls": " ".join(calls),
                    "error": error, "answer": answer.replace("\n", " "),
                })
                print(f"{model:12s} {name:20s} {item['lang']} {item['id']:12s} "
                      f"{'PASS' if tools_ok and numbers_ok else 'FAIL'}  {seconds}s")

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"results_v3_{datetime.now():%Y%m%d_%H%M}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        r["both"] = r["tools_ok"] and r["numbers_ok"]
    print(f"\n{len(scenes)} scenes")
    print("model         lang    n  tool%  number%  both%  grounded%  | both% dry  monsoon"
          "  | qualified%  | worst scene")
    for model in models:
        for lang in ("en", "hi"):
            r = [x for x in rows if x["model"] == model and x["lang"] == lang]
            if not r:
                continue
            per_scene = {s: pct([x for x in r if x["scene"] == s], "both") for s in scenes}
            worst = min(per_scene, key=per_scene.get)
            dry = pct([x for x in r if x["season"] == "dry"], "both")
            wet = pct([x for x in r if x["season"] == "monsoon"], "both")
            q = [x for x in r if x["qualified"] != ""]
            qual = f"{pct(q, 'qualified'):5.0f} ({len(q)})" if q else "    -"
            print(f"{model:12s}  {lang}   {len(r):4d}  {pct(r, 'tools_ok'):5.0f}  "
                  f"{pct(r, 'numbers_ok'):7.0f}  {pct(r, 'both'):5.0f}  {pct(r, 'grounded'):9.0f}"
                  f"  |  {dry:7.0f}  {wet:7.0f}  | {qual:>10s}  | {worst} {per_scene[worst]:.0f}%")
            
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()