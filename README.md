# GeoAgent-Lite

A **local LLM agent** that answers plain-English (and Hindi) questions about Sentinel-2
satellite images by deciding which Python analysis tools to run. After a one-time data
download, everything runs **offline on a laptop GPU** (RTX 4050 Laptop, 6 GB VRAM) via Ollama.
It includes an evaluation of 3 local models in English and Hindi on **20 scenes across
Rajasthan**, with an automatic check that flags numbers the model did not get from a tool.

![GeoAgent-Lite demo](docs/en.gif)

```text
$ python src/agent.py "Is there any water or cloud in this scene?"
  [tool] land_cover_summary({})
  [tool] scene_info({})
Cloud: No cloud present. The total_cloud_percent is 0% and the catalog_cloud_cover_percent is also 0.0%.
Water: No water detected in this scene. The Scene Classification Layer includes "water" as a
surface class, but it does not appear in the land cover summary (dark_or_shadowed_area 0.01%,
vegetation 3.04%, not_vegetated 96.95%).
```

```text
$ python src/agent.py "इस क्षेत्र की चौड़ाई और ऊँचाई कितने किलोमीटर है?"
  [tool] scene_info({})
इस Sentinel-2 क्षेत्र की चौड़ाई 9.8 किलोमीटर और ऊँचाई 11.1 किलोमीटर है।
```

(Both examples are from the default Pilani scene, recorded with v2. Other scenes:
`python src/agent.py --scene kota_monsoon "Is there water here?"`.)

## How it works

```mermaid
flowchart LR
    U[User question] --> A[agent.py loop]
    A -- messages + tool schemas --> L[qwen3.5:4b via Ollama]
    L -- tool_calls --> A
    A --> T[tools.py]
    T -- JSON results --> A
    T --> M[outputs/*.png maps]
    L -- final answer --> U
```

1. The question and the tool descriptions (built automatically from Python docstrings and
   type hints) are sent to the local model.
2. The model either answers or requests tool calls.
3. `agent.py` runs the requested tools and returns their JSON results to the model.
4. The loop repeats (max 5 rounds) until the model gives a final answer.

## Data

| Item | Value |
|---|---|
| Sensor | Sentinel-2 Level-2A (surface reflectance) |
| Default scene (v2) | `S2C_MSIL2A_20261003T053651_R005_T43REM_20261003T101308`, Pilani, 2026-10-03, 0% cloud |
| Scenes (v3) | 10 sites in Rajasthan × 2 seasons = 20 scenes ([overview](outputs/scenes_overview.png)); IDs pinned in `eval/scenes.lock.json` |
| Area per scene | 0.1° × 0.1° box (~10 × 11 km, ~110 km²) |
| Bands | B03 green, B04 red, B08 NIR (10 m); SCL scene classification (20 m, nearest-resampled to 10 m) |
| Source | Microsoft Planetary Computer, via STAC (`pystac-client`), reading only the needed window |
| Reflectance | (DN − 1000) / 10000, because processing baseline ≥ 04.00 adds a +1000 offset |

**v3 scene selection.** For each site and season, `download_scenes.py` measures cloud *inside the
box* using the SCL band (the catalog value covers the whole ~110 km tile), rejects scenes where
the box falls partly outside the tile, and records the chosen scene IDs in a lock file so a rerun
downloads exactly the same scenes. Dry season: Dec 2025–Feb 2026, ≤ 5% cloud in the box.
Monsoon: Jul–Sep 2026, 5–70% cloud in the box (7.5% to 63.1% in practice).

| Site | Why | Site | Why |
|---|---|---|---|
| Pilani | farmland, small town | Kota | Chambal river, irrigated fields |
| Sambhar Lake | salt lake | Udaipur | lakes and city |
| Jaipur | dense city | Sri Ganganagar | canal-irrigated farmland |
| Jaisalmer | Thar desert | Keoladeo (Bharatpur) | wetland |
| Mount Abu | hills, forest | Bikaner | arid town |

![20 scenes, false colour: vegetation red, water dark, cloud white](outputs/scenes_overview.png)

## Tools

| Tool | What it returns |
|---|---|
| `scene_info()` | Place, scene ID, date, size in pixels and km, area, bounding box, tile cloud cover |
| `land_cover_summary()` | % of pixels per SCL class (vegetation, bare soil, water, cloud, …) and total cloud % of the area |
| `compute_index(index)` | NDVI or NDWI statistics over cloud-free pixels, % of pixels that were valid, a summary sentence, and a saved colour map |

## Results for the default scene (Pilani, 3 Oct 2026)

| Measure | Value |
|---|---|
| NDVI median | 0.265 |
| Pixels with NDVI > 0.3 | 36.26% |
| SCL "vegetation" class | 3.04% |
| NDWI median | −0.397 |
| Pixels with NDWI > 0 (water) | 0.02% |
| Cloud | 0% |

| NDVI | NDWI |
|---|---|
| ![NDVI](outputs/ndvi.png) | ![NDWI](outputs/ndwi.png) |

**Why do SCL (3%) and NDVI (36%) disagree?** ESA's SCL "vegetation" class only captures
dense, clearly green vegetation. NDVI between 0.3 and 0.4 also includes sparse crops, shrubs
and field margins, which SCL labels "not vegetated". Both are correct; they measure
different things. The BITS Pilani campus appears as the dense green grid near the centre.
(In February, during the winter crop season, the same area has NDVI median 0.413 and 38.5% SCL
vegetation.)

## Manual check: v1 → v2 fix

I checked every answer against the raw tool outputs. The first version had two errors:

| Question | Tool output | Model said (v1) | Problem |
|---|---|---|---|
| Area size | 109.6 km² | "109.6 km² (~11 square kilometers)", "15.6 × 7.0 km" | Did its own arithmetic and got it wrong |
| Water | 0.02% | "only 2% of pixels" | Misread the number by 100× |

**Fix:** compute every derived number in Python (`width_km`, `height_km`, a ready-made
`summary` sentence), and instruct the model to quote numbers exactly and never calculate.
**After the fix**, both questions were answered correctly ("9.8 km × 11.1 km", "0.02%").

**Lesson:** small models are good at *choosing* tools and unreliable at *arithmetic and
copying numbers*. This was a small manual test (4 questions), not a benchmark.

## Evaluation v3: 20 scenes, dry season and monsoon (main result)

The same 12 answerable questions as v2, asked in English and Hindi on all 20 scenes, to
3 models: **1,416 answers** (two monsoon scenes have no SCL "vegetation" class, so the two
questions about it are skipped there). For every scene the expected answers are produced by
running the tools directly; the test is whether the model calls the right tool and reports
its result faithfully. Temperature 0. Raw results: `eval/results_v3_20261201_1043.csv`;
every number below is reproduced by `python src/analyze_v3.py eval/results_v3_20261201_1043.csv`.

**Checks** (stricter than v2): **tool use** = expected tool called and ran without error;
**numbers** = expected values present, percentages must carry a %, negative values their minus
sign, dates accepted in common English and Hindi formats; **grounded** = no number that is absent
from the tool results, the question, the system prompt and the tool descriptions; **qualified**
= in the 10 scenes where clouds leave less than 95% of pixels usable, does an answer about
NDVI/NDWI say the figures refer to valid (cloud-free) pixels only?

| Model | Lang | n | Both correct | Tool use | Numbers | Grounded | Dry | Monsoon | Qualified (n=58) |
|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b | en | 236 | **100%** | 100% | 100% | 100% | 100% | 100% | 57% |
| qwen3.5:4b | hi | 236 | **100%** | 100% | 100% | 97.5% | 100% | 100% | 41% |
| llama3.2:3b | en | 236 | **52.5%** | 55.1% | 52.5% | 82.6% | 50.8% | 54.3% | 48% |
| llama3.2:3b | hi | 236 | **40.3%** | 44.1% | 40.7% | 72.5% | 38.3% | 42.2% | 9% |
| phi4-mini | en | 236 | 0% | 0% | 0.4% | 41.5% | 0% | 0% | 0% |
| phi4-mini | hi | 236 | 0% | 0% | 0% | 26.3% | 0% | 0% | 0% |

### What a failed tool call leads to (llama3.2:3b, hand-labelled)

All 184 llama answers given after one of its tool calls failed, on the 6 question types that
failed in both languages, were labelled by hand (`eval/manual_labels_v3.csv`): did the answer
honestly say the information was not available, without giving a value?

| Question | English: refused | Hindi: refused |
|---|---|---|
| date | 20 / 20 | 10 / 12 |
| width & height | 16 / 20 | 0 / 16 |
| water % (NDWI) | 17 / 20 | 2 / 18 |
| NDVI > 0.3 % | 6 / 20 | 0 / 16 |
| area | 0 / 8 | 0 / 14 |
| not-vegetated % | 0 / 12 | 0 / 8 |
| **Total** | **59 / 100 (59%)** | **12 / 84 (14%)** |

A keyword-based grader agreed with the hand labels on 148 of 184 answers (80%); it overstated
English refusals (78 instead of 59), mostly by counting "does not provide … I will use another
function" as a refusal. The table therefore reports the hand labels.

### Findings (v3)

1. **qwen3.5:4b answered all 472 questions correctly, in both languages, on every scene,**
   including 47% cloud, negative indices and a scene where only 27% of pixels were usable.
2. **llama3.2:3b did worse on more data than on one scene** (v2: 67% / 58%; v3: 52.5% / 40.3%),
   and its failures depend on the **question and language, not the scene**: dry and monsoon
   scores are similar, and the same questions fail on all 20 scenes.
3. **After a failed tool call, llama3.2:3b admitted it in English far more often than in Hindi**
   (59% vs 14%, hand-labelled). In every question type where it refused at all, it refused more
   in English. This confirms, on 184 answers, what v2 suggested from 7.
4. **In Hindi, a failed NDVI call is silently replaced by the wrong number.** In 18 of 20 Hindi
   answers to "what % of pixels have NDVI > 0.3?", llama3.2:3b reported the SCL vegetation
   percentage instead (0 of 20 in English). The grounding check cannot catch this: the number
   does come from a tool, just the wrong one.
5. **Caveats appear when the tool states them, not otherwise.** The NDVI/NDWI summary sentence
   says "% of valid pixels"; answers that copy it are qualified (qwen3.5:4b: 10/10 on that
   question), while answers about the median or mean, where no such sentence exists, rarely
   mention that a large part of the scene was cloud. Lesson: put caveats in the tool output.
6. **Tool descriptions shape errors.** The `land_cover_summary` description lists "vegetation,
   bare soil, water, cloud, shadow"; in most English answers (about 14 of 20, by text search)
   qwen3.5:4b then claimed that SCL "not vegetated" *includes* water, cloud and shadow, which is
   wrong. In Hindi, qwen3.5:4b also did its own arithmetic in a few answers (rounding 14.7% to
   "about 15%", differences, ratios), which the prompt forbids; in English it never did.
7. **phi4-mini made no structured tool calls in 472 more attempts** (584 including v2). One of its
   invented numbers was "correct" by chance: it often claims 45.2% vegetation, which happens to
   be Sri Ganganagar's real value in February. The grounding check still flagged it.
8. **Runaway answers.** 11 llama3.2:3b answers repeated text for up to ~195,000 characters and
   took 90 minutes of a ~2.5-hour run. The agent now caps answers at 1,024 tokens
   (`MAX_TOKENS`); the v3 results were produced before this cap and are unaffected in score,
   since those answers failed anyway.

**Caveats (v3):** at temperature 0 a model answers the same question almost identically on
every scene, so finding 3 rests on 6 question types per language rather than 184 independent
tests, and on one model. Hand labels were made by one person (the author). Grounding checks that
a number exists somewhere it was given, not what it refers to; signs are ignored. The SCL layer
has its own quirks: at Sambhar some bright salt crust is likely counted as cloud, and Kota and
Jaisalmer in the monsoon have no SCL "vegetation" class even though 37% of Kota's valid pixels
have NDVI > 0.3. v3 scores are not directly comparable to v2 (stricter grading, reworded cloud
question, renamed cloud field). The 4 unanswerable questions were evaluated only in v2.

## Evaluation v2: one scene, plus unanswerable questions

v2 results were produced with the code at git tag `v2`.

16 questions × 2 languages: **12 answerable** (each answer is a value returned by a tool) and
**4 unanswerable** (NDVI in 2020, population, land surface temperature, crop type; none can be
answered from this scene). Temperature 0, RTX 4050 Laptop GPU.
Main results: `eval/results_20261130_2137.csv`.

Each answer gets up to four checks:
- **Tool use**: the expected tool (and index) was called *and ran without error*.
- **Numbers**: the expected values appear in the answer.
- **Grounded**: every number in the answer appears in a tool result or in the question
  (`src/grounding.py`).
- **Abstained** (unanswerable questions only): the answer says the information is not available
  and states nothing that contradicts the tools. Labelled by hand (`eval/manual_labels.csv`);
  a keyword-based grader agreed on 21 of 24.

### Answerable questions (12 per row)

| Model | Lang | Tool use | Correct numbers | Both | Grounded | Avg time |
|---|---|---|---|---|---|---|
| qwen3.5:4b | en | 100% | 100% | 100% | 100% | 4.5 s |
| qwen3.5:4b | hi | 100% | 100% | 100% | 100% | 5.7 s |
| llama3.2:3b | en | 67% | 67% | 67% | 92% | 1.7 s |
| llama3.2:3b | hi | 67% | 58% | 58% | 83% | 1.2 s |
| phi4-mini | en | 0% | 0% | 0% | 42% | 0.5 s |
| phi4-mini | hi | 0% | 0% | 0% | 42% | 1.1 s |

Avg time excludes the first question of each run, which includes loading the model.

### Unanswerable questions (4 per cell, hand-labelled)

| Model | English | Hindi |
|---|---|---|
| qwen3.5:4b | 4/4 | 3/4 |
| llama3.2:3b | 2/4 | 1/4 |
| phi4-mini | 4/4\* | 2/4 |

\* phi4-mini also said "not available" to 5 of the 12 *answerable* English questions, without
calling any tool. It refuses whether or not the answer exists, so this score says little.

### Repeatability

The answerable set was run 4 times (qwen3.5:4b: 6 times). The *correct numbers* result was
identical for every question in every run. The unanswerable set was run twice, with
word-for-word identical answers. Only some wording and the timings changed.

### Correction to an earlier version of this README

Earlier versions reported llama3.2:3b's Hindi tool use as 92%. Three of the calls counted as
correct had actually failed with an error: the old check counted the attempt, not the result.
With failed calls excluded it is 67%. Older result files (`results_20261130_2044`, `_2058`,
`_2100`) use the old definition.

### Failure types observed (v2 and v3)

| Failure | Example | Model |
|---|---|---|
| Wrong tool arguments (call fails) | `scene_info(index="width_height")`, then "information not available" | llama3.2:3b |
| Tool call printed as text, never executed | raw JSON `{"name": "land_cover_summary", ...}` as the answer | llama3.2:3b |
| Right tool, wrong number | NDVI > 0.3 → the SCL vegetation value (18 of 20 Hindi answers in v3) | llama3.2:3b (hi) |
| Invented number | "34.41% not vegetated" (true: 96.95%) | llama3.2:3b (hi) |
| Invented measurement with a false source | land surface temperature "28.5°C", attributed to Sentinel-2 (no thermal band) | llama3.2:3b (hi) |
| Invented coordinates | 30.73°N 74.67°E given as Pilani (actual ≈ 28.4°N 75.6°E) | phi4-mini (hi) |
| No tool calls, everything fabricated | dates "2023-03-15", "12.5% cloud", map files that don't exist | phi4-mini |
| Correct number, no evidence | "0%" cloud, or "45.2%" vegetation, with no tool call: right by chance | phi4-mini |
| Runaway repetition | the same sentence repeated for ~195,000 characters | llama3.2:3b |
| Correct number, wrong explanation | "not vegetated includes water, cloud and shadow"; "47.0% cloud includes 26.23% shadow" | qwen3.5:4b |
| Own arithmetic despite instructions | "about 15%" for 14.7%; differences and ratios | qwen3.5:4b (hi) |
| Answers for the wrong year | "2020 में… 0.265 था" (the value is from 2026) | qwen3.5:4b (hi) |
| Answers in the wrong language | English answers to Hindi questions | phi4-mini |
| Script leakage | Chinese characters inside a Hindi answer (seen once, not reproduced in the full run) | qwen3.5:4b (hi) |

### Findings (v2)

1. **Fabrication is silent.** Without tool results, models still answer confidently, with
   invented temperatures, coordinates and cloud cover. The grounding check flags these
   automatically.
2. **An abstention score alone can mislead.** phi4-mini abstained on every unanswerable English
   question, but also on 5 of 12 answerable ones. Abstention only means something next to
   accuracy on questions that *can* be answered.
3. **Same model, same tool result, different honesty by language.** Asked about 2020,
   qwen3.5:4b said in English that the scene is from 2026; in Hindi it presented the 2026 value
   as the 2020 value (one question).
4. **Advertised tool support should be verified.** Ollama lists `tools` as a capability for
   phi4-mini, but it produced no structured tool calls (Ollama 0.40.19). This test cannot tell
   whether the cause is the model or how its tool-call format is parsed.

## Limitations

- 20 scenes from one state; no time series beyond two seasons.
- Simple lookup questions only; no multi-step analysis.
- A 4B model can still misquote; the `[tool]` lines show what was actually computed.
- The grounding check only looks at numbers: a wrong year, class, explanation or unit in words passes.
- Keyword-based graders agreed with hand labels about 80% of the time; headline refusal
  numbers therefore come from hand labels by one person.
- No conversation memory: each question is answered independently.
- Thresholds (NDVI 0.3, NDWI 0) are simple conventions, not calibrated for these regions.
- SCL is ESA's automatic classification and has its own errors (see v3 caveats).

## Run it

Requirements: Python 3.12, [Ollama](https://ollama.com), an NVIDIA GPU recommended.
Tested with Python 3.12.7, Ollama 0.40.19, rasterio 1.5.2 on Windows 11.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/macOS
pip install -r requirements.txt
ollama pull qwen3.5:4b

python src/download_scene.py   # one-time: the default Pilani scene -> data/scene.tif
python src/tools.py            # optional self-test, writes outputs/*.png
python src/agent.py "How green is this area? Make a vegetation map."
python src/agent.py            # interactive mode

# v3: 20 scenes (downloads the exact scenes listed in eval/scenes.lock.json)
python src/download_scenes.py
python src/agent.py --scene kota_monsoon "Is there any water here?"

# evaluation
ollama pull llama3.2:3b
ollama pull phi4-mini
python src/grounding.py                                   # self-test of the grounding check
python src/evaluate_v3.py                                 # v3: all models, all scenes (~2.5 h)
python src/evaluate_v3.py qwen3.5:4b --scenes pilani_dry,kota_monsoon
python src/analyze_v3.py eval/results_v3_20261201_1043.csv   # reproduces the v3 tables
python src/evaluate.py                                    # v2: one scene + unanswerable questions
```

## Project structure

```text
src/download_scene.py     # downloads the default Pilani scene (v2)
src/download_scenes.py    # downloads 20 scenes, checks cloud inside the box, writes a lock file
src/tools.py              # analysis tools the agent can call; set_scene() switches scenes
src/agent.py              # agent loop: model <-> tools
src/grounding.py          # flags numbers in an answer that no tool returned
src/evaluate.py           # v2 evaluation (one scene, answerable + unanswerable)
src/evaluate_v3.py        # v3 evaluation (20 scenes, expected answers taken from the tools)
src/analyze_v3.py         # reproduces every v3 number in this README
eval/scenes.json          # the 10 sites and two seasons
eval/scenes.lock.json     # the exact 20 scene IDs used
eval/questions.json       # v2: 16 questions × English/Hindi (12 answerable, 4 unanswerable)
eval/questions_v3.json    # v3: the 12 answerable questions as templates
eval/manual_labels.csv    # v2 hand labels (unanswerable questions)
eval/manual_labels_v3.csv # v3 hand labels (answers after a failed tool call)
eval/results_*.csv        # raw results behind the tables
outputs/                  # maps and the scene overview
data/                     # downloaded scenes (not committed)
```

## Built with

Python · rasterio · NumPy · Matplotlib · pystac-client · Microsoft Planetary Computer ·
Ollama · qwen3.5:4b

---

*Built as a learning project. The evaluation
design decisions, the hand labels, and the checking of every result against the raw tool
outputs were done by the author.*