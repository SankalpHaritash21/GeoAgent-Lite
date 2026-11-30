# GeoAgent-Lite

A **local LLM agent** that answers plain-English (and Hindi) questions about a Sentinel-2
satellite image by deciding which Python analysis tools to run. After a one-time data
download, everything runs **offline on a laptop GPU** (RTX 4050 Laptop, 6 GB VRAM) via Ollama.
It includes an evaluation of 3 local models in English and Hindi, with an automatic check
that flags numbers the model did not get from a tool.

```text
$ python src/agent.py "Is there any water or cloud in this scene?"
  [tool] land_cover_summary({})
  [tool] compute_index({'index': 'ndwi'})
  [tool] scene_info({})
No cloud or water detected. The catalog shows 0% cloud cover, and the NDWI index
found only 0.02% of pixels above the water threshold across the 109.6 km² area.
An NDWI colour map has been saved at outputs/ndwi.png.
```

```text
$ python src/agent.py "इस क्षेत्र की चौड़ाई और ऊँचाई कितने किलोमीटर है?"
  [tool] scene_info({})
इस Sentinel-2 क्षेत्र की चौड़ाई 9.8 किलोमीटर और ऊँचाई 11.1 किलोमीटर है।
```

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
| Scene | `S2C_MSIL2A_20261003T053651_R005_T43REM_20261003T101308` |
| Date | 2026-10-03, 0% cloud |
| Area | ~9.8 × 11.1 km (109.6 km²) around Pilani, Rajasthan (lon 75.55–75.65, lat 28.32–28.42) |
| Bands | B03 green, B04 red, B08 NIR (10 m); SCL scene classification (20 m, nearest-resampled to 10 m) |
| Source | Microsoft Planetary Computer, via STAC (`pystac-client`), reading only the needed window |
| Reflectance | (DN − 1000) / 10000, because processing baseline ≥ 04.00 adds a +1000 offset |
| Reproducibility | The scene ID is pinned in `download_scene.py` (set `SCENE_ID = None` to search for a new scene). The expected answers in `eval/` are only valid for this scene. |

## Tools

| Tool | What it returns |
|---|---|
| `scene_info()` | Scene ID, date, size in pixels and km, area, bounding box |
| `land_cover_summary()` | % of pixels per SCL class (vegetation, bare soil, water, cloud, …) and total cloud % |
| `compute_index(index)` | NDVI or NDWI statistics over cloud-free pixels, a summary sentence, and a saved colour map |

## Results (Pilani, 3 Oct 2026)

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

## Evaluation: 3 local models, English vs Hindi

16 questions × 2 languages: **12 answerable** (each answer is a value returned by a tool) and
**4 unanswerable** (NDVI in 2020, population, land surface temperature, crop type; none can be
answered from this scene). Temperature 0, RTX 4050 Laptop GPU.
Main results: `eval/results_20261130_2137.csv`.

Each answer gets up to four checks:
- **Tool use**: the expected tool (and index) was called *and ran without error*.
- **Numbers**: the expected values appear in the answer.
- **Grounded**: every number in the answer appears in a tool result or in the question
  (`src/grounding.py`). This catches invented numbers, but cannot tell whether a real number
  was attached to the right quantity.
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

### Failure types observed

| Failure | Example | Model |
|---|---|---|
| Wrong tool arguments (call fails) | `scene_info(index="width_height")`, then "information not available" | llama3.2:3b |
| Tool call printed as text, never executed | raw JSON `{"name": "land_cover_summary", ...}` as the answer | llama3.2:3b |
| Right tool, wrong number | water 0.02% → "0.0%"; NDVI > 0.3 → "3.04%" (the SCL value) | llama3.2:3b (hi) |
| Invented number | "34.41% not vegetated" (true: 96.95%) | llama3.2:3b (hi) |
| Invented measurement with a false source | land surface temperature "28.5°C", attributed to Sentinel-2 (which has no thermal band) | llama3.2:3b (hi) |
| Invented coordinates | 30.73°N 74.67°E given as Pilani (actual ≈ 28.4°N 75.6°E) | phi4-mini (hi) |
| No tool calls, everything fabricated | dates "2023-03-15", "12.5% cloud", map files that don't exist | phi4-mini |
| Correct number, no evidence | "0%" cloud with no tool call: right by chance, flagged as ungrounded | phi4-mini (hi) |
| Answers for the wrong year | "2020 में… 0.265 था" (the value is from 2026) | qwen3.5:4b (hi) |
| Answers in the wrong language | English answers to Hindi questions | phi4-mini |
| Terminology slip, numbers correct | NDWI called "NDVI" in a Hindi answer | qwen3.5:4b |

### Findings

1. **After a failed tool call, llama3.2:3b behaved differently by language.** In English,
   3 of 3 failed calls ended with "I don't have that information". In Hindi, 0 of 4 did:
   three ended with a wrong or invented number (3.04%, 0.0%, 34.41%) and one with a raw tool
   call. This is a small sample (one model, 7 cases), but it is the failure that matters most
   for non-English users.
2. **Fabrication is silent.** Without tool results, models still answer confidently, with
   invented temperatures, coordinates and cloud cover. The grounding check flags these
   automatically.
3. **An abstention score alone can mislead.** phi4-mini abstained on every unanswerable English
   question, but also on 5 of 12 answerable ones. Abstention only means something next to
   accuracy on questions that *can* be answered.
4. **Same model, same tool result, different honesty by language.** Asked about 2020,
   qwen3.5:4b said in English that the scene is from 2026; in Hindi it presented the 2026 value
   as the 2020 value (one question).
5. **Advertised tool support should be verified.** Ollama lists `tools` as a capability for
   phi4-mini, but it produced no structured tool calls in 112 attempts over 4 runs
   (Ollama 0.40.19). This test cannot tell whether the cause is the model or how its
   tool-call format is parsed.
6. qwen3.5:4b was the most reliable, and 2.6× (English) to 4.8× (Hindi) slower than llama3.2:3b.

**Caveats:** 12 answerable and 4 unanswerable questions per cell (one answerable question =
8.3 points), simple lookups only, substring-based number grading. Grounding checks that a
number exists in a tool result, not what it refers to; signs are ignored. Abstention was
labelled by one person (the author). The keyword grader's phrase list was extended after
seeing these answers, which is why the hand labels are reported instead. Repeated runs show
the results are stable, not that they generalise.

## Limitations

- One scene, one area; no time series.
- A 4B model can still misquote; the `[tool]` lines show what was actually computed.
- The grounding check only looks at numbers: a wrong year, class name or unit in words passes.
- No conversation memory: each question is answered independently.
- Thresholds (NDVI 0.3, NDWI 0) are simple conventions, not calibrated for this region.
- SCL is ESA's automatic classification and has its own errors.

## Run it

Requirements: Python 3.12, [Ollama](https://ollama.com), an NVIDIA GPU recommended.
Tested with Python 3.12.7, Ollama 0.40.19, rasterio 1.5.2 on Windows 11.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/macOS
pip install -r requirements.txt
ollama pull qwen3.5:4b

python src/download_scene.py   # one-time: saves data/scene.tif and data/scene.json
python src/tools.py            # optional self-test, writes outputs/*.png
python src/agent.py "How green is this area? Make a vegetation map."
python src/agent.py            # interactive mode

# evaluation
ollama pull llama3.2:3b
ollama pull phi4-mini
python src/grounding.py             # self-test of the grounding check
python src/evaluate.py              # all 3 models, writes eval/results_*.csv
python src/evaluate.py qwen3.5:4b   # one model only
```

## Project structure

```text
src/download_scene.py   # downloads the pinned Sentinel-2 scene (STAC + rasterio)
src/tools.py            # analysis tools the agent can call
src/agent.py            # agent loop: model <-> tools
src/evaluate.py         # runs eval/questions.json on several models, writes a CSV
src/grounding.py        # flags numbers in an answer that no tool returned
eval/questions.json     # 16 questions × English/Hindi (12 answerable, 4 unanswerable)
eval/manual_labels.csv  # hand labels for the unanswerable questions
eval/results_*.csv      # raw results behind the evaluation tables
outputs/                # saved maps
data/                   # downloaded scene (not committed)
```

## Built with

Python · rasterio · NumPy · Matplotlib · pystac-client · Microsoft Planetary Computer ·
Ollama · qwen3.5:4b

---

*Built as a learning project. Code was written with AI assistance (Claude). The evaluation
design decisions, the hand labels, and the checking of every result against the raw tool
outputs were done by the author.*