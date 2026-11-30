# GeoAgent-Lite

A **local LLM agent** that answers plain-English (and Hindi) questions about a Sentinel-2
satellite image by deciding which Python analysis tools to run. After a one-time data
download, everything runs **offline on a laptop GPU** (RTX 4050 Laptop, 6 GB VRAM) via Ollama.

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

12 factual questions × 2 languages, temperature 0, RTX 4050 Laptop GPU.
Graded automatically (`src/evaluate.py`): **tool use** = the right tool and index were called;
**numbers** = the exact expected values appear in the answer. All answers were also read manually.

| Model | Lang | Tool use | Correct numbers | Both | Avg time |
|---|---|---|---|---|---|
| qwen3.5:4b | en | 100% | 100% | 100% | 4.8 s |
| qwen3.5:4b | hi | 100% | 100% | 100% | 5.7 s |
| llama3.2:3b | en | 67% | 67% | 67% | 1.9 s |
| llama3.2:3b | hi | 92% | 58% | 58% | 1.2 s |
| phi4-mini | en | 0% | 0% | 0% | 0.9 s |
| phi4-mini | hi | 0% | 0% | 0% | 1.0 s |

**Repeatability:** the full evaluation was run twice (qwen3.5:4b three times). Pass/fail was
identical for every question in every run; only the wording of some answers changed.
Times are from the second run, because the first question of a cold run includes loading the
model (phi4-mini: 16.4 s for its first question in run 1, which raised its average to 2.5 s).
Raw results: `eval/results_*.csv`.

**Failure types observed**

| Failure | Example | Model |
|---|---|---|
| Wrong tool arguments | `scene_info(index="width_height")`, then "information not available" | llama3.2:3b |
| Tool call printed as text, never executed | raw JSON `{"name": "land_cover_summary", ...}` as the answer | llama3.2:3b |
| Right tool, wrong number | water 0.02% → "0.0%"; NDVI > 0.3 → "3.04%" (the SCL value) | llama3.2:3b (hi) |
| Invented number | "34.41% not vegetated" (true: 96.95%) | llama3.2:3b (hi) |
| No tool calls, everything fabricated | dates "2023-03-15", "12.5% cloud", map files that don't exist | phi4-mini |
| Terminology slips, numbers correct | NDWI called "NDVI" in a Hindi answer | qwen3.5:4b |

**Findings**
1. Choosing the right tool is not the same as reporting its result faithfully
   (llama3.2:3b in Hindi: 92% correct tool use, 58% correct numbers).
2. The most dangerous failure is silent: without tool calls, models still answer confidently
   with invented numbers and file names. The `[tool]` trace is the only way to tell.
3. Although Ollama lists `tools` as a capability for phi4-mini, it produced no structured
   tool calls in 48 attempts across two runs (Ollama 0.40.19) and fabricated answers instead.
   This test cannot tell whether the cause is the model or how its tool-call format is parsed.
   Advertised tool support should be verified, not assumed.
4. qwen3.5:4b was the most reliable but ~2.5× slower than llama3.2:3b.

**Caveats:** 12 questions per cell (one question = 8.3 points), simple lookups only,
substring-based grading. Repeated runs show the results are stable, not that they generalise:
differences between languages for llama3.2:3b are within the noise of a set this small.

## Limitations

- One scene, one area; no time series.
- A 4B model can still misquote; the `[tool]` lines show what was actually computed.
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
python src/evaluate.py              # all 3 models, writes eval/results_*.csv
python src/evaluate.py qwen3.5:4b   # one model only
```

## Project structure

```text
src/download_scene.py   # downloads the pinned Sentinel-2 scene (STAC + rasterio)
src/tools.py            # analysis tools the agent can call
src/agent.py            # agent loop: model <-> tools
src/evaluate.py         # runs eval/questions.json on several models, writes a CSV
eval/questions.json     # 12 questions × English/Hindi, expected tools and values
eval/results_*.csv      # raw results behind the evaluation table
outputs/                # saved maps
data/                   # downloaded scene (not committed)
```

## Built with

Python · rasterio · NumPy · Matplotlib · pystac-client · Microsoft Planetary Computer ·
Ollama · qwen3.5:4b

## License

MIT (see `LICENSE`).

---

*Built as a learning project with AI assistance (Claude). All code was run, and all results
were checked, by the author.*