"""GeoAgent-Lite: ask questions about a Sentinel-2 scene in plain English.
A local LLM (via Ollama) decides which analysis tools to call.
Usage:
    python src/agent.py "How green is this area?"                  # default Pilani scene
    python src/agent.py --scene kota_dry "Is there water here?"    # a downloaded scene
    python src/agent.py                                            # interactive mode
"""
import json
import sys

import ollama

from tools import compute_index, current_place, land_cover_summary, scene_info, set_scene

MODEL = "qwen3.5:4b"
TOOLS = {f.__name__: f for f in (scene_info, land_cover_summary, compute_index)}
MAX_STEPS = 5
MAX_TOKENS = 1024        # stops runaway answers that repeat text forever

SYSTEM = (
    "You are a remote-sensing assistant. You analyse ONE Sentinel-2 scene of an area "
    "around {place}, Rajasthan, India. Use the tools to get facts; never invent numbers. "
    "Quote numbers EXACTLY as the tools return them, with the same decimals and units. "
    "Never convert, recalculate or estimate numbers yourself; if a number you need is "
    "not in a tool result, say it is not available. Prefer each tool's 'summary' field. "
    "Answer briefly, in the same language as the question, and mention any saved map files. "
    "Note: the SCL 'vegetation' class only counts dense vegetation, while NDVI > 0.3 "
    "also includes sparse crops and shrubs, so the two percentages can differ."
)


def ask(question, model=MODEL, verbose=True, temperature=None, trace=None):
    """Run the agent loop for one question.
    Returns (final_answer, calls), where calls looks like ['scene_info', 'compute_index:ndvi'].
    If `trace` is a list, every tool result (dict) is appended to it."""
    messages = [
        {"role": "system", "content": SYSTEM.format(place=current_place())},
        {"role": "user", "content": question},
    ]
    calls = []
    options = {"num_predict": MAX_TOKENS}
    if temperature is not None:
        options["temperature"] = temperature

    for _ in range(MAX_STEPS):
        response = ollama.chat(model=model, messages=messages,
                               tools=list(TOOLS.values()), options=options)
        msg = response.message
        messages.append(msg)

        if not msg.tool_calls:
            return msg.content or "", calls

        for call in msg.tool_calls:
            name = call.function.name
            args = call.function.arguments or {}
            label = f"{name}:{str(args['index']).lower()}" if "index" in args else name
            if verbose:
                print(f"  [tool] {name}({args})")
            func = TOOLS.get(name)
            try:
                result = func(**args) if func else {"error": f"Unknown tool '{name}'"}
            except Exception as e:
                result = {"error": str(e)}
            calls.append(label + ("!error" if "error" in result else ""))
            if trace is not None:
                trace.append(result)
            messages.append({"role": "tool", "content": json.dumps(result), "tool_name": name})

    return "Stopped: too many tool steps without a final answer.", calls


def main():
    args = sys.argv[1:]
    if len(args) >= 2 and args[0] == "--scene":
        set_scene(args[1])
        args = args[2:]
    if args:
        answer, _ = ask(" ".join(args), temperature=0)
        print(answer)
        return
    print(f"GeoAgent-Lite ({MODEL}), scene: {current_place()}. Type 'exit' to quit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            answer, _ = ask(q)
            print("\nAgent:", answer)


if __name__ == "__main__":
    main()