"""GeoAgent-Lite: ask questions about a Sentinel-2 scene in plain English.
A local LLM (via Ollama) decides which analysis tools to call."""
import json
import sys

import ollama

from tools import compute_index, land_cover_summary, scene_info

MODEL = "qwen3.5:4b"              # change to "qwen3:4b" if that's what you pulled
TOOLS = {f.__name__: f for f in (scene_info, land_cover_summary, compute_index)}
MAX_STEPS = 5                     # safety limit on tool-call rounds per question

SYSTEM = (
    "You are a remote-sensing assistant. You analyse ONE Sentinel-2 scene of an area "
    "around Pilani, Rajasthan, India. Use the tools to get facts; never invent numbers. "
    "Quote numbers EXACTLY as the tools return them, with the same decimals and units. "
    "Never convert, recalculate or estimate numbers yourself; if a number you need is "
    "not in a tool result, say it is not available. Prefer each tool's 'summary' field. "
    "Answer briefly in plain English and mention any saved map files. "
    "Note: the SCL 'vegetation' class only counts dense vegetation, while NDVI > 0.3 "
    "also includes sparse crops and shrubs, so the two percentages can differ."
)


def ask(question: str, verbose: bool = True) -> str:
    """Run the agent loop for one question and return the final answer."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    for _ in range(MAX_STEPS):
        response = ollama.chat(model=MODEL, messages=messages, tools=list(TOOLS.values()))
        msg = response.message
        messages.append(msg)

        if not msg.tool_calls:                 # no tool requested -> final answer
            return msg.content

        for call in msg.tool_calls:            # run every tool the model asked for
            name = call.function.name
            args = call.function.arguments or {}
            if verbose:
                print(f"  [tool] {name}({args})")
            func = TOOLS.get(name)
            try:
                result = func(**args) if func else {"error": f"Unknown tool '{name}'"}
            except Exception as e:             # give errors back to the model, don't crash
                result = {"error": str(e)}
            messages.append({"role": "tool", "content": json.dumps(result), "tool_name": name})

    return "Stopped: too many tool steps without a final answer."


def main():
    if len(sys.argv) > 1:                      # one-shot: python src/agent.py "question"
        print(ask(" ".join(sys.argv[1:])))
        return
    print(f"GeoAgent-Lite ({MODEL}). Ask about the Pilani scene. Type 'exit' to quit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            print("\nAgent:", ask(q))


if __name__ == "__main__":
    main()