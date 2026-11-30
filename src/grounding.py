"""Number grounding: flag numbers in an answer that do not appear in any tool
result (or in the question). Catches invented numbers automatically."""
import re

DIGITS = str.maketrans("०१२३४५६७८९−", "0123456789-")   # Hindi digits, unicode minus
NUMBER = re.compile(r"\d+(?:\.\d+)?", re.ASCII)         # signs ignored on purpose
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3})")             # "1,113" -> "1113"
# sensor names, not measurements: "Sentinel-2", "Landsat 8/9", "सेंटिनेल-2"
NAMES = re.compile(r"(sentinel|landsat|सेंटिनेल|सेंटिनल|लैंडसैट)[\s-]*\d+(?:\s*(?:/|,|&|and|or|और)\s*\d+)*|l1c|l2a")
LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")             # "1. " / "2) " at line start
ABSTAIN = (
    "not available", "not provide", "no information", "could not", "couldn't", "no data", "cannot", "can't",
    "unable", "do not have", "don't have", "not possible", "not included",
    "उपलब्ध नहीं", "जानकारी नहीं", "डेटा नहीं", "नहीं बता", "संभव नहीं",
    "नहीं कर सकता", "नहीं कर सकती", "स्पष्ट नहीं", "नहीं मिल",
)


def normalize(text):
    """Lowercase, convert Devanagari digits, drop markdown bold, unify minus signs."""
    return text.translate(DIGITS).replace("**", "").lower()


def numbers_in(text):
    """All numbers in a piece of text, as floats (absolute values)."""
    text = LIST_MARKER.sub(" ", normalize(text))
    text = NAMES.sub(" ", THOUSANDS.sub("", text))
    return [float(n) for n in NUMBER.findall(text)]


def _values(obj):
    """Walk a tool result and yield every number in its values (not its keys)."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _values(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _values(v)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        yield abs(float(obj))
    elif isinstance(obj, str):
        yield from numbers_in(obj)


def unsupported_numbers(answer, tool_results, question=""):
    """Numbers in the answer that appear in no tool result and not in the question."""
    allowed = set(numbers_in(question))
    for result in tool_results:
        allowed.update(_values(result))
    bad = {x for x in numbers_in(answer) if not any(abs(x - a) < 1e-9 for a in allowed)}
    return sorted(f"{x:g}" for x in bad)


def abstained(answer):
    """True if the answer says the information is not available."""
    text = normalize(answer)
    return any(phrase in text for phrase in ABSTAIN)


if __name__ == "__main__":
    tool = [{"total_cloud_percent": 0,
             "summary": "NDWI median -0.397; 0.02% of valid pixels are above 0.0."}]
    print(unsupported_numbers("Cloud is 0% and water is **0.02%**.", tool))   # []
    print(unsupported_numbers("Cloud is 12.5% and water is 2%.", tool))       # ['12.5', '2']
    print(unsupported_numbers("पानी ०.०२% है।", tool))                          # []
    print(abstained("2020 का डेटा उपलब्ध नहीं है।"))                            # True
    print(unsupported_numbers("Not available.\n1. Scene info\n2. Landsat 8/9 has thermal bands", []))  # []
    print(unsupported_numbers("सेंटिनेल-2 के अनुसार 34.41% है।", []))             # ['34.41']
    print(abstained("I couldn't find any information on the population."))    # True