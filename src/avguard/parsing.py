"""Map a language-model reply onto the four field codes. Missing or unmapped lines abstain."""
import re

FIELDS = ("injury", "weather", "light", "midair")
ALLOWED = {
    "injury": {"NONE": "NONE", "MINR": "MINR", "SERS": "SERS", "FATL": "FATL",
               "FATAL": "FATL", "SERIOUS": "SERS", "MINOR": "MINR", "NONE": "NONE",
               "NO": "NONE", "UNINJURED": "NONE"},
    "weather": {"VMC": "VMC", "IMC": "IMC", "VISUAL": "VMC", "INSTRUMENT": "IMC"},
    "light": {"DAY": "day", "DAYLIGHT": "day", "NIGHT": "night", "NIGHTTIME": "night"},
    "midair": {"YES": "yes", "NO": "no", "Y": "yes", "N": "no"},
}
UNKNOWN = {"UNKNOWN", "UNK", "NA", "N/A", "NONE_STATED", "UNSTATED", "UNSURE"}
LINE = {field: re.compile(rf"(?im)^{field}\s*[:=]\s*([A-Za-z0-9/\-]+)") for field in FIELDS}


def _map_token(field, token):
    raw = token.strip().upper().replace("-", "")
    if raw in UNKNOWN or raw.startswith("UNK"):
        return "unknown"
    return ALLOWED[field].get(raw, "unknown")


def parse_model_output(text):
    out = {}
    for field in FIELDS:
        match = LINE[field].search(text or "")
        out[field] = "unknown" if match is None else _map_token(field, match.group(1))
    return out


PROMPT = """Extract four coded fields from the aviation narrative. Use only the narrative. If it does not state the field, write unknown.
injury: NONE (no injury), MINR (minor), SERS (serious), or FATL (fatal). State the highest injury.
weather: VMC or IMC.
light: day or night.
midair: yes or no. Use yes only if two aircraft collided in flight.
Reply with exactly four lines and no other text:
injury: <code>
weather: <code>
light: <code>
midair: <code>
Narrative:
"""


def prompt_for(narrative, limit=1600):
    text = " ".join(narrative.split())
    clipped = text[:limit]
    return PROMPT + clipped, len(text) > limit
