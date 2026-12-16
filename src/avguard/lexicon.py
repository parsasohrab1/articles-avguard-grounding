"""Keyword extractors for the four NTSB fields. Abstains when no pattern matches."""
import re

INJURY_RANK = (("FATL", re.compile(r"\bfatal(?:ly|ity|ities)?\b|\bkilled\b", re.I), 3),
               ("SERS", re.compile(r"\bserious(?:ly)?\s+injur", re.I), 2),
               ("MINR", re.compile(r"\bminor\s+injur", re.I), 1),
               ("NONE", re.compile(r"\bno injur|\bnot injured\b|\buninjured\b|\bwithout injur", re.I), 0))
WEATHER = (("IMC", re.compile(r"instrument meteorological|\bimc\b", re.I)),
           ("VMC", re.compile(r"visual meteorological|\bvmc\b", re.I)))
LIGHT = (("night", re.compile(r"\bnight(?:time)?\b|\bdarkness\b", re.I)),
         ("day", re.compile(r"\bdaylight\b|\bdaytime\b|\bduring the day\b", re.I)))
MIDAIR = re.compile(r"\bmid[\s-]?air\b", re.I)


def _last(text, pairs):
    best = None
    for code, cre in pairs:
        for match in cre.finditer(text):
            if best is None or match.start() >= best[0]:
                best = (match.start(), code)
    return "unknown" if best is None else best[1]


def extract(text):
    best = None
    for code, cre, rank in INJURY_RANK:
        if cre.search(text) and (best is None or rank > best[0]):
            best = (rank, code)
    injury = "unknown" if best is None else best[1]
    return {
        "injury": injury,
        "weather": _last(text, WEATHER),
        "light": _last(text, LIGHT),
        "midair": "yes" if MIDAIR.search(text) else "unknown",
    }


def fill_majority(pred, majority):
    return {field: (code if code != "unknown" else majority[field]) for field, code in pred.items()}
