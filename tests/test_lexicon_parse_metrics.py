from avguard.lexicon import extract, fill_majority
from avguard.metrics import macro_f1, mcnemar_p, wilson
from avguard.parsing import parse_model_output


def test_injury_keeps_the_higher_severity():
    text = "The pilot was not injured. The passenger received minor injuries. One person was killed."
    assert extract(text)["injury"] == "FATL"


def test_weather_uses_the_later_mention():
    text = "Visual meteorological conditions prevailed, then the aircraft entered instrument meteorological conditions."
    assert extract(text)["weather"] == "IMC"


def test_light_and_midair_abstain_without_a_pattern():
    found = extract("The airplane landed on the runway.")
    assert found["light"] == "unknown"
    assert found["midair"] == "unknown"
    assert extract("The two airplanes collided in mid-air.")["midair"] == "yes"
    assert extract("Night visual meteorological conditions prevailed.")["light"] == "night"


def test_majority_fill_replaces_only_unknown():
    filled = fill_majority({"injury": "unknown", "weather": "IMC", "light": "unknown", "midair": "yes"},
                           {"injury": "NONE", "weather": "VMC", "light": "day", "midair": "no"})
    assert filled == {"injury": "NONE", "weather": "IMC", "light": "day", "midair": "yes"}


def test_parser_reads_four_lines_and_abstains():
    raw = "injury: FATL\nweather: unknown\nlight: daylight\nmidair: no\n"
    assert parse_model_output(raw) == {"injury": "FATL", "weather": "unknown", "light": "day", "midair": "no"}
    assert parse_model_output("no fields here")["injury"] == "unknown"


def test_wilson_and_mcnemar_and_f1():
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi
    assert mcnemar_p(9, 1) < 0.05
    assert mcnemar_p(0, 0) == 1.0
    assert macro_f1(["a", "b"], ["a", "a"], ["a", "b"]) < 1
