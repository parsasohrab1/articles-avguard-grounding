"""Build result figures for the manuscript pack from outputs/results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results.json"
OUT = ROOT / "outputs" / "figures"


def main() -> None:
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    claims = results["claims"]
    by = claims["by_field"]
    fields = ["injury", "weather", "light", "midair"]
    labels = ["Injury", "Weather", "Light", "Mid-air"]
    OUT.mkdir(parents=True, exist_ok=True)

    match_rates = [100 * by[f]["match_rate_answered"] for f in fields]
    fig, ax = plt.subplots(figsize=(6.7, 2.9))
    ax.bar(labels, match_rates, color="#2c6e8f")
    ax.set_ylabel("Match rate among answered slots (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Field values stated by the language model")
    for i, v in enumerate(match_rates):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_match_rate.png", dpi=200)
    plt.close(fig)

    answered = [by[f]["n_answered"] for f in fields]
    abstain = [by[f]["n_abstain"] for f in fields]
    fig, ax = plt.subplots(figsize=(6.7, 2.9))
    ax.bar(labels, answered, label="Answered", color="#4a9f6e")
    ax.bar(labels, abstain, bottom=answered, label="Abstained", color="#c4c4c4")
    ax.set_ylabel("Slots (n=200 per field)")
    ax.legend(loc="upper right")
    ax.set_title("Answered versus abstained slots")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_answer_abstain.png", dpi=200)
    plt.close(fig)

    matched = [by[f]["n_match"] for f in fields]
    mismatched = [by[f]["n_mismatch"] for f in fields]
    fig, ax = plt.subplots(figsize=(6.7, 2.9))
    ax.bar(labels, matched, label="Matched", color="#3d7ea6")
    ax.bar(labels, mismatched, bottom=matched, label="Mismatched", color="#c45c4a")
    ax.set_ylabel("Answered slots")
    ax.legend(loc="upper right")
    ax.set_title("Matches and mismatches among answered slots")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_match_mismatch.png", dpi=200)
    plt.close(fig)

    prov = results["provenance"]
    fig, ax = plt.subplots(figsize=(6.7, 2.3))
    ax.axis("off")
    text = (
        f"NTSB pre-2008 corpus: {prov['corpus_n']:,} records\n"
        f"Sample: n={prov['sample_n']}, seed={prov['seed']}\n"
        f"Model: {prov['model']}\n"
        f"Overall match among answered: {100 * claims['match_rate_answered']:.1f}% "
        f"({claims['n_match']}/{claims['n_answered']})"
    )
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11, family="monospace")
    ax.set_title("Graphical abstract — data and main finding")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_graphical_abstract.png", dpi=200)
    plt.close(fig)

    print("Wrote figures under", OUT)


if __name__ == "__main__":
    main()
