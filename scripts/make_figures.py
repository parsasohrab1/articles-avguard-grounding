"""Figures drawn only from outputs/results.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC = os.path.join(ROOT, "outputs", "results.json")
DEST = os.path.join(ROOT, "outputs", "figures")
FIELDS = ["injury", "weather", "light", "midair"]
SYSTEMS = [
    ("language_model", "Language model"),
    ("tfidf_logreg", "Narrative classifier"),
    ("lexicon_majority", "Lexicon, else majority"),
    ("majority", "Majority label"),
]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]


def pct(value):
    return 0.0 if value is None else 100 * value


def main():
    os.makedirs(DEST, exist_ok=True)
    data = json.load(open(SRC, encoding="utf8"))
    sample_accuracy(data)
    minority(data)
    external(data)
    support(data)
    print("figures", DEST)


def sample_accuracy(data):
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    x = np.arange(len(FIELDS))
    width = 0.18
    for i, (key, label) in enumerate(SYSTEMS):
        heights, lows, highs = [], [], []
        for field in FIELDS:
            block = data["llm_sample"][field]["systems"][key]
            heights.append(pct(block["accuracy"]))
            lo, hi = block["wilson95"]
            lows.append(pct(block["accuracy"]) - pct(lo))
            highs.append(pct(hi) - pct(block["accuracy"]))
        ax.bar(x + (i - 1.5) * width, heights, width, label=label, color=COLORS[i],
               yerr=np.vstack([lows, highs]), capsize=2, ecolor="#333333")
    ax.set_xticks(x, FIELDS)
    ax.set_ylabel("Slots matching the stored code (%)")
    ax.set_ylim(0, 100)
    n = data["model"]["sample_n"]
    ax.set_title(f"Same {n} narratives from 2006–2007")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(DEST, "fig1_sample_accuracy.png"), dpi=160)
    plt.close(fig)


def minority(data):
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    keys = [("tfidf_logreg", "Narrative classifier"), ("lexicon", "Lexicon"), ("majority", "Majority label")]
    x = np.arange(len(FIELDS))
    width = 0.22
    for i, (key, label) in enumerate(keys):
        heights = [pct(data["external_test"][field][key]["minority_recall"]) for field in FIELDS]
        ax.bar(x + (i - 1) * width, heights, width, label=label, color=COLORS[i + 1])
    ax.set_xticks(x, [f"{field}\n({data['external_test'][field]['majority']['minority']})" for field in FIELDS])
    ax.set_ylabel("Recall of the less common code (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"All {data['splits']['external_test']['n']} records from 2006–2007")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(DEST, "fig2_minority_recall.png"), dpi=160)
    plt.close(fig)


def external(data):
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    keys = [("tfidf_logreg", "Narrative classifier"), ("lexicon_majority", "Lexicon, else majority"), ("majority", "Majority label")]
    x = np.arange(len(FIELDS))
    width = 0.22
    for i, (key, label) in enumerate(keys):
        heights = [pct(data["external_test"][field][key]["accuracy"]) for field in FIELDS]
        ax.bar(x + (i - 1) * width, heights, width, label=label, color=COLORS[i + 1])
    ax.set_xticks(x, FIELDS)
    ax.set_ylabel("Slots matching the stored code (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Extractors on every 2006–2007 record")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(DEST, "fig3_external_extractors.png"), dpi=160)
    plt.close(fig)


def support(data):
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    matched, mismatched = [], []
    for field in FIELDS:
        block = data["llm_sample"][field]["support"]
        matched.append(0 if block["mean_score_matched_eval"] is None else block["mean_score_matched_eval"])
        mismatched.append(0 if block["mean_score_mismatched_eval"] is None else block["mean_score_mismatched_eval"])
    x = np.arange(len(FIELDS))
    ax.bar(x - 0.16, matched, 0.32, label="Matched the record", color="#0072B2")
    ax.bar(x + 0.16, mismatched, 0.32, label="Did not match", color="#D55E00")
    ax.set_xticks(x, FIELDS)
    ax.set_ylabel("Mean classifier probability of the stated code")
    ax.set_ylim(0, 1)
    ax.set_title("Support score on the held-out part of the model sample")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(DEST, "fig4_support_scores.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
