"""Counts, Wilson intervals, exact McNemar tests, and macro-F1. No model code."""
import math

from scipy.stats import binomtest, mannwhitneyu


def wilson(k, n, z=1.96):
    if n <= 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(b, n, 0.5, alternative="two-sided").pvalue)


def macro_f1(y_true, y_pred, labels):
    scores = []
    for lab in labels:
        tp = fp = fn = 0
        for truth, pred in zip(y_true, y_pred):
            if pred == lab and truth == lab:
                tp += 1
            elif pred == lab and truth != lab:
                fp += 1
            elif truth == lab and pred != lab:
                fn += 1
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(sum(scores) / len(scores)) if scores else 0.0


def summarize(y_true, y_pred, labels, minority):
    n = len(y_true)
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    support = sum(t == minority for t in y_true)
    hit = sum(t == minority and p == minority for t, p in zip(y_true, y_pred))
    return {
        "n": int(n),
        "correct": int(correct),
        "accuracy": float(correct / n) if n else None,
        "wilson95": wilson(correct, n),
        "minority": minority,
        "minority_support": int(support),
        "minority_correct": int(hit),
        "minority_recall": float(hit / support) if support else None,
        "macro_f1": macro_f1(y_true, y_pred, labels),
    }


def paired(y_true, left, right):
    b = c = 0
    for truth, a, d in zip(y_true, left, right):
        a_ok, d_ok = a == truth, d == truth
        if a_ok and not d_ok:
            b += 1
        elif d_ok and not a_ok:
            c += 1
    return {"llm_only_correct": int(b), "baseline_only_correct": int(c), "p": mcnemar_p(b, c)}


def mannwhitney_p(matched, mismatched):
    if len(matched) < 2 or len(mismatched) < 2:
        return None
    return float(mannwhitneyu(matched, mismatched, alternative="two-sided").pvalue)
