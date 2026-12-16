"""Maturity level 5 run: language-model field values versus extractors on public NTSB records.

Train narratives are year <= 2004. The external test is year >= 2006.
The language model is scored only on a fixed sample of that external test.
Year 2005 is held out of both and is not used.
"""
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from avguard import conformal, lexicon, metrics, parsing
from avguard.claims import FIELDS
from avguard.verifier import Verifier

ROOT = os.path.join(os.path.dirname(__file__), "..")
CSV_PATH = os.path.join(ROOT, "data", "records.csv")
OUT_DIR = os.path.join(ROOT, "outputs")
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SAMPLE_N = int(os.environ.get("AVGUARD_SAMPLE_N", "240"))
SAMPLE_SEED = 20261216
NARRATIVE_CHARS = 1600
MINORITY = {"injury": "FATL", "weather": "IMC", "light": "night", "midair": "yes"}
LABELS = {name: list(values) for name, values in FIELDS.items()}


def load_rows():
    csv.field_size_limit(10**8)
    with open(CSV_PATH, encoding="utf8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["year"] = int(row["year"])
    return rows


def mode(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return max(counts, key=counts.get)


def fit_predict(field, train, targets):
    verifier = Verifier(field).fit(
        [row["narrative"] for row in train],
        [row[field] for row in train],
    )
    predicted = {}
    probabilities = {}
    for name, rows in targets.items():
        if not rows:
            predicted[name] = np.array([])
            probabilities[name] = None
            continue
        proba = verifier.proba([row["narrative"] for row in rows])
        codes = verifier.clf.classes_[proba.argmax(1)]
        predicted[name] = np.asarray(codes)
        probabilities[name] = proba
    return verifier, predicted, probabilities


def column(rows, field, preds):
    return [preds[field][i] if not isinstance(preds, dict) else preds[i][field] for i in range(len(rows))]


def system_summary(rows, field, predictions):
    truth = [row[field] for row in rows]
    return metrics.summarize(truth, list(predictions), LABELS[field], MINORITY[field])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load_rows()
    years = [row["year"] for row in rows]
    train = [row for row in rows if row["year"] <= 2004]
    test = [row for row in rows if row["year"] >= 2006]
    early = sum(year < 1993 for year in years)
    rng = np.random.default_rng(SAMPLE_SEED)
    take = min(SAMPLE_N, len(test))
    chosen = np.sort(rng.choice(len(test), size=take, replace=False))
    sample = [test[int(i)] for i in chosen]
    majority = {field: mode(row[field] for row in train) for field in LABELS}

    print(f"records {len(rows)} train {len(train)} external {len(test)} sample {len(sample)}", flush=True)
    lex_test = [lexicon.extract(row["narrative"]) for row in test]
    lex_sample = [lexicon.extract(row["narrative"]) for row in sample]
    lexmaj_test = [lexicon.fill_majority(pred, majority) for pred in lex_test]
    lexmaj_sample = [lexicon.fill_majority(pred, majority) for pred in lex_sample]

    tfidf_test = {}
    tfidf_sample = {}
    verifiers = {}
    sample_proba = {}
    t0 = time.time()
    for field in LABELS:
        verifier, predicted, proba = fit_predict(field, train, {"test": test, "sample": sample})
        verifiers[field] = verifier
        tfidf_test[field] = predicted["test"]
        tfidf_sample[field] = predicted["sample"]
        sample_proba[field] = proba["sample"]
        print(f"fit {field} {time.time() - t0:.1f}s", flush=True)

    external = {}
    llm_block = {}
    for field in LABELS:
        truth_test = [row[field] for row in test]
        external[field] = {
            "majority": system_summary(test, field, [majority[field]] * len(test)),
            "lexicon": system_summary(test, field, [pred[field] for pred in lex_test]),
            "lexicon_majority": system_summary(test, field, [pred[field] for pred in lexmaj_test]),
            "tfidf_logreg": system_summary(test, field, tfidf_test[field]),
        }
        print(field, "external tfidf", round(external[field]["tfidf_logreg"]["accuracy"], 4), flush=True)

    responses = run_language_model(sample)
    parsed = [parsing.parse_model_output(item["raw"]) for item in responses]
    with open(os.path.join(OUT_DIR, "llm_responses.jsonl"), "w", encoding="utf8") as handle:
        for row, item, pred in zip(sample, responses, parsed):
            handle.write(json.dumps({
                "ev_id": row["ev_id"],
                "year": row["year"],
                "gold": {field: row[field] for field in LABELS},
                "narrative_sent": item["narrative_sent"],
                "truncated": item["truncated"],
                "raw": item["raw"],
                "parsed": pred,
            }, ensure_ascii=False) + "\n")

    for field in LABELS:
        truth = [row[field] for row in sample]
        llm_pred = [pred[field] for pred in parsed]
        answered = [(t, p) for t, p in zip(truth, llm_pred) if p != "unknown"]
        n_ans = len(answered)
        n_match = sum(t == p for t, p in answered)
        systems = {
            "language_model": system_summary(sample, field, llm_pred),
            "majority": system_summary(sample, field, [majority[field]] * len(sample)),
            "lexicon": system_summary(sample, field, [pred[field] for pred in lex_sample]),
            "lexicon_majority": system_summary(sample, field, [pred[field] for pred in lexmaj_sample]),
            "tfidf_logreg": system_summary(sample, field, tfidf_sample[field]),
        }
        pairs = {
            "llm_vs_majority": metrics.paired(truth, llm_pred, [majority[field]] * len(sample)),
            "llm_vs_lexicon": metrics.paired(truth, llm_pred, [pred[field] for pred in lex_sample]),
            "llm_vs_lexicon_majority": metrics.paired(truth, llm_pred, [pred[field] for pred in lexmaj_sample]),
            "llm_vs_tfidf_logreg": metrics.paired(truth, llm_pred, list(tfidf_sample[field])),
        }
        llm_block[field] = {
            "n": len(sample),
            "answered": n_ans,
            "abstained": len(sample) - n_ans,
            "matched_among_answered": int(n_match),
            "match_rate_among_answered": float(n_match / n_ans) if n_ans else None,
            "match_rate_among_answered_wilson95": metrics.wilson(n_match, n_ans),
            "systems": systems,
            "mcnemar": pairs,
            "support": support_block(field, sample, parsed, verifiers[field], sample_proba[field]),
        }
        acc = systems["language_model"]["accuracy"]
        print(field, "llm accuracy", None if acc is None else round(acc, 4), "answered", n_ans, flush=True)

    synthetic = synthetic_swap(test, verifiers)
    zip_path = os.path.join(ROOT, "data", "Pre2008.zip")
    sha = hashlib.sha256(open(zip_path, "rb").read()).hexdigest() if os.path.isfile(zip_path) else None
    payload = {
        "study": "ntsb-language-model-field-grounding",
        "generated": "2026-12-16",
        "dataset": {
            "name": "NTSB aviation accident database, pre-2008 release",
            "url": "https://data.ntsb.gov/avdata",
            "download": "https://data.ntsb.gov/avdata/FileDirectory/DownloadFile?fileID=Pre2008.zip",
            "zip_sha256": sha,
            "licence": "U.S. government public record; the zip contains no separate licence file",
            "accessed": "2026-12-16",
            "n_records": len(rows),
            "year_min": int(min(years)),
            "year_max": int(max(years)),
            "n_before_1993": int(early),
            "filter": "one probable-cause narrative of at least 120 characters; injury in NONE, MINR, SERS, FATL; weather VMC or IMC; light day or night",
        },
        "splits": {
            "train": {"rule": "year<=2004", "n": len(train)},
            "unused_year": {"rule": "year==2005", "n": sum(row["year"] == 2005 for row in rows)},
            "external_test": {"rule": "year>=2006", "n": len(test)},
            "note": "After the narrative-length filter, almost all retained records are from 1993 onward, so a cutoff in 1994 would not create a long historical training set.",
        },
        "model": {
            "name": MODEL_ID,
            "decoding": "greedy, max_new_tokens 80",
            "narrative_chars": NARRATIVE_CHARS,
            "sample_n": len(sample),
            "sample_seed": SAMPLE_SEED,
            "sample_rule": "simple random sample without replacement from year>=2006",
            "n_truncated": int(sum(item["truncated"] for item in responses)),
        },
        "majority_label": majority,
        "external_test": external,
        "llm_sample": llm_block,
        "synthetic_swap": synthetic,
        "limits": [
            "The language model is scored on a sample of the 2006-2007 records, not on every record.",
            "The structured field is the stored code, not an independent rereading by an investigator.",
            "Nothing here is a basis for accepting a summary in an investigation.",
            "Twilight records are excluded because the light field keeps only day and night.",
            "The swapped-label check is synthetic and is not a language-model result.",
        ],
    }
    path = os.path.join(OUT_DIR, "results.json")
    with open(path, "w", encoding="utf8") as handle:
        json.dump(payload, handle, indent=1)
    print("wrote", path, flush=True)


def support_block(field, sample, parsed, verifier, proba):
    claimed = []
    scores = []
    matched = []
    classes = {code: i for i, code in enumerate(verifier.clf.classes_)}
    for i, pred in enumerate(parsed):
        code = pred[field]
        if code not in classes:
            continue
        score = float(proba[i, classes[code]])
        claimed.append(code)
        scores.append(score)
        matched.append(code == sample[i][field])
    scores = np.asarray(scores, dtype=float)
    matched = np.asarray(matched, dtype=bool)
    rng = np.random.default_rng(7)
    order = rng.permutation(len(scores))
    cut = int(round(0.4 * len(scores))) if len(scores) else 0
    cal, ev = order[:cut], order[cut:]
    cal_false = scores[cal][~matched[cal]] if len(cal) else np.array([])
    ev_m = scores[ev][matched[ev]] if len(ev) else np.array([])
    ev_f = scores[ev][~matched[ev]] if len(ev) else np.array([])
    block = {
        "n_scored": int(len(scores)),
        "n_cal": int(len(cal)),
        "n_eval": int(len(ev)),
        "n_cal_false": int(len(cal_false)),
        "n_eval_matched": int(len(ev_m)),
        "n_eval_mismatched": int(len(ev_f)),
        "mean_score_matched_eval": float(ev_m.mean()) if len(ev_m) else None,
        "mean_score_mismatched_eval": float(ev_f.mean()) if len(ev_f) else None,
        "mannwhitney_p": metrics.mannwhitney_p(ev_m, ev_f),
        "threshold": None,
        "false_accept": None,
        "true_accept": None,
        "rule": "t is the k-th smallest calibration score among mismatched answered claims, k = ceil((n+1)*(1-0.05)); accept when the score is strictly greater than t",
    }
    if len(cal_false) >= 15 and len(ev):
        threshold = float(conformal.false_accept_threshold(cal_false, 0.05))
        block["threshold"] = threshold
        block["false_accept"] = float(np.mean(ev_f > threshold)) if len(ev_f) else None
        block["true_accept"] = float(np.mean(ev_m > threshold)) if len(ev_m) else None
    else:
        block["note"] = "Threshold not estimated: fewer than 15 mismatched calibration claims, or no evaluation rows."
    return block


def synthetic_swap(test, verifiers):
    rng = np.random.default_rng(1)
    take = min(1500, len(test))
    pick = rng.choice(len(test), size=take, replace=False)
    out = {"n": int(take), "labelled": "synthetic value swap, not a language-model output", "fields": {}}
    for field, verifier in verifiers.items():
        rows = [test[int(i)] for i in pick]
        proba = verifier.proba([row["narrative"] for row in rows])
        classes = {code: i for i, code in enumerate(verifier.clf.classes_)}
        wins = 0
        for i, row in enumerate(rows):
            others = [code for code in LABELS[field] if code != row[field]]
            wrong = others[int(rng.integers(0, len(others)))]
            if proba[i, classes[row[field]]] > proba[i, classes[wrong]]:
                wins += 1
        out["fields"][field] = {"true_score_gt_swap": int(wins), "rate": float(wins / take)}
    return out


def run_language_model(sample):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = os.environ.get("AVGUARD_MODEL_DIR")
    if not local:
        snap = "/tmp/hf/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots"
        if os.path.isdir(snap):
            names = [name for name in os.listdir(snap) if os.path.isdir(os.path.join(snap, name))]
            local = os.path.join(snap, names[0]) if names else MODEL_ID
        else:
            local = MODEL_ID
    os.environ.setdefault("HF_HOME", "/tmp/hf")
    tokenizer = AutoTokenizer.from_pretrained(local)
    model = AutoModelForCausalLM.from_pretrained(local)
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    responses = []
    batch = 4
    started = time.time()
    for start in range(0, len(sample), batch):
        chunk = sample[start:start + batch]
        prompts = []
        flags = []
        for row in chunk:
            text, truncated = parsing.prompt_for(row["narrative"], NARRATIVE_CHARS)
            flags.append((text[len(parsing.PROMPT):], truncated))
            messages = [{"role": "user", "content": text}]
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        encoded = tokenizer(prompts, return_tensors="pt", padding=True)
        prompt_len = encoded["input_ids"].shape[1]
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=80,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for i, row in enumerate(chunk):
            new_tokens = generated[i, prompt_len:]
            raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            sent, truncated = flags[i]
            responses.append({"raw": raw, "narrative_sent": sent, "truncated": truncated})
        done = start + len(chunk)
        if done <= batch or done % 40 == 0 or done == len(sample):
            rate = (time.time() - started) / done
            print(f"llm {done}/{len(sample)} {rate:.2f}s each", flush=True)
    return responses


if __name__ == "__main__":
    main()
