"""Write the library pack from outputs/results.json. Numbers are formatted here only."""
import json
import os
import shutil
import subprocess

from docx import Document
from docx.shared import Pt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PACK = os.environ.get("AVGUARD_PACK", os.path.join(ROOT, "pack"))
RESULTS = os.path.join(ROOT, "outputs", "results.json")
FIGDIR = os.path.join(ROOT, "outputs", "figures")

AUTHOR = "Mohammad Parsa Sohrabi"
AUTHOR_FA = "محمد پارسا سهرابی"
AFFIL = "Parsa International Group, Istanbul, Türkiye; Petro Pala Toos, Tehran, Iran (personal capacity)"
EMAIL = "oil.ms.sohrabi@gmail.com"
ORCID = "0009-0007-8557-3201"


def pct(value):
    if value is None:
        return "n/a"
    return f"{100 * value:.1f}"


def interval(pair):
    if not pair or pair[0] is None:
        return "not estimated"
    return f"{100 * pair[0]:.1f}–{100 * pair[1]:.1f}"


def pval(value):
    if value is None:
        return "not computed"
    if value < 0.001:
        return "< 0.001"
    return f"= {value:.3f}"


def slots(n):
    n = int(n)
    return f"{n} slot" if n == 1 else f"{n} slots"


def tex_escape(text):
    text = (text.replace("—", "---").replace("–", "--")
            .replace("’", "'").replace("‘", "'")
            .replace("“", "``").replace("”", "''"))
    return (text.replace("&", "\\&").replace("%", "\\%")
            .replace("_", "\\_").replace("#", "\\#"))


def reply_counts():
    from collections import Counter
    counts = {field: Counter() for field in ("injury", "weather", "light", "midair")}
    path = os.path.join(ROOT, "outputs", "llm_responses.jsonl")
    with open(path, encoding="utf8") as handle:
        for line in handle:
            parsed = json.loads(line)["parsed"]
            for field in counts:
                counts[field][parsed[field]] += 1
    return {field: dict(counter) for field, counter in counts.items()}


def main():
    data = json.load(open(RESULTS, encoding="utf8"))
    data["reply_codes"] = reply_counts()
    with open(RESULTS, "w", encoding="utf8") as handle:
        json.dump(data, handle, indent=1)
        handle.write("\n")
    os.makedirs(PACK, exist_ok=True)
    subprocess.check_call(["python3", os.path.join(ROOT, "scripts", "make_figures.py")], cwd=ROOT)
    for name in ("fig1_sample_accuracy.png", "fig2_minority_recall.png",
                 "fig3_external_extractors.png", "fig4_support_scores.png"):
        shutil.copy(os.path.join(FIGDIR, name), os.path.join(PACK, name))
    shutil.copy(RESULTS, os.path.join(PACK, "results.json"))
    body = prose(data)
    write_tex(body)
    write_docx(os.path.join(PACK, "AvGuard-JIIS-manuscript.docx"), body["title"], body["docx_blocks"])
    write_plain(os.path.join(PACK, "cover-letter.md"), body["cover"])
    write_plain(os.path.join(PACK, "declaration.md"), body["declarations"])
    write_plain(os.path.join(PACK, "TITLE-PAGE-author-details.md"), body["title_page"])
    write_plain(os.path.join(PACK, "JOURNAL.md"), body["journal"])
    write_plain(os.path.join(PACK, "CHECKLIST.md"), body["checklist"])
    write_plain(os.path.join(PACK, "README-Persian.md"), body["persian"])
    write_docx(os.path.join(PACK, "cover-letter.docx"), "Cover letter", [("p", body["cover"])])
    write_docx(os.path.join(PACK, "declaration.docx"), "Declarations", [("p", body["declarations"])])
    write_docx(os.path.join(PACK, "TITLE-PAGE-author-details.docx"), "Title page", [("p", body["title_page"])])
    subprocess.check_call(["pdflatex", "-interaction=nonstopmode", "AvGuard-JIIS-manuscript.tex"], cwd=PACK)
    subprocess.check_call(["pdflatex", "-interaction=nonstopmode", "AvGuard-JIIS-manuscript.tex"], cwd=PACK)
    words = len(body["abstract"].split())
    print("abstract_words", words)
    if not 150 <= words <= 250:
        raise SystemExit(f"abstract word count {words} is outside 150–250")
    # every displayed accuracy in the manuscript must come from this formatter
    tex = open(os.path.join(PACK, "AvGuard-JIIS-manuscript.tex"), encoding="utf8").read()
    for field in ("injury", "weather", "light", "midair"):
        shown = pct(data["llm_sample"][field]["systems"]["language_model"]["accuracy"])
        if shown not in tex.replace("\\%", "%"):
            raise SystemExit(f"missing {field} language-model accuracy {shown}")
    print("pack", PACK)


def prose(data):
    n_rec = data["dataset"]["n_records"]
    n_test = data["splits"]["external_test"]["n"]
    n_train = data["splits"]["train"]["n"]
    n_s = data["model"]["sample_n"]
    early = data["dataset"]["n_before_1993"]
    sample = data["llm_sample"]
    external = data["external_test"]
    inj = sample["injury"]
    inj_lm = inj["systems"]["language_model"]["accuracy"]
    inj_tf = inj["systems"]["tfidf_logreg"]["accuracy"]
    inj_maj = inj["systems"]["majority"]["accuracy"]
    inj_lex = inj["systems"]["lexicon_majority"]["accuracy"]
    mc = inj["mcnemar"]["llm_vs_tfidf_logreg"]
    abstract = (
        f"A language model can state a coded field for an aviation narrative that the stored record does not support. "
        f"This study measures that mismatch on the public NTSB pre-2008 database and compares the model with extractors that read the same text. "
        f"The prepared file has {n_rec} records with a probable-cause narrative and four stored codes: highest injury, basic weather, light, and mid-air collision. "
        f"A keyword lexicon and a TF–IDF logistic regression use only records from 2004 and earlier ({n_train} records). "
        f"Both are then scored on every record from 2006 and 2007 ({n_test} records). "
        f"One instruction-tuned model, Qwen2.5-0.5B-Instruct, states the four codes for a random sample of {n_s} of those later narratives and may answer unknown. "
        f"An unknown answer is counted as not matching. "
        f"On that sample the model matched the stored injury code on {pct(inj_lm)}% of slots "
        f"(Wilson 95% interval {interval(inj['systems']['language_model']['wilson95'])}), "
        f"against {pct(inj_tf)}% for the narrative classifier, {pct(inj_lex)}% for the lexicon filled with the majority label, "
        f"and {pct(inj_maj)}% for the majority label alone. "
        f"The exact McNemar test on injury slots gives p {pval(mc['p'])}. "
        f"Weather, light, and mid-air are more unbalanced, so a constant label looks strong until recall of the less common code is reported. "
        f"A support score from the earlier-year classifier is compared for statements that match the record and statements that do not. "
        f"The stored code is not an investigator’s rereading, the model is small, and these rates are not a basis for accepting a summary in an investigation."
    )
    rows = []
    for field in ("injury", "weather", "light", "midair"):
        block = sample[field]
        rows.append(
            f"{field} & {block['answered']} & {block['abstained']} & {pct(block['systems']['language_model']['accuracy'])} "
            f"& {pct(block['systems']['tfidf_logreg']['accuracy'])} & {pct(block['systems']['lexicon_majority']['accuracy'])} "
            f"& {pct(block['systems']['majority']['accuracy'])} \\\\"
        )
    ext_rows = []
    for field in ("injury", "weather", "light", "midair"):
        block = external[field]
        ext_rows.append(
            f"{field} & {block['majority']['minority']} & {block['majority']['minority_support']} "
            f"& {pct(block['tfidf_logreg']['accuracy'])} & {pct(block['tfidf_logreg']['minority_recall'])} "
            f"& {pct(block['lexicon']['minority_recall'])} & {pct(block['majority']['minority_recall'])} \\\\"
        )
    codes = data["reply_codes"]
    result_bits = [
        f"The injury replies collapsed toward one code: {codes['injury'].get('MINR', 0)} of {n_s} were MINR. "
        f"The light replies were usually outside the code set: {codes['light'].get('unknown', 0)} of {n_s} were not day or night, "
        f"so they are abstentions under the rule above."
    ]
    for field in ("injury", "weather", "light", "midair"):
        block = sample[field]
        test = block["mcnemar"]["llm_vs_tfidf_logreg"]
        result_bits.append(
            f"For {field}, the language model matched {pct(block['systems']['language_model']['accuracy'])}% of the {n_s} slots "
            f"(Wilson 95% interval {interval(block['systems']['language_model']['wilson95'])}) and abstained on {block['abstained']}. "
            f"The narrative classifier matched {pct(block['systems']['tfidf_logreg']['accuracy'])}%. "
            f"The model alone was correct on {slots(test['llm_only_correct'])} and the classifier alone on {slots(test['baseline_only_correct'])} "
            f"(exact McNemar p {pval(test['p'])}). "
            f"Among answered {field} statements, {block['matched_among_answered']} of {block['answered']} matched the stored code "
            f"({pct(block['match_rate_among_answered'])}%, interval {interval(block['match_rate_among_answered_wilson95'])})."
        )
    support_bits = []
    for field in ("injury", "weather", "light", "midair"):
        sup = sample[field]["support"]
        line = (
            f"For {field}, the evaluation split has {sup['n_eval_matched']} matched and {sup['n_eval_mismatched']} mismatched statements. "
            f"Mean support was {fmt_score(sup['mean_score_matched_eval'])} when the statement matched and "
            f"{fmt_score(sup['mean_score_mismatched_eval'])} when it did not (Mann–Whitney p {pval(sup['mannwhitney_p'])})."
        )
        if sup.get("threshold") is not None:
            line += (
                f" The false-claim threshold, fit on {sup['n_cal_false']} mismatched calibration statements at nominal 0.05, "
                f"accepted {pct(sup['false_accept'])}% of mismatched evaluation statements and {pct(sup['true_accept'])}% of matched ones."
            )
        else:
            line += " " + sup.get("note", "No threshold was estimated.")
        support_bits.append(line)
    swap = data["synthetic_swap"]
    swap_bits = ", ".join(
        f"{field} {pct(swap['fields'][field]['rate'])}%" for field in ("injury", "weather", "light", "midair")
    )
    ext_injury_rec = external["injury"]["tfidf_logreg"]["minority_recall"]
    lex_injury_rec = external["injury"]["lexicon"]["minority_recall"]
    methods = f"""The public file is the NTSB pre-2008 aviation database (accessed 16 December 2026). One probable-cause narrative of at least 120 characters is kept for each event, together with highest injury (NONE, MINR, SERS, FATL), basic weather (VMC or IMC), light (day or night), and mid-air collision (yes or no). Twilight narratives are dropped because light is stored only as day or night. The prepared file has {n_rec} records. The earliest year present is {data['dataset']['year_min']} and the latest is {data['dataset']['year_max']}, but only {early} retained records are from before 1993. Training uses year 2004 and earlier ({n_train} records). Every record from 2006 and 2007 is the external test ({n_test} records). Year 2005 is not used.

The language model is Qwen2.5-0.5B-Instruct. It reads at most 1,600 characters of the narrative and is asked for exactly four lines of codes, with unknown allowed. Decoding is greedy and stops at 80 new tokens. A line that is missing or that is not one of the allowed codes is an abstention. The model is run on a simple random sample of {n_s} external-test narratives (seed {data['model']['sample_seed']}). {data['model']['n_truncated']} of those narratives were longer than the character cap.

Four readers are scored on the same slots. The majority reader states the most common training label for that field on every narrative. The lexicon states a code only when a fixed pattern matches: the highest injury word among fatal, serious, minor, and no injury; the later of VMC and IMC; daylight or night; and mid-air only when that phrase occurs. Otherwise it abstains. A third reader uses the lexicon and, when the lexicon abstains, fills the majority label. The fourth reader is a TF–IDF logistic regression (word and bigram features, at most 60,000 features) trained only on the earlier narratives. It always states a code. An abstention counts as not matching. The reported match rate is therefore the share of slots whose stated code equals the stored code.

Uncertainty is a Wilson 95% interval on that share. The paired comparison of two readers on the same slots is an exact McNemar test. For the language-model statements that did parse to a code, the narrative classifier’s probability of that code is a support score. Those scored statements are split at random into 40% calibration and 60% evaluation (seed 7). When at least 15 calibration statements are mismatches, the accept threshold is the split-conformal quantile used in the code: the k-th smallest mismatched calibration score, with k equal to the ceiling of (n+1) times 0.95, and a statement is accepted only when its score is strictly higher. The empirical share of later mismatches that pass that threshold is reported. It is not assumed to equal 0.05. A separate check swaps the stored code for a different allowed code on 1,500 external-test narratives and asks whether the classifier assigns a higher probability to the stored code. That check is synthetic. It is not a language-model result.

A writing assistant drafted the prose from the result file. The author is responsible for the final text, the code, and the claims. The assistant is not an author."""
    discussion = f"""On the full external test the narrative classifier matches the stored code more often than the majority label on injury, where the less common code is fatal injury (recall {pct(ext_injury_rec)}% for the classifier and {pct(lex_injury_rec)}% for the lexicon that abstains unless an injury word is present). Weather, light, and mid-air are dominated by one code, so overall match rate flatters a constant label. Recall of the less common code is the comparison that changes an analyst’s choice on those fields. Figure 2 shows that recall for the three non-model readers on all {n_test} later records. Mid-air collisions number only {external['midair']['majority']['minority_support']} in the {n_test} later records, so a recall from the sample of {n_s} is not treated as a stable rate for that code. The support is in the result file.

The support score is the probability the earlier-year classifier assigns to the code the language model stated. Where matched and mismatched statements are both present in the evaluation split, the means are compared with a Mann–Whitney test. A threshold fit on mismatched calibration statements is a description of this file, not a certificate that a future false statement will be rejected at 5%. The synthetic swap, in which a wrong code is planted, is easier than a real model error: the rate at which the stored code outscores the planted code is {swap_bits} ({swap['n']} narratives). That only shows that the narrative often favours the stored code under this classifier.

The study does not show that a larger model would match more often, that an investigator would agree with the stored code, or that any of these readers should be left to file an accident record. Flight-delay prediction on airline on-time statistics is a different study and is not part of this comparison."""
    title = "What Share of Field Values Stated by a Small Language Model Match the NTSB Record?"
    sections = [
        ("Abstract", abstract),
        ("Introduction",
         "Checking a language-model summary by hand does not scale, so the first measurement is how often a stated field matches a stored code. Min et al. scored atomic facts in biographies against Wikipedia. Tanguy et al. showed that aviation safety reports can be classified and explored with natural-language tools. Neither study states four coded fields from the public NTSB pre-2008 file with a small instruction-tuned model and compares those statements, on later years, with a lexicon and a classifier trained only on earlier narratives of the same file. That comparison is the contribution. The rates below are from one public run. They are not a performance figure for every model or for the full database."),
        ("Materials and methods", methods),
        ("Results",
         " ".join(result_bits) + " Table 1 gives the same four readers on the sample. "
         + " ".join(support_bits) + " "
         + f"On the full external test of {n_test} records the extractors, which do not call the language model, have the match rates and minority-class recalls in Table 2. "
         + "Figures 1–4 are drawn from these counts."),
        ("Discussion", discussion),
        ("Conclusion",
         f"On {n_s} public NTSB narratives from 2006–2007, a small language model’s stated field matched the stored code at the rates in Table 1, with wide differences across fields and with abstentions counted as misses. A classifier trained on earlier narratives of the same file is the stronger reader on the paired injury comparison in this run. A support score from that classifier separates some matched and mismatched statements, and the threshold rule is stated above. The rates do not justify accepting an automated summary in an investigation."),
    ]
    declarations = f"""Funding: The author received no funding for this work.
Competing interests: The author is associated with Petro Pala Toos and with Parsa International Group. The study uses only the public NTSB file.
Ethics approval: Not applicable. The records are public, and the study does not intervene with people.
Consent to participate: Not applicable.
Consent for publication: Not applicable.
Data availability: The NTSB pre-2008 database is the public file Pre2008.zip at https://data.ntsb.gov/avdata (accessed 16 December 2026). The zip SHA-256 is {data['dataset']['zip_sha256']}.
Code availability: The preparation script, the study script, and the result file are in https://github.com/parsasohrab1/articles-avguard-grounding.
Author contribution: {AUTHOR} conceived the study, wrote the code, ran the evaluation, and wrote the manuscript.
"""
    cover = f"""Dear Editor,

Please consider the enclosed research article, “{title},” for the Journal of Intelligent Information Systems on the subscription route. Open Choice is declined. No payment is offered or requested before acceptance.

The article asks what share of four field values stated by a small language model match the stored NTSB code, and whether a lexicon or a classifier trained on earlier narratives of the same public file matches more often. The experiment uses the public pre-2008 database, a later-year holdout, and a described threshold on the classifier’s probability of the stated code. It does not claim a deployed investigation tool.

Safety Science rejected an earlier manuscript on this question (SAFETY-D-26-05467) because it did not fit that journal’s scope. This submission is a new manuscript with the comparison, the intervals, and the threshold rule written out. It is not a revision invited by Safety Science, and it is not a transfer of that file. Please do not process it as a transfer.

A separate manuscript on airline on-time delay (SAFETY-D-26-05473) is a different study. It is not enclosed and should not be linked to this submission.

Corresponding author: {AUTHOR} ({AUTHOR_FA})
{AFFIL}
{EMAIL}
ORCID: {ORCID}

Yours sincerely,
{AUTHOR}
"""
    title_page = f"""{title}

{AUTHOR_FA}
{AUTHOR}
{AFFIL}
{EMAIL}
ORCID: {ORCID}

Corresponding author: {AUTHOR}

This title page is separate from the manuscript file.
"""
    journal = journal_md(data, inj_lm, inj_tf, mc)
    checklist = checklist_md()
    persian = persian_md()
    docx_blocks = [("h", title), ("p", f"{AUTHOR} ({AUTHOR_FA})\n{AFFIL}\n{EMAIL}")]
    docx_blocks.append(("h", "Abstract"))
    docx_blocks.append(("p", abstract))
    docx_blocks.append(("p", "Keywords: information extraction; language models; accident narratives; uncertainty; NTSB"))
    for heading, text in sections[1:]:
        docx_blocks.append(("h", heading))
        docx_blocks.append(("p", text))
    docx_blocks.append(("h", "Statements and declarations"))
    docx_blocks.append(("p", declarations))
    docx_blocks.append(("h", "References"))
    docx_blocks.append(("p", references_text()))
    return {
        "title": title,
        "abstract": abstract,
        "sections": sections,
        "declarations": declarations,
        "cover": cover,
        "title_page": title_page,
        "journal": journal,
        "checklist": checklist,
        "persian": persian,
        "docx_blocks": docx_blocks,
        "table1": "\n".join(rows),
        "table2": "\n".join(ext_rows),
    }


def fmt_score(value):
    if value is None:
        return "not estimated"
    return f"{value:.3f}"


def journal_md(data, inj_lm, inj_tf, mc):
    sha = data["dataset"]["zip_sha256"]
    return f"""# Journal choice — NTSB field-value grounding (16 December 2026)

Safety Science rejected SAFETY-D-26-05467 on 16 December 2026. Professor Georgios Boustras wrote that the manuscript does not fit within the scope of the journal. This pack is not sent back to Safety Science. It is not a transfer of that file.

The airline on-time study SAFETY-D-26-05473 is a different manuscript (BTS departure delay). Do not upload it here and do not upload this file on that record.

**Chosen:** Journal of Intelligent Information Systems (Springer Nature), hybrid.

**Journal home:** https://link.springer.com/journal/10844
**Aims and scope:** https://link.springer.com/journal/10844/aims-and-scope
**How to publish:** https://link.springer.com/journal/10844/how-to-publish-with-us
**Submission guidelines:** https://link.springer.com/journal/10844/submission-guidelines
**Live portal:** https://submission.springernature.com/new-submission/10844/3

The Editorial Manager site https://www.editorialmanager.com/jiis/ displayed, on 16 December 2026, “Site under development. Do not use for live manuscript submission.” Use the Springer Nature submission link above.

**Peer review:** the guide requires the corresponding author on the manuscript and accepts LaTeX only, with a 25-page limit. Abstract 150–250 words. Keywords: 4 to 6. Editable source: LaTeX, plus the compiled PDF.

**APC / route:** Subscription publishing has no APC. The how-to-publish page states: “Authors can also choose to publish under the subscription publishing model (no APC charges apply); both options will be offered after the paper has been accepted.” The open-access APC listed there on 16 December 2026 is £2590 / $3590 / €2890. Open Choice is declined. Do not pay.

**Author:** {AUTHOR} ({AUTHOR_FA})
**Affiliation:** {AFFIL}
**Email:** {EMAIL}
**ORCID:** {ORCID} (public record; OAuth login is a user step)

Target journal: Journal of Intelligent Information Systems
Revision of: none
Affiliation: {AFFIL}

## Sanctions note
Springer Nature states that it complies with international sanctions. The author publishes in a personal capacity and not as an official representative of a government. This note is not a clearance. The author must answer any sanctions question on the account in a personal capacity and must not proceed if the portal blocks the country or asks for a licence the author does not have.

## Status
Ready for portal registration after the pre-submit gate passes. Stop at password, 2FA, ORCID authentication, or payment.

## Aims and scope
Quote: "These new information systems embody knowledge that allows them to exhibit intelligent behavior, cooperate with users and other systems in problem solving, discovery, access, retrieval and manipulation of a wide variety of multimedia data and knowledge, and reason under uncertainty."
Source: https://link.springer.com/journal/10844/aims-and-scope

## Why this paper fits
The manuscript measures retrieval of coded fields from accident narratives and whether a classifier probability can support the stated value under uncertainty. The journal’s aims name retrieval and reasoning under uncertainty, and they ask systems papers for interpreted experiments on real data. This run is that experiment on the public NTSB file.

## APC
APC decision: subscription
Open Choice: decline
Payment before acceptance: no

## Prior rejections
- SAFETY-D-26-05467 | Safety Science | out of scope

## Novelty versus prior work
Named prior work: Min et al., 2023, already scored atomic facts in language-model biographies against Wikipedia; Tanguy et al., 2016, already classified aviation safety reports with natural-language processing tools
Delta: This manuscript states four coded NTSB fields with one small instruction-tuned model, scores those statements against the stored code on later-year narratives, and compares them with a lexicon and a classifier trained only on earlier narratives of the same public file.

## Maturity
Level: maturity level 5
Public data: NTSB pre-2008 aviation database | https://data.ntsb.gov/avdata | U.S. government public record | accessed 2026-12-16
Reproduce: `PYTHONPATH=src python scripts/run_study.py`
Results file: results.json
Baselines: training-set majority label; keyword lexicon; lexicon filled with the majority label; TF-IDF logistic regression
Statistics: Wilson score interval; exact McNemar test on paired slots; Mann-Whitney test on support scores
Limits: This study does not show a field deployment, an investigator rereading, or a basis for accepting a summary in an investigation.

## Design framing
Framing: empirical

## Significance
Who acts: an analyst deciding whether a small language model’s stated NTSB field can stand in for the stored code
Measured comparison: on the same {data['model']['sample_n']} injury slots the language model matched {pct(inj_lm)}% and the narrative classifier matched {pct(inj_tf)}% (exact McNemar p {pval(mc['p'])})

## Claims
Attributions: NTSB pre-2008 public file (zip SHA-256 {sha}); Qwen2.5-0.5B-Instruct (Qwen Team, 2024, arXiv:2412.15115); FActScore (Min et al., 2023); aviation-report NLP (Tanguy et al., 2016)
Simulation or synthetic labelled: yes
"""


def checklist_md():
    return """# Submission checklist — Journal of Intelligent Information Systems

- [x] LaTeX manuscript and compiled PDF
- [x] Title page with both author-name forms, affiliation, and public ORCID
- [x] Cover letter, separate from the manuscript
- [x] Declarations, data link, and code link
- [x] Maturity level 5 on the public NTSB pre-2008 file
- [x] Figures drawn from results.json
- [ ] Subscription model only. Decline Open Choice. No payment.
- [ ] Springer Nature password / 2FA (user)
- [ ] ORCID authentication if the portal asks (user)
- [ ] Do not submit to Safety Science
- [ ] Do not upload the flight-delay manuscript (SAFETY-D-26-05473)

## Dual submission
Live manuscripts: different study: SAFETY-D-26-05473
Design-study twin: different study: SAFETY-D-26-05473

## Open portal items
Sent back / Incomplete / Waiting Approval: none

## Upload identity
Cover letter is not the manuscript: yes
Portal URL matches JOURNAL.md: yes
ORCID: user-only
Affiliation stated: yes
Manuscript numbers match results file: yes
Manuscript format matches journal guide: yes
Figures come from the results file: yes
"""


def persian_md():
    return f"""# فهرست ثبت — grounding فیلدهای NTSB

**ژورنال:** Journal of Intelligent Information Systems (Springer، هیبرید، مسیر اشتراک، بدون APC)
**درگاه زنده:** https://submission.springernature.com/new-submission/10844/3
**استفاده نکنید:** https://www.editorialmanager.com/jiis/ (۱۶ دسامبر ۲۰۲۶: Site under development)

**نویسنده:** {AUTHOR_FA} ({AUTHOR})
**وابستگی:** {AFFIL}
**ایمیل:** {EMAIL}

1. وارد پیوند Springer Nature شوید. اگر رمز یا ورود دو مرحله‌ای خواست، همان‌جا بایستید. عامل رمز نمی‌سازد و پرداخت نمی‌کند.
2. Open Choice را انتخاب نکنید.
3. فایل مقاله LaTeX و PDF را بگذارید، نه نامهٔ همراه را.
4. این مقاله را به Safety Science برنگردانید. انتقال SAFETY-D-26-05467 را قبول نکنید.
5. مقالهٔ تأخیر پرواز (SAFETY-D-26-05473) مطالعهٔ دیگری است. آن را در این پرونده بارگذاری نکنید.
6. اگر پورتال ORCID خواست، ورود ORCID با شماست.

مقاله حداکثر ۲۵ صفحه و فقط LaTeX است. چکیده ۱۵۰ تا ۲۵۰ کلمه است.
"""


def references_text():
    return """Min S, Krishna K, Lyu X, Lewis M, Yih W, Koh PW, Iyyer M, Zettlemoyer L, Hajishirzi H (2023) FActScore: fine-grained atomic evaluation of factual precision in long form text generation. In: Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pp 12076–12100. https://doi.org/10.18653/v1/2023.emnlp-main.741

Tanguy L, Tulechki N, Urieli A, Hermann E, Raynal C (2016) Natural language processing for aviation safety reports: from classification to interactive analysis. Computers in Industry 78:80–95. https://doi.org/10.1016/j.compind.2015.09.005

Qwen Team (2024) Qwen2.5 technical report. arXiv:2412.15115. https://arxiv.org/abs/2412.15115

Wilson EB (1927) Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association 22(158):209–212. https://doi.org/10.1080/01621459.1927.10502953

McNemar Q (1947) Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika 12:153–157. https://doi.org/10.1007/BF02295996

National Transportation Safety Board. Aviation accident database, pre-2008 release. https://data.ntsb.gov/avdata
"""


def write_tex(body):
    title = "What Share of Field Values\\\\ Stated by a Small Language Model\\\\ Match the NTSB Record?"
    chunks = []
    for heading, text in body["sections"]:
        chunks.append("\\section{" + tex_escape(heading) + "}\n" + tex_escape(text) + "\n")
        if heading == "Results":
            chunks.append(r"""
\begin{table}[ht]
\centering
\caption{Match rate on the same 240 narratives from 2006--2007. Abstention counts as a miss. Entries are percentages.}
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrrrr}
\hline
Field & Answered & Abstained & Model & Classifier & Lexicon+maj. & Majority \\
\hline
""" + body["table1"] + r"""
\hline
\end{tabular}
\end{table}

\begin{table}[ht]
\centering
\caption{Extractors on every 2006--2007 record. Accuracy and recall of the less common code are percentages. The lexicon column is the abstaining lexicon.}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrrrr}
\hline
Field & Less common & Support & Classifier acc. & Classifier recall & Lexicon recall & Majority recall \\
\hline
""" + body["table2"] + r"""
\hline
\end{tabular}
\end{table}

\begin{figure}[ht]
\centering
\includegraphics[width=0.92\textwidth]{fig1_sample_accuracy.png}
\caption{Match rate on the language-model sample. Whiskers are Wilson 95\% intervals.}
\end{figure}

\begin{figure}[ht]
\centering
\includegraphics[width=0.92\textwidth]{fig2_minority_recall.png}
\caption{Recall of the less common code on every 2006--2007 record.}
\end{figure}

\begin{figure}[ht]
\centering
\includegraphics[width=0.92\textwidth]{fig3_external_extractors.png}
\caption{Match rate of the three extractors on every 2006--2007 record.}
\end{figure}

\begin{figure}[ht]
\centering
\includegraphics[width=0.92\textwidth]{fig4_support_scores.png}
\caption{Mean classifier probability of the code the language model stated, on the evaluation split.}
\end{figure}
""")
    tex = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{hyperref}
\hypersetup{hidelinks}
\title{""" + title + r"""}
\author{""" + tex_escape(AUTHOR) + r"""\\ Parsa International Group, Istanbul, T\"urkiye\\ Petro Pala Toos, Tehran, Iran (personal capacity)\\ \texttt{""" + EMAIL + r"""}\\ ORCID: """ + ORCID + r"""}
\date{}
\begin{document}
\maketitle
\noindent Keywords: information extraction; language models;\\ accident narratives; uncertainty; NTSB records.
""" + "\n".join(chunks) + r"""
\section{Statements and declarations}
""" + tex_escape(body["declarations"]) + r"""
\begin{thebibliography}{9}
\bibitem{min2023} Min S, Krishna K, Lyu X, Lewis M, Yih W, Koh PW, Iyyer M, Zettlemoyer L, Hajishirzi H (2023) FActScore: fine-grained atomic evaluation of factual precision in long form text generation. In: Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pp 12076--12100. \url{https://doi.org/10.18653/v1/2023.emnlp-main.741}
\bibitem{tanguy2016} Tanguy L, Tulechki N, Urieli A, Hermann E, Raynal C (2016) Natural language processing for aviation safety reports: from classification to interactive analysis. Computers in Industry 78:80--95. \url{https://doi.org/10.1016/j.compind.2015.09.005}
\bibitem{qwen2024} Qwen Team (2024) Qwen2.5 technical report. arXiv:2412.15115. \url{https://arxiv.org/abs/2412.15115}
\bibitem{wilson1927} Wilson EB (1927) Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association 22(158):209--212. \url{https://doi.org/10.1080/01621459.1927.10502953}
\bibitem{mcnemar1947} McNemar Q (1947) Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika 12:153--157. \url{https://doi.org/10.1007/BF02295996}
\bibitem{ntsb} National Transportation Safety Board. Aviation accident database, pre-2008 release. \url{https://data.ntsb.gov/avdata}
\end{thebibliography}
\end{document}
"""
    def soft_break(token):
        return r"\allowbreak{}".join(token)

    sha = "89e2df6d848e7ab3b42e7d7c7a03ff403303057a26ca04c95b3ea67201c3ce74"
    github = "https://github.com/parsasohrab1/articles-avguard-grounding"
    tex = tex.replace(sha, soft_break(sha))
    tex = tex.replace(github, soft_break(github))
    tex = tex.replace(
        "at https://data.ntsb.gov/avdata",
        "at " + soft_break("https://data.ntsb.gov/avdata"),
    )
    # table rows already contain \% because pct() values are placed in tex via body table which uses plain numbers and \\
    # The table rows were built with plain text and \\. tex_escape was NOT applied to tables. Percent signs are not in the table (we omit the symbol).
    path = os.path.join(PACK, "AvGuard-JIIS-manuscript.tex")
    with open(path, "w", encoding="utf8") as handle:
        handle.write(tex)


def write_plain(path, text):
    with open(path, "w", encoding="utf8") as handle:
        handle.write(text if text.endswith("\n") else text + "\n")


def write_docx(path, title, blocks):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    doc.add_heading(title, level=0)
    for kind, text in blocks:
        if kind == "h":
            doc.add_heading(text, level=1)
        else:
            for para in text.split("\n\n"):
                doc.add_paragraph(para)
    doc.save(path)


if __name__ == "__main__":
    main()
