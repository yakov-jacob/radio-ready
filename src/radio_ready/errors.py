"""Automatic error tags for the rewrites scored by radio_ready.evaluate, for the error analysis.

Each (section, system) of an evaluation run gets the tags below (1 = the error is present).
Section-level scores (LaBSE similarity, AAE delta) come from the run's scores.csv; the rest is
computed line by line from the rewrites.

  explicit_left   a detected explicit word is still in the rewrite
  meaning_drift   a changed line kept less than --retain (default 0.5) of its content words
                  other than the explicit ones (words of 3+ letters, not stopwords): the
                  rewrite says something else, not just a cleaner version of the line
                  (section-level LaBSE similarity is almost 1 for every system, since most
                  lines are copied, so it cannot show drift)
  dialect_lost    AAE proportion fell by --aae-cutoff or more (default 0.10)
  stock_swap      a line that had an explicit word now has a stock substitute for it
                  (STOCK: freak, frick, stuff, dang, heck, darn, shoot, chick, butt, jerk...)
                  that the original line did not have
  deletion        a changed line is shorter and brings in no new word (the explicit word was
                  just dropped, as a mute edit would)
  syllables_off   a changed line is more than one syllable off the original
  rhyme_broken    a changed line neither keeps its end word nor rhymes with it
  overedit        a line without an explicit word was changed
And one non-error count, for the "rhyme kept by keeping the end word" analysis:
  end_word_copied share of rhyme-keeping changed lines that kept the very same end word

Outputs in the evaluation folder (outputs/evaluation/<name>/):
  errors.csv        tags per (section, system)
  error_counts.csv  share of sections with each tag, per system (the error table)
  check_sample.csv  --check rows (default 50), stratified over systems, with an empty
                    `agree` column per tag: a person marks y/n whether each tag is right
  examples.md       for each tag and system, up to --examples sections with the lines

After the check sheet is filled in:  python -m radio_ready.errors --agreement NAME
prints, per tag, how often the person agreed with the automatic tag.

Run:  python -m radio_ready.errors NAME [--systems A B ...]
      (NAME is the folder of a radio_ready.evaluate run, e.g. eval_sections_test)
"""

import argparse
import json
import random
import re

import numpy as np
import pandas as pd

from radio_ready.eval_set import EVAL_SECTIONS_JSONL
from radio_ready.evaluate import COPY, OUT_DIR, load_systems
from radio_ready.explicit import ExplicitDetector
from radio_ready.text import end_rhyme_kept, end_word, syllables

TAGS = ["explicit_left", "meaning_drift", "dialect_lost", "stock_swap", "deletion",
        "syllables_off", "rhyme_broken", "overedit"]
STOCK = {"stuff", "freak", "freaks", "freaking", "freakin", "freaked", "frick", "fricking",
         "frickin", "fricken", "dang", "darn", "darned", "heck", "shoot", "chick", "chicks",
         "butt", "butts", "jerk", "jerks", "crap", "crud", "fudge", "fudging", "effing",
         "flipping", "flippin", "mother-lover", "mother-lovin", "doggone", "dagnabbit"}
STOP = {"the", "and", "you", "your", "that", "this", "with", "for", "but", "are", "was", "all",
        "got", "get", "just", "like", "they", "them", "she", "her", "his", "him", "have", "what",
        "when", "then", "from", "out", "can", "not", "don't", "i'm", "it's", "ain't", "yeah",
        "know", "now", "too", "who", "how", "she's", "he's", "we're", "you're", "they're"}
RETAIN = 0.5
WORD = re.compile(r"[a-z']+")


def content(line: str, drop: set[str]) -> set[str]:
    return {w for w in WORD.findall(line.lower()) if len(w) >= 3 and w not in STOP
            and w not in drop}


def is_stock(new: str, old: str, explicit: set[str]) -> bool:
    """The line had an explicit word and now has a stock substitute it did not have."""
    have = set(WORD.findall(old.lower()))
    return bool(explicit) and any(w in STOCK and w not in have for w in WORD.findall(new.lower()))


def drifted(new: str, old: str, explicit: set[str], retain: float = RETAIN) -> bool:
    keep = content(old, explicit)
    return bool(keep) and len(keep & set(WORD.findall(new.lower()))) / len(keep) < retain


def tag(original: list[str], lines: list[str], detector, retain: float = RETAIN) -> dict:
    changed = [(a, b) for a, b in zip(original, lines) if a != b]
    flagged = [bool(detector.find(l)) for l in original]
    found = {a: set(detector.find(a)) for a, _ in changed}
    kept = [(a, b) for a, b in changed if end_rhyme_kept(a, b)]

    def deleted(a, b):
        new = set(WORD.findall(b.lower())) - set(WORD.findall(a.lower()))
        return syllables(b) < syllables(a) and not new

    return {
        "explicit_left": int(bool(detector.find("\n".join(lines)))),
        "stock_swap": int(any(is_stock(b, a, found[a]) for a, b in changed)),
        "meaning_drift": int(any(drifted(b, a, found[a], retain) for a, b in changed)),
        "deletion": int(any(deleted(a, b) for a, b in changed)),
        "syllables_off": int(any(abs(syllables(a) - syllables(b)) > 1 for a, b in changed)),
        "rhyme_broken": int(any(not end_rhyme_kept(a, b) for a, b in changed)),
        "overedit": int(any(a != b and not f for (a, b), f in zip(zip(original, lines), flagged))),
        "lines_changed": len(changed),
        "end_word_copied": (np.mean([end_word(a) == end_word(b) for a, b in kept])
                            if kept else np.nan),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Automatic error tags for an evaluation run.")
    parser.add_argument("name", help="folder of a radio_ready.evaluate run")
    parser.add_argument("--input", default=str(EVAL_SECTIONS_JSONL))
    parser.add_argument("--systems", nargs="+", default=None)
    parser.add_argument("--retain", type=float, default=RETAIN)
    parser.add_argument("--aae-cutoff", type=float, default=0.10)
    parser.add_argument("--check", type=int, default=50)
    parser.add_argument("--examples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--agreement", action="store_true",
                        help="score a filled-in check_sample.csv instead of tagging")
    args = parser.parse_args()
    out = OUT_DIR / args.name

    if args.agreement:
        sheet = pd.read_csv(out / "check_sample.csv", dtype=str, keep_default_na=False)
        print("| Tag | Tagged | Checked | Person agreed |\n| --- | --- | --- | --- |")
        for t in TAGS:
            marks = sheet[f"agree_{t}"].str.strip().str.lower().str[:1]
            done = marks.isin(["y", "n"])
            print(f"| {t} | {int((sheet[t] == '1').sum())} | {int(done.sum())} | "
                  f"{(marks[done] == 'y').mean():.0%} |" if done.any() else f"| {t} | - | 0 | - |")
        return

    scores = pd.read_csv(out / "scores.csv")
    sections = {r["id"]: r for r in map(json.loads, open(args.input, encoding="utf-8"))}
    systems = load_systems(set(scores["id"]))
    names = [s for s in scores["system"].unique() if s != COPY
             and (not args.systems or s in args.systems) and s in systems]
    detector = ExplicitDetector()
    rows = []
    for _, s in scores[scores["system"].isin(names)].iterrows():
        original, lines = sections[s["id"]]["lines"], systems[s["system"]][s["id"]]
        t = tag(original, lines, detector, args.retain)
        t["dialect_lost"] = int(pd.notna(s["aae_delta"]) and s["aae_delta"] <= -args.aae_cutoff)
        rows.append({"id": s["id"], "system": s["system"], **t,
                     "similarity": s["similarity"], "aae_delta": s["aae_delta"]})
    errors = pd.DataFrame(rows)
    errors.to_csv(out / "errors.csv", index=False)
    counts = errors.groupby("system")[TAGS + ["end_word_copied"]].mean().round(3)
    counts.insert(0, "sections", errors.groupby("system").size())
    counts["any_error"] = errors[TAGS].max(axis=1).groupby(errors["system"]).mean().round(3)
    counts.to_csv(out / "error_counts.csv")
    print(counts.to_string())

    # check sheet: the same number of rows from each system, rows with at least one tag first
    rng = random.Random(args.seed)
    per = max(1, args.check // max(1, len(names)))
    picked = []
    for n in names:
        sub = errors[errors["system"] == n].to_dict("records")
        rng.shuffle(sub)
        sub.sort(key=lambda r: -max(r[t] for t in TAGS))
        picked += sub[:per]
    rng.shuffle(picked)
    sheet = pd.DataFrame([{
        "id": r["id"], "system": r["system"],
        "original": "\n".join(sections[r["id"]]["lines"]),
        "rewrite": "\n".join(systems[r["system"]][r["id"]]),
        **{t: r[t] for t in TAGS}, **{f"agree_{t}": "" for t in TAGS}, "notes": ""}
        for r in picked[: args.check]])
    sheet.to_csv(out / "check_sample.csv", index=False)

    with open(out / "examples.md", "w", encoding="utf-8") as md:
        for t in TAGS:
            md.write(f"# {t}\n\n")
            for n in names:
                hits = errors[(errors["system"] == n) & (errors[t] == 1)]
                for _, r in hits.sample(min(args.examples, len(hits)),
                                        random_state=args.seed).iterrows():
                    md.write(f"**{n}** | {r['id']} | similarity {r['similarity']:.2f}\n\n")
                    md.write("| original | rewrite |\n| --- | --- |\n")
                    for a, b in zip(sections[r["id"]]["lines"], systems[n][r["id"]]):
                        md.write(f"| {a} | {'=' if a == b else b} |\n")
                    md.write("\n")
    print(f"outputs: {out}/errors.csv, error_counts.csv, check_sample.csv, examples.md")


if __name__ == "__main__":
    main()
