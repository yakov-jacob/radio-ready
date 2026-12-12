"""Blind human ranking of rewrite systems: build the sheet, then score the filled-in copies.

sheet  picks --sections sections (seeded) of the evaluation set that every named system
       rewrote, shuffles the systems per section and labels them A, B, C, ...; writes
         outputs/human_eval/<name>/sheet.csv  id, original, version_A.., rank_A.., notes
                                              (one row per section, lines one per line in a
                                              cell; open it in Google Sheets or Excel)
         outputs/human_eval/<name>/key.csv    id, letter, system (do not open before scoring)
       Each annotator fills rank_A.. with 1 (best radio edit) to K (worst), no ties, judging
       clean, same meaning, singable (syllables and rhyme) and the same voice and dialect.
       Save each copy as outputs/human_eval/<name>/ranks_<annotator>.csv.

score  reads every ranks_*.csv and the key and prints, per system, the mean rank and the share
       of sections ranked first (all annotators pooled), and the agreement between annotators:
       Kendall's W per section (1 = identical rankings, 0 = no agreement), averaged, and
       Cohen's kappa of the system ranked first for each pair of annotators.

Run:  python -m radio_ready.human_eval sheet --systems SYS_A SYS_B ... [--sections 30]
      python -m radio_ready.human_eval score
      (system names as in radio_ready.evaluate: output file stems)
"""

import argparse
import itertools
import json
import random

import numpy as np
import pandas as pd

from radio_ready import paths
from radio_ready.eval_set import EVAL_SECTIONS_JSONL
from radio_ready.evaluate import load_systems

OUT = paths.OUTPUTS / "human_eval"


def sheet(args) -> None:
    sections = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    sections = [s for s in sections if not args.group or s.get("eval_group") == args.group]
    systems = load_systems({s["id"] for s in sections})
    missing = [n for n in args.systems if n not in systems]
    if missing:
        raise SystemExit(f"no outputs for {missing}; available: {sorted(systems)}")
    common = [s for s in sections if all(s["id"] in systems[n] for n in args.systems)]
    rng = random.Random(args.seed)
    chosen = rng.sample(common, min(args.sections, len(common)))
    letters = [chr(ord("A") + i) for i in range(len(args.systems))]
    rows, key = [], []
    for s in chosen:
        order = args.systems[:]
        rng.shuffle(order)
        row = {"id": s["id"], "original": "\n".join(s["lines"])}
        for letter, n in zip(letters, order):
            row[f"version_{letter}"] = "\n".join(systems[n][s["id"]])
            key.append({"id": s["id"], "letter": letter, "system": n})
        row.update({f"rank_{l}": "" for l in letters})
        row["notes"] = ""
        rows.append(row)
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "sheet.csv", index=False)
    pd.DataFrame(key).to_csv(out / "key.csv", index=False)
    print(f"{len(rows)} sections ({len(common)} rewritten by every system), "
          f"{len(args.systems)} versions each: {out / 'sheet.csv'} (key: key.csv)")


def kendalls_w(ranks: np.ndarray) -> float:
    """ranks: annotators x items, each row a ranking 1..n without ties."""
    m, n = ranks.shape
    if m < 2 or n < 2:
        return np.nan
    totals = ranks.sum(0)
    s = ((totals - totals.mean()) ** 2).sum()
    return 12 * s / (m**2 * (n**3 - n))


def cohens_kappa(a: list, b: list) -> float:
    labels = sorted(set(a) | set(b))
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum(a.count(l) / len(a) * b.count(l) / len(b) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def score(args) -> None:
    out = OUT / args.name
    key = pd.read_csv(out / "key.csv")
    system_of = {(r.id, r.letter): r.system for r in key.itertuples()}
    files = sorted(out.glob("ranks_*.csv"))
    if not files:
        raise SystemExit(f"no ranks_<annotator>.csv in {out}")
    long = []  # (annotator, id, system, rank)
    for f in files:
        who = f.stem.removeprefix("ranks_")
        for _, r in pd.read_csv(f, dtype=str, keep_default_na=False).iterrows():
            for col in [c for c in r.index if c.startswith("rank_")]:
                if r[col].strip():
                    long.append((who, r["id"], system_of[(r["id"], col[5:])], int(float(r[col]))))
    df = pd.DataFrame(long, columns=["annotator", "id", "system", "rank"])
    table = df.groupby("system").agg(mean_rank=("rank", "mean"),
                                     first=("rank", lambda x: (x == 1).mean()),
                                     judgments=("rank", "size")).sort_values("mean_rank")
    print(f"{len(files)} annotators, {df['id'].nunique()} sections\n")
    print(table.round(3).to_string())

    ws = []
    for _, g in df.groupby("id"):
        wide = g.pivot(index="annotator", columns="system", values="rank").dropna(axis=1)
        if len(wide) >= 2:
            ws.append(kendalls_w(wide.to_numpy(dtype=float)))
    print(f"\nKendall's W (mean over sections): {np.nanmean(ws):.3f}")
    firsts = df[df["rank"] == 1].pivot_table(index="id", columns="annotator", values="system",
                                             aggfunc="first")
    for a, b in itertools.combinations(firsts.columns, 2):
        both = firsts[[a, b]].dropna()
        print(f"Cohen's kappa, first choice, {a} vs {b}: "
              f"{cohens_kappa(both[a].tolist(), both[b].tolist()):.3f} ({len(both)} sections)")
    table.round(3).to_csv(out / "results.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind human ranking sheet and its scores.")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--systems", nargs="+", required=True)
    s.add_argument("--sections", type=int, default=30)
    s.add_argument("--group", default="test", help="eval_group to draw from (test or commercial)")
    s.add_argument("--input", default=str(EVAL_SECTIONS_JSONL))
    s.add_argument("--name", default="ranking")
    s.add_argument("--seed", type=int, default=42)
    c = sub.add_parser("score")
    c.add_argument("--name", default="ranking")
    args = parser.parse_args()
    sheet(args) if args.command == "sheet" else score(args)


if __name__ == "__main__":
    main()
