"""Reward weights fitted to your vetting verdicts, and what separates superlike from like.

Each vetted proposal of an explicit line (annotations/vetting.csv: verdict dislike, edited,
like or superlike on the model's line as proposed) is one item. Its features are the terms of
the GRPO reward (radio_ready.grpo), computed on the line:
  clean   no detected explicit word and P(toxic) < 0.5 (radio_ready.dpo)
  sim     meaning similarity to the original line (all-distilroberta)
  syl     same syllable count as the original
  rhyme   end word kept or rhyming (text.end_rhyme_kept)
  fresh   brings in no stock swap (free.generic_v3)
  fluent  CoLA acceptability drop <= pairs.MAX_FLUENCY_DROP
The verdicts are ordered, dislike < edited < like < superlike, and a proportional-odds model
P(verdict > k) = sigmoid(w . x - t_k) is fitted on the train split (by artist). Its w are the
reward weights: few parameters, so 1,000+ verdicts can fix them without memorizing anything,
unlike DPO on the same verdicts (experiments/failed/human_dpo.py). They are scaled so that clean
keeps the hand weight of radio_ready.dpo (2), and compared with the hand weights on the val and
test splits: Spearman correlation with the verdict, AUC of accepted (like/superlike) vs not,
AUC of superlike vs like.

Also printed: the mean of each feature, and of the share of new words and the word-count
change, per verdict (superlike vs like).

Output: outputs/grpo/reward_weights.json ({"weights": {...}, "scaled": {...}, scores})
        outputs/grpo/reward_items.csv (ids, verdicts and features; no lyrics)
Run:  python -m radio_ready.reward_fit [--cpu]
"""

import argparse
import csv
import json

import numpy as np

from radio_ready import paths

ORDER = ["dislike", "edited", "like", "superlike"]
FEATURES = ["clean", "sim", "syl", "rhyme", "fresh", "fluent"]
OUT = paths.OUTPUTS / "grpo"


def items(on: str | None) -> list[dict]:
    from radio_ready import free
    from radio_ready.dpo import TOXIC
    from radio_ready.explicit import ExplicitDetector
    from radio_ready.labels import artist_split
    from radio_ready.pairs import MAX_FLUENCY_DROP, load_sections, load_sheet
    from radio_ready.scoring import Fluency, Similarity, Toxicity
    from radio_ready.text import end_rhyme_kept, syllables

    detector, sections = ExplicitDetector(), load_sections()
    rows = []
    for r in load_sheet(sections):
        v = (r.get("verdict") or "").strip().lower()
        a, b = r.get("original") or "", r.get("rewrite") or ""
        if v in ORDER and b and a != b and detector.find(a):
            kind = sections.get(r["id"], (None, {}))[0]
            split = (sections[r["id"]][1].get("split") if kind == "kidzbop"
                     else artist_split(r.get("artist", "")))
            rows.append({"id": r["id"], "line": r["line"], "verdict": v, "split": split,
                         "original": a, "rewrite": b})
    a, b = [r["original"] for r in rows], [r["rewrite"] for r in rows]
    sims = Similarity(on=on).pairwise(b, a)
    tox = Toxicity(on=on).score(b)
    flu = Fluency(on=on)
    drop = flu.score(a) - flu.score(b)
    free.stock_table()
    for r, s, t, d in zip(rows, sims, tox, drop):
        o, n = r["original"], r["rewrite"]
        new = set(free.added(n, o))
        r.update({
            "clean": float(not detector.find(n) and t < TOXIC), "sim": float(s),
            "syl": float(syllables(o) == syllables(n)), "rhyme": float(end_rhyme_kept(o, n)),
            "fresh": float(not free.generic_v3(n, o, detector)),
            "fluent": float(d <= MAX_FLUENCY_DROP),
            "new_words": len(new), "word_change": len(n.split()) - len(o.split())})
    return rows


def fit(x: np.ndarray, y: np.ndarray, l2: float = 1e-2):
    """Proportional odds: P(y > k) = sigmoid(x @ w - t_k), k = 0..2, t increasing."""
    from scipy.optimize import minimize

    k = x.shape[1]

    def unpack(p):
        return p[:k], np.cumsum(np.concatenate([[p[k]], np.exp(p[k + 1:])]))

    def nll(p):
        w, t = unpack(p)
        z = x @ w
        cum = 1 / (1 + np.exp(-(z[:, None] - t[None, :])))  # P(y > k)
        probs = np.concatenate([1 - cum[:, :1], cum[:, :-1] - cum[:, 1:], cum[:, -1:]], axis=1)
        return -np.log(np.clip(probs[np.arange(len(y)), y], 1e-9, 1)).sum() + l2 * (w ** 2).sum()

    p = minimize(nll, np.zeros(k + 3), method="L-BFGS-B").x
    return unpack(p)


def scores(s: np.ndarray, y: np.ndarray) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    acc = y >= 2
    out = {"n": int(len(y)), "spearman": round(float(spearmanr(s, y)[0]), 3),
           "auc_accepted": round(float(roc_auc_score(acc, s)), 3) if 0 < acc.sum() < len(y) else None}
    m = y >= 2
    sup = y[m] == 3
    out["auc_superlike_vs_like"] = (round(float(roc_auc_score(sup, s[m])), 3)
                                    if 0 < sup.sum() < m.sum() else None)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the reward weights to the verdicts.")
    parser.add_argument("--cpu", action="store_true", help="score on CPU (GPU busy)")
    args = parser.parse_args()
    from radio_ready.dpo import WEIGHTS

    rows = items("cpu" if args.cpu else None)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["id", "line", "verdict", "split", *FEATURES, "new_words", "word_change"]
    with open(OUT / "reward_items.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    x = np.array([[r[k] for k in FEATURES] for r in rows])
    y = np.array([ORDER.index(r["verdict"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    print("items per split and verdict:")
    for s in ("train", "val", "test"):
        print(f"  {s}: " + ", ".join(f"{v} {int(((split == s) & (y == i)).sum())}"
                                     for i, v in enumerate(ORDER)))
    print("\nmean per verdict (all splits):")
    print("  " + "verdict".ljust(10) + "".join(k.rjust(12) for k in FEATURES + ["new_words",
                                                                            "word_change"]))
    for i, v in enumerate(ORDER):
        m = y == i
        vals = [x[m, j].mean() for j in range(len(FEATURES))] + [
            np.mean([r["new_words"] for r, k in zip(rows, m) if k]),
            np.mean([r["word_change"] for r, k in zip(rows, m) if k])]
        print("  " + v.ljust(10) + "".join(f"{val:12.3f}" for val in vals))

    tr = split == "train"
    weights, thresholds = fit(x[tr], y[tr])
    hand = np.array([WEIGHTS.get(k, 0.0) for k in FEATURES])
    scale = WEIGHTS["clean"] / weights[0] if weights[0] > 0 else 1.0
    result = {"features": FEATURES, "weights": dict(zip(FEATURES, np.round(weights, 4).tolist())),
              "scaled": dict(zip(FEATURES, np.round(weights * scale, 4).tolist())),
              "thresholds": np.round(thresholds, 4).tolist(), "splits": {}}
    print("\nfitted weights (train):", result["weights"])
    print("scaled so clean = 2:   ", result["scaled"])
    for s in ("train", "val", "test"):
        m = split == s
        if m.sum() < 10:
            continue
        result["splits"][s] = {"fitted": scores(x[m] @ weights, y[m]),
                               "hand (dpo.py)": scores(x[m] @ hand, y[m])}
        print(f"{s}: fitted {result['splits'][s]['fitted']}\n"
              f"{' ' * len(s)}  hand   {result['splits'][s]['hand (dpo.py)']}")
    (OUT / "reward_weights.json").write_text(json.dumps(result, indent=2))
    print(f"\n{OUT / 'reward_weights.json'}")


if __name__ == "__main__":
    main()
