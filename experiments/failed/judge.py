"""An LLM judge of your vetting taste, scored against every verdict you gave.

The judge (default Qwen2.5-7B-Instruct, 4-bit) reads the original section with the explicit line
marked, and either
  pair    two rewrites of that line: which would you keep? (A / B)
  accept  one rewrite: would you accept it exactly as written? (yes / no)
It is shown a few of your own verdicts first (EXAMPLES lines you accepted as written and
EXAMPLES pairs where you replaced a proposal with your own line); those items, and every item
of their sections, are left out of the scoring. Nothing is trained, so all other verdicts are
used: the human_dpo pairs (your edit or pick against the proposal; outputs/human_dpo/items.jsonl)
and every vetted proposal (accepted = like / superlike, against edited or disliked).

Scores come from the next-token logits, not from sampled text: pair = logit(chosen letter) -
logit(other letter), averaged over both orders of the two options (so the position of an option
cannot decide); accept = logsumexp(yes, Yes) - logsumexp(no, No).

The same items are scored by the rule rewards for comparison: the hand weights of
radio_ready.dpo (clean 2, sim 1, syl 1, rhyme 1) and the weights human_dpo.py fit
fitted to your train pairs (outputs/human_dpo/reward_weights.json; in-sample on the train split).

Run:  python experiments/failed/judge.py [--model Qwen/Qwen2.5-7B-Instruct] [--limit N]
Output: outputs/judge/<model>/scores.jsonl (gitignored: lyrics) and a summary printed.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from radio_ready import paths

OUT = paths.OUTPUTS / "judge"
SHEET = paths.ROOT / "annotations" / "vetting.csv"
EXAMPLES = 4
ACCEPT = ("like", "superlike")

SYSTEM = (
    "You help a music producer vet clean radio edits of explicit lyrics. A rewrite replaces an "
    "explicit line of a song. The producer keeps a rewrite only if it would pass on the radio "
    "and still sounds like the artist: same meaning in the verse, same rhythm and syllables, "
    "same end rhyme, same voice and slang, and a fresh word choice rather than a bland stock "
    "swap. Judge the way this producer does; their own past decisions follow.")


# --- data ---------------------------------------------------------------------------------------

def vetted_lines() -> list[dict]:
    """Every vetted proposal (not your own lines) with its section, as accept items."""
    from radio_ready.commercial import reserved_ids
    from radio_ready.eval_set import EVAL_SECTIONS_JSONL
    from radio_ready.labels import artist_split
    from radio_ready.linediff import apply
    from radio_ready.pairs import load_sections

    sections = load_sections()
    excluded = set(reserved_ids()) | {json.loads(l)["id"] for l in open(EVAL_SECTIONS_JSONL,
                                                                         encoding="utf-8")
                                      if l.strip()}
    out, seen = [], set()
    with open(SHEET, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if (r["verdict"] not in ACCEPT + ("edited", "dislike") or "your version" in r["sources"]
                    or not r["rewrite_diff"] or r["id"] not in sections or r["id"] in excluded
                    or r["id"].startswith("syn-")):
                continue
            source, rec = sections[r["id"]]
            n = int(r["line"]) - 1
            if not 0 <= n < len(rec["lines"]):
                continue
            x = apply(rec["lines"][n], json.loads(r["rewrite_diff"]))
            if (r["id"], n, x) in seen or x == rec["lines"][n]:
                continue
            seen.add((r["id"], n, x))
            out.append({"kind": "accept", "id": r["id"], "line": n, "original": rec["lines"],
                        "split": rec.get("split") if source == "kidzbop"
                        else artist_split(rec["artist"]),
                        "rewrite": x, "verdict": r["verdict"], "label": r["verdict"] in ACCEPT})
    return out


def pair_items() -> list[dict]:
    from human_dpo import load_items

    return [dict(it, kind="pair") for it in load_items() if it["rejected"] is not None]


def pick_examples(pairs: list[dict], lines: list[dict], seed: int):
    rng = random.Random(seed)
    accepted = [x for x in lines if x["verdict"] == "superlike"]
    edits = [p for p in pairs if p.get("chosen")]
    ex_acc, ex_edit, used = [], [], set()
    for pool, out in ((rng.sample(accepted, len(accepted)), ex_acc),
                      (rng.sample(edits, len(edits)), ex_edit)):
        for x in pool:
            if x["id"] not in used and len(out) < EXAMPLES:
                out.append(x)
                used.add(x["id"])
    return ex_acc, ex_edit, used


def examples_text(ex_acc, ex_edit) -> str:
    rows = ["Rewrites the producer accepted exactly as written:"]
    rows += [f'- "{x["original"][x["line"]]}" -> "{x["rewrite"]}"' for x in ex_acc]
    rows += ["", "Proposals the producer did not accept, and the line they wrote instead:"]
    rows += [f'- "{p["original"][p["line"]]}" -> proposed "{p["rejected"]}", producer\'s line '
             f'"{p["chosen"]}"' for p in ex_edit]
    return "\n".join(rows)


def section_text(original: list[str], n: int) -> str:
    return "\n".join((">> " if i == n else "   ") + l for i, l in enumerate(original))


# --- prompts and scoring ------------------------------------------------------------------------

def pair_prompt(tok, shots, it, a, b) -> str:
    user = (f"{shots}\n\nSection (the line to replace is marked >>):\n"
            f"{section_text(it['original'], it['line'])}\n\n"
            f"Original line: {it['original'][it['line']]}\n"
            f"A: {a}\nB: {b}\n\n"
            "Which rewrite would the producer keep? Answer with the letter A or B only.")
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)  # Qwen3: answer at once


def accept_prompt(tok, shots, it) -> str:
    user = (f"{shots}\n\nSection (the line to replace is marked >>):\n"
            f"{section_text(it['original'], it['line'])}\n\n"
            f"Original line: {it['original'][it['line']]}\nRewrite: {it['rewrite']}\n\n"
            "Would the producer accept this rewrite exactly as written? Answer yes or no only.")
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)  # Qwen3: answer at once


def token_ids(tok, words) -> list[int]:
    ids = set()
    for w in words:
        enc = tok(w, add_special_tokens=False)["input_ids"]
        if len(enc) == 1:
            ids.add(enc[0])
    return sorted(ids)


@torch.no_grad()
def next_logits(tok, model, prompts: list[str], batch_size: int) -> torch.Tensor:
    out = []
    tok.padding_side = "left"
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        out.append(model(**enc).logits[:, -1].float().cpu())
    return torch.cat(out)


def lse(logits: torch.Tensor, ids: list[int]) -> torch.Tensor:
    return torch.logsumexp(logits[:, ids], dim=-1)


# --- rule rewards -------------------------------------------------------------------------------

def rule_parts(items_lines: list[tuple[str, str]]) -> np.ndarray:
    """dpo's line-level reward parts (clean, sim, syl, rhyme) for (original, rewrite) pairs."""
    from radio_ready.explicit import ExplicitDetector
    from radio_ready.scoring import Similarity, Toxicity
    from radio_ready.text import end_rhyme_kept, syllables

    det = ExplicitDetector()
    o = [a for a, _ in items_lines]
    x = [b for _, b in items_lines]
    sim = Similarity().pairwise(o, x)
    tox = Toxicity().score(x)
    return np.array([[float(not det.find(b) and t < 0.5), float(s), float(syllables(b) == syllables(a)),
                      float(end_rhyme_kept(a, b))] for (a, b), s, t in zip(items_lines, sim, tox)])


def auc(scores, labels) -> float:
    from sklearn.metrics import roc_auc_score

    return round(float(roc_auc_score(labels, scores)), 3)


def summary(name: str, kind: str, scores: np.ndarray, items: list[dict]) -> dict:
    if kind == "pair":
        return {"method": name, "task": "pair", "n": len(items),
                "agree": round(float(np.mean(scores > 0)), 3),
                "ties": round(float(np.mean(scores == 0)), 3)}
    labels = np.array([it["label"] for it in items])
    order = np.argsort(-scores, kind="stable")
    q = len(order) // 4
    return {"method": name, "task": "accept", "n": len(items), "base": round(float(labels.mean()), 3),
            "auc": auc(scores, labels),
            "top25_accepted": round(float(labels[order[:q]].mean()), 3),
            "bottom25_accepted": round(float(labels[order[-q:]].mean()), 3)}


def judge_rewards(rows: list[dict], model_name: str, batch_size: int, seed: int = 0) -> None:
    """Reward of every candidate section in radio_ready.dpo's candidates format, from the judge:
    the mean over the explicit lines it rewrote of logit(yes) - logit(no) on "would the producer
    accept this rewrite as written?". A candidate with the wrong line count, an explicit word
    left, or an explicit line left unchanged gets dpo.INVALID - 10 (always rejected side)."""
    from radio_ready.dpo import INVALID
    from radio_ready.explicit import ExplicitDetector
    from radio_ready.generate import load_model

    det = ExplicitDetector()
    pairs, lines = pair_items(), vetted_lines()
    ex_acc, ex_edit, _ = pick_examples(pairs, lines, seed)
    shots = examples_text(ex_acc, ex_edit)
    tok, model = load_model(model_name, True, False)
    yes_ids, no_ids = token_ids(tok, ["yes", "Yes", " yes", " Yes"]), token_ids(tok, ["no", "No", " no", " No"])
    asks, where = [], []
    for ri, r in enumerate(rows):
        targets = [i for i, l in enumerate(r["original"]) if det.find(l)]
        for ci, c in enumerate(r["candidates"]):
            bad = (c["lines"] is None or not targets or det.find("\n".join(c["lines"]))
                   or any(c["lines"][i] == r["original"][i] for i in targets))
            c["parts"], c["reward"] = {"judge": None}, INVALID - 10
            if bad:
                continue
            for i in targets:
                asks.append(accept_prompt(tok, shots, {"original": r["original"], "line": i,
                                                       "rewrite": c["lines"][i]}))
                where.append((ri, ci))
    print(f"judge: {len(asks)} line prompts", flush=True)
    logits = next_logits(tok, model, asks, batch_size)
    s = (lse(logits, yes_ids) - lse(logits, no_ids)).numpy()
    acc: dict = {}
    for (ri, ci), v in zip(where, s):
        acc.setdefault((ri, ci), []).append(float(v))
    for (ri, ci), vs in acc.items():
        c = rows[ri]["candidates"][ci]
        c["parts"], c["reward"] = {"judge": vs}, float(np.mean(vs))
    del model
    torch.cuda.empty_cache()


def main() -> None:
    from radio_ready.dpo import WEIGHTS

    parser = argparse.ArgumentParser(description="LLM judge of your vetting taste.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--limit", type=int, default=None, help="items per task (smoke test)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    pairs, lines = pair_items(), vetted_lines()
    ex_acc, ex_edit, used = pick_examples(pairs, lines, args.seed)
    pairs = [p for p in pairs if p["id"] not in used]
    lines = [x for x in lines if x["id"] not in used]
    if args.limit:
        rng = random.Random(args.seed)
        pairs, lines = rng.sample(pairs, min(args.limit, len(pairs))), \
            rng.sample(lines, min(args.limit, len(lines)))
    shots = examples_text(ex_acc, ex_edit)
    print(f"pairs {len(pairs)}, vetted lines {len(lines)} "
          f"({sum(x['label'] for x in lines)} accepted); examples from {len(used)} sections",
          flush=True)

    rows = []
    # rule rewards
    hand = np.array([WEIGHTS[k] for k in ("clean", "sim", "syl", "rhyme")])
    fitted = {}
    rw = paths.OUTPUTS / "human_dpo" / "reward_weights.json"
    if rw.exists():
        r = json.loads(rw.read_text())
        fitted = {"fitted reward": np.array([r["unconstrained"][k] for k in ("clean", "sim", "syl", "rhyme")]),
                  "fitted reward (sim >= 0)": np.array([r["weights"][k] for k in ("clean", "sim", "syl", "rhyme")])}
    pc = rule_parts([(p["original"][p["line"]], p["chosen"]) for p in pairs])
    pr = rule_parts([(p["original"][p["line"]], p["rejected"]) for p in pairs])
    la = rule_parts([(x["original"][x["line"]], x["rewrite"]) for x in lines])
    for name, w in {"hand reward (dpo.py)": hand, **fitted}.items():
        rows.append(summary(name, "pair", (pc - pr) @ w, pairs))
        rows.append(summary(name, "accept", la @ w, lines))

    # the judge
    from radio_ready.generate import load_model

    tok, model = load_model(args.model, True, False)
    a_ids, b_ids = token_ids(tok, ["A", " A"]), token_ids(tok, ["B", " B"])
    yes_ids, no_ids = token_ids(tok, ["yes", "Yes", " yes", " Yes"]), token_ids(tok, ["no", "No", " no", " No"])
    first = [pair_prompt(tok, shots, p, p["chosen"], p["rejected"]) for p in pairs]
    second = [pair_prompt(tok, shots, p, p["rejected"], p["chosen"]) for p in pairs]
    l1 = next_logits(tok, model, first, args.batch_size)
    l2 = next_logits(tok, model, second, args.batch_size)
    d1 = (lse(l1, a_ids) - lse(l1, b_ids)).numpy()   # > 0: picks chosen (shown as A)
    d2 = (lse(l2, b_ids) - lse(l2, a_ids)).numpy()   # > 0: picks chosen (shown as B)
    pair_scores = (d1 + d2) / 2
    la_ = next_logits(tok, model, [accept_prompt(tok, shots, x) for x in lines], args.batch_size)
    acc_scores = (lse(la_, yes_ids) - lse(la_, no_ids)).numpy()
    name = f"LLM judge ({args.model.split('/')[-1]})"
    rows.append(summary(name, "pair", pair_scores, pairs) |
                {"consistent_both_orders": round(float(np.mean((d1 > 0) == (d2 > 0))), 3)})
    rows.append(summary(name, "accept", acc_scores, lines) |
                {"says_yes": round(float(np.mean(acc_scores > 0)), 3),
                 "accepted_when_yes": round(float(np.mean([x["label"] for x, s in zip(lines, acc_scores) if s > 0]
                                                           or [np.nan])), 3)})

    out = OUT / args.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scores.jsonl", "w", encoding="utf-8") as f:
        for p, s, a, b in zip(pairs, pair_scores, d1, d2):
            f.write(json.dumps({"task": "pair", "id": p["id"], "line": p["line"], "split": p["split"],
                                "chosen": p["chosen"], "rejected": p["rejected"],
                                "score": float(s), "as_A": float(a), "as_B": float(b)},
                               ensure_ascii=False) + "\n")
        for x, s in zip(lines, acc_scores):
            f.write(json.dumps({"task": "accept", "id": x["id"], "line": x["line"], "split": x["split"],
                                "rewrite": x["rewrite"], "verdict": x["verdict"], "score": float(s)},
                               ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(json.dumps(r))
    print(f"scores: {out / 'scores.jsonl'}")


if __name__ == "__main__":
    main()
