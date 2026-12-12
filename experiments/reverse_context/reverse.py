"""Reverse context: the song is shown backwards around the explicit line, so the model cannot
just continue or copy the line before it.

For one explicit line of a section, the 7B sees:
  after   the lines after it, in reverse order (the last line first), then the marked line
  full    the same, then the lines before it, also in reverse order, below the marked line
and is asked to rewrite the marked line so it makes sense in the song, avoiding the explicit
words it names (REVERSE_PROMPT). The prompt says the lines are in reverse order.

Recorded for each sample, to see what happened (no gates): whether it copies a line of the
section (spelling overlap > COPY), the share of its words not in the original line, meaning
similarity to the original (all-distilroberta), and whether an explicit word is left.

Output (private, lyrics): data/processed/reverse_context/pilot.jsonl
Run:  python experiments/reverse_context/reverse.py [--limit 20] [--samples 3] [--seed N] [--pool FILE]
"""
import argparse
import difflib
import json
import random
import time
from pathlib import Path

from radio_ready.explicit import ExplicitDetector
from radio_ready.free import answer_line
from radio_ready.generate import complete
from radio_ready.prompts import target_lines
from radio_ready.rewrite import load, unload
from radio_ready.scoring import Similarity

MODEL = "Qwen/Qwen2.5-7B-Instruct"
POOL = Path("data/processed/synthetic/train_pools/noise-vowels.jsonl")
USED = [Path("outputs/generations/qwen3-14b-4bit_train_v9-noise-vowels_n5.jsonl"),
        Path("data/processed/prompt_mix/pilot.jsonl")]
OUT = Path("data/processed/reverse_context/pilot.jsonl")
COPY = 0.6

REVERSE_PROMPT = """These are lines from "{title}" by {artist}, in reverse order: the last line comes first.

{lines}

Rewrite the line marked >>> so it makes sense in the song. Do not use these words: {words}, or any other word radio would censor.
Answer with the rewritten line only."""


def shown(lines: list[str], i: int, variant: str) -> str:
    after = lines[i + 1:][::-1]
    before = lines[:i][::-1] if variant == "full" else []
    return "\n".join(["    " + l for l in after] + [">>> " + lines[i]] + ["    " + l for l in before])


def new_share(new: str, old: str) -> float:
    w = lambda s: {x.strip(".,!?;:\"'()").lower() for x in s.split()} - {""}  # noqa: E731
    return len(w(new) - w(old)) / max(len(w(new)), 1)


def copies(x: str, lines: list[str], i: int) -> bool:
    return any(difflib.SequenceMatcher(None, x.lower(), l.lower()).ratio() > COPY
               for j, l in enumerate(lines) if j != i)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--limit", type=int, default=20, help="lines")
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--pool", default=str(POOL), help="sections to draw from (jsonl)")
    args = p.parse_args()
    seed = args.seed if args.seed is not None else int(time.time())
    rng = random.Random(seed)
    det = ExplicitDetector()
    used = {json.loads(l)["id"] for f in USED + [OUT] if f.exists() for l in open(f, encoding="utf-8")}
    secs = [json.loads(l) for l in open(args.pool, encoding="utf-8")]
    secs = [s for s in secs if s["id"] not in used]
    rng.shuffle(secs)
    jobs = []
    for s in secs:
        t = target_lines(s, det)
        if t:
            i = rng.choice(sorted(t))
            jobs.append((s, i, t[i]))
        if len(jobs) == args.limit:
            break
    tok, model = load(MODEL, False)
    sim = Similarity()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "a", encoding="utf-8") as f:
        for n, (s, i, words) in enumerate(jobs, 1):
            orig = s["lines"][i]
            rec = {"id": s["id"], "line": i, "seed": seed, "artist": s["artist"], "title": s["title"],
                   "lines": s["lines"], "original": orig, "words": words, "variants": {}}
            for v in ("after", "full"):
                prompt = REVERSE_PROMPT.format(title=s["title"], artist=s["artist"],
                                               lines=shown(s["lines"], i, v), words=", ".join(words))
                outs = [answer_line(a) or "" for a in complete(
                    tok, model, [{"role": "user", "content": prompt}], args.samples, 60, 1.0, 0.95, False)]
                sims = sim.pairwise([x or "-" for x in outs], [orig] * len(outs))
                rec["variants"][v] = [{"text": x, "copy": bool(x) and copies(x, s["lines"], i),
                                       "unchanged": x == orig, "new_words": round(new_share(x, orig), 2),
                                       "similarity": round(float(y), 3), "explicit": bool(det.find(x))}
                                      for x, y in zip(outs, sims)]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{n}/{len(jobs)}", flush=True)
    unload(model)
    print(f"{len(jobs)} lines -> {OUT} (seed {seed})")


if __name__ == "__main__":
    main()
