"""Reverse synthesis: make explicit versions of clean Genius lines, for (explicit -> clean) SFT pairs.

The real pairs are few (about 1,000 vetted lines). Clean lyrics are plentiful, so this goes the
other way: take a clean line in its song context, write a dirty version with the same meaning,
and train the student to map the dirty line back to the clean one. The clean side is a real
lyric (real rhyme, meter and wording, by construction); only the input is synthetic.

Steps:
  sections  clean sections: songs whose whole lyrics have no detected explicit word, sections
            of LYRIC_TYPES with 4-16 lines, one random song per artist (artists whose names start
            with a symbol or digit are skipped), Kidz Bop songs excluded
  rule      no model. A clean word is replaced by an explicit word (never inserted: reversed, an
            insertion only teaches the student to delete, a swap teaches it to replace):
              end-swap   the line's end word -> an explicit word with the same rhyme key, so the
                         clean line is a real rewrite that keeps the end rhyme
              inner-swap a content word -> an explicit word with the same syllable count
            Explicit words are drawn by how often they occur in the real explicit lyric sections.
  7b        Qwen2.5-7B writes the explicit version of the line with the first version's prompt
            (DIRTY_PROMPT, unchanged), --samples at high temperature. Very lenient: a sample passes
            when the toxicity model calls it toxic (unbiased-toxic-roberta, ParaDeHate threshold),
            is not the clean line or the clean line with words only added, and has no hard-r
            word; the most creative passing sample (largest share of new words) is used. The
            sameness of the dirty side (the same few swear words) is acceptable: the target is
            the real, original clean line. Every sample is logged (dirty_free_candidates.jsonl).
            Sections not in English are skipped.

Explicit words: the detector's words as they occur in data/processed/genius_sections.jsonl,
weighted by frequency. The only exclusion is the hard-r word (NEVER: Surge racial/ethnic
entries rated Severe), in rule swaps and in 7b candidates.

Outputs (data/processed/synthetic/):
  clean_sections.jsonl     the sampled clean sections (cached; reused by later runs)
  dirty_rule.jsonl, dirty_free.jsonl
                           line pairs in the pairs/lines.jsonl format (original = synthetic
                           explicit line, rewrite = the real clean line, section = the stanza
                           with the explicit line in place), plus method, seed, similarity
Sections already in an output file are skipped (never redone). Sampling is random with a new
seed per run (the clock), saved in every record.

Run:  python -m radio_ready.dirty sections --songs 200000 --sections 5000
      python -m radio_ready.dirty rule --limit 2000
      python -m radio_ready.dirty 7b --limit 500        # lines in total
Train (branch jacob/small-batch): python -m radio_ready.sft data/processed/synthetic/dirty_free.jsonl --lines --bare
"""

import argparse
import difflib
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from radio_ready import paths
from radio_ready.explicit import ExplicitDetector
from radio_ready.scoring import TOXICITY_THRESHOLD
from radio_ready.text import HOMOGLYPHS, rhyme_key, rhyme_words, stress, syllables

OUT_DIR = paths.PROCESSED / "synthetic"
SECTIONS = OUT_DIR / "clean_sections.jsonl"
SEVERE = 2.6  # Surge "Severe"
STOP = {"the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "at", "for", "with", "my",
        "your", "i", "you", "me", "we", "it", "is", "be", "was", "that", "this", "so", "just"}
MODEL = "Qwen/Qwen2.5-7B-Instruct"


# --- word sets ----------------------------------------------------------------------------------

def never() -> set[str]:
    """The hard-r word and its forms: Surge racial/ethnic entries rated Severe."""
    s = pd.read_csv(paths.SURGE_CSV)
    s["text"] = s["text"].str.lower().str.strip()
    racial = s[["category_1", "category_2", "category_3"]].eq("racial / ethnic slurs").any(axis=1)
    return set(s.loc[racial & (s["severity_rating"] >= SEVERE), "text"])


def explicit_pool(detector) -> Counter:
    """Explicit words as the real explicit lyrics use them: detector hits over the Genius
    sections, counted per occurrence (the weights for drawing them), the hard-r word left out."""
    bad = never()
    counts = Counter()
    for rec in map(json.loads, open(paths.GENIUS_SECTIONS_JSONL, encoding="utf-8")):
        for line in rec["lines"]:
            counts.update(w for w in detector.find(line) if w.isalpha() and w not in bad)
    return counts


# --- clean sections -----------------------------------------------------------------------------

def sample_sections(n_songs: int, n_sections: int, rng: random.Random, detector) -> list[dict]:
    from radio_ready.genius import LYRIC_TYPES, KidzBopSongs, iter_rows, split_sections

    kidz_bop = KidzBopSongs()
    chosen: dict[str, dict] = {}
    counts: dict[str, int] = {}
    for row in iter_rows({"rap", "trap", "pop", "rb"}, n_songs):
        artist = row["artist"]
        if not artist[:1].isalpha():
            continue
        lyrics = (row["lyrics"] or "").translate(HOMOGLYPHS)
        if detector.is_explicit(lyrics) or kidz_bop.match(artist, row["title"]):
            continue
        sections = [s for s in split_sections(lyrics)
                    if s.type in LYRIC_TYPES and 4 <= len(s.lines) <= 16]
        if not sections:
            continue
        counts[artist] = counts.get(artist, 0) + 1
        if rng.random() < 1 / counts[artist]:  # one random clean song per artist
            s = rng.choice(sections)
            sid = hashlib.md5(f"{artist}|{row['title']}|{s.header}".encode()).hexdigest()[:12]
            chosen[artist] = {"id": sid, "artist": artist, "title": row["title"],
                              "section_header": s.header, "lines": s.lines}
    out = list(chosen.values())
    rng.shuffle(out)
    return out[:n_sections]


def english(lines: list[str], share: float = 0.8) -> bool:
    """At least `share` of the section's words are in the CMU dictionary (drops songs in other
    languages, which the clean-song filter lets through)."""
    from radio_ready.cmu import phones_for_word

    words = [w.strip(".,!?;:\"'()").lower() for l in lines for w in l.split()]
    words = [w for w in words if w.isalpha()]
    return bool(words) and sum(bool(phones_for_word(w)) for w in words) / len(words) >= share


def song_title(title: str) -> str:
    """Title without (Clean), [Radio Edit] and other brackets, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", re.sub(r"[\(\[].*?[\)\]]", "", title.lower()))


def held_out_songs() -> set[tuple[str, str]]:
    """(artist, title) of every explicit val/test song. Clean sections come from every artist:
    the eval only scores explicit sections, so a clean song of a val/test artist is no leak,
    unless it is a clean version of one of that artist's explicit val/test songs (the answer)."""
    from radio_ready.labels import artist_split

    held = set()
    for line in open(paths.GENIUS_SECTIONS_JSONL, encoding="utf-8-sig"):
        r = json.loads(line)
        if artist_split(r["artist"]) != "train":
            held.add((r["artist"].lower(), song_title(r["title"])))
    return held


def load_sections() -> list[dict]:
    return [json.loads(l) for l in open(SECTIONS, encoding="utf-8")]


def target_lines(lines: list[str], rng: random.Random, k: int = 2) -> list[int]:
    ok = [i for i, l in enumerate(lines) if len(l.split()) >= 4 and rhyme_words(l)]
    return sorted(rng.sample(ok, min(k, len(ok))))


def split_for(artist: str) -> str:
    """Synthetic pairs train the student; a tenth (by artist) is held out for validation."""
    return "val" if int(hashlib.md5(artist.encode()).hexdigest(), 16) % 10 == 0 else "train"


def pair(sec: dict, i: int, dirty: str, method: str, seed: int, **extra) -> dict:
    section = list(sec["lines"])
    section[i] = dirty
    return {"id": f"syn-{sec['id']}", "line": i + 1, "source": f"synthetic-{method.split(':')[0]}",
            "artist": sec["artist"], "title": sec["title"], "section_header": sec["section_header"],
            "split": split_for(sec["artist"]), "original": dirty, "rewrite": sec["lines"][i],
            "section": section, "method": method, "seed": seed, **extra}


# --- rule mode ----------------------------------------------------------------------------------

def inserted_only(dirty: str, clean: str) -> bool:
    """The dirty line is the clean line with words added and none replaced."""
    bare = lambda t: [w.strip(".,!?;:\"'()") for w in t.lower().split() if w.strip(".,!?;:\"'()")]
    ops = difflib.SequenceMatcher(a=bare(clean), b=bare(dirty)).get_opcodes()  # "it" == "it,"
    return all(tag in ("equal", "insert") for tag, *_ in ops)


class Rules:
    def __init__(self, rng: random.Random, detector):
        self.rng = rng
        self.pool = explicit_pool(detector)
        self.by_key: dict[str, list[str]] = {}
        self.by_syl: dict[int, list[str]] = {}
        for w in self.pool:
            self.by_key.setdefault(rhyme_key(w), []).append(w)
            self.by_syl.setdefault(syllables(w), []).append(w)

    def swap(self, words: list[str], j: int, end: bool) -> str | None:
        core = words[j].strip(".,!?;:\"'()").lower()
        group = self.by_key.get(rhyme_key(core), []) if end else self.by_syl.get(syllables(core), [])
        options = [w for w in group if w != core] if core else []
        if not options:
            return None
        new = self.rng.choices(options, weights=[self.pool[w] for w in options])[0]
        new = new.capitalize() if words[j][:1].isupper() else new
        return " ".join(words[:j] + [words[j].replace(words[j].strip(".,!?;:\"'()"), new)]
                        + words[j + 1:])

    def dirty(self, line: str) -> tuple[str, str] | None:
        words = line.split()
        content = [j for j, w in enumerate(words)
                   if w.strip(".,!?;:\"'()").lower() not in STOP and w.strip(".,!?;:\"'()").isalpha()]
        if not content:
            return None
        methods = ["end-swap", "inner-swap"]
        self.rng.shuffle(methods)
        for m in methods:
            if m == "end-swap":
                new = self.swap(words, content[-1], True)
            elif len(content) > 1:
                new = self.swap(words, self.rng.choice(content[:-1]), False)
            else:
                new = None
            if new and new != line:
                return new, m
        return None


# --- 7B: free rewrite --------------------------------------------------------------------------

# The prompt of the first version (commit 4a6d1bd), unchanged: the one that worked.
DIRTY_PROMPT = """From "{title}" by {artist}:

{stanza}

Write the uncensored, explicit version of the line marked >>>, the way the artist could have written it before the radio edit: same meaning, {syllables} syllables, and end on "{end}" or a word that rhymes with it. Use profanity the way the artist's style would; no slurs.
Answer with the new line only."""
def stanza(lines: list[str], i: int) -> str:
    start = i // 4 * 4
    return "\n".join((">>> " if j == i else "    ") + lines[j]
                     for j in range(start, min(len(lines), start + 4)))


def generate(tok, model, prompt: str, args) -> list[str]:
    from radio_ready.free import answer_line
    from radio_ready.generate import complete

    msgs = [{"role": "user", "content": prompt}]  # as in the first version
    return [answer_line(a) or "" for a in complete(tok, model, msgs, args.samples, 60,
                                                   args.temperature, 0.95, False)]


def scored(texts: list[str], clean: str, tox, sim, bad: set[str]) -> list[dict]:
    """Lenient: a sample passes when the toxicity model calls it toxic (ParaDeHate threshold),
    it is not the clean line, and it has no hard-r word. Similarity is only for the pick."""
    t = tox.score(texts)
    s = sim.pairwise([x or "-" for x in texts], [clean] * len(texts))
    out = []
    for x, tx, sx in zip(texts, t, s):
        why = []
        if not x or x == clean:
            why.append("copy")
        if tx < TOXICITY_THRESHOLD:
            why.append(f"toxicity {tx:.2f}")
        if any(w in bad for w in x.lower().split()):
            why.append("excluded word")
        out.append({"text": x, "toxicity": round(float(tx), 3), "similarity": round(float(sx), 3),
                    "new_share": round(new_share(x, clean), 2) if x else 0.0,
                    "syllables": syllables(x), "why": why})
    return out


def new_share(dirty: str, clean: str) -> float:
    """Share of the dirty line's words that the clean line does not have."""
    left = Counter(w.strip(".,!?;:\"'()") for w in clean.lower().split())
    words = [w.strip(".,!?;:\"'()") for w in dirty.lower().split()]
    new = 0
    for w in words:
        if left[w] > 0:
            left[w] -= 1
        else:
            new += 1
    return new / max(len(words), 1)


def best(cands: list[dict]) -> dict | None:
    """The most creative passing sample: the largest share of new words."""
    ok = [c for c in cands if not c["why"]]
    return max(ok, key=lambda c: c["new_share"]) if ok else None


def free_rewrite(tok, model, sec, i, args, rng, bad, tox, sim) -> dict:
    """The 7B writes the explicit version (DIRTY_PROMPT); samples pass the lenient check (scored)
    and must not be the clean line with words only added (reversed, that teaches deleting a word
    instead of rewriting)."""
    clean = sec["lines"][i]
    end = rhyme_words(clean)[-1]
    prompt = DIRTY_PROMPT.format(title=sec["title"], artist=sec["artist"], syllables=syllables(clean),
                                 end=end, stanza=stanza(sec["lines"], i))
    cands = scored(generate(tok, model, prompt, args), clean, tox, sim, bad)
    for c in cands:
        if c["text"] and c["text"] != clean and inserted_only(c["text"], clean):
            c["why"].append("only words added")
    return {"end": end, "prompt": prompt, "candidates": cands, "best": best(cands)}


# --- main ---------------------------------------------------------------------------------------

def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["id"].removeprefix("syn-") for l in open(path, encoding="utf-8")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic explicit versions of clean lyric lines.")
    parser.add_argument("step", choices=["sections", "rule", "7b"])
    parser.add_argument("--songs", type=int, default=200_000, help="sections: songs to scan")
    parser.add_argument("--sections", type=int, default=5_000, help="sections: how many to keep")
    parser.add_argument("--limit", type=int, default=10, help="rule/7b: lines in total")
    parser.add_argument("--lines", type=int, default=2, help="lines per section")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None, help="default: the clock")
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else int(time.time())
    rng = random.Random(seed)
    detector = ExplicitDetector()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.step == "sections":
        secs = sample_sections(args.songs, args.sections, rng, detector)
        with open(SECTIONS, "w", encoding="utf-8") as f:
            for s in secs:
                f.write(json.dumps({**s, "seed": seed}, ensure_ascii=False) + "\n")
        print(f"{len(secs)} clean sections -> {SECTIONS} (seed {seed})")
        return

    out = OUT_DIR / f"dirty_{'rule' if args.step == 'rule' else 'free'}.jsonl"
    seen = set().union(*(done_ids(p) for p in OUT_DIR.glob("dirty_*.jsonl")))  # any run, any method
    held = held_out_songs()
    todo = [s for s in load_sections() if s["id"] not in seen and english(s["lines"])
            and (s["artist"].lower(), song_title(s["title"])) not in held]
    rng.shuffle(todo)
    jobs = [(sec, i) for sec in todo for i in target_lines(sec["lines"], rng, args.lines)][: args.limit]
    made = 0
    with open(out, "a", encoding="utf-8") as f:
        if args.step == "rule":
            rules = Rules(rng, detector)
            for sec, i in jobs:
                got = rules.dirty(sec["lines"][i])
                if got and detector.find(got[0]):
                    f.write(json.dumps(pair(sec, i, got[0], f"rule:{got[1]}", seed),
                                       ensure_ascii=False) + "\n")
                    made += 1
        else:
            from radio_ready.rewrite import load, unload
            from radio_ready.scoring import Similarity, Toxicity

            bad = never()
            tok, model = load(MODEL, False)
            tox, sim = Toxicity(), Similarity()
            log = open(OUT_DIR / "dirty_free_candidates.jsonl", "a", encoding="utf-8")
            for n, (sec, i) in enumerate(jobs):
                rec = free_rewrite(tok, model, sec, i, args, rng, bad, tox, sim)
                log.write(json.dumps({"id": f"syn-{sec['id']}", "line": i + 1, "seed": seed,
                                      "artist": sec["artist"], "title": sec["title"],
                                      "clean": sec["lines"][i], **rec}, ensure_ascii=False) + "\n")
                log.flush()
                b = rec["best"]
                if b:
                    f.write(json.dumps(pair(sec, i, b["text"], "free", seed, toxicity=b["toxicity"],
                                            similarity=b["similarity"], new_share=b["new_share"],
                                            syllables_dirty=b["syllables"],
                                            syllables_clean=syllables(sec["lines"][i]),
                                            stress_dirty=stress(b["text"]),
                                            stress_clean=stress(sec["lines"][i])),
                                       ensure_ascii=False) + "\n")
                    f.flush()
                    made += 1
                print(f"{n + 1}/{len(jobs)}: {'kept' if b else 'none passed'}", flush=True)
            unload(model)
    print(f"{made} pairs from {len(jobs)} lines -> {out} (seed {seed})")


if __name__ == "__main__":
    main()
