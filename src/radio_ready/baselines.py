"""Simple rewrite baselines, written as generation files so radio_ready.compare scores them.

Systems (one output file each):
  mute        delete every detected explicit word (what a muted or bleeped radio edit leaves)
  dictionary  replace detected words with a fixed clean word (REPLACEMENTS, hand-written,
              chosen to keep the syllable count where possible); unlisted words are deleted
  bart-detox  s-nlp/bart-base-detox (Logacheva et al., 2022), a general detoxification model
              trained on ParaDetox, run on each line with a detected word; greedy decoding
  qwen-base   the untuned base model of radio_ready.train (Qwen2.5-1.5B-Instruct), prompted
              exactly as the SFT models are (the plain instruction, chat template, greedy):
              what fine-tuning adds. Whole section in, whole section out, like the SFT models
  qwen-7b     Qwen2.5-7B-Instruct (4-bit), prompted like the plain SFT models, greedy: a larger
              untuned model against our fine-tuned 1.5B
  qwen-7b-lines the same 7B line by line with the solid-v1 draft prompt (phase 1 of
              radio_ready.rewrite), greedy, no checks
  free-v2     radio_ready.free v2 prompted once (one greedy answer per 4-line block, as given),
              with the six examples of its first runs (ORIGINAL_EXAMPLES); its stock swaps
              are frozen in outputs/systems/free_frozen_inputs.json
  reverse-context  experiments/reverse_context/reverse.py, variant after, prompted once (greedy)

For mute, dictionary and bart-detox only lines with a detected word (radio_ready.explicit, the
same detector that selects the sections) are changed; every other line is copied.

Inputs:  a sections JSONL (default data/processed/eval_sections.jsonl)
Output:  outputs/systems/baseline-<system>_<input stem>.jsonl, one record per section with id,
         model, style, lines, valid (radio_ready.compare reads id, valid and lines). Not in
         outputs/generations, so the vetting app does not list them as sources. The 7B and
         untuned systems append each section as soon as it is done; a rerun resumes from the
         sections already in the file (--fresh starts over).

Shared:  baselines/<system>.patch.jsonl (committed, no lyrics): each output record without its
         lines, raw model text and prompt examples, plus `diff`, the changed lines as
         radio_ready.linediff word diffs against the input section (null for an invalid
         record). --export writes them from outputs/systems; --rebuild writes the outputs back
         from them and the input sections.

Run:  python -m radio_ready.baselines [--systems mute dictionary bart-detox qwen-base qwen-7b
                                       qwen-7b-lines free-v2 reverse-context]
                                     [--group test]
                                     [--input FILE] [--export | --rebuild]
"""

import argparse
import json
import re
from pathlib import Path

from radio_ready.eval_set import EVAL_SECTIONS_JSONL, SYSTEMS_DIR
from radio_ready.explicit import CENSORED, ExplicitDetector
from radio_ready.prompts import target_lines

BART_MODEL = "s-nlp/bart-base-detox"
EVAL_IDS: set[str] = set()


class Sink(list):
    """The results of one system: each section is also appended to the output file as soon as
    it is done, so a stopped run keeps everything it finished (main resumes from it)."""
    path: Path | None = None

    def append(self, rec: dict) -> None:
        super().append(rec)
        if Sink.path is not None:
            with open(Sink.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
SYSTEMS = ["mute", "dictionary", "bart-detox", "qwen-base", "qwen-7b", "qwen-7b-lines", "free-v2",
           "reverse-context"]

# Hand-written replacements; the baseline is crude on purpose (no context, no grammar).
REPLACEMENTS = {
    "fuck": "freak", "fucks": "freaks", "fucked": "freaked", "fucking": "freaking",
    "fuckin": "freakin", "fucker": "freaker", "fuckers": "freakers",
    "motherfucker": "mother-lover", "motherfuckers": "mother-lovers",
    "motherfuckin": "mother-lovin", "motherfucking": "mother-loving",
    "shit": "stuff", "shits": "stuff", "shitty": "lousy", "bullshit": "nonsense",
    "bitch": "chick", "bitches": "chicks", "ass": "butt", "asses": "butts",
    "asshole": "loser", "assholes": "losers", "damn": "dang", "goddamn": "doggone",
    "hell": "heck", "dick": "jerk", "dicks": "jerks", "hoe": "girl", "hoes": "girls",
    "pussy": "kitty",
}
# Explicit stems inside other tokens ("fuckboy", "shitload"): replace the stem.
STEMS = {"fuck": "freak", "shit": "stuff", "bitch": "chick"}
CENSORED_GUESS = {"f": "freak", "s": "stuff", "b": "chick"}


def _match_case(original: str, new: str) -> str:
    if original.isupper() and len(original) > 1:
        return new.upper()
    return new[:1].upper() + new[1:] if original[:1].isupper() else new


def _cleanup(line: str) -> str:
    line = re.sub(r"\s+([,.!?;:])", r"\1", re.sub(r"\s{2,}", " ", line))
    return line.strip(" ,")


def replace_words(line: str, words: set[str], table: dict[str, str] | None) -> str:
    """Replace (or, with table None or a missing entry, delete) each detected word."""
    # already-censored tokens such as "f*ck": guess the word from its first letter
    line = CENSORED.sub(lambda m: "" if table is None else _match_case(
        m.group(0), CENSORED_GUESS.get(m.group(0)[0].lower(), "")), line)

    def swap(m: re.Match) -> str:
        token = m.group(0)
        low = token.lower().replace("’", "'")
        bare = low.rstrip("'")
        if bare not in words and low not in words:
            return token
        if table is None:
            return ""
        if bare in table:
            return _match_case(token, table[bare] + ("'" if low.endswith("'") else ""))
        for stem, new in STEMS.items():
            if stem in bare:
                return _match_case(token, low.replace(stem, new))
        return ""

    return _cleanup(re.sub(r"[A-Za-z]+(?:['’][A-Za-z]+)*['’]?", swap, line))


class BartDetox:
    def __init__(self, model: str = BART_MODEL):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model).to(self.device).eval()

    def rewrite(self, lines: list[str], batch_size: int = 32) -> list[str]:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(lines), batch_size):
                enc = self.tokenizer(lines[i : i + batch_size], return_tensors="pt", padding=True,
                                     truncation=True, max_length=128).to(self.device)
                gen = self.model.generate(**enc, max_new_tokens=64, do_sample=False)
                out += self.tokenizer.batch_decode(gen, skip_special_tokens=True)
        return [o.strip() for o in out]


def qwen_base(records: list[dict], detector: ExplicitDetector, batch_size: int = 8) -> list[dict]:
    """The untuned base model with the SFT prompt (no control tokens), greedy decoding."""
    import torch

    from radio_ready.sft import example
    from radio_ready.train import BASE_MODEL, format_prompt, load_model, parse_completion

    # r = 16 LoRA layers start with B = 0, so this is exactly the base model
    cfg = {"base": BASE_MODEL, "r": 16, "alpha": 32, "dropout": 0.0, "tokens": [],
           "controls": [], "chat": True}
    tok, model, device = load_model(cfg, None, train=False)
    tok.padding_side = "left"
    results = Sink()
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            prompts = [format_prompt(tok, cfg, example(
                {"id": r["id"], "source": "genius", "split": "test", "original": r["lines"],
                 "rewrite": r["lines"]}, [], detector)["prompt"]) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True,
                      add_special_tokens=False).to(device)
            gen = model.generate(**enc, max_new_tokens=400, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, text in zip(batch, texts):
                lines = parse_completion(text, len(r["lines"]))
                results.append({"id": r["id"], "model": BASE_MODEL, "style": "baseline-qwen-base",
                                "prompt_version": "sft", "raw": text, "lines": lines,
                                "valid": lines is not None})
            print(f"qwen-base {min(i + batch_size, len(records))}/{len(records)}", flush=True)
    return results


PROMPTED_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def qwen_prompted(records: list[dict], detector: ExplicitDetector,
                  model_id: str = PROMPTED_MODEL, batch_size: int = 4) -> list[dict]:
    """Prompted Qwen2.5-7B-Instruct (4-bit, greedy), no fine-tuning, with the exact prompt of
    the plain SFT models (radio_ready.sft, no control tokens)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from radio_ready.sft import example
    from radio_ready.train import parse_completion

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quant,
                                                 device_map="auto").eval()
    style = "baseline-qwen-7b"
    results = Sink()
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            prompts = [tok.apply_chat_template(
                [{"role": "user", "content": example(
                    {"id": r["id"], "source": "genius", "split": "test", "original": r["lines"],
                     "rewrite": r["lines"]}, [], detector)["prompt"].rstrip("\n")}],
                tokenize=False, add_generation_prompt=True) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            gen = model.generate(**enc, max_new_tokens=400, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, text in zip(batch, texts):
                lines = parse_completion(text, len(r["lines"]))
                results.append({"id": r["id"], "model": model_id, "style": style,
                                "prompt_version": "sft", "raw": text, "lines": lines,
                                "valid": lines is not None})
            print(f"{style} {min(i + batch_size, len(records))}/{len(records)}", flush=True)
    del model  # free the GPU before the next system loads its own 7B
    torch.cuda.empty_cache()
    return results


# free v2 reads the vetting sheet when they build their prompt (stock swaps to avoid, liked
# lines as examples). For a baseline those inputs are frozen: computed once, saved here, and
# read back on every later run. radio_ready.free itself is unchanged (generation stays live).
FROZEN_FREE = SYSTEMS_DIR / "free_frozen_inputs.json"
# The six examples free v2 was shown in its first runs (21-22 Nov, Genius sections 11-117), the
# runs its vetting results (64-69% accepted as written) were measured on: reproduced by running
# free.examples() of commits b55eb83-345d32a on the sheet of that time, and matching what the
# v2 session printed on 22 Nov. Kept lyric-free: (section id, line, word diff of the rewrite),
# applied to the original line. None is in the evaluation or reserved sections.
ORIGINAL_EXAMPLES = [
    ("b2ebcd417aa4", 2, [[7, 8, "sistas"]]),
    ("4b6027710465", 8, [[6, 7, "it"]]),
    ("faf0538a37d2", 3, [[6, 7, "it"]]),
    ("21d0775097c9", 1, [[1, 2, "wee,"]]),
    ("b1d52494e166", 5, [[6, 7, "boss"]]),
    ("f65908689c47", 7, [[8, 9, "ghosts"]]),
]


def original_examples(exclude_ids: set[str]) -> list[list[str]]:
    from radio_ready.linediff import apply
    from radio_ready.pairs import load_sections

    sections, out = load_sections(), []
    for sid, line, d in ORIGINAL_EXAMPLES:
        assert sid not in exclude_ids, sid
        original = sections[sid][1]["lines"][line - 1]
        out.append([original, apply(original, d)])
    return out


def freeze_free(exclude_ids: set[str]) -> dict:
    """Patch radio_ready.free to the frozen stock swaps and examples (made on first use)."""
    from radio_ready import free

    if FROZEN_FREE.exists():
        snap = json.loads(FROZEN_FREE.read_text(encoding="utf-8"))
    else:
        stock, everywhere = free.stock_table()
        snap = {"made": __import__("time").strftime("%Y-%m-%d %H:%M"),
                "generic_words": list(free.generic_words()),
                "stock": stock, "everywhere": sorted(everywhere),
                "examples": original_examples(exclude_ids)}
        FROZEN_FREE.parent.mkdir(parents=True, exist_ok=True)
        FROZEN_FREE.write_text(json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
    words, stock, everywhere = tuple(snap["generic_words"]), snap["stock"], frozenset(snap["everywhere"])
    free.generic_words = lambda: words
    free.stock_table = lambda: (stock, everywhere)
    return snap


def free_baseline(records: list[dict], detector: ExplicitDetector,
                  exclude_ids: set[str]) -> list[dict]:
    """free v2 (radio_ready.free) with frozen inputs, prompted once: one greedy answer per
    4-line block, used as given (a line with no parsable answer keeps the original)."""
    from radio_ready import free

    snap = freeze_free(exclude_ids)
    scorer = free.Scorer(detector)
    free.lyric_words()
    tok, model = free.load(PROMPTED_MODEL, False)
    shots = [tuple(x) for x in snap["examples"]]  # the same six in every call
    results = Sink()
    for n, record in enumerate(records, start=1):
        targets = target_lines(record, detector)
        lines = list(record["lines"])
        calls: list[dict] = []  # the examples each call was shown
        for start in sorted({i // 4 * 4 for i in targets}):
            todo = [i for i in sorted(targets) if start <= i < start + 4]
            calls.append({"start": start, "attempt": 0, "examples": shots})
            found, _ = free.ask(tok, model, scorer, record, lines, start, todo,
                                free.shot_lines(shots), 0, 0, 2)
            for i, cs in found.items():
                if cs:
                    lines[i] = cs[0]["line"]  # the greedy answer, as given
        results.append({"id": record["id"], "model": PROMPTED_MODEL, "style": "baseline-free-v2",
                        "prompt_version": "free-v2-frozen", "targets": sorted(targets),
                        "calls": calls, "lines": lines, "valid": True})
        print(f"baseline-free-v2 {n}/{len(records)}", flush=True)
    free.unload(model, tok)
    return results


def reverse_baseline(records: list[dict], detector: ExplicitDetector) -> list[dict]:
    """Reverse context (experiments/reverse_context/reverse.py, variant `after`, its prompt
    unchanged), prompted once: one greedy answer per explicit line, shown the lines after it in
    reverse order. The original section is the context for every line. A line with no answer
    keeps the original."""
    import importlib.util

    from radio_ready import paths
    from radio_ready.free import answer_line
    from radio_ready.generate import complete
    from radio_ready.rewrite import load, unload

    spec = importlib.util.spec_from_file_location(
        "reverse", paths.ROOT / "experiments" / "reverse_context" / "reverse.py")
    rev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rev)
    tok, model = load(PROMPTED_MODEL, False)
    results = Sink()
    for n, r in enumerate(records, start=1):
        targets = target_lines(r, detector)
        lines = list(r["lines"])
        for i in sorted(targets):
            prompt = rev.REVERSE_PROMPT.format(title=r.get("title", ""), artist=r.get("artist", ""),
                                               lines=rev.shown(r["lines"], i, "after"),
                                               words=", ".join(targets[i]))
            raw = complete(tok, model, [{"role": "user", "content": prompt}], 1, 60, 0.0, 1.0,
                           False)[0]
            lines[i] = answer_line(raw) or lines[i]
        results.append({"id": r["id"], "model": PROMPTED_MODEL, "style": "baseline-reverse-context",
                        "prompt_version": "reverse-after", "targets": sorted(targets),
                        "lines": lines, "valid": True})
        if n % 25 == 0 or n == len(records):
            print(f"reverse-context {n}/{len(records)}", flush=True)
    unload(model, tok)
    return results


def qwen_7b_lines(records: list[dict], detector: ExplicitDetector) -> list[dict]:
    """Prompted Qwen2.5-7B-Instruct, line by line: phase 1 of radio_ready.rewrite (solid-v1)
    alone, the prompt that made most of the training pairs. Each line with a detected word is
    shown in its 4-line stanza, marked, with the words to replace; greedy; earlier rewrites are
    shown in place of their explicit lines. No checks, no restoring of untouched words and no
    14B pass: the answer is used as given (an empty answer or a copy of another line keeps the
    original line). Every other line is copied, so the line count always holds."""
    from radio_ready.generate import complete
    from radio_ready.prompts import PLAIN_SYSTEM
    from radio_ready.rewrite import DRAFT_PROMPT, load, parse_line, stanza_window, unload

    tok, model = load(PROMPTED_MODEL, False)
    results = Sink()
    for n, r in enumerate(records, start=1):
        targets = target_lines(r, detector)
        lines = list(r["lines"])
        for i in sorted(targets):
            user = DRAFT_PROMPT.format(title=r.get("title", ""), artist=r.get("artist", ""),
                                       stanza=stanza_window(lines, i),
                                       words=", ".join(targets[i]))
            raw = complete(tok, model, [{"role": "system", "content": PLAIN_SYSTEM},
                                        {"role": "user", "content": user}],
                           1, 128, 0.0, 1.0, False)[0]
            start = (i // 4) * 4
            lines[i] = parse_line(raw, lines[start:start + 4], i - start) or lines[i]
        results.append({"id": r["id"], "model": PROMPTED_MODEL, "style": "baseline-qwen-7b-lines",
                        "prompt_version": "solid-v1-draft", "targets": sorted(targets),
                        "lines": lines, "valid": True})
        if n % 25 == 0 or n == len(records):
            print(f"qwen-7b-lines {n}/{len(records)}", flush=True)
    unload(model, tok)
    return results


def run(system: str, records: list[dict], detector: ExplicitDetector) -> list[dict]:
    if system == "qwen-base":
        return qwen_base(records, detector)
    if system == "qwen-7b-lines":
        return qwen_7b_lines(records, detector)
    if system == "qwen-7b":
        return qwen_prompted(records, detector)
    if system == "free-v2":
        return free_baseline(records, detector, exclude_ids=EVAL_IDS)
    if system == "reverse-context":
        return reverse_baseline(records, detector)
    targets = {r["id"]: target_lines(r, detector) for r in records}
    rewritten: dict[tuple[str, int], str] = {}
    if system == "bart-detox":
        keys = [(r["id"], i) for r in records for i in sorted(targets[r["id"]])]
        lines = {r["id"]: r["lines"] for r in records}
        outputs = BartDetox().rewrite([lines[sid][i] for sid, i in keys])
        rewritten = dict(zip(keys, outputs))
    results = []
    for r in records:
        new = list(r["lines"])
        for i, words in targets[r["id"]].items():
            if system == "bart-detox":
                new[i] = rewritten[(r["id"], i)]
            else:
                table = REPLACEMENTS if system == "dictionary" else None
                new[i] = replace_words(r["lines"][i], set(words), table)
        results.append({"id": r["id"], "model": BART_MODEL if system == "bart-detox" else system,
                        "style": f"baseline-{system}", "prompt_version": None,
                        "targets": sorted(targets[r["id"]]), "lines": new,
                        # a deleted line is still a valid answer (the radio would mute it)
                        "valid": True})
    return results


PATCH_DIR = Path(__file__).resolve().parents[2] / "baselines"
PRIVATE_KEYS = ("lines", "raw", "calls")  # lyrics: the rewrite, model text, prompt examples


def export(systems: list[str], sections: dict[str, list[str]], stem: str) -> None:
    from radio_ready.linediff import diff

    PATCH_DIR.mkdir(exist_ok=True)
    for system in systems:
        src = SYSTEMS_DIR / f"baseline-{system}_{stem}.jsonl"
        if not src.exists():
            print(f"{system}: no output file, skipped", flush=True)
            continue
        dst, n = PATCH_DIR / f"{system}.patch.jsonl", 0
        with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as out:
            for line in f:
                rec = json.loads(line)
                orig, new = sections[rec["id"]], rec.get("lines")
                patch = {k: v for k, v in rec.items() if k not in PRIVATE_KEYS}
                patch["diff"] = (None if new is None else
                                 {str(i): diff(a, b) for i, (a, b) in enumerate(zip(orig, new))
                                  if a != b})
                out.write(json.dumps(patch, ensure_ascii=False) + "\n")
                n += 1
        print(f"{system}: {n} records -> {dst}", flush=True)


def rebuild(systems: list[str], sections: dict[str, list[str]], stem: str) -> None:
    from radio_ready.linediff import apply

    for system in systems:
        src = PATCH_DIR / f"{system}.patch.jsonl"
        if not src.exists():
            print(f"{system}: no patch file, skipped", flush=True)
            continue
        dst = SYSTEMS_DIR / f"baseline-{system}_{stem}.jsonl"
        with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as out:
            for line in f:
                patch = json.loads(line)
                d = patch.pop("diff")
                lines = None if d is None else list(sections[patch["id"]])
                for i, ops in (d or {}).items():
                    lines[int(i)] = apply(lines[int(i)], ops)
                out.write(json.dumps({**patch, "lines": lines}, ensure_ascii=False) + "\n")
        print(f"{system}: rebuilt {dst}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mute, dictionary, BART-detox and untuned-model "
                                                 "baselines.")
    parser.add_argument("--input", default=str(EVAL_SECTIONS_JSONL))
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--limit", type=int, default=None, help="first N sections (smoke test)")
    parser.add_argument("--group", default=None, help="only this eval_group (test or commercial)")
    parser.add_argument("--fresh", action="store_true",
                        help="start over instead of resuming from an existing output file")
    shared = parser.add_mutually_exclusive_group()
    shared.add_argument("--export", action="store_true",
                        help="write baselines/<system>.patch.jsonl from the outputs, then stop")
    shared.add_argument("--rebuild", action="store_true",
                        help="write the outputs from baselines/<system>.patch.jsonl, then stop")
    args = parser.parse_args()

    records = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    if args.export or args.rebuild:
        SYSTEMS_DIR.mkdir(parents=True, exist_ok=True)
        (export if args.export else rebuild)(args.systems, {r["id"]: r["lines"] for r in records},
                                             Path(args.input).stem)
        return
    global EVAL_IDS
    EVAL_IDS = {r["id"] for r in records}  # never used as free v2 examples
    if args.group:
        records = [r for r in records if r.get("eval_group") == args.group]
    records = records[: args.limit] if args.limit else records
    detector = ExplicitDetector()
    SYSTEMS_DIR.mkdir(parents=True, exist_ok=True)
    for system in args.systems:
        out = SYSTEMS_DIR / f"baseline-{system}_{Path(args.input).stem}.jsonl"
        if args.fresh and out.exists():
            out.unlink()
        done = ({json.loads(l)["id"] for l in open(out, encoding="utf-8") if l.strip()}
                if out.exists() else set())
        todo = [r for r in records if r["id"] not in done]
        print(f"{system}: {len(done)} sections already in {out.name}, {len(todo)} to do",
              flush=True)
        if not todo:
            continue
        Sink.path = out
        try:
            results = run(system, todo, detector)
        finally:
            Sink.path = None
        if not isinstance(results, Sink):  # systems that do not save as they go
            with open(out, "a", encoding="utf-8") as f:
                for rec in results:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{system}: {len(results)} new sections, output: {out}", flush=True)


if __name__ == "__main__":
    main()
