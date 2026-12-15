"""Keep generating fresh lines with every synthetic-pair method, in turns, until stopped.

Methods, one chunk each per round (the GPU switches between them so all keep growing):
  dirty     reverse synthesis, the first dirty prompt (radio_ready.dirty 7b): synthetic
            explicit input for a real clean line
  free-v2   radio_ready.free --version 2 on real explicit sections
  free-v3   radio_ready.free --version 3
  reverse   experiments/reverse_context/reverse.py (the song shown backwards around the line)
  noise     radio_ready.generate --style noise-vowels with Qwen3-14B (slow: smaller chunks)

Sections: train-split artists only (labels.artist_split). Each clean-direction method has its
own pool (data/processed/run_all/<method>.jsonl), built once from genius_sections.jsonl: train
sections with an explicit line, not reserved for commercial models, artist name starting with a
letter, not covered by any earlier run (outputs/generations, reverse context, prompt mix), split
between the methods by section id so no section goes to two methods. Every method skips what it
already did, so stopping (Ctrl+C, closing the window, a crash) loses at most the chunk in
progress: run it again and it carries on.

Log: data/processed/run_all/log.txt (one line per chunk); a method that fails three chunks in a
row is skipped for the rest of the run.

Run:  python experiments/run_all.py [--until 23:30] [--rounds N] [--only free-v2 reverse ...]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]
REVERSE_WT = MAIN.parent / "radio-ready-reverse"
DIR = MAIN / "data/processed/run_all"
PY = sys.executable
POOLED = ["free-v2", "free-v3", "reverse", "noise"]

METHODS = {
    # dirty.py (jacob/reverse-synth + its saved uncommitted patch) now runs from main; it
    # writes to data/processed/synthetic as before (the worktree shared main's data)
    "dirty": (MAIN, lambda pool: [PY, "-m", "radio_ready.dirty", "7b", "--limit", "100"]),
    "free-v2": (MAIN, lambda pool: [PY, "-m", "radio_ready.free", "--input", pool, "--order", "file",
                                   "--limit", "25", "--version", "2"]),
    "free-v3": (MAIN, lambda pool: [PY, "-m", "radio_ready.free", "--input", pool, "--order", "file",
                                   "--limit", "25", "--version", "3"]),
    "reverse": (MAIN, lambda pool: [PY, "experiments/reverse_context/reverse.py", "--limit", "100",
                                   "--pool", pool]),
    "noise": (MAIN, lambda pool: [PY, "-m", "radio_ready.generate", "--input", pool, "--model",
                                 "Qwen/Qwen3-14B", "--style", "noise-vowels", "--samples", "5",
                                 "--name", "qwen3-14b-4bit_runall_v9-noise-vowels_n5", "--limit", "10"]),
}


def covered() -> set[str]:
    sys.path.insert(0, str(MAIN / "src"))
    from radio_ready.free import generated_ids

    done = generated_ids()
    for f in [*MAIN.glob("data/processed/reverse_context/*.jsonl"), *MAIN.glob("data/processed/prompt_mix/*.jsonl")]:
        done |= {json.loads(l)["id"] for l in open(f, encoding="utf-8")}
    return done


def build_pools() -> None:
    if all((DIR / f"{m}.jsonl").exists() for m in POOLED):
        return
    sys.path.insert(0, str(MAIN / "src"))
    from radio_ready import paths
    from radio_ready.commercial import reserved_ids
    from radio_ready.explicit import ExplicitDetector
    from radio_ready.labels import artist_split
    from radio_ready.prompts import target_lines

    det, skip = ExplicitDetector(), covered() | reserved_ids()
    files = {m: open(DIR / f"{m}.jsonl", "w", encoding="utf-8") for m in POOLED}
    n = dict.fromkeys(POOLED, 0)
    for line in open(paths.GENIUS_SECTIONS_JSONL, encoding="utf-8-sig"):
        r = json.loads(line)
        if (r["id"] in skip or not r["artist"].strip()[:1].isalpha()
                or artist_split(r["artist"]) != "train" or not target_lines(r, det)):
            continue
        m = POOLED[int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % len(POOLED)]
        files[m].write(json.dumps(r, ensure_ascii=False) + "\n")
        n[m] += 1
    for f in files.values():
        f.close()
    log(f"pools built: {n}")


def log(text: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
    print(line, flush=True)
    with open(DIR / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--until", default=None, help="stop starting new chunks after this time (HH:MM)")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--only", nargs="+", choices=list(METHODS), default=list(METHODS))
    args = p.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    build_pools()
    fails = dict.fromkeys(args.only, 0)
    rnd = 0
    while args.rounds is None or rnd < args.rounds:
        rnd += 1
        for m in args.only:
            if args.until and time.strftime("%H:%M") >= args.until:
                log("time is up")
                return
            if fails[m] >= 3:
                continue
            cwd, cmd = METHODS[m]
            if not cwd.is_dir():  # e.g. dirty's worktree was removed: skip it, don't crash
                log(f"round {rnd} {m}: skipped for this run, folder missing: {cwd}")
                fails[m] = 3
                continue
            env ={**os.environ, "PYTHONPATH": str(cwd / "src"), "PYTHONIOENCODING": "utf-8"}
            start = time.time()
            res = subprocess.run(cmd(str(DIR / f"{m}.jsonl")), cwd=cwd, env=env,
                                 capture_output=True, text=True, encoding="utf-8", errors="replace")
            tail = (res.stdout.strip().splitlines() or [""])[-1][:160]
            ok = res.returncode == 0
            fails[m] = 0 if ok else fails[m] + 1
            log(f"round {rnd} {m}: {'ok' if ok else 'FAILED'} in {(time.time() - start) / 60:.1f} min; {tail}"
                + ("" if ok else f" | {(res.stderr.strip().splitlines() or [''])[-1][:200]}"))
        if all(fails[m] >= 3 for m in args.only):
            log("every method failed three times; stopping")
            return


if __name__ == "__main__":
    main()
