"""Pick one: every distinct rewrite of a line, from every source, so you choose the best (or none).

For each line it gathers:
  - the sheet's proposals for it (annotations/vetting.csv rows, your own versions included);
  - every sampled candidate of every generation run (units[].candidates of the records in
    outputs/generations, one source per method as radio_ready.pairs.sources), not only the
    candidate the run chose;
  - the reverse-context samples (data/processed/reverse_context/pilot.jsonl, branch
    jacob/reverse-context; its "line" is 0-based), source "reverse-context";
  - the dirty-direction samples (data/processed/synthetic/dirty_free_candidates.jsonl): for a
    clean line of a clean section, explicit versions of it (source "dirty-free"; the pair trains
    explicit -> clean). Their section ids are "syn-<clean section id>".

Rewrites the same up to case and punctuation are one option. A rewrite that leaves the line as
it was is never an option, nor (explicit -> clean) one that still has an explicit word, nor
(dirty direction) one without an explicit word. Only lines with at least two options are asked;
lines with one stay in the one-at-a-time lists.

Verdicts (radio_ready.vet, pick mode) go to the sheet: the chosen option like / superlike, the
other shown ones NOT_CHOSEN (not a dislike); "none fits" marks every shown one NOT_CHOSEN and
adds a marker row with no rewrite (status PICK: NONE_FIT). A sample not yet in the sheet becomes
a row of its own with status SAMPLE for the sources that sampled it.
"""

import json
from pathlib import Path

from radio_ready import paths
from radio_ready.pairs import (
    HUMAN_REQUEST, NONE_FIT, PICK, SAMPLE, SYNTHETIC_PREFIX, add_source, diff_cell,
    line_key, only_nonsense, source_names, sources,
)
from radio_ready.text import restore_quotes

REVERSE_CONTEXT = paths.PROCESSED / "reverse_context" / "pilot.jsonl"
DIRTY_FREE = paths.PROCESSED / "synthetic" / "dirty_free_candidates.jsonl"
REVERSE, DIRTY = "reverse-context", "dirty-free"


def _records(path: Path):
    if path.exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


def run_samples(sections) -> list[tuple[str, int, str, str]]:
    """(id, line 1-based, text, source) of every sampled candidate of every run."""
    from radio_ready.commercial import reserved_ids

    out, reserved = [], None
    for name, spec in sources().items():
        if not spec["include_reserved"] and reserved is None:
            reserved = reserved_ids()
        for path in spec["files"]:
            for gen in _records(path):
                sid = gen.get("id")
                if sid not in sections or (not spec["include_reserved"] and sid in reserved):
                    continue
                lines = sections[sid][1]["lines"]
                for unit in gen.get("units") or []:
                    for cand in unit.get("candidates") or []:
                        texts = [cand["line"]] if "line" in cand else cand.get("lines") or []
                        for j, text in enumerate(texts):
                            i = unit["start"] + j
                            if isinstance(text, str) and 0 <= i < len(lines):
                                out.append((sid, i + 1, restore_quotes(lines[i], text), name))
    return out


def reverse_samples(sections) -> list[tuple[str, int, str, str]]:
    out = []
    for r in _records(REVERSE_CONTEXT):
        if r["id"] in sections:
            for variant in r.get("variants", {}).values():
                for s in variant:
                    out.append((r["id"], r["line"] + 1, s["text"], REVERSE))
    return out


def dirty_samples(sections) -> list[tuple[str, int, str, str]]:
    out = []
    for r in _records(DIRTY_FREE):
        if r["id"] in sections:
            for s in r.get("candidates", []):
                out.append((r["id"], r["line"], s["text"], DIRTY))
    return out


def gather(rows: list[dict], sections, detector) -> dict[tuple[str, int], list[dict]]:
    """{(id, line): options}, lines with two or more options only. An option: text (as first
    seen), rows (the sheet rows with that text, case and punctuation ignored), sources."""
    found: dict[tuple[str, int], dict[str, dict]] = {}

    def add(sid, n, text, names, row=None):
        if sid not in sections:
            return
        lines = sections[sid][1]["lines"]
        if not 0 < n <= len(lines) or not text or not text.strip():
            return
        original, text = lines[n - 1], " ".join(text.split())
        dirty = sid.startswith(SYNTHETIC_PREFIX)
        if line_key(text) == line_key(original) or bool(detector.find(text)) != dirty:
            return
        if row is None and not dirty and not detector.find(original):
            return  # a sample of a line the run was not asked to clean (multi-line units)
        opt = found.setdefault((sid, n), {}).setdefault(
            line_key(text), {"text": text, "rows": [], "sources": set()})
        if row is not None:
            if not opt["rows"]:
                opt["text"] = text  # the sheet's text wins: it is the row's key
            opt["rows"].append(row)
        opt["sources"] |= set(names)

    for r in rows:
        statuses = {s.split(": ", 1)[-1] for s in r.get("sources", "").split("; ") if s}
        if r.get("rewrite") and not only_nonsense(r) and HUMAN_REQUEST not in statuses:
            add(r["id"], int(r["line"]), r["rewrite"], source_names(r) - {PICK}, r)
    for sid, n, text, name in (run_samples(sections) + reverse_samples(sections)
                               + dirty_samples(sections)):
        add(sid, n, text, {name})
    out = {}
    for key, opts in found.items():
        if len(opts) >= 2:
            # most sources agreeing first, then rows already in the sheet, then shorter
            out[key] = sorted(opts.values(), key=lambda o: (-len(o["sources"]), not o["rows"],
                                                            len(o["text"])))
    return out


def marker(rows: list[dict], sid: str, n: int) -> dict | None:
    """The row that says no option fitted this line (status PICK: NONE_FIT), if any."""
    return next((r for r in rows if r["id"] == sid and int(r["line"]) == n
                 and not r.get("rewrite_diff") and PICK in source_names(r)), None)


def option_rows(rows: list[dict], option: dict, base: dict) -> list[dict]:
    """The sheet rows of an option; a sample not yet in the sheet becomes a row of its own
    (status SAMPLE for each source that sampled it). `base` gives id, line, artist, title and
    the original line."""
    if option["rows"]:
        return option["rows"]
    row = {"id": base["id"], "line": str(base["line"]), "artist": base["artist"],
           "title": base["title"], "rewrite_diff": diff_cell(base["original"], option["text"]),
           "original": base["original"], "rewrite": option["text"], "edit": "", "verdict": "",
           "note": "", "sources": ""}
    for name in sorted(option["sources"]):
        add_source(row, name, SAMPLE)
    rows.append(row)
    option["rows"] = [row]
    return option["rows"]


def empty_row(rows: list[dict], sid: str, n: int) -> dict | None:
    """The line's row with no rewrite (key id, line, ""): a marker, a human-list request, or a
    source's "no usable answer". There is at most one: it is the row's key."""
    return next((r for r in rows if r["id"] == sid and int(r["line"]) == n
                 and not r.get("rewrite_diff")), None)


def set_marker(rows: list[dict], base: dict, on: bool) -> None:
    """Add (on) or take away the no-option-fits marker of a line (on the line's row with no
    rewrite, when there is one)."""
    row = empty_row(rows, base["id"], int(base["line"]))
    if not on and (row is None or PICK not in source_names(row)):
        return
    if on and row is None:
        row = {"id": base["id"], "line": str(base["line"]), "artist": base["artist"],
               "title": base["title"], "rewrite_diff": "", "original": base["original"],
               "rewrite": "", "edit": "", "verdict": "", "note": "", "sources": ""}
        rows.append(row)
    if row is None:
        return
    if on:
        add_source(row, PICK, NONE_FIT)
        row["verdict"] = row.get("verdict") or NONE_FIT
        return
    row["sources"] = "; ".join(s for s in row.get("sources", "").split("; ")
                               if s and s.split(":", 1)[0] != PICK)
    if row.get("verdict") == NONE_FIT:
        row["verdict"] = ""
    if not row["sources"]:
        rows.remove(row)
