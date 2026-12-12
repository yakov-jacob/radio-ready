"""Quick human vetting of synthetic rewrites, one line at a time (tkinter, no extra installs).

Double-click vet.bat: a start window lists every source (radio_ready.pairs.sources: every run
in outputs/generations, runs of one method grouped, whatever sections or batch they cover)
with how many of its lines you have vetted, plus "All sources". Enter or double-click opens
one. Nothing to export by hand: when the window opens and whenever you close a vetting window,
everything is updated in the background (radio_ready.pairs.update: new runs added, every
source's pairs, pairs/final and pairs/lines). A vetting window asked for meanwhile opens when
the update is done.

The vetting window shows one line: the original with its explicit words highlighted and the
proposed rewrite in an edit field. A rewrite that several sources proposed for the same line is
one row (annotations/vetting.csv), so it is vetted once. Change the text if you want: your
version is saved as a row of its own for the list you are vetting (radio_ready.pairs.
add_your_version) and becomes a pair of its own; the proposal keeps its verdict (a like on it
is never replaced), and another list shows the proposal, not your version. Then:

  Enter          like
  Ctrl+Enter     superlike
  Esc            dislike
  Up / Down      back to the previous line / skip this line (no verdict)
  Tab            context: the 4-line stanza, original and rewritten (closes on every line)
  Alt+1 ... 9    (Cmd+1 ... 9 on a Mac) put a suggestion in place of an explicit word: clean words that rhyme with
                 the explicit word itself, with its syllable count, never a sound-alike of it
                 (radio_ready.rhymes; scored by fit in the line and meaning, picked to differ
                 from each other; computed in the background). Every explicit word of the
                 line gets suggestions, numbered in order: 9 for one word, 4 each for two,
                 3 each for three, fewer as there are more

"pick one" (first in the start window) shows one line with every distinct rewrite of it side by
side, numbered: the sheet's proposals from every source, every candidate the runs sampled (not
only the one they chose), the reverse-context samples and the dirty-direction samples
(radio_ready.pick). Above them, the 4-line stanza and the original with its explicit words in red;
in each rewrite the words it adds are bold. A number selects a rewrite: it appears in the edit
field, where you can change it, then

  Enter          like it (your edited text, if you changed it, is a row of its own, as below);
                 every other rewrite shown is marked not_chosen (not a dislike)
  Ctrl+Enter     (Cmd+Enter on a Mac) superlike it
  Ctrl+D         dislike this one and stay on the line
  Esc            back to choosing

While choosing (nothing selected):
  1 ... 9        or a click: select a rewrite
  0              none fits: every rewrite shown is not_chosen, and the line is marked
  D              dislike all the rewrites shown
  O              the original line is fine as it is (your version: the original, liked)
  Up / Down      previous / next line
  Left / Right   the next 9 rewrites, when a line has more than 9
Every action also has a button.

Finishing a line again replaces what this window did on it; verdicts given before it (in the
lists below) and single dislikes stay. Lines with only one rewrite are vetted in the lists
below. Dirty-direction lines (synthetic clean sections) show a real clean line and explicit
versions of it: pick the most natural one.

Every save is also logged locally (data/processed/vetting_log.jsonl, not committed, no lyrics):
one JSON line per save with the time, the window, what you did (song, line, verdict) and every
sheet row it changed, keyed by (id, line, rewrite_diff), as it was before and after (null: the
row did not exist). Applying "before" from the newest entry back undoes saves; "after" redoes
them.

The "human" list holds the lines that keep a section from being paired: the section has accepted
lines, but this one has no accepted version in any source and no proposal waiting for your
verdict (it was disliked, or no model rewrote it). Write a clean version (Alt+1-9 for rhymes)
and press Enter or Ctrl+Enter; Esc skips. Finished sections are the pairs of the human source
(radio_ready.pairs.export_human).

The "garbage" list holds the rows no source list shows: proposals that change nothing (no
usable answer, or the original line back) and those every source marks nonsense. The sheet keeps
each source's status on them, so they still count as that model's failures (pairs --stats).

Repeated lines of a section are vetted once: a line is not asked when another occurrence of
it already has an accepted version, or when the same rewrite of it is already asked (pairs
use one version for every occurrence).

Every verdict is saved at once. All unvetted lines come first, the most original substitutions
before stock ones: ordered by how rarely the proposals in the sheet add the rewrite's new words
("girl", "stuff", "homie" come last), then by how rare they are in clean lyrics.
Then a pause screen: close the window, or press Enter to go on to the lines already vetted
(same order), to review or change them.

Run:  vet.bat (Windows) or vet.command (Mac)    # start window
      python -m radio_ready.vet [SOURCE]
"""

import argparse
import contextlib
import difflib
import io
import json
import math
import queue
import re
import sys
import threading
import time
import tkinter as tk
from collections import Counter
from tkinter import font as tkfont

from radio_ready import paths
from radio_ready.explicit import ExplicitDetector
from radio_ready import pick
from radio_ready.pairs import (
    APPROVE, HUMAN, HUMAN_REQUEST, NOT_CHOSEN, PICK, SECTION_FILES, SYNTHETIC_PREFIX,
    YOURS, add_your_version, diff_cell, garbage, line_key, load_sheet, pick_marker,
    read_sheet, row_key, source_names, sources, synthetic_sections, update, write_sheet,
)
from radio_ready.text import syllables

WORD = re.compile(r"[a-z']+")
CORPUS_FILES = ["corpus_200k.jsonl", "corpus.jsonl"]
ALL = "All sources"
WATCH_MS = 30_000  # how often the start window looks for new generation runs
GARBAGE = "garbage"  # one list for rows no source list shows: no change, or nonsense



def word_rarity() -> tuple[Counter, int]:
    for name in CORPUS_FILES:
        path = paths.PROCESSED / "match" / name
        if path.exists():
            counts: Counter = Counter()
            with open(path, encoding="utf-8") as f:
                for i, line in enumerate(f):
                    counts.update(WORD.findall(json.loads(line)["text"].lower()))
                    if i >= 300_000:
                        break
            return counts, sum(counts.values())
    return Counter(), 1


def added_words(original: str, rewrite: str) -> list[str]:
    old = set(WORD.findall(original.lower()))
    return [w for w in WORD.findall(rewrite.lower()) if w not in old]


def uniqueness(original: str, rewrite: str, counts: Counter, total: int) -> float:
    """Mean surprisal of the words the rewrite adds (rare words score high, "stuff" low)."""
    new = added_words(original, rewrite)
    if not new:
        return 0.0
    return sum(-math.log((counts[w] + 1) / total) for w in new) / len(new)


def substitution_counts(rows: list[dict]) -> tuple[Counter, int]:
    """How often each word is added by the proposals in the sheet (each distinct rewrite of a
    line once): the stock swaps every model reaches for ("stuff", "chick") count high."""
    counts, seen = Counter(), set()
    for r in rows:
        text = r.get("rewrite", "")
        key = (r["id"], r["line"], text)
        if text and key not in seen:
            seen.add(key)
            counts.update(set(added_words(r.get("original", ""), text)))
    return counts, max(1, len(seen))


def load_sections(ids: set[str] | None = None) -> dict[str, tuple[str, dict]]:
    """{id: (source, record)} for the given ids (all when None), read quickly; the clean
    sections of the dirty-direction synthesis as "syn-<id>"."""
    found = {}
    for source, path in SECTION_FILES.items():
        if not path.exists():
            continue
        for line in open(path, encoding="utf-8"):
            m = re.search(r'"id": "([0-9a-f]+)"', line[:60])
            if m and (ids is None or m.group(1) in ids):
                found[m.group(1)] = (source, json.loads(line))
    found.update({k: v for k, v in synthetic_sections().items() if ids is None or k in ids})
    return found


KEYS = 9  # Alt+1 ... Alt+9 (Cmd+1 ... Cmd+9 on a Mac, where Option+digit types a character)
MAC = sys.platform == "darwin"
SUGGEST_KEY = "Cmd" if MAC else "Alt"


def per_word(n_slots: int) -> int:
    """Suggestions per explicit word so that every word gets some within KEYS keys."""
    return max(1, KEYS // max(1, n_slots))


def slots(original: str, current: str, detector) -> list[dict]:
    """Where each explicit word of the original sits in the current line: the explicit word,
    the token span of current that replaces it, and trailing punctuation to keep."""
    a, b = original.split(" "), current.split(" ")
    ops = difflib.SequenceMatcher(None, [w.lower() for w in a], [w.lower() for w in b],
                                  autojunk=False).get_opcodes()
    found = []
    for i, token in enumerate(a):
        words = detector.find(token)
        if not words:
            continue
        for op, i1, i2, j1, j2 in ops:
            if i1 <= i < i2 or (op == "insert" and i1 == i):
                if op == "equal":
                    j1, j2 = j1 + (i - i1), j1 + (i - i1) + 1
                punct = re.search(r"[^\w']*$", b[j2 - 1] if j2 > j1 else token).group(0)
                found.append({"word": words[0], "start": j1, "end": j2, "punct": punct})
                break
    return found


class App:
    def __init__(self, root, rows, order, sections, detector, title, boundary=None):
        self.root, self.rows, self.order = root, rows, order
        # order[:boundary] are unvetted; a pause screen comes before the vetted ones
        self.boundary = len(order) if boundary is None else boundary
        self.paused, self.past_pause = False, False
        self.sections, self.detector, self.source = sections, detector, title
        self.journal = Journal(title)
        self.pos, self.history, self.context = 0, [], False
        self.drafts: dict[int, str] = {}  # row index -> text typed but not voted on
        self.inserted: dict[int, set[str]] = {}  # row index -> suggestion words put in
        self.suggestions, self.results, self.pending, self.slots = [], queue.Queue(), None, []
        base = tkfont.nametofont("TkDefaultFont").actual()["family"]
        big = (base, 15)
        root.title(f"RadioReady vetting: {title}")
        root.geometry("1000x450")
        self.header = tk.Label(root, anchor="w", font=(base, 11))
        self.header.pack(fill="x", padx=12, pady=(10, 2))
        tk.Label(root, text="original", anchor="w", fg="#777").pack(fill="x", padx=12)
        self.orig = tk.Text(root, height=1, wrap="word", font=big, relief="flat", bg="#f4f4f4")
        self.orig.pack(fill="x", padx=12)
        self.orig.tag_configure("explicit", foreground="#c0392b", font=(base, 15, "bold"))
        tk.Label(root, text="rewrite (edit in place)", anchor="w", fg="#777").pack(
            fill="x", padx=12, pady=(8, 0))
        self.edit = tk.Text(root, height=1, wrap="word", font=big, undo=True)
        self.edit.pack(fill="x", padx=12)
        self.edit.bind("<KeyRelease>", lambda e: self.update_info())
        self.ctx = tk.Text(root, height=5, wrap="word", font=(base, 12), relief="flat",
                           bg="#f9f9f9")
        self.ctx.tag_configure("current", background="#fff3b0")
        self.info = tk.Label(root, anchor="w", fg="#555", font=(base, 11))
        self.info.pack(fill="x", padx=12, pady=(6, 0))
        self.rhymes = tk.Label(root, anchor="w", fg="#2c6e49", font=(base, 12), justify="left",
                               wraplength=960)
        self.rhymes.pack(fill="x", padx=12, pady=(4, 0))
        bar = tk.Frame(root)
        bar.pack(fill="x", padx=12, pady=10)
        for text, verdict in [("Dislike (Esc)", "dislike"), ("Like (Enter)", "like"),
                              ("Superlike (Ctrl+Enter)", "superlike")]:
            tk.Button(bar, text=text, width=22, takefocus=False,
                      command=lambda v=verdict: self.vote(v)).pack(side="left", padx=(0, 8))
        tk.Button(bar, text="Context (Tab)", takefocus=False,
                  command=self.toggle).pack(side="right")
        tk.Button(bar, text="Skip (Down)", takefocus=False,
                  command=self.skip).pack(side="right", padx=(0, 8))
        tk.Button(bar, text="Back (Up)", takefocus=False,
                  command=self.back).pack(side="right", padx=(0, 8))
        self.status = tk.Label(root, anchor="w", fg="#999")
        self.status.pack(fill="x", padx=12)
        self.edit.bind("<Return>", lambda e: self.vote("like") or "break")
        self.edit.bind("<Control-Return>", lambda e: self.vote("superlike") or "break")
        if MAC:
            self.edit.bind("<Command-Return>", lambda e: self.vote("superlike") or "break")
        root.bind("<Escape>", lambda e: self.vote("dislike"))
        self.edit.bind("<Tab>", lambda e: self.toggle() or "break")
        self.edit.bind("<Up>", lambda e: self.back() or "break")
        self.edit.bind("<Down>", lambda e: self.skip() or "break")
        for n in range(1, KEYS + 1):
            self.edit.bind(f"<{'Command' if MAC else 'Alt'}-Key-{n}>",
                           lambda e, n=n: self.use_suggestion(n) or "break")
        self.show()
        self.poll()

    # --- rows -----------------------------------------------------------------------------

    def row(self) -> dict:
        return self.rows[self.order[self.pos]]

    def lines_of(self, sid: str) -> list[str]:
        return self.sections[sid][1]["lines"] if sid in self.sections else []

    def proposed(self, row: dict) -> str:
        """The line as the row proposes it (never an edit you made in another list)."""
        return row.get("rewrite", "") or row["original"]

    def yours(self, row: dict) -> str:
        """Your latest saved version of this line for this list ("" if none)."""
        names = source_names(row) if self.source in (ALL, GARBAGE) else {self.source}
        found = [r for r in self.rows if r is not row and r["id"] == row["id"]
                 and r["line"] == row["line"] and r.get("rewrite")
                 and any(f"{n}: {YOURS}" in r.get("sources", "") for n in names)]
        return found[-1]["rewrite"] if found else (row.get("edit") or "").strip()

    def keep_draft(self) -> None:
        """Remember text typed on the current line but not voted on."""
        if self.paused or self.pos >= len(self.order):
            return
        text = self.edit.get("1.0", "end").strip()
        r = self.row()
        if text and text not in (self.proposed(r), self.yours(r)):
            self.drafts[self.order[self.pos]] = text

    def blank(self, message: str) -> None:
        self.header.config(text=message)
        self.orig.config(state="normal")
        for w in (self.orig, self.edit):
            w.delete("1.0", "end")
        self.orig.config(state="disabled")
        self.rhymes.config(text="")
        self.info.config(text="")
        self.context = False
        self.ctx.pack_forget()

    def show(self) -> None:
        self.paused = False
        if self.pos >= len(self.order):
            self.blank("All lines are done. Close the window.")
            return
        if self.pos == self.boundary and not self.past_pause:
            self.paused = True
            self.edit.focus_set()
            self.blank(f"All {self.boundary} unvetted lines are done. Close the window, or press "
                       f"Enter (or Down) to review the {len(self.order) - self.boundary} lines "
                       f"you already vetted.")
            return
        r = self.row()
        done = sum(bool(self.rows[k].get("verdict")) for k in self.order)
        self.header.config(text=f'{r["artist"]} - {r["title"]}   line {r["line"]}   '
                                f'[{r.get("sources", "")}]   {done}/{len(self.order)} vetted'
                                + (f'   (was: {r["verdict"]})' if r.get("verdict") else ""))
        self.orig.config(state="normal")
        self.orig.delete("1.0", "end")
        self.orig.insert("1.0", r["original"])
        low = r["original"].lower()
        for w in set(self.detector.find(r["original"])):
            for m in re.finditer(rf"(?<![\w']){re.escape(w)}(?![\w'])", low):
                self.orig.tag_add("explicit", f"1.0+{m.start()}c", f"1.0+{m.end()}c")
        self.orig.config(state="disabled")
        self.edit.delete("1.0", "end")
        self.edit.insert("1.0", self.drafts.get(self.order[self.pos]) or self.yours(r)
                         or self.proposed(r))
        self.edit.focus_set()
        self.edit.mark_set("insert", "end-1c")
        self.context = False  # context closes on every line
        self.render_context()
        self.update_info()
        self.load_suggestions()

    def render_context(self) -> None:
        if not self.context:
            self.ctx.pack_forget()
            return
        r = self.row()
        i = int(r["line"]) - 1
        orig = self.lines_of(r["id"])
        new = list(orig)
        if 0 <= i < len(new):
            new[i] = self.edit.get("1.0", "end").strip()
        start = (i // 4) * 4
        self.ctx.config(state="normal")
        self.ctx.delete("1.0", "end")
        for title, lines in [("original", orig), ("rewrite", new)]:
            self.ctx.insert("end", f"{title}\n")
            for j in range(start, min(len(lines), start + 4)):
                self.ctx.insert("end", f"  {lines[j]}\n", ("current",) if j == i else ())
        self.ctx.config(state="disabled", height=11)
        self.ctx.pack(fill="x", padx=12, pady=(8, 0), before=self.info)

    def update_info(self) -> None:
        if self.pos >= len(self.order):
            return
        r, text = self.row(), self.edit.get("1.0", "end").strip()
        left = self.detector.find(text)
        self.info.config(text=f"syllables {syllables(r['original'])} -> {syllables(text)}"
                              + (f"   still explicit: {', '.join(sorted(set(left)))}" if left
                                 else ""))

    def toggle(self) -> None:
        self.context = not self.context
        self.render_context()

    def vote(self, verdict: str) -> None:
        if self.paused:
            if verdict == "like":  # Enter on the pause screen: go on to the vetted lines
                self.go_on()
            return
        if self.pos >= len(self.order):
            return
        r = self.row()
        text = self.edit.get("1.0", "end").strip()
        if self.source == HUMAN:
            if verdict == "dislike":  # nothing to dislike here: Esc skips the line
                self.skip()
                return
            if not text or text == r["original"] or self.detector.find(text):
                self.status.config(text="write a clean version of the line first "
                                        f"({SUGGEST_KEY}+1-9 for rhymes), then Enter")
                return
        if verdict != "dislike" and text and text != self.proposed(r):
            # your own version: a row of its own for this list; the proposal keeps its verdict
            names = source_names(r) if self.source in (ALL, GARBAGE) else {self.source}
            words = set(re.findall(r"[\w']+", text.lower()))
            used = " ".join(sorted(w for w in self.inserted.get(self.order[self.pos], ())
                                   if w.lower() in words))
            mine = add_your_version(self.rows, r, text, verdict, names)
            if mine is None:
                # the same line has another verdict in another list: keep it on this row
                r["edit"], r["verdict"] = text, verdict
                mine = r
            else:
                r["verdict"] = r.get("verdict") or "edited"
            if used:
                mine["suggested"] = used
            saved = f"your version of line {r['line']} ({verdict}, a pair of its own)"
        else:
            r["verdict"] = verdict
            saved = f"line {r['line']} {verdict}"
        try:
            self.journal.save(self.rows, f'{r["artist"]} - {r["title"]} line {r["line"]}: '
                                         f'{saved}')
            self.status.config(text=f"saved: {saved}")
        except PermissionError:
            self.status.config(text="could not save: close the sheet in Excel (kept in memory)")
        self.drafts.pop(self.order[self.pos], None)
        self.inserted.pop(self.order[self.pos], None)
        self.history.append(self.pos)
        self.pos += 1
        self.show()

    def go_on(self) -> None:
        self.past_pause = True
        self.show()

    def back(self) -> None:
        if self.history:
            self.keep_draft()
            self.pos = self.history.pop()
            if self.pos < self.boundary:
                self.past_pause = False
            self.show()

    def skip(self) -> None:
        if self.paused:
            self.go_on()
            return
        if self.pos < len(self.order):
            self.keep_draft()
            self.history.append(self.pos)
            self.pos += 1
            self.show()

    # --- suggestions for the explicit words -----------------------------------------------

    def load_suggestions(self) -> None:
        """Queue a request; one worker thread answers the latest request only."""
        self.suggestions = []
        r = self.row()
        current = self.edit.get("1.0", "end").strip()
        self.slots = slots(r["original"], current, self.detector)
        if not self.slots:
            self.rhymes.config(text="")
            return
        self.rhymes.config(text="rhymes for the explicit word: ...")
        i = int(r["line"]) - 1
        lines = self.lines_of(r["id"])
        before = lines[i - 1] if 0 < i <= len(lines) else ""
        self.pending = (self.pos, current, self.slots, before)
        if not getattr(self, "worker", None):
            self.worker = threading.Thread(target=self.work, daemon=True)
            self.worker.start()

    def work(self) -> None:
        from radio_ready.rhymes import suggest_for_word
        from radio_ready.scoring import shared

        try:
            sim = shared("similarity")  # one copy for the app, not one per window
            embed = lambda t: sim.model.encode(t, normalize_embeddings=True)  # noqa: E731
        except Exception as e:  # noqa: BLE001
            self.results.put((None, [], str(e)))
            return
        while True:
            job, self.pending = self.pending, None
            if job is None:
                threading.Event().wait(0.05)
                continue
            pos, current, found_slots, before = job
            tokens, out, err = current.split(" "), [], ""
            try:
                k = per_word(len(found_slots))
                for s in found_slots:
                    template = " ".join(tokens[:s["start"]] + ["<mask>" + s["punct"]]
                                        + tokens[s["end"]:])
                    for c in suggest_for_word(template, s["word"], current, embed, k=k,
                                              before=before):
                        out.append({**c, "slot": s})
                out = out[:KEYS]
            except Exception as e:  # noqa: BLE001 (shown, never fatal)
                err = str(e)
            self.results.put((pos, out, err))  # tkinter is only touched by the main thread

    def poll(self) -> None:
        while not self.results.empty():
            pos, found, err = self.results.get()
            if pos is None or pos == self.pos:
                self.suggestions = found
                if err:
                    self.rhymes.config(text=f"rhymes unavailable: {err}")
                elif not found:
                    self.rhymes.config(text="rhymes for the explicit word: none found")
                else:
                    groups: dict[str, list[str]] = {}
                    for n, s in enumerate(found, start=1):
                        groups.setdefault(s["slot"]["word"], []).append(f"{n}={s['word']}")
                    self.rhymes.config(text=f"{SUGGEST_KEY}+n:   " + "      ".join(
                        f"{w}: " + "  ".join(v) for w, v in groups.items()))
        self.root.after(100, self.poll)

    def use_suggestion(self, n: int) -> None:
        if n > len(self.suggestions):
            return
        s = self.suggestions[n - 1]
        tokens = self.edit.get("1.0", "end").strip().split(" ")
        slot = s["slot"]
        tokens[slot["start"]:slot["end"]] = [s["word"] + slot["punct"]]
        self.inserted.setdefault(self.order[self.pos], set()).add(s["word"])
        self.edit.delete("1.0", "end")
        self.edit.insert("1.0", " ".join(tokens))
        self.update_info()
        self.load_suggestions()  # the slots moved: recompute for the new text



# --- local log of every save (for undo / redo) ----------------------------------------------

LOG = paths.PROCESSED / "vetting_log.jsonl"  # local only (data/ is gitignored); no lyrics


def sheet_state() -> dict[str, dict]:
    """The sheet as stored: {row key as JSON: row}."""
    return {json.dumps(list(row_key(r))): r for r in read_sheet()}


class Journal:
    """Every save of one vetting window: what it did (song, line, verdict) and the sheet rows
    it changed, as they were before and after (lyric-free, like the sheet), appended to LOG."""

    def __init__(self, window: str):
        self.window = f"{window} (opened {time.strftime('%Y-%m-%d %H:%M')})"
        self.last: dict | None = None

    def save(self, rows: list[dict], what: str) -> None:
        before = self.last if self.last is not None else sheet_state()
        write_sheet(rows)
        after = sheet_state()
        changes = [{"key": k, "before": before.get(k), "after": after.get(k)}
                   for k in sorted(before.keys() | after.keys()) if before.get(k) != after.get(k)]
        self.last = after
        if changes:
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    "window": self.window, "what": what,
                                    "changes": changes}, ensure_ascii=False) + "\n")


PICK_MODE = "pick one"  # start-window entry: the best of several rewrites of a line
SHOWN_SOURCES = 3  # source names listed per option; more are "+n"


class PickApp:
    """Pick mode: one line, every distinct rewrite of it side by side (radio_ready.pick).

    A number selects a rewrite: it is put in the edit field, where you can change it, and then
    like / superlike / dislike it. The line is finished by a like or superlike (the other
    rewrites shown become not_chosen), "none fits", "dislike all" or "original is fine";
    disliking one rewrite keeps you on the line."""

    def __init__(self, root, rows, keys, options, sections, detector, boundary):
        self.root, self.rows, self.keys, self.options = root, rows, keys, options
        self.sections, self.detector, self.boundary = sections, detector, boundary
        self.pos, self.page, self.sel = 0, 0, None  # sel: index of the selected option
        self.paused, self.past_pause = False, False
        self.seen: dict[tuple, set[int]] = {}  # line -> option indexes shown (pages viewed)
        # line -> {id(row): (row, verdict, edit, sources) before this window finished the
        # line}; rows it added. Finishing a line again first puts these back.
        self.before: dict[tuple, dict[int, tuple]] = {}
        self.added: dict[tuple, list[dict]] = {}
        self.done = set(keys[boundary:])  # lines with a pick-mode verdict
        self.journal = Journal("pick one")
        base = tkfont.nametofont("TkDefaultFont").actual()["family"]
        ctrl = "Cmd" if MAC else "Ctrl"
        root.title("RadioReady vetting: pick one")
        root.geometry("1150x780")
        self.header = tk.Label(root, anchor="w", font=(base, 11), justify="left")
        self.header.pack(fill="x", padx=12, pady=(10, 2))
        tk.Label(root, text="stanza", anchor="w", fg="#777").pack(fill="x", padx=12)
        self.ctx = tk.Text(root, height=4, wrap="word", font=(base, 12), relief="flat",
                           bg="#f9f9f9")
        self.ctx.tag_configure("current", background="#fff3b0")
        self.ctx.pack(fill="x", padx=12)
        self.orig_label = tk.Label(root, text="original", anchor="w", fg="#777")
        self.orig_label.pack(fill="x", padx=12, pady=(8, 0))
        self.orig = tk.Text(root, height=1, wrap="word", font=(base, 15), relief="flat",
                            bg="#f4f4f4")
        self.orig.tag_configure("explicit", foreground="#c0392b", font=(base, 15, "bold"))
        self.orig.pack(fill="x", padx=12)
        self.opts_label = tk.Label(root, anchor="w", fg="#777")
        self.opts_label.pack(fill="x", padx=12, pady=(8, 0))
        self.opts = tk.Text(root, height=12, wrap="word", font=(base, 14), relief="flat",
                            cursor="hand2", spacing1=4, spacing3=4)
        self.opts.tag_configure("num", font=(base, 14, "bold"), foreground="#1f4e79")
        self.opts.tag_configure("new", font=(base, 14, "bold"))
        self.opts.tag_configure("explicit", foreground="#c0392b", font=(base, 14, "bold"))
        self.opts.tag_configure("meta", foreground="#999", font=(base, 10))
        self.opts.tag_configure("was", foreground="#2c6e49", font=(base, 10, "bold"))
        self.opts.tag_configure("selected", background="#dbeafe")
        self.opts.pack(fill="both", expand=True, padx=12)
        self.edit_label = tk.Label(root, anchor="w", fg="#777")
        self.edit_label.pack(fill="x", padx=12, pady=(8, 0))
        self.edit = tk.Text(root, height=1, wrap="word", font=(base, 15), undo=True)
        self.edit.pack(fill="x", padx=12)
        self.edit.tag_configure("explicit", foreground="#c0392b")
        bar = tk.Frame(root)
        bar.pack(fill="x", padx=12, pady=(8, 0))
        for text, command in [("Like (Enter)", lambda: self.finish_selected("like")),
                              (f"Superlike ({ctrl}+Enter)",
                               lambda: self.finish_selected("superlike")),
                              (f"Dislike this one ({ctrl}+D)", self.dislike_selected)]:
            tk.Button(bar, text=text, takefocus=False, command=command).pack(
                side="left", padx=(0, 6))
        tk.Label(bar, text="  |  whole line:", fg="#777").pack(side="left")
        self.line_buttons = []
        for text, command in [("None fits (0)", self.none), ("Dislike all (D)", self.dislike_all),
                              ("Original is fine (O)", self.original_fine)]:
            b = tk.Button(bar, text=text, takefocus=False, command=command)
            b.pack(side="left", padx=(6, 0))
            self.line_buttons.append(b)
        tk.Button(bar, text="Skip (Down)", takefocus=False,
                  command=lambda: self.move(1)).pack(side="right")
        tk.Button(bar, text="Back (Up)", takefocus=False,
                  command=lambda: self.move(-1)).pack(side="right", padx=(0, 6))
        self.info = tk.Label(root, anchor="w", fg="#555", font=(base, 11), justify="left",
                             wraplength=1100)
        self.info.pack(fill="x", padx=12, pady=(6, 0))
        self.status = tk.Label(root, anchor="w", fg="#999")
        self.status.pack(fill="x", padx=12, pady=(0, 8))
        # choosing (nothing selected): keys on the window; editing: keys on the edit field
        for n in range(1, KEYS + 1):
            root.bind(f"<Key-{n}>", lambda e, n=n: self.when_choosing(self.select, n))
            root.bind(f"<KP_{n}>", lambda e, n=n: self.when_choosing(self.select, n))
        for key in ("0", "KP_0"):
            root.bind(f"<Key-{key}>" if key == "0" else f"<{key}>",
                      lambda e: self.when_choosing(self.none))
        for key in ("d", "D"):
            root.bind(f"<Key-{key}>", lambda e: self.when_choosing(self.dislike_all))
        for key in ("o", "O"):
            root.bind(f"<Key-{key}>", lambda e: self.when_choosing(self.original_fine))
        root.bind("<Return>", lambda e: self.when_choosing(self.enter_when_choosing))
        root.bind("<Control-Return>", lambda e: self.when_choosing(self.enter_when_choosing))
        root.bind("<Up>", lambda e: self.when_choosing(self.move, -1))
        root.bind("<Down>", lambda e: self.when_choosing(self.move, 1))
        root.bind("<Right>", lambda e: self.when_choosing(self.turn, 1))
        root.bind("<Left>", lambda e: self.when_choosing(self.turn, -1))
        root.bind("<Next>", lambda e: self.when_choosing(self.turn, 1))
        root.bind("<Prior>", lambda e: self.when_choosing(self.turn, -1))
        self.opts.bind("<Button-1>", self.click)
        self.edit.bind("<FocusIn>", lambda e: self.sel is None and self.root.focus_set())
        self.edit.bind("<Return>", lambda e: self.finish_selected("like") or "break")
        for mod in ["Control"] + (["Command"] if MAC else []):
            self.edit.bind(f"<{mod}-Return>",
                           lambda e: self.finish_selected("superlike") or "break")
            self.edit.bind(f"<{mod}-d>", lambda e: self.dislike_selected() or "break")
            self.edit.bind(f"<{mod}-D>", lambda e: self.dislike_selected() or "break")
        self.edit.bind("<Escape>", lambda e: self.unselect() or "break")
        self.edit.bind("<KeyRelease>", lambda e: self.update_edit_info())
        self.show()

    def when_choosing(self, action, *args):
        """Window keys act only while no rewrite is selected (then they type in the field)."""
        if self.sel is None:
            action(*args)
        return None

    def enter_when_choosing(self) -> None:
        if self.paused:
            self.go_on()
        else:
            self.status.config(text="select a rewrite first: press its number (1-9) or click it")

    # --- the current line -----------------------------------------------------------------

    def key(self) -> tuple[str, int]:
        return self.keys[self.pos]

    def base(self) -> dict:
        sid, n = self.key()
        rec = self.sections[sid][1]
        return {"id": sid, "line": n, "artist": rec["artist"], "title": rec["title"],
                "original": rec["lines"][n - 1]}

    def base_row(self) -> dict:
        return {**self.base(), "line": str(self.key()[1])}

    def dirty(self) -> bool:
        return self.key()[0].startswith(SYNTHETIC_PREFIX)

    def page_range(self) -> range:
        total = len(self.options[self.key()])
        return range(self.page * KEYS, min(total, (self.page + 1) * KEYS))

    def active(self) -> bool:
        return not self.paused and self.pos < len(self.keys)

    def blank(self, message: str) -> None:
        self.header.config(text=message)
        for w in (self.ctx, self.orig, self.opts):
            w.config(state="normal")
            w.delete("1.0", "end")
            w.config(state="disabled")
        self.opts_label.config(text="")
        self.info.config(text="")
        self.unselect(render=False)

    def show(self) -> None:
        self.paused = False
        if self.pos >= len(self.keys):
            self.blank("All lines are done. Close the window.")
            return
        if self.pos == self.boundary and not self.past_pause:
            self.paused = True
            self.blank(f"All {self.boundary} lines to pick are done. Close the window, or press "
                       f"Enter (or Down) to go over the {len(self.keys) - self.boundary} lines "
                       f"you already picked for.")
            return
        sid, n = self.key()
        b, opts = self.base(), self.options[self.key()]
        self.seen.setdefault(self.key(), set()).update(self.page_range())
        marker = pick.marker(self.rows, sid, n)
        self.header.config(text=f'{b["artist"]} - {b["title"]}   line {n}   {len(opts)} '
                                f'rewrites   {len(self.done)}/{len(self.keys)} lines picked'
                                + ("   (was: none fits)" if marker else "")
                                + ("\nDirty direction: the original is a real clean line; pick "
                                   "the most natural explicit version of it (the pair trains "
                                   "explicit -> clean)." if self.dirty() else ""))
        lines = self.sections[sid][1]["lines"]
        start = ((n - 1) // 4) * 4
        self.ctx.config(state="normal")
        self.ctx.delete("1.0", "end")
        for j in range(start, min(len(lines), start + 4)):
            self.ctx.insert("end", f"{lines[j]}\n", ("current",) if j == n - 1 else ())
        self.ctx.config(state="disabled")
        self.orig_label.config(text="original (clean)" if self.dirty() else "original")
        self.orig.config(state="normal")
        self.orig.delete("1.0", "end")
        self.orig.insert("1.0", b["original"])
        self.mark_explicit(self.orig, b["original"], "1.0")
        self.orig.config(state="disabled")
        self.line_buttons[2].config(state="disabled" if self.dirty() else "normal")
        self.unselect()

    def mark_explicit(self, widget, text: str, start: str) -> None:
        widget.tag_remove("explicit", start, "end")
        low = text.lower()
        for w in set(self.detector.find(text)):
            for m in re.finditer(rf"(?<![\w']){re.escape(w)}(?![\w'])", low):
                widget.tag_add("explicit", f"{start}+{m.start()}c", f"{start}+{m.end()}c")

    def render_options(self) -> None:
        opts, b = self.options[self.key()], self.base()
        pages = math.ceil(len(opts) / KEYS)
        self.opts_label.config(text="rewrites (new words in bold)" + (
            f"   page {self.page + 1} of {pages}: Left / Right for the others" if pages > 1
            else ""))
        old = set(WORD.findall(b["original"].lower()))
        self.opts.config(state="normal")
        self.opts.delete("1.0", "end")
        for k, i in enumerate(self.page_range(), start=1):
            o, tag = opts[i], f"opt{k}"
            sel = ("selected",) if i == self.sel else ()
            self.opts.insert("end", f"{k}  ", ("num", tag) + sel)
            start = self.opts.index("end-1c")
            for m in re.finditer(r"\S+", o["text"]):
                word = WORD.findall(m.group(0).lower())
                tags = ("new",) if word and any(w not in old for w in word) else ()
                self.opts.insert("end", m.group(0) + " ", tags + (tag,) + sel)
            self.mark_explicit(self.opts, o["text"], start)
            names = sorted(o["sources"])
            label = ", ".join(names[:SHOWN_SOURCES]) + (
                f" +{len(names) - SHOWN_SOURCES}" if len(names) > SHOWN_SOURCES else "")
            self.opts.insert("end", f"   {label}", ("meta", tag) + sel)
            verdicts = sorted({r.get("verdict") for r in o["rows"] if r.get("verdict")})
            if verdicts:
                self.opts.insert("end", "   was: " + ", ".join(
                    v.replace("_", " ") for v in verdicts), ("was", tag) + sel)
            self.opts.insert("end", "\n")
        self.opts.config(state="disabled")

    def turn(self, step: int) -> None:
        if not self.active():
            return
        pages = math.ceil(len(self.options[self.key()]) / KEYS)
        if pages > 1:
            self.page = (self.page + step) % pages
            self.seen[self.key()].update(self.page_range())
            self.render_options()

    def move(self, step: int) -> None:
        if self.paused:
            if step > 0:
                self.go_on()
            return
        new = self.pos + step
        if 0 <= new <= len(self.keys):
            self.pos, self.page = new, 0
            if self.pos < self.boundary:
                self.past_pause = False
            self.show()

    def go_on(self) -> None:
        self.past_pause = True
        self.show()

    # --- selecting and editing a rewrite --------------------------------------------------

    def click(self, event) -> None:
        for tag in self.opts.tag_names(f"@{event.x},{event.y}"):
            if tag.startswith("opt"):
                self.select(int(tag[3:]))
                return

    def select(self, n: int) -> None:
        if not self.active():
            return
        r = self.page_range()
        if not 0 < n <= len(r):
            return
        self.sel = r[n - 1]
        self.edit.config(state="normal")
        self.edit.delete("1.0", "end")
        self.edit.insert("1.0", self.options[self.key()][self.sel]["text"])
        self.edit_label.config(text=f"rewrite {n}: edit it here if you want, then Enter (like), "
                                    f"{'Cmd' if MAC else 'Ctrl'}+Enter (superlike) or "
                                    f"{'Cmd' if MAC else 'Ctrl'}+D (dislike this one); "
                                    "Esc goes back to choosing")
        self.render_options()
        self.edit.focus_set()
        self.edit.mark_set("insert", "end-1c")
        self.update_edit_info()
        self.info.config(text="")

    def unselect(self, render: bool = True) -> None:
        self.sel = None
        self.edit.config(state="normal")
        self.edit.delete("1.0", "end")
        self.edit_label.config(text="press a number to select a rewrite (it appears here, "
                                    "to edit if you want)")
        self.root.focus_set()
        if render and self.active():
            self.render_options()
            self.info.config(
                text="1-9 or click: select a rewrite     0: none fits     D: dislike all     "
                     + ("" if self.dirty() else "O: the original line is fine     ")
                     + "Up / Down: previous / next line"
                     + ("     Left / Right: other rewrites"
                        if len(self.options[self.key()]) > KEYS else ""))

    def update_edit_info(self) -> None:
        if self.sel is None:
            return
        text = self.edit.get("1.0", "end").strip()
        self.mark_explicit(self.edit, text, "1.0")
        left = self.detector.find(text)
        self.status.config(text=f"syllables {syllables(self.base()['original'])} -> "
                                f"{syllables(text)}"
                                + (f"   explicit: {', '.join(sorted(set(left)))}" if left
                                   else ""))

    # --- verdicts -------------------------------------------------------------------------

    def remember(self, row: dict) -> None:
        self.before.setdefault(self.key(), {}).setdefault(
            id(row), (row, row.get("verdict", ""), row.get("edit", ""), row.get("sources", "")))

    def undo_line(self) -> None:
        """Put back what this window did when it last finished the current line, so a new
        choice replaces the old one (verdicts given before, and single dislikes, stay)."""
        key = self.key()
        for row, verdict, edit, srcs in self.before.get(key, {}).values():
            row["verdict"], row["edit"], row["sources"] = verdict, edit, srcs
        for row in self.added.get(key, []):
            if row in self.rows:
                self.rows.remove(row)
            for o in self.options[key]:
                if row in o["rows"]:
                    o["rows"].remove(row)
        self.before[key], self.added[key] = {}, []

    def rows_of(self, i: int, track: bool = True) -> list[dict]:
        """The sheet rows of option i, a new row for a sample not yet in the sheet."""
        o = self.options[self.key()][i]
        new = not o["rows"]
        rows = pick.option_rows(self.rows, o, self.base())
        if track:
            if new:
                self.added.setdefault(self.key(), []).extend(rows)
            for r in rows:
                self.remember(r)
        return rows

    def mark_shown(self, verdict: str, skip: int | None = None) -> None:
        """Every option shown (pages viewed) but `skip`: `verdict`, unless it has a verdict of
        its own (given in another list, or a single dislike here)."""
        for i in sorted(self.seen.get(self.key(), ())):
            if i != skip:
                for r in self.rows_of(i):
                    if r.get("verdict", "") in ("", NOT_CHOSEN):
                        r["verdict"] = verdict

    def set_marker(self, on: bool) -> None:
        b = self.base()
        row = pick.empty_row(self.rows, b["id"], b["line"])
        if row is not None:
            self.remember(row)
        pick.set_marker(self.rows, b, on)
        if on and row is None:
            self.added.setdefault(self.key(), []).append(
                pick.empty_row(self.rows, b["id"], b["line"]))

    def your_version(self, base: dict, text: str, verdict: str, names: set[str]) -> None:
        cell = diff_cell(base["original"], text)
        for r in self.rows:  # the same text may already be a row: remember it as it was
            if r["id"] == base["id"] and r["line"] == base["line"] \
                    and r.get("rewrite_diff", "") == cell:
                self.remember(r)
        count = len(self.rows)
        mine = add_your_version(self.rows, base, text, verdict, names)
        if mine is None:  # the same text has another verdict: keep yours on the base row
            self.remember(base)
            base["edit"], base["verdict"] = text, verdict
        elif len(self.rows) > count:
            self.added.setdefault(self.key(), []).append(mine)

    def finish_selected(self, verdict: str) -> None:
        """Like or superlike the selected rewrite (as edited); the others shown: not_chosen."""
        if not self.active():
            return
        if self.sel is None:
            self.status.config(text="select a rewrite first: press its number (1-9) or click it")
            return
        text = " ".join(self.edit.get("1.0", "end").split())
        dirty = self.dirty()
        if not text or bool(self.detector.find(text)) != dirty:
            self.status.config(text="the explicit version needs an explicit word" if dirty
                               else "an explicit word is left: change it first (or Esc)")
            return
        i, n = self.sel, self.sel - self.page * KEYS + 1
        self.undo_line()
        o = self.options[self.key()][i]
        rows = self.rows_of(i)
        if text != o["text"]:
            # your own version: a row of its own (as in the one-at-a-time view); the rewrite
            # you started from is marked edited
            self.your_version(rows[0], text, verdict, (o["sources"] - {HUMAN}) or {PICK})
            for r in rows:
                if r.get("verdict", "") in ("", NOT_CHOSEN):
                    r["verdict"] = "edited"
            saved = f"your version of rewrite {n} ({verdict})"
        else:
            for r in rows:
                r["verdict"] = verdict
            saved = f"rewrite {n} {verdict}"
        self.mark_shown(NOT_CHOSEN, skip=i)
        self.set_marker(False)
        self.save(saved)

    def dislike_selected(self) -> None:
        """Dislike the selected rewrite and stay on the line."""
        if not self.active() or self.sel is None:
            return
        n = self.sel - self.page * KEYS + 1
        for r in self.rows_of(self.sel, track=False):
            snap = self.before.get(self.key(), {}).get(id(r))
            if snap is not None:  # a later new choice must not undo this dislike
                self.before[self.key()][id(r)] = (r, "dislike", snap[2], snap[3])
            r["verdict"] = "dislike"
        self.write(f"rewrite {n} dislike")
        self.unselect()

    def none(self) -> None:
        if not self.active():
            return
        self.undo_line()
        self.mark_shown(NOT_CHOSEN)
        self.set_marker(True)
        self.save("none fits")

    def dislike_all(self) -> None:
        if not self.active():
            return
        self.undo_line()
        self.mark_shown("dislike")
        self.set_marker(False)
        self.save("all disliked")

    def original_fine(self) -> None:
        """The original line needs no change: your version of it is the original (liked)."""
        if not self.active() or self.dirty():
            return
        self.undo_line()
        b = self.base_row()
        self.your_version(b, b["original"], "like", {PICK})
        self.mark_shown(NOT_CHOSEN)
        self.set_marker(False)
        self.save("original is fine")

    def write(self, saved: str) -> bool:
        b = self.base()
        try:
            self.journal.save(self.rows, f'{b["artist"]} - {b["title"]} line {b["line"]}: '
                                         f'{saved}')
            self.status.config(text=f"saved: line {b['line']}: {saved}")
            return True
        except PermissionError:
            self.status.config(text="could not save: close the sheet in Excel (kept in memory)")
            return False

    def save(self, saved: str) -> None:
        self.done.add(self.key())
        self.write(saved)
        self.pos, self.page = self.pos + 1, 0
        self.show()


def pick_queue(rows, options) -> tuple[list[tuple], int]:
    """(lines, how many still to pick): lines without a pick-mode verdict first, in section
    order; a line every option of which has a verdict already counts as picked."""
    markers = {(r["id"], int(r["line"])) for r in rows if pick_marker(r)}

    def done(k):
        opts = options[k]
        return k in markers or all(o["rows"] and all(r.get("verdict") for r in o["rows"])
                                   for o in opts) or any(
            r.get("verdict") == NOT_CHOSEN for o in opts for r in o["rows"])
    todo = sorted(k for k in options if not done(k))
    return todo + sorted(k for k in options if done(k)), len(todo)


def open_pick(window, rows, sections, options) -> bool:
    keys, boundary = pick_queue(rows, options)
    if not keys:
        return False
    PickApp(window, rows, keys, options, sections, ExplicitDetector(), boundary)
    return True


def vetting_queue(rows: list[dict], name: str) -> tuple[list[int], list[int]]:
    """(unvetted, vetted) row indexes a list shows. Every version of a line is an option of its
    own; repeated lines of a section share their versions (radio_ready.pairs.share_repeats),
    so a rewrite is asked once for all occurrences of a line, and not again when the same text
    already has a verdict on any of them. The human list asks a line until any source has an
    accepted version of it, and not while a proposal of it waits for a verdict."""
    if name == GARBAGE:
        mine = [k for k, r in enumerate(rows) if garbage(r)]
    else:
        mine = [k for k, r in enumerate(rows) if (name == ALL or name in source_names(r))
                and not garbage(r) and not pick_marker(r)]
    unvetted = [k for k in mine if not rows[k].get("verdict")]
    group = lambda r: (r["id"], line_key(r.get("original", "")))  # noqa: E731
    text = lambda r: (r.get("edit") or "").strip() or r.get("rewrite", "")  # noqa: E731
    if name == HUMAN:
        settled = {(r["id"], r["line"]) for r in rows
                   if r.get("verdict", "").strip().lower() in APPROVE
                   or (r.get("rewrite") and not r.get("verdict", "").strip())}
        accepted = {group(r) for r in rows if r.get("verdict", "").strip().lower() in APPROVE}
        unvetted = [k for k in mine if f"{HUMAN}: {HUMAN_REQUEST}" in rows[k].get("sources", "")
                    and (rows[k]["id"], rows[k]["line"]) not in settled
                    and group(rows[k]) not in accepted]
    judged = {(group(r), text(r)) for r in rows if r.get("verdict")}
    queued, kept = set(), []
    for k in sorted(unvetted, key=lambda k: (rows[k]["id"], int(rows[k]["line"]))):
        key = (group(rows[k]), text(rows[k]))
        if key in judged or key in queued:
            continue
        queued.add(key)
        kept.append(k)
    return kept, [k for k in mine if rows[k].get("verdict")]


def open_source(window, name: str, rows, sections) -> bool:
    """A vetting window over the rows of one source (or all): every unvetted line first, then,
    after a pause screen, the lines already vetted."""
    unvetted, vetted = vetting_queue(rows, name)
    if not unvetted and not vetted:
        return False
    counts, total = word_rarity()
    swaps, n_swaps = substitution_counts(rows)

    def ranked(ks):
        """Most original substitutions first: words the proposals rarely add, then words rare
        in clean lyrics."""
        def score(k):
            text = rows[k].get("edit") or rows[k].get("rewrite", "")
            return (round(uniqueness(rows[k]["original"], text, swaps, n_swaps), 1),
                    uniqueness(rows[k]["original"], text, counts, total))
        return sorted(ks, key=score, reverse=True)

    App(window, rows, ranked(unvetted) + ranked(vetted), sections, ExplicitDetector(), name,
        boundary=len(unvetted))
    return True


class Launcher:
    """Start window: pick a source and vet it. Pairs update by themselves in the background."""

    def __init__(self, root):
        self.root = root
        root.title("RadioReady vetting")
        root.geometry("760x440")
        base = tkfont.nametofont("TkDefaultFont").actual()["family"]
        tk.Label(root, text="Double-click or Enter to vet. New runs and all pairs update by "
                            "themselves (new runs within 30 s while no vetting window is open).",
                 anchor="w", fg="#555").pack(fill="x", padx=12, pady=(10, 4))
        self.list = tk.Listbox(root, font=(base, 12), activestyle="dotbox")
        self.list.pack(fill="both", expand=True, padx=12)
        self.list.bind("<Double-Button-1>", lambda e: self.open())
        self.list.bind("<Return>", lambda e: self.open())
        bar = tk.Frame(root)
        bar.pack(fill="x", padx=12, pady=8)
        tk.Button(bar, text="Vet", width=12, command=self.open).pack(side="left")
        self.status = tk.Label(root, anchor="w", fg="#777", justify="left", wraplength=730)
        self.status.pack(fill="x", padx=12, pady=(0, 10))
        self.busy, self.again, self.waiting, self.windows = False, False, None, 0
        self.done: queue.Queue = queue.Queue()
        self.reload()
        self.runs = self.run_files()
        self.start_update()
        self.root.after(WATCH_MS, self.watch)

    def reload(self) -> None:
        self.sections = load_sections()
        self.rows = load_sheet(self.sections)
        self.pick_options = None  # gathered in the background (reads every run's samples)
        rows, found = self.rows, queue.Queue()

        def work():
            try:
                found.put(pick.gather(rows, self.sections, ExplicitDetector()))
            except Exception as e:  # noqa: BLE001 (shown in the window)
                found.put(e)

        def wait():
            try:
                result = found.get_nowait()
            except queue.Empty:
                self.root.after(300, wait)
                return
            if rows is self.rows:  # not reloaded meanwhile
                self.pick_options = result
                self.refresh()

        threading.Thread(target=work, daemon=True).start()
        self.root.after(300, wait)
        self.refresh()

    def pick_count(self) -> str:
        if self.pick_options is None:
            return "gathering rewrites ..."
        if isinstance(self.pick_options, Exception):
            return f"failed: {self.pick_options}"
        keys, todo = pick_queue(self.rows, self.pick_options)
        return f"{len(keys) - todo}/{len(keys)} lines picked"

    def refresh(self) -> None:
        keep = self.selected()
        self.items = [(PICK_MODE, f"{PICK_MODE}: the best of several rewrites of a line, "
                                  f"all sources    {self.pick_count()}")]
        self.items.append((ALL, f"{ALL}    {self.count(ALL)}"))
        self.items.append((HUMAN, f"{HUMAN} (finish sections yourself)    {self.count(HUMAN)}"))
        self.items.append((GARBAGE, f"{GARBAGE} (no change or nonsense, all sources)    "
                                    f"{self.count(GARBAGE)}"))
        # sources with runs on this machine, then those known only from the shared sheet
        # (outputs/ is not shared: a teammate vets every proposal through the sheet)
        names = list(sources())
        names += sorted({n for r in self.rows for n in source_names(r)} - set(names)
                        - {HUMAN, PICK})
        for name in names:
            self.items.append((name, f"{name}    {self.count(name)}"))
        self.list.delete(0, "end")
        for _, label in self.items:
            self.list.insert("end", label)
        names = [n for n, _ in self.items]
        k = names.index(keep) if keep in names else 0
        self.list.selection_set(k)
        self.list.activate(k)
        self.list.focus_set()

    def count(self, name: str) -> str:
        if name == HUMAN:
            asked = {(r["id"], r["line"]) for r in self.rows
                     if f"{HUMAN}: {HUMAN_REQUEST}" in r.get("sources", "")}
            done = {(r["id"], r["line"]) for r in self.rows
                    if r.get("verdict", "").strip().lower() in APPROVE} & asked
            return f"{len(done)}/{len(asked)} lines finished" if asked else "nothing to finish"
        unvetted, vetted = vetting_queue(self.rows, name)
        if not unvetted and not vetted:
            return "new: its lines appear after the update" if self.busy else "nothing to vet"
        return f"{len(vetted)}/{len(vetted) + len(unvetted)} lines vetted"

    def selected(self) -> str | None:
        sel = self.list.curselection() if hasattr(self, "items") else ()
        return self.items[sel[0]][0] if sel else None

    # --- background update --------------------------------------------------------------------

    @staticmethod
    def run_files() -> dict[str, float]:
        """Generation runs on this machine, with their modification times."""
        return {f.name: f.stat().st_mtime for f in paths.GENERATIONS_DIR.glob("*.jsonl")}

    def watch(self) -> None:
        """New or changed runs are picked up by themselves: an update runs as soon as no
        vetting window is open (a window holds its own copy of the sheet)."""
        runs = self.run_files()
        if runs != self.runs and not self.windows:
            self.runs = runs
            self.status.config(text="New runs found ...")
            self.start_update()
        self.root.after(WATCH_MS, self.watch)

    def start_update(self) -> None:
        if self.busy:
            self.again = True  # one more round after this one (new verdicts came in)
            return
        self.busy = True
        self.status.config(text="Updating pairs in the background ...")

        def work():
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out):
                    text = update()
            except Exception as e:  # noqa: BLE001 (shown in the window)
                text = f"update failed: {e}"
            self.done.put(text)

        threading.Thread(target=work, daemon=True).start()
        self.root.after(300, self.poll)

    def poll(self) -> None:
        try:
            text = self.done.get_nowait()
        except queue.Empty:
            self.root.after(300, self.poll)
            return
        self.busy = False
        self.reload()
        final = [l for l in text.splitlines() if l.startswith(("final:", "lines:", "update failed",
                                                              "removed old"))]
        self.status.config(text="Up to date. " + " ".join(l.split(" {")[0] for l in final))
        if self.again:
            self.again = False
            self.start_update()
        elif self.waiting:
            name, self.waiting = self.waiting, None
            self.open(name)

    # --- vetting ------------------------------------------------------------------------------

    def open(self, name: str | None = None) -> None:
        name = name or self.selected()
        if not name:
            return
        if self.busy:  # the update writes the sheet: open the window once it is done
            self.waiting = name
            self.status.config(text=f"Updating pairs ... {name} opens when it is done.")
            return
        if name == PICK_MODE and not isinstance(self.pick_options, dict):
            self.pick_options = pick.gather(self.rows, self.sections, ExplicitDetector())
        window = tk.Toplevel(self.root)
        if not (open_pick(window, self.rows, self.sections, self.pick_options)
                if name == PICK_MODE else open_source(window, name, self.rows, self.sections)):
            window.destroy()
            self.status.config(text="Nothing to vet here.")
            return

        self.windows += 1

        def closed():
            window.destroy()
            self.windows -= 1
            self.refresh()
            if not self.windows:  # never while a vetting window can still write the sheet
                self.start_update()

        window.protocol("WM_DELETE_WINDOW", closed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vet synthetic rewrites line by line.")
    parser.add_argument("source", nargs="?", default=None,
                        help="a source name (default: the start window)")
    args = parser.parse_args()
    root = tk.Tk()
    if args.source == PICK_MODE:
        sections = load_sections()
        rows = load_sheet(sections)
        if not open_pick(root, rows, sections, pick.gather(rows, sections, ExplicitDetector())):
            raise SystemExit("no line has two or more rewrites")
    elif args.source:
        sections = load_sections()
        if not open_source(root, args.source, load_sheet(sections), sections):
            raise SystemExit(f"nothing to vet for {args.source}")
    else:
        Launcher(root)
    root.mainloop()


if __name__ == "__main__":
    main()
