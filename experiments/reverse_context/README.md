# Reverse context

The 7B rewrites an explicit line while seeing the song backwards around it, so it cannot just
continue or copy the line before it (the failure of the infill pilot: 28 of 60 infill lines
copied a line of the stanza).

`reverse.py`: the lines after the explicit line in reverse order above it (`after`), or also
the lines before it, reversed, below it (`full`). The prompt says the order is reversed and
names the explicit words to avoid. No gates; every sample is recorded.

## Pilot, 27 Nov 2026 (20 train-split lines, 3 samples per variant, Qwen2.5-7B-Instruct)

| Variant | Copies a line of the section | Explicit word left | New words (median) | Meaning (median) |
| --- | --- | --- | --- | --- |
| after | 4 of 60 | 0 | 44% | 0.61 |
| full | 4 of 60 | 0 | 50% | 0.52 |

New words: share of the rewrite's words not in the original line. Meaning: all-distilroberta
cosine to the original. Copy: spelling overlap above 0.6 with another line of the section
(some are lines the section itself repeats).

- The lines are rewritten, not word-swapped, and usually keep the line's start, idea and
  ad-libs; `after` stays closer to the original than `full`.
- Very short lines can fall out of the song voice into assistant replies (meaning about 0.1).
- Some lines barely change (only the explicit word dropped).
