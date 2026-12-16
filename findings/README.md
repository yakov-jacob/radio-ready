# Findings

One line per experiment; details in the linked files. Human vetting numbers are from
`annotations/vetting.csv` (share of vetted lines accepted as written = like + superlike; only proposals that passed the source's filters count for it, the share that failed them is its fail rate, new words edited = share of the words a rewrite introduced that the final version replaced (and how many of those with a suggested rhyme), and edits of failed rewrites are human versions; `python -m radio_ready.pairs --stats`).

## Data preparation

| Topic | Result |
| --- | --- |
| Explicit-word detection (MGPHot gold, 16,036 songs) | Learned word list after human vetting: macro-F1 95.4 (precision 88.9, recall 96.2). Surge list at severity >= 2 misses common profanity (shit 1.2, bitch 1.4); at >= 1 it adds everyday words (finger, sheet). Pipeline detector = vetted learned list + Surge words among learned candidates (95.2). |
| Genius sections | 100,169 explicit sections, one per artist (75% rap); cleaning maps homoglyphs, drops scrape junk, filler lines and repeated choruses. |
| Kidz Bop | 300 of 1,353 rows delete the line; most censored words are not radio-explicit (kiss, body, god). Used only as a side-by-side and evaluation set: 119 explicit sections, 50 in the pilot. |
| Official clean versions (Genius) | 421 clean/explicit song pairs; explicit lines are rewritten (643), bleeped (548), muted (224), partial (87) or different (43). 218 fully rewritten sections serve as human references. |
| ParaDeHate | 7,637 usable pairs. The GPT-4o-mini rewrites formalize dialect: AAE proportion 0.225 -> 0.125; 18% of pairs lose >= 0.2. |
| Licenses | `cmudict` Python package is GPL; replaced by reading the BSD-style CMU dictionary file directly (identical output on 29,415 lines). |

## Rewrite generation

| Method | Result |
| --- | --- |
| **free v2** (`free.py`, 7B, section context, stock swaps named) | **Best local method: 69% accepted as written, 7% disliked (29 filter-passed lines; 78% of its 282 proposals fail the filters; 14% of the words it introduced were edited)**, ahead of Claude (59% / 27%) and Gemini (58% / 28%). Chosen for the training data. [free_prompt.md](free_prompt.md) |
| free v3 (mined stock swaps per explicit word) | Stock swaps in rewritten lines: 7 of 20 against 12 of 22 for v2 on the same sections. 46% accepted, 46% edited, 8% disliked (52 lines). |
| Section order for generation runs | The sections file is sorted by artist name; the free v2/v3 runs took it in order (sections 11-817), so artists whose names start with symbols, digits or early letters are over-represented in those pairs. Runs now take a seeded random sample (`free.py --order random`, the default). |
| Lines saturated with profanity | Filter-passed proposals by explicit words in the original line: 1 word 48% accepted as written (791 vetted), 2 words 49% (79), 3+ words 8% (12; half edited). 17,101 of 235,606 explicit lines are dense (>= 3 explicit words, or >= 2 that are >= 25% of the line). `free.py --dense` targets only those lines. |
| One free rewrite per line (free v4, dropped) | 7B rewriting most of each line from its stanza, with a user-written prompt; on the 47 open dense lines: 36 rewritten, 26 mostly, but only 8 kept the end rhyme, and many drifted off-meaning or nearly copied a neighbor line. Dropped as a method; its lines stay in the sheet as data (source free-v4). |
| free v1 | 56% accepted, 0% disliked (16 lines). Naming the stock swaps (v2) cut them from 11 to 4 of 27 lines. |
| sing v2 (`sing.py`, 7B meaning draft + sing pass) on the human-list lines | 62 of 101 lines proposed (55 drafts, 7 sung); the draft wins unless it breaks rhyme or meter. The draft sometimes returns another line of the stanza; candidates must now keep meaning to the original and not copy a line. Not vetted yet. |
| match v4 / sing v3 (`sing.py --scope all`) on all missing lines | 841 lines in 441 sections: match-v4 proposes 411, sing-v3 338 (488 lines with either). Drafts fail mostly because the 7B keeps an explicit word (199) or toxicity rejects a kept "damn"; 126 drift from the original. match-v4 so far: 39% accepted, 23% disliked (31 lines). |
| Noise (14B, noise-vowels) on 238 complementary sections | Sections with disliked commercial rewrites or only stock-swap accepted lines: 144 of 238 pass the filters. Noise source overall: 52% accepted, 34% disliked (61 lines). |
| solid (`rewrite.py`, 7B draft + 14B) | 49% accepted, 19% disliked (116 lines); proposes far fewer lines (8 of 27 on Genius). |
| Vetted training pairs only (2026-12-15) | solid-v1 needed no approval, so 111 of the 607 pairs in `pairs/final` (18%) had lines never vetted (and 6 kept a model line you had marked edited). Every source now needs approval: `final` is 494 pairs, each changed line liked, superliked or written by you. SFT data built before this date (all earlier adapters) includes the unvetted pairs. |
| Vetting ablation sets (`pairs.py --ablation`) | vetted = final (494 pairs); unvetted: model versions of the same sections, same counts, no verdicts (398; 81 vetted pairs are lines only you wrote, with no model version; 181 identical to a vetted pair); unvetted_all: every usable model version (1,777); combined: vetted + unvetted_all (2,045). Not trained yet. |
| `generate.py` whole section (v1) | Left explicit words in 37% of pilot sections and changed 27% of clean lines. |
| `generate.py` marked lines (v3, v5) | Clean in 90% of pilot sections, close syllables and rhyme; all `generate.py` pilot runs together: 19% accepted, 71% disliked (259 lines). The 7B standardizes dialect (gon' -> 'll). |
| `generate.py` lines + neighbors (v4) | Freer, but shuffled or invented lines and normalized dialect in neighbor lines. |
| Qwen3-14B (4-bit, embeddings on CPU) | Best meter and rhyme on the pilot, but often returns the explicit line unchanged (7 of 10 clean). |
| Best-of-N with ParaDeHate filters | Used by `generate.py` and `free.py`; the filters remove explicit, toxic and off-meaning candidates. |
| Matching to real clean Genius lines | Retrieved lines rarely keep the meaning (cosine 0.35-0.6); a 7B word-replacement draft does (0.75-0.95). |
| Rhyme swap (`rhyme_swap.py`) | 17 usable of 67 pilot lines; rhyme v2: 25% accepted, 50% disliked (8 lines). |
| Noise styles (explicit words replaced by made-up sounds) | 52% accepted, 34% disliked (61 filter-passed lines; the sense filter drops gibberish). |
| Few-shot full sections (real clean versions as examples) | 1 of 10 pilot sections clean for both 7B and 14B: the models copied the section. Dropped. |
| Commercial windows (3-line windows, Claude) | 39% accepted, 45% disliked (67 lines). |

## Baselines (test sections, `radio_ready.baselines`, `radio_ready.evaluate --group test`)

Outputs shared as word diffs in `baselines/<system>.patch.jsonl` (`python -m radio_ready.baselines --rebuild`); scores in [baselines_test_summary.csv](baselines_test_summary.csv) and per section in [baselines_test_scores.csv](baselines_test_scores.csv). No significance tests.

| System | Result (250 test sections) |
| --- | --- |
| bart-detox | Highest radio_j (0.199): clean 0.83, rhyme kept 0.81, but syllables within 1 only 0.59. |
| free v2, prompted once (7B, the six examples of its first runs, frozen stock swaps, one greedy answer per block) | radio_j 0.178: best form among model baselines (syllables within 1 0.85, similarity 0.98), but clean only 0.59; it often keeps one of two swears or the n-word, and sometimes swaps a swear or slur for another. |
| dictionary / qwen-7b-lines | radio_j 0.174 / 0.169, close to free v2 (differences untested). |
| reverse context, prompted once (7B, lines after the target in reverse order, greedy) | Cleanest model baseline (0.99) and most fluent (0.88; highest j 0.50), but radio_j 0.114: rhyme kept 0.38, syllables within 1 0.59, chrF to human references 51 (others ~70). It rewrites lines as plain prose and loses slang. |
| qwen-7b / mute / qwen-base | radio_j 0.113 (76% coverage) / 0.105 / 0.054 (48% coverage). |
| free v3 and free v2 teacher (frozen) | Not run as baselines: freezing removes v3's learned stock table, and teacher mode only adds sampling and filters to v2. |

## Failed experiments (`experiments/failed/`)

| Experiment | Result |
| --- | --- |
| Human DPO (`human_dpo.py`): DPO + 0.2 NLL on your own vetting (your edit > the edited proposal, chosen > not chosen, accepted lines as NLL only; superlikes weighted 2), from `rr_controlled_stage2`, Adafactor, batch 1, 3 epochs | 311 edit and 51 pick pairs (222 + 48 train). Memorized: train accuracy 1.0, but val DPO loss rose 0.693 -> 0.92; best checkpoint (step 250) is the SFT model. Pair agreement with your picks: SFT 43% val / 31% test, human DPO 41% / 38% (16 test pairs). |
| LLM judge (`judge.py`, Qwen2.5-7B, 8 vetted examples in the prompt, A/B logits in both orders) | On 351 pairs: 44% agreement with your picks (order-consistent 52%); accept vs edited/disliked on 1,279 vetted lines: AUC 0.53. The hand reward of `dpo.py` does better (59%, AUC 0.64; fitted weights 67%). A Qwen3-14B judge was stopped unfinished. |

## Future work

| Topic | Note |
| --- | --- |
| Drop penalty (BLEU-like) | Score rewrites so that only deleting an explicit word, with no flavorful substitute, loses: a brevity penalty `exp(1 - syllables(original) / syllables(rewrite))` when the rewrite is shorter, times the mean over explicit words of (aligned slot filled with a new content word) x (rarity of that word among all proposals, so stock swaps score low). Drop-only rewrites are rare among filter-passed proposals now (0-6% for current sources, 5-8% for the pilots, all disliked when vetted), so it matters most as an evaluation metric and DPO preference signal for the fine-tuned 1.5B. |
| Explicit detector senses | The detector is a word list and stays strict: some vetted lines keep a flagged word in a clean sense (the 'Gram, headline clips, suck at, a name like Dick). Sense-aware detection is left for later. |
